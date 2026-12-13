import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from AlphaEdit import AlphaEdit_main as alpha
from memit import memit_seq_main as memit
from nse import nse_main as nse

from . import metrics
from .checkpoints import (
    check_budget, digest, load_state, precompute_nse, restore, save_tensor,
)
from .corpus import benchmark, extend_anchor_pool, prefix_indices, statistics
from .data_splits import Setting, exclusions, objective, partition, select
from .nullspace import (
    CASCADE, INTER, RANDOM, SPECTRAL, STATIC, STATIC_ANCHOR, Projectors, diagnostics,
    clock, project, refresh,
)
from .reporting import BASELINES, selected_arms

WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
MODEL_REVISIONS = {"gpt2-xl": "15ea56dee5df4983c59b2538573817e1667135e2"}
MODELS = {"gpt2-xl": "gpt2-xl", "gpt-j-6b": "EleutherAI/gpt-j-6B"}


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def parameters(model_id):
    filename = model_id.replace("/", "_") + ".json"
    return {
        STATIC: alpha.AlphaEditHyperParams.from_json(f"hparams/AlphaEdit/{filename}"),
        "MEMIT_seq": memit.MEMITHyperParams.from_json(f"hparams/MEMIT/{filename}"),
        "NSE": nse.NSEHyperParams.from_json(f"hparams/NSE/{filename}"),
    }


def apply(model, tok, rows, params, arm, cache, projections, template=None):
    requests = [dict(r["requested_rewrite"], case_id=r["case_id"]) for r in rows]
    args = model, tok, requests, params.get(arm, params[STATIC])
    if arm == "MEMIT_seq":
        # The public entry point omits cache_c in its call to execute_memit.
        execute = partial(memit.execute_memit, cache_c=cache)
        with patch.object(memit, "execute_memit", execute):
            return memit.apply_memit_seq_to_model(*args, cache_c=cache)[1]
    if arm == "NSE":
        return nse.apply_nse_to_model(
            *args, cache_c=cache, cache_template=template
        )[1]
    return alpha.apply_AlphaEdit_to_model(*args, cache_c=cache, P=projections)[1]


class Experiment:
    def __init__(self, model, tok, params, names, stats, resources, config,
                 root, deadline, banks):
        self.root, self.deadline, self.banks = root, deadline, banks
        self.model, self.tok, self.params = model, tok, params
        self.names, self.resources, self.config = names, resources, config
        self.general, self.pool, self.clean = stats
        self.texts = [tok.decode(row) for row in self.pool.tolist()]
        self.selections = {}
        self.device = next(model.parameters()).device
        self.weights = [model.get_submodule(name).weight for name in names]
        self.original = [w.detach().cpu().clone() for w in self.weights]
        self.threshold = params[STATIC].nullspace_threshold
        self.static = [
            project(c.to(self.device), self.threshold)[0].cpu() for c in self.clean
        ]
        self.general = self.general.chunk(2)
        self.initial = [metrics.nll(model, x) for x in self.general]
        alpha.CONTEXT_TEMPLATES_CACHE = None
        seed(42)
        self.templates = alpha.get_context_templates(model, tok)
        alpha.CONTEXT_TEMPLATES_CACHE = self.templates
        model_id = model.config._name_or_path.replace("/", "_")
        for module in (memit, nse):
            module.CONTEXT_TEMPLATES_CACHE = self.templates
            module.COV_CACHE = {
                (model_id, name): cov for name, cov in zip(names, self.clean)
            }

    def measure(self, names):
        return refresh(self.model, names, self.anchors)

    def set_anchors(self, records, end):
        count = self.config["anchor_count"]
        key = exclusions(records[:end])
        if key not in self.selections:
            eligible = prefix_indices(self.texts, records, end)
            if len(eligible) < count:
                raise ValueError(f"Only {len(eligible)} anchors survive at edit {end}")
            self.selections[key] = eligible[:count], len(eligible)
        indices, self.surviving = self.selections[key]
        self.anchors = self.pool[indices]
        return digest(self.anchors)

    def clean_anchor_moments(self):
        path = self.root / "clean_anchor_moments" / (digest(self.anchors) + ".pt")
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        current = [w.detach().cpu().clone() for w in self.weights]
        try:
            restore(self.weights, self.original)
            paired = self.measure(self.names)
            save_tensor(path, paired)
            return paired
        finally:
            restore(self.weights, current)

    def static_anchor_projectors(self, setting, bank):
        """Hold weights at W0, matching the live arm's current causal bank."""
        path = self.root / "state" / f"static_anchor_{bank}_{setting.beta}.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        initial = self.clean_anchor_moments()
        frozen = []
        for anchor, clean in zip(initial, self.clean, strict=True):
            cov = anchor.lerp(clean, setting.beta).to(self.device)
            frozen.append(project(cov, self.threshold)[0].cpu())
        save_tensor(path, frozen)
        return frozen

    def evaluate(self, records, projections, dev):
        size = self.config["num_edits"]
        result = metrics.score(self.model, self.tok, records, size)
        baseline = self.initial[int(dev)]
        delta = metrics.nll(self.model, self.general[int(dev)]) - baseline
        result.update(
            anchor_ppl=math.exp(baseline + delta),
            anchor_ppl_ratio=math.exp(delta),
            anchor_nll_delta=delta,
        )
        if not dev:
            live = self.measure(self.names)
            result["layers"] = diagnostics(
                self.weights, self.original, self.clean, live, self.static,
                projections.used if projections else None, self.threshold,
                self.clean_anchor_moments(),
            )
            if self.resources:
                seed(42)
                result.update(metrics.generation(
                    self.model, self.tok, records,
                    self.config["generation_cases"], self.resources,
                ))
        return result

    def trajectory(self, records, arm, setting, output, persist, matched=None,
                   dev=False):
        restore(self.weights, self.original)
        size = self.config["num_edits"]
        total = len(records) // size
        phase = "dev" if dev else "test"
        key = f"{arm}_{setting.beta}_{setting.gamma}_{setting.power}"
        path = self.root / "state" / f"{phase}_{key}.pt"
        identity = dict(arm=arm, setting=asdict(setting), banks=self.banks)
        output.update(identity)
        output.setdefault("completed_batch", 0)
        output.setdefault("anchor_digests", [])
        output.setdefault("ranks", [])
        output.setdefault("checkpoints", [])
        output["pool_total"] = len(self.pool)
        output.setdefault("pool_surviving_min", len(self.pool))
        template = None
        if arm == "NSE":
            seed(42)
            template = precompute_nse(
                self.model, self.tok, records, self.params[arm], self.templates,
                self.root, self.deadline, persist,
            )
        cache = load_state(path, identity, output, self.weights, total)
        if cache is None:
            cache = torch.zeros(len(self.names), *self.clean[0].shape)
        else:
            end = output["completed_batch"] * size
            if self.set_anchors(records, end) != output["anchor_digests"][-1]:
                raise ValueError("Saved anchor selection changed")
        for batch in range(output["completed_batch"] + 1, total + 1):
            estimate = max(300, output.get("elapsed_sec", 0) * 1.15)
            check_budget(self.deadline, estimate)
            start = time.monotonic()
            seed(42 + batch)
            end = batch * size
            bank_hash = self.set_anchors(records, end)
            projections = None
            editing = clock(self.device)
            static = self.static
            if arm == STATIC_ANCHOR:
                static = self.static_anchor_projectors(setting, bank_hash)
            if arm.startswith(STATIC):
                projections = Projectors(
                    arm, self.names, self.clean, static, self.threshold,
                    setting, self.measure, batch, self.device,
                    matched[batch - 1] if matched else None,
                )
            if arm != "Origin":
                cache = apply(
                    self.model, self.tok, records[end - size:end], self.params,
                    arm, cache, projections, template,
                )
            completed = dict(
                output, completed_batch=batch, batch_sec=clock(self.device) - editing,
                cov_refresh_sec=projections.cov_refresh_sec if projections else 0,
                svd_sec=projections.svd_sec if projections else 0,
                anchor_digests=[*output["anchor_digests"], bank_hash],
                pool_surviving_min=min(output["pool_surviving_min"], self.surviving),
            )
            if batch == total or (not dev and batch in (1, 2, 5, 10)):
                result = self.evaluate(records[:end], projections, dev)
                completed["checkpoints"] = [
                    *output["checkpoints"], dict(batch=batch, **result)
                ]
            if projections:
                completed["ranks"] = [*output["ranks"], projections.ranks]
            completed["elapsed_sec"] = time.monotonic() - start
            save_tensor(path, dict(
                completed, weights=[w.detach().cpu() for w in self.weights],
                cache_c=cache, seed=42 + batch,
            ))
            output.update(completed)
            persist()
        return output["checkpoints"][-1]


def time_dev(experiment, dev, report, persist):
    timing = report["timing"]
    size = experiment.config["num_edits"]
    for arm in selected_arms(experiment.config):
        prefix = "static" if arm == STATIC else "cascade"
        output = report.setdefault("timing_trials", {}).setdefault(arm, {})
        score = experiment.trajectory(
            dev[:size], arm, Setting(0), output, persist, dev=True
        )
        timing[prefix + "_batch_sec"] = output["batch_sec"]
        timing[prefix + "_score"] = score["preference_score"]
        if arm == CASCADE:
            timing["cov_refresh_sec"] = output["cov_refresh_sec"]
            timing["svd_sec"] = output["svd_sec"]
        persist()


def run(config, root, report, persist, run_root, deadline):
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = MODELS[config["model"]]
    params = parameters(model_id)
    hp = params[STATIC]
    names = [hp.rewrite_module_tmp.format(i) for i in hp.layers]
    timing = config["mode"] == "dev-timing"
    dev_only = timing or config["stop_before_test"]
    generation = 0 if dev_only else config["generation_cases"]
    data, resources, hashes = benchmark(root, generation)
    size = config["num_edits"]
    dev, test = partition(
        data, size * config["dev_batches"], size * config["num_batches"]
    )
    if dev_only:
        test = []
    del data
    banned = exclusions(dev)
    revision = report.get("wiki_revision") or WIKI_REVISION
    model_revision = (
        report.get("model_revision") or MODEL_REVISIONS.get(config["model"])
        or HfApi().model_info(model_id).sha
    )
    dev_hash = hashlib.sha256(json.dumps(dev, sort_keys=True).encode()).hexdigest()
    if report.get("dev_hash", dev_hash) != dev_hash:
        raise ValueError("Development data changed")
    report.update(
        dev_hash=dev_hash, wiki_revision=revision, model_revision=model_revision,
        layers=names, dev_ids=[r["case_id"] for r in dev],
    )
    persist()
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=model_revision, torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval().requires_grad_(False).cuda()
    started = clock(model.device)
    stats = statistics(
        root, model, tok, names, config["mom2_samples"] or hp.mom2_n_samples,
        config["anchor_count"] + 512, banned, revision, receipt=report,
    )
    if timing:
        report.setdefault("timing", {}).setdefault(
            "clean_stats_sec", clock(model.device) - started
        )
    persist()
    check_budget(deadline, 300)
    fingerprints = {
        key: digest(x)
        for key, x in zip(("general", "anchors"), stats[:2])
    }
    if report.get("banks", fingerprints) != fingerprints:
        raise ValueError("Evaluation banks changed")
    report["banks"] = fingerprints
    general, base_anchors, clean = stats
    pool = extend_anchor_pool(
        root, revision, tok, banned, general, base_anchors,
        target_size=max(len(base_anchors), config["anchor_count"] * 8),
        samples=config["mom2_samples"] or hp.mom2_n_samples,
        maxlen=getattr(model.config, "n_positions", None)
        or model.config.max_position_embeddings,
    )
    pool_hash = digest(pool)
    if report.get("pool_sha256", pool_hash) != pool_hash:
        raise ValueError("Candidate pool changed")
    report["pool_sha256"] = pool_hash
    persist()
    experiment = Experiment(
        model, tok, params, names, (general, pool, clean), resources, config,
        run_root, deadline, fingerprints,
    )
    if report.get("templates", experiment.templates) != experiment.templates:
        raise ValueError("Context templates changed")
    report["templates"] = experiment.templates
    report.setdefault("development", [])
    report.setdefault("trajectories", {})
    persist()
    if timing:
        return time_dev(experiment, dev, report, persist)
    roster = dict.fromkeys(BASELINES, Setting(0))
    if config["mode"] == "hillclimb":
        for arm in (CASCADE, SPECTRAL):
            def trial(rows, setting, name=arm):
                trials = report["development"]
                for output in trials:
                    if output["arm"] == name and output["setting"] == asdict(setting):
                        if output["checkpoints"]:
                            result = output["checkpoints"][-1]
                            output["objective"] = objective(result)
                            return result
                        break
                else:
                    output = dict(arm=name, setting=asdict(setting), checkpoints=[])
                    trials.append(output)
                result = experiment.trajectory(
                    rows, name, setting, output, persist, dev=True
                )
                output["objective"] = objective(result)
                return result

            roster[arm] = select(dev, trial, arm == SPECTRAL)
        roster[STATIC_ANCHOR] = roster[CASCADE]
        roster[INTER] = Setting(0)
        roster[RANDOM] = roster[CASCADE]
        frozen = {k: asdict(s) for k, s in roster.items()}
        if report.get("frozen", frozen) != frozen:
            raise ValueError("Frozen settings changed")
        report["frozen"] = frozen
        persist()
        if config["stop_before_test"]:
            return
    if report.get("files", hashes) != hashes:
        raise ValueError("Benchmark data changed")
    report["files"] = hashes
    report["test_ids"] = [r["case_id"] for r in test]
    results = report["trajectories"]
    for name in selected_arms(config):
        previous = results.get(name, {}).get("checkpoints", [])
        if previous and previous[-1]["batch"] == config["num_batches"]:
            continue
        matched = None
        if name == RANDOM:
            matched = results.get(CASCADE, {}).get("ranks", [])
            if len(matched) != config["num_batches"]:
                raise ValueError("Complete CascadeCov before the matched control")
        output = results.setdefault(name, {"checkpoints": []})
        experiment.trajectory(test, name, roster[name], output, persist, matched)
