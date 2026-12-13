"""Score only the requested arms after verifying the persisted dev decision."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import fmean

from weight_decoding import SubspaceConsistentProjector

from .benchmark_eval import benchmark_descriptions, parse_benchmarks
from .hf_fishfarm_backend import load_sakana_vllm_eval, primary_metric
from .lol_cache import gte_embeddings
from .probes import MISTRAL_BACKBONE_REPO
from .recon_runner import _save_generated_lora
from .recon_training import generate_lora_from_embedding
from .runtime import free_cuda, sha256_file, write_json_atomic
from .sft_bank import (
    INPUTS,
    PROBES,
    backbone,
    load_artifact,
    probe_features,
    shared_spans,
    tokenizers,
)
from .sft_conditioning import shuffle
from .sft_resume import restore_hypermod


def _project(bank: Path, manifest: Mapping, name: str, features: Mapping) -> dict:
    import torch

    state = load_artifact(bank, manifest, f"projectors/{name}.pt")
    projector = SubspaceConsistentProjector(*state["basis"].shape)
    projector.load_state_dict(state)
    result = {}
    for task, rows in features.items():
        # Table 2 provides descriptions only. A missing support block contributes
        # zero after centering, without borrowing any benchmark answer.
        if manifest["config"]["regime"] == "support_examples":
            tail = projector.mean[rows.size(1) :].expand(len(rows), -1)
            rows = torch.cat((rows, tail), dim=-1)
        result[task] = projector(rows)
    return result


def _generate(
    root: Path,
    manifest: Mapping,
    split: Mapping,
    names: tuple,
    selected: tuple,
    n_descs: int,
    toks: tuple,
) -> dict:
    import torch

    config = manifest["config"]
    seed = config["seed"]
    bank = root / "bank"
    spans, full = shared_spans(
        benchmark_descriptions(None, per_benchmark=n_descs), {}, toks
    )
    inputs = {}
    if {"gte", "shuffled"} & set(names):
        with torch.no_grad():
            gte = gte_embeddings(full, Path.cwd() / "gte", device="cuda")
        inputs.update(gte=gte, shuffled=shuffle(gte, list(gte), seed))
        free_cuda()
    if "constant" in names:
        data = load_artifact(bank, manifest, INPUTS)
        constant = data["conditioning"]["constant"][split["train"][0]][:1]
        inputs["constant"] = {b: constant.expand(len(full[b]), -1) for b in selected}
    model = backbone(seed, manifest["pad_token_id"], manifest["backbone_revision"])
    if set(names) & set(PROBES):
        raw, _ = probe_features(model, toks[1], {b: spans[b] for b in selected}, config)
        for name in set(names) & set(PROBES):
            inputs[name] = _project(bank, manifest, name, raw[name])
    dirs = {}
    for name in names:
        if name == "origin":
            continue
        path = root / "arms" / name / "hypermod.pt"
        hypermod = restore_hypermod(model, seed, path, bind_head_order=True)
        if hypermod.scaling != 2.0 or hypermod.peft_config.use_rslora:
            raise ValueError("Adapter scale mismatch.")
        dirs[name] = {}
        for bench in selected:
            paths = []
            for i, row in enumerate(inputs[name][bench]):
                sd = generate_lora_from_embedding(
                    hypermod, row[None], model.config.num_hidden_layers
                )
                dest = Path.cwd() / "generated_loras" / name / bench / f"lora_{i}"
                _save_generated_lora(hypermod, sd, dest)
                paths.append(str(dest))
            dirs[name][bench] = paths
        del hypermod
    return dirs


def _benchmarks(
    root: Path,
    manifest: Mapping,
    split: Mapping,
    names: tuple,
    benchmarks: str,
    n_descs: int,
    checksum: str,
    on_commit: Callable,
) -> dict:
    path = root / "sft_dev_gate_receipts.json"
    if (
        sha256_file(path) != checksum
        or json.loads(path.read_text())["gate_passed"] is not True
    ):
        raise ValueError("Scoring requires the verified passing receipt.")
    import vllm

    if vllm.__version__ != "0.5.4":
        raise ValueError("Expected vllm==0.5.4.")
    selected = parse_benchmarks(benchmarks)
    pending = []
    scores = {name: {} for name in names}
    for name in names:
        for bench in selected:
            dest = root / "benchmarks" / name / f"{bench}.json"
            if not dest.exists():
                pending.append((name, bench, dest))
                continue
            result = json.loads(dest.read_text())
            if result["gate_sha256"] != checksum or result["n_descs"] != n_descs:
                raise ValueError("Incompatible saved benchmark score.")
            scores[name][bench] = result["score"]
    if not pending:
        return scores
    toks = tokenizers(manifest["backbone_revision"])
    dirs = {}
    remaining = tuple(dict.fromkeys(name for name, _, _ in pending))
    if set(remaining) != {"origin"}:
        todo = tuple(dict.fromkeys(bench for _, bench, _ in pending))
        dirs = _generate(root, manifest, split, remaining, todo, n_descs, toks)
        free_cuda()
    engine = load_sakana_vllm_eval()
    for name, bench, dest in pending:
        rows = engine.eval(
            MISTRAL_BACKBONE_REPO,
            dirs.get(name, {}).get(bench),
            bench,
            toks[1].chat_template,
            gpu_memory_utilization=0.6,
            ds_kwargs=None,
            use_icl=False,
        )
        value = fmean(primary_metric(r)[1] for r in rows.values())
        scores[name][bench] = value
        write_json_atomic(
            dest,
            {
                "gate_sha256": checksum,
                "n_descs": n_descs,
                "score": value,
            },
        )
        on_commit()
        free_cuda()
    return scores
