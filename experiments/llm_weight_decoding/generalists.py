"""Study B: decoded generalists against matched-roster merging baselines.

Candidates (each only eligible if its own validation gate passed):

* `decoded_{kind}`: the frozen decoder over the full training dictionary,
  plus its behaviorally refined version.
* `decoded_teachers_{kind}`: the same rule restricted to the atoms of the
  merge constituents (the routed best teachers), so it combines exactly the
  checkpoints that Task Arithmetic, TIES, DARE-TIES and RegMean merge.

Comparators include `full_pool_task_arithmetic` over every training atom,
the same roster as the full-dictionary decoder, so every decoded candidate
faces a static merge built from the same atoms. All candidate and
comparator hyper-parameters are tuned on dev tuning items only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .baselines import baseline_grid
from .decoder import hull_control_coefficients
from .eval_benchmarks import aggregate_scores, summarize
from .export import export_checkpoint, merged_state
from .generation import accumulate_covariances, load_model, make_batches, score_panel
from .operators import SafetensorsReader, trunk_entries
from .pipeline import assert_split_allowed, run_frozen_evaluation
from .probes import teacher_topk
from .refine import AtomMaterializer, refine
from .screening import fetch
from .splits import stratified_sample
from .weightspace import (
    AtomSource,
    CovarianceStore,
    baseline_delta_fn,
    coefficient_delta_fn,
)

def compute_model_grams(cfg, model_dirs, tok, fit, domains):
    """Each constituent's own input second moments for RegMean.

    Prompts are a domain-stratified sample of `D_fit` (equal weights), the
    same for every model, so the moments are comparable across models.
    """
    pairs = [p for _, p in stratified_sample(
        fit, dict.fromkeys(domains, 1.0), 4 * cfg.n_gram_per_domain, seed=cfg.seed)]
    keys = [f"model{i}" for i in range(len(model_dirs))]
    store = CovarianceStore(cfg.work_dir / "regmean_grams", keys,
                            dict.fromkeys(keys, 1.0))
    batches = make_batches(tok, pairs)
    for key, model_dir in zip(keys, model_dirs, strict=True):
        model = load_model(model_dir)
        n_layers = model.config.num_hidden_layers
        for start in range(0, n_layers, cfg.layer_chunk):
            layers = list(range(start, min(n_layers, start + cfg.layer_chunk)))
            for (layer, group), acc in accumulate_covariances(
                model, batches, layers
            ).items():
                store.save(key, layer, group, acc.value())
        del model
        torch.cuda.empty_cache()

    def grams(layer: int, group: str) -> list[torch.Tensor]:
        return [store.get(k, layer, group) for k in keys]

    return grams



@torch.no_grad()
def build_fit_batches(
    tok, fit, teacher_dirs, anchor_dir, domains
) -> list[dict[str, Any]]:
    """Routed best-teacher and anchor-retention top-k caches on `D_fit`."""
    out: list[dict[str, Any]] = []
    plan = [(d, teacher_dirs[d], "routed", None) for d in domains]
    plan += [(d, anchor_dir, "retention", 4) for d in ("chat", "knowledge")]
    for domain, model_dir, kind, limit in plan:
        model = load_model(model_dir)
        for b in make_batches(tok, fit[domain])[:limit]:
            logits = model(input_ids=b["input_ids"].cuda(),
                           attention_mask=b["attention_mask"].cuda()).logits
            cache = teacher_topk(logits, b["labels"].cuda())
            out.append({**b, "kind": kind, "domain": domain, "teacher": cache})
        del model
        torch.cuda.empty_cache()
    return out


def _tune(method, grid, readers, ctx, export_dir, judge, grams=None):
    """Best hyper-parameters of one merge on the dev tuning items."""
    best = None
    for hp in grid:
        fn = baseline_delta_fn(method, hp, ctx["anchor"], readers, grams=grams)
        s, _ = score_panel(export_dir(f"tune_{method}", fn), ctx["cap_items"],
                           judge=judge, ifeval_check=ctx["ifeval"])
        mean = sum(s.values()) / len(s)
        if best is None or mean > best[0]:
            best = (mean, hp)
    return best[1]


def study_b(cfg, judge: Callable, ctx: dict[str, Any]) -> dict[str, Any]:
    """Build candidates and comparators, then freeze on dev and test once."""
    if cfg.stop_before_test:
        raise PermissionError("development-only run")
    anchor, anchor_dir, dirs = ctx["anchor"], ctx["anchor_dir"], ctx["dirs"]
    pool, tr, readers, domains = ctx["pool"], ctx["tr"], ctx["readers"], ctx["domains"]
    teacher, b_star, gate_ok = ctx["teacher"], ctx["b_star"], ctx["gate_ok"]
    teacher_dirs = {d: dirs[pool[tr[teacher[d]]]] for d in domains}
    fit_batches = build_fit_batches(ctx["tok"], ctx["sets"]["fit"], teacher_dirs,
                                    anchor_dir, domains)
    names = anchor.names()
    entries = trunk_entries()
    index = {e[0]: e for e in entries}
    candidates: dict[str, Callable[[], dict[str, torch.Tensor]]] = {}
    refine_logs = {}
    con_readers_k = [readers[tr[k]] for k in ctx["con_atoms"]]
    con_doms_k = [ctx["dom_of"][tr[k]] for k in ctx["con_atoms"]]
    a_model = load_model(anchor_dir)
    for kind in ctx["decoded_kinds"]:
        src = ctx["sources"][kind]
        for tag, fit, source in (
            (f"decoded_{kind}", ctx["fits"][kind], src),
            (f"decoded_teachers_{kind}", ctx["fits_con"][kind],
             AtomSource(src.anchor, con_readers_k, con_doms_k, covariances=src.cov,
                        tau=src.tau)),
        ):
            with torch.no_grad():
                alpha = fit["decoder"](b_star.unsqueeze(0))[0]
            fn = coefficient_delta_fn(source, alpha)
            candidates[tag] = lambda fn=fn: merged_state(names, anchor, fn)
        if not gate_ok[f"decoded_{kind}"]:
            continue  # refinement only for a dictionary that passed its gate
        dec = ctx["fits"][kind]["decoder"]
        mat = AtomMaterializer(
            [e[0] for e in entries], anchor, lambda n, s=src: s(*index[n]),
            dec.A.detach() * dec.output_gain, dec.scale, b_star, top_m=cfg.top_m,
        ).cuda()
        refine_logs[kind] = refine(mat, a_model, fit_batches, steps=cfg.refine_steps)
        path = cfg.work_dir / "refined" / f"{kind}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(mat.final_deltas(), str(path))
        del mat
        torch.cuda.empty_cache()
        candidates[f"decoded_{kind}_refined"] = (
            lambda p=path: merged_state(names, anchor, load_file(str(p)).get)
        )
    del a_model

    def export_dir(tag: str, delta_fn) -> Path:
        out = cfg.work_dir / "comparators" / tag
        export_checkpoint(merged_state(names, anchor, delta_fn), out,
                          anchor_dir=anchor_dir)
        return out

    constituents = ctx["constituents"]
    con_readers = [SafetensorsReader(dirs[r]) for r in constituents]
    grams = compute_model_grams(cfg, [dirs[r] for r in constituents], ctx["tok"],
                                ctx["sets"]["fit"], domains)
    tuned = {m: _tune(m, grid, con_readers, ctx, export_dir, judge, grams)
             for m, grid in baseline_grid().items()}
    train_readers = [readers[i] for i in tr]
    ratio = len(constituents) / len(tr)
    pool_grid = [{"lam": hp["lam"] * ratio}
                 for hp in baseline_grid()["task_arithmetic"]]
    tuned["full_pool_task_arithmetic"] = _tune(
        "task_arithmetic", pool_grid, train_readers, ctx, export_dir, judge)
    ext_name, ext_sha, ext_files = ctx["external"]
    comparators = {"origin": anchor_dir,
                   ext_name: fetch(ext_name, ext_sha, cfg.cache_dir, ext_files)}
    for r in sorted(set(constituents) | {s for s in ctx["specialists"] if s in dirs}):
        comparators[r] = dirs[r]
    for method, hp in tuned.items():
        if method == "full_pool_task_arithmetic":
            fn = baseline_delta_fn("task_arithmetic", hp, anchor, train_readers)
            comparators[method] = export_dir(method, fn)
            continue
        fn = baseline_delta_fn(method, hp, anchor, con_readers, grams=grams)
        comparators[f"full_rank_{method}"] = export_dir(method, fn)
    controls = hull_control_coefficients(ctx["w_star"], len(entries), seed=cfg.seed)
    for tag, coef in controls.items():
        comparators[tag] = export_dir(
            tag, coefficient_delta_fn(ctx["sources"]["dense"], coef))

    label_of = {str(p): name for name, p in comparators.items()}
    summaries: dict[str, Any] = {}
    sets = ctx["sets"]

    def score(path: Path, split: str) -> dict[str, float]:
        assert_split_allowed(split)
        scores, rows_ = score_panel(path, sets[split]["items"], judge=judge,
                                    ifeval_check=ctx["ifeval"])
        label = f"{label_of.get(str(path), path.name)}:{split}"
        summaries[label] = {"benchmarks": summarize(rows_),
                            "aggregates": aggregate_scores(scores)}
        return scores

    clusters = {
        i["item_id"]: i["item_id"] for v in sets["test"]["items"].values() for i in v
    }
    excluded = ("task_shuffled", "constant_mean", ext_name)
    final = run_frozen_evaluation(
        candidates=candidates, comparators=comparators,
        iut_against=[c for c in comparators if c not in excluded],
        score=score, clusters=clusters, work_dir=cfg.work_dir, anchor_dir=anchor_dir,
        eligible=lambda a: gate_ok.get(a, False), seed=cfg.seed,
    )
    return {
        "tuned_baselines": tuned,
        "atom_rosters": {
            "decoded_<kind>": "all training checkpoints",
            "decoded_teachers_<kind>": constituents,
            "full_pool_task_arithmetic": "all training checkpoints",
            "full_rank_<method>": constituents,
        },
        "refinement": {
            k: {"supervised_tokens": v["supervised_tokens"],
                "final_loss": v["loss_trace"][-1],
                "microbatch_size": v["microbatch_size"]}
            for k, v in refine_logs.items()
        },
        "evaluation": final, "benchmark_summaries": summaries,
    }
