"""End-to-end GPU experiment: decoding dense Qwen2.5-1.5B fine-tunes.

Order of operations (each step only reads splits it is allowed to read):

1. Census pool -> whole-lineage-group splits (>= 7 val and >= 6 test groups)
   -> tokenizer pre-screen -> root-only pinned snapshots -> clone / low-rank
   screens -> post-screen group floors (>= 6 val, >= 5 test).
2. Probe, fit, dev and test prompt sets (normalized-disjoint); every item in
   the committed exposure manifest is removed by id and problem stem; test
   panel reserved first, dev drawn from the remainder.
3. Behavioral coordinates, per-domain covariances on fit prompts, Gram banks
   for the dense and protected dictionaries.
4. Ridge `lambda` and the protected `tau` chosen by train-only
   leave-one-lineage-group-out CV; each frozen decoder is gated on val once.
5. Study A: capability prediction and weight reconstruction on held-out
   checkpoints, unless the development-only lock is active.
6. Study B (only after a primary decoder passes its gate): decoded
   generalists on the full and the matched constituent dictionaries,
   merging baselines on matched rosters and hull controls; one candidate
   frozen on dev, then a single test pass with the exact discordance IUT.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from . import capability as cap
from .cache import WorkCache, cache_identity
from .census import ANCHOR_REPO, ROOT_SNAPSHOT_FILES
from .decoder import (
    GramBank,
    cosine_matrix,
    fit_ridge_decoder,
    routed_target_behavior,
    simplex_least_squares,
)
from .diagnostics import factorial_report
from .eval_benchmarks import (
    PANEL,
    collect_exposed_ids,
    exposed_stem_digests,
    load_exposed_history,
    reserve_panel,
)
from .generation import (
    accumulate_covariances,
    load_model,
    load_tokenizer,
    make_batches,
    score_panel,
)
from .operators import INPUT_GROUP, SafetensorsReader, trunk_entries
from .panel_data import ifeval_checker, load_benchmark, load_domain_pools
from .generalists import study_b
from .pipeline import SKIPPED, STOPPED, EvalSplitAccessGuard, assert_split_allowed
from .probes import behavioral_coordinates, probe_values, qr_select
from .screening import SCREEN_LAYER, screen_pool
from .qwen2_spec import QWEN2P5_1P5B
from .selection import (
    RAW_GRID,
    RIDGE_GRID,
    choose_protected,
    freeze_and_gate,
    select_lambda,
)
from .splits import (
    assert_disjoint,
    assert_stem_disjoint,
    clean_pool,
    item_stem,
    lineage_group,
    prompt_digest,
    stem_digest,
)
from .weightspace import AtomSource, CovarianceStore, build_gram_bank

DOMAINS = ("code", "math", "knowledge", "chat")
SPECIALISTS = ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-Math-1.5B-Instruct")
EXTERNAL_REFERENCE = "Qwen/Qwen3-1.7B"
EXTERNAL_REFERENCE_SHA = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXTERNAL_REFERENCE_SHARDS = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)


@dataclass
class RunConfig:
    census: Path
    cache_dir: Path
    work_dir: Path
    exposed_results: list[Path] = field(default_factory=list)
    n_probe: int = 48
    n_fit: int = 128
    n_test: int = 64
    n_dev: int = 32
    n_tune: int = 8
    taus: tuple[float, ...] = (1.0, 0.5, 0.1)
    ridge: tuple[float, ...] = RIDGE_GRID
    top_m: int = 8
    refine_steps: int = 400
    n_gram_per_domain: int = 32
    layer_chunk: int = 4
    seed: int = 0
    stop_before_test: bool = False
    reuse_work_dir: bool = False


def _digests(items) -> set[str]:
    return {prompt_digest(str(i["prompt"])) for v in items.values() for i in v}


def _stems(items) -> set[str]:
    return {stem_digest(item_stem(i)) for v in items.values() for i in v}


def build_prompt_sets(cfg: RunConfig) -> dict[str, Any]:
    """Test panel first, dev from the remainder, then probe and fit pools.

    The committed exposure manifest is always loaded (the run refuses to
    start without it); extra result files only add to it. Exposed items are
    removed by canonical id and by wrapper-agnostic problem-stem digest from
    both the test and the dev reservation.
    """
    history = load_exposed_history()
    exposed: set[str] = set(history["ids"])
    for path in cfg.exposed_results:
        exposed |= collect_exposed_ids(json.loads(Path(path).read_text()))
    items = {b.name: load_benchmark(b.name) for b in PANEL}
    stems = history["stem_digests"] | exposed_stem_digests(
        items, exposed, history["configs"]
    )
    test = reserve_panel(items, n_per_benchmark=cfg.n_test, exposed_ids=exposed,
                         replication_digests=stems, seed=cfg.seed)
    taken = exposed | {i["item_id"] for v in test["items"].values() for i in v}
    test_stems = _stems(test["items"])
    dev = reserve_panel(items, n_per_benchmark=cfg.n_dev, exposed_ids=taken,
                        replication_digests=stems | test_stems
                        | _digests(test["items"]), seed=cfg.seed + 1)
    blocked_prompts = _digests(test["items"]) | _digests(dev["items"])
    blocked_stems = set(stems) | test_stems | _stems(dev["items"])
    raw = load_domain_pools(cfg.n_probe + cfg.n_fit, cfg.seed)
    pools = {
        d: clean_pool(raw[d], blocked_prompts, blocked_stems) for d in DOMAINS
    }
    probe = {d: pools[d][: cfg.n_probe] for d in DOMAINS}
    fit = {d: pools[d][cfg.n_probe : cfg.n_probe + cfg.n_fit] for d in DOMAINS}
    for d in DOMAINS:
        if len(probe[d]) != cfg.n_probe or len(fit[d]) != cfg.n_fit:
            raise RuntimeError(
                f"domain {d} short after deduplication: "
                f"probe={len(probe[d])}/{cfg.n_probe}, fit={len(fit[d])}/{cfg.n_fit}"
            )
    sizes = assert_disjoint({
        "probe": [p["prompt"] for d in DOMAINS for p in probe[d]],
        "fit": [p["prompt"] for d in DOMAINS for p in fit[d]],
        "dev": [i["prompt"] for v in dev["items"].values() for i in v],
        "test": [i["prompt"] for v in test["items"].values() for i in v],
    })
    assert_stem_disjoint({
        "probe": [p for d in DOMAINS for p in probe[d]],
        "fit": [p for d in DOMAINS for p in fit[d]],
        "dev": [i for v in dev["items"].values() for i in v],
        "test": [i for v in test["items"].values() for i in v],
    })
    if cfg.stop_before_test:
        # Reservation and disjointness need the panel, diagnostics only its digest.
        test = {"manifest_sha256": test["manifest_sha256"]}
    return {"probe": probe, "fit": fit, "dev": dev, "test": test, "sizes": sizes,
            "n_exposed_ids": len(exposed), "n_exposed_stem_digests": len(stems),
            "exposed_stem_digests": sorted(stems)}


def compute_covariances(cfg, anchor_dir, tok, fit, cache) -> CovarianceStore:
    weights = dict.fromkeys(DOMAINS, 1.0)
    store = CovarianceStore(cfg.work_dir / "covariances", DOMAINS, weights)
    paths = [
        store.path(d, layer, group)
        for d in DOMAINS
        for layer in range(QWEN2P5_1P5B["num_hidden_layers"])
        for group in sorted(set(INPUT_GROUP.values()))
    ]
    if cache.ready("covariances", paths):
        return store
    model = load_model(anchor_dir)
    n_layers = model.config.num_hidden_layers
    batches = {d: make_batches(tok, fit[d]) for d in DOMAINS}
    for start in range(0, n_layers, cfg.layer_chunk):
        layers = list(range(start, min(n_layers, start + cfg.layer_chunk)))
        for d in DOMAINS:
            accs = accumulate_covariances(model, batches[d], layers)
            for (layer, group), acc in accs.items():
                store.save(d, layer, group, acc.value())
    del model
    torch.cuda.empty_cache()
    cache.finish("covariances", paths)
    return store


def compute_coordinates(cache, tok, pairs, anchor_dir, pool, dirs):
    path = cache.root / "behavioral_coords.pt"
    if cache.ready("behavioral_coords", [path]):
        return torch.load(path, map_location="cpu", weights_only=True)
    batches = make_batches(tok, pairs)
    v0 = probe_values(load_model(anchor_dir), batches)
    rows = []
    for r in pool:
        values = probe_values(load_model(dirs[r]), batches)
        rows.append(behavioral_coordinates(values, v0))
    coords = torch.stack(rows)
    torch.save(coords, path)
    cache.finish("behavioral_coords", [path])
    return coords


def cached_bank(cache, source, readers, cov):
    name = f"gram_bank_{source.kind}"
    path = cache.root / f"{name}.pt"
    if cache.ready(name, [path]):
        return GramBank(**torch.load(path, map_location="cpu", weights_only=True))
    bank = build_gram_bank(source, readers, cov)
    torch.save(vars(bank), path)
    cache.finish(name, [path])
    return bank


def layer_statistics(readers, anchor) -> torch.Tensor:
    names = [n for n, layer, _, k in trunk_entries()
             if layer == SCREEN_LAYER and k == "linear"]
    rows = []
    for r in readers:
        feats: list[float] = []
        for n in names:
            w0 = anchor(n).float()
            feats += cap.tensor_statistics(w0, r(n).float() - w0)
        rows.append(feats)
    return torch.tensor(rows, dtype=torch.float64)


def capability_study(
    bank, b_all, idx, groups, readers, anchor, labels
) -> dict[str, Any]:
    """Capability prediction and reconstruction on held-out checkpoints."""
    assert_split_allowed("test")
    tr, te = idx["train"], idx["test"]
    n = b_all.shape[0]
    norms = torch.stack([bank.T[:, j, j].sqrt() for j in range(n)])
    qr = qr_select(b_all[tr], r=min(16, b_all.shape[1]))
    families = {
        "train_mean": torch.zeros(n, 0, dtype=torch.float64),
        "weight_norm_metadata": norms,
        "weight_statistics": layer_statistics(readers, anchor),
        "behavioral": b_all,
        "behavioral_qr": b_all[:, qr],
        "hybrid": torch.cat([b_all[:, qr], norms], dim=1),
    }
    y = torch.tensor(labels, dtype=torch.float64)
    capability = {
        f: cap.evaluate_family(x, y, tr, te, groups) for f, x in families.items()
    }
    probe_name = f"model.layers.{SCREEN_LAYER}.self_attn.o_proj.weight"
    w0 = anchor(probe_name).float()
    w_stack = torch.stack([r(probe_name).float() - w0 for r in readers]).cuda()
    capability["probex"] = cap.evaluate_probex(w_stack, y, tr, te, groups)
    recon = {}
    for f in ("behavioral", "behavioral_qr", "hybrid", "weight_norm_metadata"):
        dec = fit_ridge_decoder(bank, families[f][tr], tr)
        with torch.no_grad():
            m = cosine_matrix(bank, dec(families[f][te]), te)
        recon[f] = {"heldout_mean_m_ii": float(m.diagonal().mean())}
    return {"capability": capability, "reconstruction": recon, "qr_probes": qr}


def load_pool(cfg: RunConfig) -> tuple[dict[str, Any], list[str]]:
    census = json.loads(cfg.census.read_text())
    recs = {r["repo_id"]: r for r in census["admitted"]}
    pool = sorted(
        r for r, v in recs.items()
        if v["interface_format"] == "chat_instruct_compatible" and r != ANCHOR_REPO
    )
    return recs, pool


def _write_report(cfg: RunConfig, report: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(report, indent=2, default=str)
    (cfg.work_dir / "report.json").write_text(text)
    return report


def run(cfg: RunConfig, judge: Callable[[list[dict]], dict[str, bool]]) -> dict:
    with EvalSplitAccessGuard(("test",) if cfg.stop_before_test else ()):
        return _run(cfg, judge)


def _run(cfg: RunConfig, judge: Callable) -> dict:
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    prior = cfg.work_dir / "report.json"
    if prior.exists():
        status = json.loads(prior.read_text())["evaluation"]["status"]
        if not cfg.reuse_work_dir or status not in (STOPPED, SKIPPED):
            raise ValueError("choose a fresh run id or reuse a sealed run")
    recs, census_pool = load_pool(cfg)
    scr = screen_pool(recs, census_pool, cfg.cache_dir, cfg.seed)
    anchor_dir, anchor, dirs = scr["anchor_dir"], scr["anchor"], scr["dirs"]
    pool, split_of = scr["pool"], scr["split_of"]
    idx = {
        s: [i for i, r in enumerate(pool) if split_of[r] == s]
        for s in ("train", "val", "test")
    }
    tr = idx["train"]
    groups = [lineage_group(r) for r in pool]
    readers = [SafetensorsReader(dirs[r]) for r in pool]

    # Prompt sets and behavioral coordinates (anchor token ids for every model).
    tok = load_tokenizer(anchor_dir)
    sets = build_prompt_sets(cfg)
    probe_pairs = [p for d in DOMAINS for p in sets["probe"][d]]
    dims = {
        d: list(range(k * cfg.n_probe, (k + 1) * cfg.n_probe))
        for k, d in enumerate(DOMAINS)
    }
    revisions = [(r, recs[r]["commit_sha"]) for r in (ANCHOR_REPO, *pool)]
    identity = cache_identity(revisions, tr, sets["probe"], sets["fit"], cfg.taus)
    cache = WorkCache(cfg.work_dir, identity, cfg.reuse_work_dir)
    b_all = compute_coordinates(cache, tok, probe_pairs, anchor_dir, pool, dirs)

    def domain_mean(i: int, d: str) -> float:
        return float(b_all[i, dims[d]].mean())

    dom_of = [
        max(DOMAINS, key=lambda d, i=i: domain_mean(i, d)) for i in range(len(pool))
    ]

    # Weight space; selection on train only, then one val gate per decoder.
    cov = compute_covariances(cfg, anchor_dir, tok, sets["fit"], cache)
    train_readers = [readers[i] for i in tr]
    train_doms = [dom_of[i] for i in tr]
    sources = {"dense": AtomSource(anchor, train_readers, train_doms)}
    for tau in cfg.taus:
        src = AtomSource(anchor, train_readers, train_doms, covariances=cov, tau=tau)
        sources[src.kind] = src
    banks = {k: cached_bank(cache, s, readers, cov) for k, s in sources.items()}
    selected = {k: select_lambda(b, b_all, tr, groups, cfg.ridge)
                for k, b in banks.items()}
    raw = {
        k: select_lambda(b, b_all, tr, groups, RAW_GRID, target_mode="raw")
        for k, b in banks.items()
    }
    protected = choose_protected(selected)
    decoded_kinds = ("dense", protected)
    fits = {k: freeze_and_gate(banks[k], b_all, tr, idx["val"], groups,
                               selected[k]["lambda"], seed=cfg.seed,
                               output_gain=selected[k]["output_gain"])
            for k in decoded_kinds}

    # Routed target and constituents (training checkpoints only).
    teacher = {
        d: max(range(len(tr)), key=lambda k, d=d: domain_mean(tr[k], d))
        for d in DOMAINS
    }
    b_star = routed_target_behavior(b_all[tr], dims, teacher)
    w_star = simplex_least_squares(b_all[tr].T, b_star)
    con_atoms = sorted(set(teacher.values()))
    constituents = sorted({pool[tr[k]] for k in con_atoms})
    fits_con = {k: freeze_and_gate(banks[k], b_all, tr, idx["val"], groups,
                                   selected[k]["lambda"], atoms=con_atoms,
                                   seed=cfg.seed)
                for k in decoded_kinds}
    gate_ok = {}
    for k in decoded_kinds:
        gate_ok[f"decoded_{k}"] = bool(fits[k]["gate"]["passed"])
        gate_ok[f"decoded_{k}_refined"] = bool(fits[k]["gate"]["passed"])
        gate_ok[f"decoded_teachers_{k}"] = bool(fits_con[k]["gate"]["passed"])

    report: dict[str, Any] = {
        "version": "0.2.0",
        "development_split_role": "development_reused_after_v0_1_diagnosis",
        "cache": {"inputs": identity, "reused": cache.hits},
        "config": {k: str(v) for k, v in asdict(cfg).items()},
        "pool": pool, "screens": scr["screens"], "splits": split_of,
        "tokenizer_checks": scr["tokenizer_checks"],
        "splits_before_screen": scr["splits_before_screen"],
        "lineage_group_counts": {"before_screen": scr["group_counts_before_screen"],
                                 "after_screen": scr["group_counts"]},
        "prompt_set_sizes": sets["sizes"],
        "n_exposed_ids": sets["n_exposed_ids"],
        "n_exposed_stem_digests": sets["n_exposed_stem_digests"],
        "exposed_stem_digests": sets["exposed_stem_digests"],
        "test_manifest_sha256": sets["test"]["manifest_sha256"],
        "dev_manifest_sha256": sets["dev"]["manifest_sha256"],
        "inner_cv_selection": selected,
        "raw_inner_cv_selection": raw,
        "factorial_ablation": {
            k: factorial_report(b, b_all, tr, idx["val"], groups, raw[k], selected[k])
            for k, b in banks.items()
        },
        "teacher_gains": {k: fits_con[k]["output_gain"] for k in decoded_kinds},
        "decoded_kinds": decoded_kinds,
        "gates": {f"decoded_{k}": fits[k]["gate"] for k in decoded_kinds}
        | {f"decoded_teachers_{k}": fits_con[k]["gate"] for k in decoded_kinds},
        "gate_passed": gate_ok,
        "teachers": {d: pool[tr[k]] for d, k in teacher.items()},
        "w_star": w_star.tolist(), "constituents": constituents,
        "external_reference_commit": EXTERNAL_REFERENCE_SHA,
    }
    if cfg.stop_before_test:
        report["evaluation"] = {"status": STOPPED, "frozen": None, "iut": None}
        return _write_report(cfg, report)

    # Study A on held-out checkpoints (labels from dev tuning items only).
    ifeval = ifeval_checker()
    cap_items = {k: v[: cfg.n_tune] for k, v in sets["dev"]["items"].items()}
    labels = []
    for r in pool:
        scores, _ = score_panel(dirs[r], cap_items, judge=judge, ifeval_check=ifeval)
        labels.append(sum(scores.values()) / len(scores))
    report["capability_study"] = capability_study(
        banks["dense"], b_all, idx, groups, readers, anchor, labels
    )
    if not any(gate_ok[f"decoded_{k}"] for k in decoded_kinds):
        report["evaluation"] = {"status": SKIPPED, "frozen": None, "iut": None}
        return _write_report(cfg, report)
    _write_report(cfg, {**report, "evaluation": {"status": "running"}})
    ctx = {
        "anchor": anchor, "anchor_dir": anchor_dir, "dirs": dirs, "pool": pool,
        "tr": tr, "readers": readers, "tok": tok, "sets": sets, "sources": sources,
        "fits": fits, "fits_con": fits_con, "decoded_kinds": decoded_kinds,
        "b_star": b_star, "w_star": w_star, "teacher": teacher,
        "con_atoms": con_atoms, "constituents": constituents, "dom_of": dom_of,
        "gate_ok": gate_ok, "cap_items": cap_items, "ifeval": ifeval,
        "domains": DOMAINS, "specialists": SPECIALISTS,
        "external": (EXTERNAL_REFERENCE, EXTERNAL_REFERENCE_SHA,
                     [*ROOT_SNAPSHOT_FILES, *EXTERNAL_REFERENCE_SHARDS]),
    }
    report.update(study_b(cfg, judge, ctx))
    return _write_report(cfg, report)
