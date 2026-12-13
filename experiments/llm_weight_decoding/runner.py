"""End-to-end GPU experiment: decoding dense Qwen2.5-1.5B fine-tunes.

Order of operations (each step only reads splits it is allowed to read):

1. Census pool -> pinned snapshots -> clone / low-rank screens -> lineage
   splits (train / val / test checkpoints).
2. Probe, fit, dev and test prompt sets (normalized-disjoint); test panel
   reserved first, dev drawn from the remainder.
3. Behavioral coordinates, per-domain covariances on fit prompts, Gram banks
   for the dense and protected dictionaries.
4. Closed-form decoders and the anti-collapse gate on validation checkpoints.
5. Study A: capability prediction and weight reconstruction on held-out
   checkpoints with every feature family on the same ridge budget.
6. Study B: decoded generalists, merging baselines and hull controls; one
   candidate frozen on dev, then a single test pass with the IUT.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from . import capability as cap
from .baselines import baseline_grid
from .census import ANCHOR_REPO
from .decoder import (
    anti_collapse_gate,
    cosine_matrix,
    fit_ridge_decoder,
    hull_control_coefficients,
    routed_target_behavior,
    simplex_least_squares,
)
from .eval_benchmarks import PANEL, collect_exposed_ids, reserve_panel, summarize
from .export import export_checkpoint, merged_state
from .generation import (
    accumulate_covariances,
    load_model,
    load_tokenizer,
    make_batches,
    score_panel,
)
from .operators import SafetensorsReader, classify_screen, delta_screen, trunk_entries
from .panel_data import ifeval_checker, load_benchmark, load_domain_pools
from .pipeline import run_frozen_evaluation
from .probes import behavioral_coordinates, probe_values, qr_select, teacher_topk
from .refine import AtomMaterializer, refine
from .splits import (
    assert_disjoint,
    assign_lineage_splits,
    lineage_group,
    prompt_digest,
    stratified_sample,
)
from .weightspace import (
    AtomSource,
    CovarianceStore,
    baseline_delta_fn,
    build_gram_bank,
    coefficient_delta_fn,
)

DOMAINS = ("code", "math", "knowledge", "chat")
SPECIALISTS = ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-Math-1.5B-Instruct")
EXTERNAL_REFERENCE = "Qwen/Qwen3-1.7B"
EXTERNAL_REFERENCE_SHA = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SCREEN_LAYER = 14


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
    taus: tuple[float, ...] = (0.5, 1.0, 2.0)
    ridge: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
    top_m: int = 8
    refine_steps: int = 400
    n_gram_per_domain: int = 32
    layer_chunk: int = 4
    seed: int = 0


def fetch(repo: str, sha: str | None, cache: Path) -> Path:
    from huggingface_hub import snapshot_download

    patterns = ["*.safetensors", "*.json", "merges.txt", "vocab.json", "*.jinja"]
    return Path(snapshot_download(repo, revision=sha, cache_dir=str(cache),
                                  allow_patterns=patterns))


def screen(anchor: SafetensorsReader, ckpt: SafetensorsReader) -> str:
    entries = [e for e in trunk_entries() if e[1] == SCREEN_LAYER and e[3] == "linear"]
    return classify_screen([delta_screen(ckpt(n).float() - anchor(n).float(), anchor(n))
                            for n, *_ in entries])


def _digests(items) -> set[str]:
    return {prompt_digest(str(i["prompt"])) for v in items.values() for i in v}


def _clean_pool(rows, blocked: set[str]) -> list[dict[str, str]]:
    """Drop panel prompts and repeated normalized prompts (first one wins)."""
    out = []
    for row in rows:
        digest = prompt_digest(row["prompt"])
        if digest not in blocked:
            blocked.add(digest)
            out.append(row)
    return out


def build_prompt_sets(cfg: RunConfig) -> dict[str, Any]:
    """Test panel first, dev from the remainder, then probe and fit pools."""
    exposed: set[str] = set()
    for path in cfg.exposed_results:
        exposed |= collect_exposed_ids(json.loads(Path(path).read_text()))
    items = {b.name: load_benchmark(b.name) for b in PANEL}
    test = reserve_panel(items, n_per_benchmark=cfg.n_test, exposed_ids=exposed,
                         seed=cfg.seed)
    taken = exposed | {i["item_id"] for v in test["items"].values() for i in v}
    dev = reserve_panel(items, n_per_benchmark=cfg.n_dev, exposed_ids=taken,
                        replication_digests=_digests(test["items"]),
                        seed=cfg.seed + 1)
    panel = _digests(test["items"]) | _digests(dev["items"])
    raw = load_domain_pools(cfg.n_probe + cfg.n_fit, cfg.seed)
    pools = {d: _clean_pool(raw[d], panel) for d in DOMAINS}
    probe = {d: pools[d][: cfg.n_probe] for d in DOMAINS}
    fit = {d: pools[d][cfg.n_probe : cfg.n_probe + cfg.n_fit] for d in DOMAINS}
    sizes = assert_disjoint({
        "probe": [p["prompt"] for d in DOMAINS for p in probe[d]],
        "fit": [p["prompt"] for d in DOMAINS for p in fit[d]],
        "dev": [i["prompt"] for v in dev["items"].values() for i in v],
        "test": [i["prompt"] for v in test["items"].values() for i in v],
    })
    return {"probe": probe, "fit": fit, "dev": dev, "test": test, "sizes": sizes,
            "n_exposed_ids": len(exposed)}


def compute_covariances(cfg: RunConfig, anchor_dir, tok, fit) -> CovarianceStore:
    weights = dict.fromkeys(DOMAINS, 1.0)
    store = CovarianceStore(cfg.work_dir / "covariances", DOMAINS, weights)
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
    return store


def compute_model_grams(cfg: RunConfig, model_dirs, tok, fit):
    """Each constituent's own input second moments for RegMean.

    Prompts are a domain-stratified sample of `D_fit` (equal weights), the
    same for every model, so the moments are comparable across models.
    """
    pairs = [p for _, p in stratified_sample(
        fit, dict.fromkeys(DOMAINS, 1.0), 4 * cfg.n_gram_per_domain, seed=cfg.seed)]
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


def fit_and_gate(bank, b_all, train_idx, val_idx, groups, ridge) -> dict[str, Any]:
    """Closed-form decoder per ridge value; keep the best gated one on val."""
    best: dict[str, Any] | None = None
    trials = []
    for lam in ridge:
        dec = fit_ridge_decoder(bank, b_all[train_idx], train_idx, lam=lam)
        gate = anti_collapse_gate(bank, dec, b_all, train_idx=train_idx,
                                  heldout_idx=val_idx, groups=groups)
        key = (gate["passed"], gate["heldout"]["mean_m_ii"])
        trials.append({"lambda": lam, "passed": key[0], "val_m_ii": key[1]})
        if best is None or key > best["key"]:
            best = {"decoder": dec, "gate": gate, "lambda": lam, "key": key}
    best["trials"] = trials
    return best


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
        m = cosine_matrix(bank, dec(families[f][te]), te)
        recon[f] = {"heldout_mean_m_ii": float(m.diagonal().mean())}
    return {"capability": capability, "reconstruction": recon, "qr_probes": qr}


@torch.no_grad()
def build_fit_batches(tok, fit, teacher_dirs, anchor_dir) -> list[dict[str, Any]]:
    """Routed best-teacher and anchor-retention top-k caches on `D_fit`."""
    out: list[dict[str, Any]] = []
    plan = [(d, teacher_dirs[d], "routed", None) for d in DOMAINS]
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


def load_pool(cfg: RunConfig) -> tuple[dict[str, Any], list[str]]:
    census = json.loads(cfg.census.read_text())
    recs = {r["repo_id"]: r for r in census["admitted"]}
    pool = sorted(
        r for r, v in recs.items()
        if v["interface_format"] == "chat_instruct_compatible" and r != ANCHOR_REPO
    )
    return recs, pool


def run(cfg: RunConfig, judge: Callable[[list[dict]], dict[str, bool]]) -> dict:
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    recs, pool = load_pool(cfg)
    anchor_dir = fetch(ANCHOR_REPO, recs[ANCHOR_REPO]["commit_sha"], cfg.cache_dir)
    anchor = SafetensorsReader(anchor_dir)
    dirs = {r: fetch(r, recs[r]["commit_sha"], cfg.cache_dir) for r in pool}
    screens = {r: screen(anchor, SafetensorsReader(dirs[r])) for r in pool}
    pool = [r for r in pool if screens[r] == "dense"]
    split_of = assign_lineage_splits(pool, anchor=ANCHOR_REPO, seed=cfg.seed)
    idx = {
        s: [i for i, r in enumerate(pool) if split_of[r] == s]
        for s in ("train", "val", "test")
    }
    tr = idx["train"]
    groups = [lineage_group(r) for r in pool]
    readers = [SafetensorsReader(dirs[r]) for r in pool]

    # Prompt sets and behavioral coordinates.
    tok = load_tokenizer(anchor_dir)
    sets = build_prompt_sets(cfg)
    probe_pairs = [p for d in DOMAINS for p in sets["probe"][d]]
    dims = {
        d: list(range(k * cfg.n_probe, (k + 1) * cfg.n_probe))
        for k, d in enumerate(DOMAINS)
    }
    batches = make_batches(tok, probe_pairs)
    model = load_model(anchor_dir)
    v0 = probe_values(model, batches)
    rows = []
    for r in pool:
        model = load_model(dirs[r])
        rows.append(behavioral_coordinates(probe_values(model, batches), v0))
    del model
    b_all = torch.stack(rows)

    def domain_mean(i: int, d: str) -> float:
        return float(b_all[i, dims[d]].mean())

    dom_of = [
        max(DOMAINS, key=lambda d, i=i: domain_mean(i, d)) for i in range(len(pool))
    ]

    # Weight space: covariances, dictionaries, Gram banks, decoders, gate.
    cov = compute_covariances(cfg, anchor_dir, tok, sets["fit"])
    train_readers = [readers[i] for i in tr]
    train_doms = [dom_of[i] for i in tr]
    sources = {"dense": AtomSource(anchor, train_readers, train_doms)}
    for tau in cfg.taus:
        src = AtomSource(anchor, train_readers, train_doms, covariances=cov, tau=tau)
        sources[src.kind] = src
    banks = {k: build_gram_bank(s, readers, cov) for k, s in sources.items()}
    fits = {
        k: fit_and_gate(b, b_all, tr, idx["val"], groups, cfg.ridge)
        for k, b in banks.items()
    }
    protected = max((k for k in fits if k != "dense"), key=lambda k: fits[k]["key"])
    decoded_kinds = ("dense", protected)

    # Study A on held-out checkpoints (labels from dev tuning items only).
    ifeval = ifeval_checker()
    cap_items = {k: v[: cfg.n_tune] for k, v in sets["dev"]["items"].items()}
    labels = []
    for r in pool:
        scores, _ = score_panel(dirs[r], cap_items, judge=judge, ifeval_check=ifeval)
        labels.append(sum(scores.values()) / len(scores))
    capability_report = capability_study(
        banks["dense"], b_all, idx, groups, readers, anchor, labels
    )

    # Study B: routed target, hull weights, decoded and refined candidates.
    teacher = {
        d: max(range(len(tr)), key=lambda k, d=d: domain_mean(tr[k], d))
        for d in DOMAINS
    }
    b_star = routed_target_behavior(b_all[tr], dims, teacher)
    w_star = simplex_least_squares(b_all[tr].T, b_star)
    constituents = sorted({pool[tr[k]] for k in teacher.values()})
    teacher_dirs = {d: dirs[pool[tr[teacher[d]]]] for d in DOMAINS}
    fit_batches = build_fit_batches(tok, sets["fit"], teacher_dirs, anchor_dir)

    names = anchor.names()
    entries = trunk_entries()
    index = {e[0]: e for e in entries}
    candidates: dict[str, Callable[[], dict[str, torch.Tensor]]] = {}
    refine_logs = {}
    a_model = load_model(anchor_dir)
    for kind in decoded_kinds:
        dec, src = fits[kind]["decoder"], sources[kind]
        with torch.no_grad():
            alpha = dec(b_star.unsqueeze(0))[0]
        closed_form = coefficient_delta_fn(src, alpha)
        candidates[f"decoded_{kind}"] = (
            lambda fn=closed_form: merged_state(names, anchor, fn)
        )
        mat = AtomMaterializer(
            [e[0] for e in entries], anchor, lambda n, s=src: s(*index[n]),
            dec.A.detach(), dec.scale, b_star, top_m=cfg.top_m,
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
    gate_ok = {
        f"decoded_{k}{suffix}": bool(fits[k]["gate"]["passed"])
        for k in decoded_kinds
        for suffix in ("", "_refined")
    }

    # Comparators: anchor, specialists, external reference, baselines, controls.
    def export_dir(tag: str, delta_fn) -> Path:
        out = cfg.work_dir / "comparators" / tag
        state = merged_state(names, anchor, delta_fn)
        export_checkpoint(state, out, anchor_dir=anchor_dir)
        return out

    con_readers = [SafetensorsReader(dirs[r]) for r in constituents]
    grams = compute_model_grams(cfg, [dirs[r] for r in constituents], tok,
                                sets["fit"])
    tuned = {}
    for method, grid in baseline_grid().items():
        best = None
        for hp in grid:
            fn = baseline_delta_fn(method, hp, anchor, con_readers, grams=grams)
            path = export_dir(f"tune_{method}", fn)
            s, _ = score_panel(path, cap_items, judge=judge, ifeval_check=ifeval)
            mean = sum(s.values()) / len(s)
            if best is None or mean > best[0]:
                best = (mean, hp)
        tuned[method] = best[1]
    external_dir = fetch(EXTERNAL_REFERENCE, EXTERNAL_REFERENCE_SHA, cfg.cache_dir)
    comparators = {"origin": anchor_dir, EXTERNAL_REFERENCE: external_dir}
    for r in sorted(set(constituents) | {s for s in SPECIALISTS if s in dirs}):
        comparators[r] = dirs[r]
    for method, hp in tuned.items():
        fn = baseline_delta_fn(method, hp, anchor, con_readers, grams=grams)
        comparators[f"full_rank_{method}"] = export_dir(method, fn)
    controls = hull_control_coefficients(w_star, len(entries), seed=cfg.seed)
    for tag, coef in controls.items():
        comparators[tag] = export_dir(tag, coefficient_delta_fn(sources["dense"], coef))

    label_of = {str(p): name for name, p in comparators.items()}
    summaries: dict[str, Any] = {}

    def score(path: Path, split: str) -> dict[str, float]:
        scores, rows_ = score_panel(path, sets[split]["items"], judge=judge,
                                    ifeval_check=ifeval)
        summaries[f"{label_of.get(str(path), path.name)}:{split}"] = summarize(rows_)
        return scores

    clusters = {
        i["item_id"]: i["item_id"] for v in sets["test"]["items"].values() for i in v
    }
    excluded = ("task_shuffled", "constant_mean", EXTERNAL_REFERENCE)
    final = run_frozen_evaluation(
        candidates=candidates, comparators=comparators,
        iut_against=[c for c in comparators if c not in excluded],
        score=score, clusters=clusters, work_dir=cfg.work_dir, anchor_dir=anchor_dir,
        eligible=lambda a: gate_ok.get(a, False), seed=cfg.seed,
    )
    report = {
        "config": {k: str(v) for k, v in asdict(cfg).items()},
        "pool": pool, "screens": screens, "splits": split_of,
        "prompt_set_sizes": sets["sizes"],
        "n_exposed_ids": sets["n_exposed_ids"],
        "test_manifest_sha256": sets["test"]["manifest_sha256"],
        "dev_manifest_sha256": sets["dev"]["manifest_sha256"],
        "gates": {k: v["gate"] for k, v in fits.items()},
        "decoder_trials": {k: v["trials"] for k, v in fits.items()},
        "decoded_kinds": decoded_kinds,
        "capability_study": capability_report,
        "teachers": {d: pool[tr[k]] for d, k in teacher.items()},
        "w_star": w_star.tolist(), "constituents": constituents,
        "tuned_baselines": tuned,
        "refinement": {
            k: {"supervised_tokens": v["supervised_tokens"],
                "final_loss": v["loss_trace"][-1]}
            for k, v in refine_logs.items()
        },
        "external_reference_commit": EXTERNAL_REFERENCE_SHA,
        "evaluation": final, "benchmark_summaries": summaries,
    }
    text = json.dumps(report, indent=2, default=str)
    (cfg.work_dir / "report.json").write_text(text)
    return report
