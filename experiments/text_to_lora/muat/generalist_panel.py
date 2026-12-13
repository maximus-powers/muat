"""Confirmatory panel for the frozen generalist candidate, and the GPU entry.

`run_confirmatory` deduplicates the panel against every quarantine bucket,
materializes the frozen candidate once per pack as a standalone BF16
checkpoint (`(w0.float() + delta.float()).to(bfloat16)`), reloads it from
disk into the model, and grades it next to the comparators: the static hull
sum, MT-LoRA, every constituent single-pillar specialist, and the blind
balanced reference (reported only). LiveCodeBench items run in the
subprocess sandbox after its canaries pass. Scores feed the all-constituent
99% paired-bootstrap IUT.

`run_train_generalist` streams the pinned sources, builds packs, probe pools,
LiveCodeBench items and quarantine buckets, loads the backbone, and runs the
core.
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .code_sandbox import (
    extract_code_block,
    grade_livecodebench_item,
    run_grader_canaries,
)
from .data import PILLARS, deduplicate_confirmatory_panel
from .generalist import (
    ScoredPanelItem,
    export_and_verify_reloaded_bf16_checkpoint,
    paired_bootstrap_iut,
)
from .generalist_candidates import (
    HULL,
    MT_LORA,
    GeneralistConfig,
    candidate_dense,
)
from .generalist_data import (
    BLIND_NAME,
    SINGLE_NAMES,
    FamilyPools,
    livecodebench_prompt,
)
from .generalist_model import (
    DeltaHooks,
    dense_deltas,
    lowrank_deltas,
    render_chat,
)
from .runtime import sha256_file

logger = logging.getLogger(__name__)

QWEN_BACKBONE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
CANDIDATE_ARM = "candidate"


def build_panel(
    packs: Sequence[Mapping[str, FamilyPools]],
    lcb_items: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Test items per pack (LiveCodeBench items split across packs), deduped."""
    items: list[dict[str, Any]] = []
    for k, pack in enumerate(packs):
        for pillar in PILLARS:
            fam = pack[pillar]
            for i, ex in enumerate(fam.test):
                items.append(
                    {
                        "item_id": f"pack{k}:{fam.family_id}:{i}",
                        "pack": k,
                        "pillar": pillar,
                        "cluster_id": fam.family_id,
                        "kind": "qa",
                        "sub_benchmark": fam.family_id,
                        "prompt": ex["prompt"],
                        "reference": ex["response"],
                    }
                )
        for lcb in lcb_items[k :: len(packs)]:
            items.append(
                {
                    "item_id": f"pack{k}:{lcb['item_id']}",
                    "pack": k,
                    "pillar": "coding",
                    "cluster_id": "livecodebench",
                    "kind": "lcb",
                    "sub_benchmark": "LiveCodeBench",
                    "prompt": livecodebench_prompt(lcb),
                    "lcb": dict(lcb),
                }
            )
    report = deduplicate_confirmatory_panel(
        [
            {"item_id": it["item_id"], "sub_benchmark": it["sub_benchmark"],
             "text": it["prompt"]}
            for it in items
        ],
        quarantine,
    )
    kept = set(report["kept_item_ids"])
    summary = {k: v for k, v in report.items() if k != "kept_item_ids"}
    return [it for it in items if it["item_id"] in kept], summary


def score_outputs(
    items: Sequence[Mapping[str, Any]], texts: Sequence[str]
) -> tuple[list[float], list[bool]]:
    """ROUGE-L F1 for free-form items; sandboxed pass/fail for LiveCodeBench."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores: list[float] = []
    extracted: list[bool] = []
    for item, text in zip(items, texts, strict=True):
        if item["kind"] == "lcb":
            code = extract_code_block(text).strip()
            ok = bool(code)
            passed = ok and grade_livecodebench_item(code, item["lcb"])["passed"]
            scores.append(1.0 if passed else 0.0)
        else:
            ok = bool(text.strip())
            fm = scorer.score(item["reference"], text)["rougeL"].fmeasure if ok else 0.0
            scores.append(float(fm))
        extracted.append(ok)
    return scores, extracted


def _generate(
    session: Any, tokenizer: Any, model: Any, items: Sequence[Any], deltas: Any
) -> tuple[list[str], int]:
    prompts = [render_chat(tokenizer, it["prompt"]) for it in items]
    before = session.stats["n_cap_hits"]
    with DeltaHooks(model, deltas):
        texts = session.generate_texts(prompts)
    return texts, session.stats["n_cap_hits"] - before


def run_confirmatory(
    model: Any,
    tokenizer: Any,
    *,
    arts: Sequence[Mapping[str, Any]],
    packs: Sequence[Mapping[str, FamilyPools]],
    freeze: Mapping[str, Any],
    lcb_items: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
    cfg: GeneralistConfig,
    out_dir: Path,
) -> dict[str, Any]:
    """Open the quarantined test panel once and grade the frozen candidate."""
    from .hf_fishfarm_backend import HFPeftSession

    canaries = run_grader_canaries() if lcb_items else {"canaries_passed": None}
    panel, panel_report = build_panel(packs, lcb_items, quarantine)
    frozen = str(freeze["frozen_candidate"])
    setting = freeze.get("setting_values", {}).get(frozen, {})
    comparators = [c for c in (HULL, MT_LORA) if c != frozen] + list(SINGLE_NAMES)
    arms = [CANDIDATE_ARM, *comparators, BLIND_NAME]
    session = HFPeftSession(
        model,
        tokenizer,
        batch_size=cfg.gen_batch,
        max_new_tokens=cfg.max_new_tokens,
        max_model_len=cfg.max_seq_len + cfg.max_new_tokens + 1,
    )
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    scored: dict[str, dict[str, float]] = {it["item_id"]: {} for it in panel}
    stats = {a: {"n": 0, "cap_hits": 0, "extracted": 0} for a in arms}
    checkpoints = []
    for art in arts:
        k = int(art["index"])
        items = [it for it in panel if it["pack"] == k]
        if not items:
            continue
        arm_deltas: dict[str, Any] = {
            HULL: dense_deltas(candidate_dense(art, HULL, {}, cfg.scale)),
            MT_LORA: lowrank_deltas(art["mt_factors"], cfg.scale),
            BLIND_NAME: lowrank_deltas(art["member_factors"][BLIND_NAME], cfg.scale),
        }
        for name in SINGLE_NAMES:
            arm_deltas[name] = lowrank_deltas(art["member_factors"][name], cfg.scale)
        dense = candidate_dense(art, frozen, setting, cfg.scale)
        weight_deltas = {f"{p}.weight": d.detach().cpu() for p, d in dense.items()}
        with tempfile.TemporaryDirectory(prefix="muat_bf16_") as tmp:
            ckpt_path = Path(tmp) / f"pack{k}_{frozen}_bf16.pt"
            res = export_and_verify_reloaded_bf16_checkpoint(
                base_sd, weight_deltas, ckpt_path
            )
            ckpt_sha = sha256_file(ckpt_path)
            model.load_state_dict(res.pop("state_dict"), strict=True)
            try:
                cand = _generate(session, tokenizer, model, items, None)
                outputs = {CANDIDATE_ARM: cand}
            finally:
                model.load_state_dict(base_sd, strict=True)
        res["checkpoint_path"] = ckpt_path.name
        checkpoints.append({**res, "pack": k, "method": frozen, "sha256": ckpt_sha})
        for arm in arms[1:]:
            outputs[arm] = _generate(session, tokenizer, model, items, arm_deltas[arm])
        for arm, (texts, cap_hits) in outputs.items():
            scores, extracted = score_outputs(items, texts)
            for it, s in zip(items, scores, strict=True):
                scored[it["item_id"]][arm] = s
            stats[arm]["n"] += len(items)
            stats[arm]["cap_hits"] += cap_hits
            stats[arm]["extracted"] += sum(extracted)
    panel_items = [
        ScoredPanelItem(
            it["item_id"], it["pillar"], it["cluster_id"], scored[it["item_id"]]
        )
        for it in panel
    ]
    iut = paired_bootstrap_iut(
        panel_items,
        CANDIDATE_ARM,
        comparators,
        required_constituent_specialists=list(SINGLE_NAMES),
        alpha=cfg.iut_alpha,
        n_boot=cfg.n_boot,
        seed=cfg.seed,
    )
    arm_stats = {
        a: {
            "n_items": v["n"],
            "cap_hit_rate": v["cap_hits"] / v["n"] if v["n"] else math.nan,
            "answer_extraction_rate": v["extracted"] / v["n"] if v["n"] else math.nan,
            "mean_score": (
                math.fsum(scored[it["item_id"]][a] for it in panel) / len(panel)
                if panel
                else math.nan
            ),
        }
        for a, v in stats.items()
    }
    arm_stats = {a: {k: _finite(x) for k, x in v.items()} for a, v in arm_stats.items()}
    return {
        "frozen_candidate": frozen,
        "frozen_setting": setting,
        "comparators": comparators,
        "canaries": canaries,
        "panel_report": panel_report,
        "n_panel_items": len(panel),
        "iut": iut,
        "arm_stats": arm_stats,
        "checkpoints": checkpoints,
        "panel_texts": [it["prompt"] for it in panel],
        "out_dir": str(out_dir),
    }


def _finite(x: Any) -> Any:
    return None if isinstance(x, float) and not math.isfinite(x) else x


def run_train_generalist(
    run_dir: Path,
    cache_root: Path,
    *,
    seed: int,
    n_packs: int = 8,
    n_fit: int = 84,
    n_dev: int = 8,
    n_test: int = 24,
    lcb_items: int = 40,
    lcb_revision: str | None = None,
    quarantine_benchmarks: bool = True,
    runs_root: Path | None = None,
    device: str = "cuda",
    on_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Stream pinned sources, assemble packs and quarantine, run the core."""
    import json

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .data import load_multi_domain_sources
    from .generalist_data import (
        assign_packs,
        benchmark_item_texts,
        build_quarantine_buckets,
        load_livecodebench_items,
        load_probe_prompts,
        split_distinct_pools,
        stream_source_rows,
        upstream_exposed_texts,
    )
    from .generalist_runner import run_generalist_core
    from .hf_fishfarm_backend import load_sakana_vllm_eval
    from .runtime import stable_digest, write_json_atomic

    cfg = GeneralistConfig(seed=seed)
    vllm_eval = load_sakana_vllm_eval()
    sources = load_multi_domain_sources()
    pack_sources = assign_packs(sources["families"], n_packs=8)[:n_packs]
    row_cache = cache_root / "generalist_rows"
    packs: list[dict[str, FamilyPools]] = []
    for pack_src in pack_sources:
        pack: dict[str, FamilyPools] = {}
        for pillar, src in pack_src.items():
            n_rows = 3 * (n_fit + n_dev + n_test)
            key = stable_digest({"src": dict(src), "n": n_rows})
            path = row_cache / f"{key}.json"
            if path.is_file():
                rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
            else:
                rows = stream_source_rows(src, n_rows)
                write_json_atomic(path, {"family_id": src["family_id"], "rows": rows})
            pack[pillar] = split_distinct_pools(
                str(src["family_id"]), pillar, rows, n_fit=n_fit, n_dev=n_dev,
                n_test=n_test,
            )
        packs.append(pack)
    probes = load_probe_prompts(sources["probe_sources"], cfg.n_calib)
    items = []
    if lcb_items:
        items = load_livecodebench_items(lcb_items, revision=lcb_revision)
    prior_path = cache_root / "generalist_prior_exposed.json"
    prior = []
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))["texts"]
    bench_texts = benchmark_item_texts(vllm_eval) if quarantine_benchmarks else []
    quarantine = build_quarantine_buckets(
        fit_texts=[x["prompt"] for p in packs for f in p.values() for x in f.fit],
        dev_texts=[x["prompt"] for p in packs for f in p.values() for x in f.dev],
        probe_texts=[t for v in probes.values() for t in v],
        upstream_texts=upstream_exposed_texts(runs_root, bench_texts),
        prior_texts=prior,
    )
    tokenizer = AutoTokenizer.from_pretrained(QWEN_BACKBONE_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_BACKBONE_REPO, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    out = run_generalist_core(
        cfg,
        model=model,
        tokenizer=tokenizer,
        packs=packs,
        probe_prompts=probes,
        lcb_items=items,
        quarantine=quarantine,
        out_dir=run_dir,
        on_commit=on_commit,
    )
    confirm = json.loads((run_dir / "generalist_confirmatory.json").read_text())
    write_json_atomic(prior_path, {"texts": [*prior, *confirm["panel_texts"]]})
    out["n_prior_exposed_texts"] = len(prior) + len(confirm["panel_texts"])
    out["lcb_revision"] = lcb_revision or "unpinned"
    out["n_packs"] = n_packs
    return out
