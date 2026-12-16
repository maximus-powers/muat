"""GPU entry point for the multi-domain generalist (`--mode train-generalist`).

Loads the committed exposure index first (fail closed), streams the pinned
sources, builds packs, probe pools, LiveCodeBench items (minus every item the
index or the volume ledger marks as already opened), and the quarantine
buckets, loads the backbone, and runs `generalist_runner.run_generalist_core`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .generalist_candidates import GeneralistConfig
from .generalist_data import FamilyPools

QWEN_BACKBONE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"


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
    from .generalist_custodian import load_exposure_index, load_opened_ledger
    from .generalist_runner import run_generalist_core

    index = load_exposure_index()
    ledger = load_opened_ledger(cache_root)
    cfg = GeneralistConfig(seed=seed)
    inputs = load_generalist_inputs(
        cache_root, cfg, index, ledger, runs_root=runs_root, n_packs=n_packs,
        n_fit=n_fit, n_dev=n_dev, n_test=n_test, lcb_items=lcb_items,
        lcb_revision=lcb_revision, quarantine_benchmarks=quarantine_benchmarks,
    )
    model, tokenizer = load_backbone(device)
    out = run_generalist_core(
        cfg, model=model, tokenizer=tokenizer, out_dir=run_dir,
        exposure_dir=cache_root, on_commit=on_commit, **inputs,
    )
    out["exposure_index_items"] = int(index["n_items"])
    out["n_prior_opened_items"] = len(ledger["item_ids"])
    out["lcb_revision"] = lcb_revision or "unpinned"
    out["n_packs"] = n_packs
    return out


def load_backbone(device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN_BACKBONE_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_BACKBONE_REPO, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    return model, tokenizer


def load_generalist_inputs(
    cache_root: Path,
    cfg: GeneralistConfig,
    index: dict[str, Any],
    ledger: dict[str, Any],
    *,
    runs_root: Path | None,
    n_packs: int = 8,
    n_fit: int = 84,
    n_dev: int = 8,
    n_test: int = 24,
    lcb_items: int = 40,
    lcb_revision: str | None,
    quarantine_benchmarks: bool = True,
    read_only: bool = False,
) -> dict[str, Any]:
    """Assemble the same inputs for selection and read-only reservation replay."""
    from .data import load_multi_domain_sources
    from .generalist_custodian import exposed_livecodebench_ids
    from .generalist_data import (
        assign_packs,
        benchmark_item_texts,
        build_quarantine_buckets,
        load_livecodebench_items,
        load_probe_records,
        split_distinct_pools,
        stream_source_rows,
        upstream_exposed_texts,
    )
    from .hf_fishfarm_backend import load_sakana_vllm_eval
    from .runtime import stable_digest, write_json_atomic

    vllm_eval = load_sakana_vllm_eval()
    sources = load_multi_domain_sources()
    pack_sources = assign_packs(sources["families"], n_packs=8)[:n_packs]
    row_cache = cache_root / "generalist_rows"
    packs: list[dict[str, FamilyPools]] = []
    for pack_src in pack_sources:
        pack: dict[str, FamilyPools] = {}
        for pillar, src in pack_src.items():
            n_rows = 3 * (n_fit + n_dev + n_test)
            key = stable_digest(
                {"src": dict(src), "n": n_rows, "schema": "sni_stem_v2"}
            )
            path = row_cache / f"{key}.json"
            if path.is_file():
                rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
            elif read_only:
                raise FileNotFoundError(f"Missing original row cache: {path}")
            else:
                rows = stream_source_rows(src, n_rows)
                write_json_atomic(path, {"family_id": src["family_id"], "rows": rows})
            pack[pillar] = split_distinct_pools(
                str(src["family_id"]), pillar, rows, n_fit=n_fit, n_dev=n_dev,
                n_test=n_test,
            )
        packs.append(pack)
    probe_records = load_probe_records(sources["probe_sources"], cfg.n_calib)
    probes = {
        pillar: [str(r["prompt"]) for r in rows]
        for pillar, rows in probe_records.items()
    }
    demo_stems = [
        str(d)
        for p in packs
        for f in p.values()
        for pool in (f.fit, f.dev, f.test)
        for x in pool
        for d in (x.get("demo_stems") or ())
    ] + [
        str(d)
        for rows in probe_records.values()
        for r in rows
        for d in (r.get("demo_stems") or ())
    ]
    items = []
    if lcb_items:
        opened_lcb = {
            i.split(":", 1)[1] for i in ledger["item_ids"] if i.startswith("lcb:")
        }
        items = load_livecodebench_items(
            lcb_items,
            revision=lcb_revision,
            exclude_question_ids=exposed_livecodebench_ids(index) | opened_lcb,
        )
    bench_texts = benchmark_item_texts(vllm_eval) if quarantine_benchmarks else []
    quarantine = build_quarantine_buckets(
        fit_texts=[
            str(x.get("stem") or x["prompt"])
            for p in packs
            for f in p.values()
            for x in f.fit
        ],
        dev_texts=[
            str(x.get("stem") or x["prompt"])
            for p in packs
            for f in p.values()
            for x in f.dev
        ],
        probe_texts=[
            str(r.get("stem") or r["prompt"])
            for rows in probe_records.values()
            for r in rows
        ],
        upstream_texts=upstream_exposed_texts(runs_root, bench_texts),
        prior_texts=list(ledger["texts"]),
        demo_stems=demo_stems,
    )
    return {
        "packs": packs,
        "probe_prompts": probes,
        "lcb_items": items,
        "quarantine": quarantine,
    }
