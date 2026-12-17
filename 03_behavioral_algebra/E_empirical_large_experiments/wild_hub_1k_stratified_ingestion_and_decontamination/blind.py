"""CPU-only comparison of open probes against blinded signatures and diagnostic twins."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import (
    BENCHMARK_FORMATS,
    blinded_preclaim_cpu_decontamination_check,
    scan_overlap,
)
from panel import panel
from probes import canaries
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PIN = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def certify(root: Path, prompts: list[str]) -> dict[str, Any]:
    dry = json.loads((root / "results/preflight.json").read_bytes())
    if dry["key"] != root.name + ":template_aware_v1:stage2" or any(
        dry[k] for k in ("claims", "locks", "outputs")
    ):
        raise ValueError("custody")
    banks = {"open": prompts}
    signatures = dict(BENCHMARK_FORMATS, twins=tuple(canaries()))
    projection = scan_overlap(banks, signatures)
    twins = blinded_preclaim_cpu_decontamination_check(
        banks, {"twins": canaries()}, claims=dry["claims"]
    )
    # The default lexical projection responds to common option punctuation.
    # Also measure all unmodified strings with a pinned sentence encoder.
    model = (
        AutoModel.from_pretrained(
            MODEL, revision=PIN, trust_remote_code=False, use_safetensors=True
        )
        .cpu()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=PIN, trust_remote_code=False
    )
    cache: dict[str, list[float]] = {}

    def embed(text: str) -> list[float]:
        if text not in cache:
            inputs = tokenizer(text, return_tensors="pt")
            with torch.inference_mode():
                cache[text] = model(**inputs).last_hidden_state[0].mean(0).tolist()
        return cache[text]

    semantic_all = scan_overlap(banks, signatures, embed=embed)
    excluded = [
        i
        for i, text in enumerate(prompts)
        if not scan_overlap({"one": [text]}, signatures).passed
        or not scan_overlap({"one": [text]}, signatures, embed=embed).passed
    ]
    clean = {"open": [p for i, p in enumerate(prompts) if i not in excluded]}
    lexical = blinded_preclaim_cpu_decontamination_check(
        clean, signatures, claims=dry["claims"]
    )
    report = blinded_preclaim_cpu_decontamination_check(
        clean, signatures, claims=dry["claims"], embed=embed
    )
    return {
        "excluded": excluded,
        "semantic_all": asdict(semantic_all),
        "projection": asdict(lexical),
        "prompts": len(prompts),
        "claims": dry["claims"],
        "model": MODEL,
        "revision": PIN,
        "semantic": asdict(report),
        "projection_all": asdict(projection),
        "projection_twins": asdict(twins),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path(sys.argv[1]).resolve()
    report = certify(root, panel(int(sys.argv[2]))[0][: int(sys.argv[3])])
    print(report)
    (root / "results/screening.json").write_text(
        json.dumps(report, sort_keys=True) + "\n"
    )
