"""CPU-only comparison of open probes against blinded signatures and diagnostic twins."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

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


T = TypeVar("T")


def token_ngrams(tokens: Sequence[T], n: int) -> set[tuple[T, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_screen(
    prompts: list[str], encode: Callable[[str], list[int]]
) -> dict[str, dict[str, int]]:
    references = [
        text for group in BENCHMARK_FORMATS.values() for text in group
    ] + canaries()

    def words(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", unicodedata.normalize("NFKC", text).casefold())

    def counts(tokenize: Callable[[str], list[T]], start: int) -> dict[str, int]:
        probes = list(map(tokenize, prompts))
        bank = list(map(tokenize, references))
        hits = {}
        for n in range(start, 14):
            forbidden = {g for tokens in bank for g in token_ngrams(tokens, n)}
            hits[str(n)] = sum(
                not forbidden.isdisjoint(token_ngrams(tokens, n)) for tokens in probes
            )
        return hits

    result = {"word": counts(words, 8), "subword": counts(encode, 10)}
    if any(any(group.values()) for group in result.values()):
        raise ValueError("probe and signature n-gram overlap")
    return result


def reference_tokenizer() -> Any:
    load: Callable[..., Any] = AutoTokenizer.from_pretrained
    return load(MODEL, revision=PIN, trust_remote_code=False, use_fast=True)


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
    tokenizer = reference_tokenizer()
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
        "ngrams": ngram_screen(
            prompts, lambda text: tokenizer.encode(text, add_special_tokens=False)
        ),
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
