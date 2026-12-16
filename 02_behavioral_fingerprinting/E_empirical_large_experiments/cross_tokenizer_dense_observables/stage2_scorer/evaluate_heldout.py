"""Single-use scoring. Run as a module only after separate authorization."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np
import torch

from bank import DOMAINS, hashes, render, split_ids
from evaluation import anchor_ppl, components, merge, receiver, score
from runtime import RECEIVER, ROOT, STATE, TEACHER, model, tokenizer
from seal import (
    BINDING,
    DRAW_COUNT,
    OUTPUT,
    SEED,
    claim,
    development_hashes,
    verify,
    write,
)


def bootstrap(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(left) != 256 or len({v["uid"] for v in left}) != 256:
        raise ValueError("Expected 256 distinct paired items")
    groups: dict[str, list[int]] = {k: [] for k in DOMAINS}
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("uid", "domain", "answer", "teacher")):
            raise ValueError("Unpaired rows")
        if any(row["correct"] not in (0, 1) for row in (a, b)):
            raise ValueError("Nonbinary outcome")
        groups[a["domain"]].append(a["correct"] - b["correct"])
    if any(len(v) != 64 for v in groups.values()):
        raise ValueError("Unequal domain counts")
    rng = np.random.default_rng(SEED)
    deltas = np.zeros(DRAW_COUNT)
    for group in groups.values():
        deltas += rng.choice(group, (DRAW_COUNT, 64), replace=True).mean(1) / 4
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        "estimate": sum(map(sum, groups.values())) / 256,
        "interval": [float(lo), float(hi)],
        "positive": bool(lo > 0),
        "draws": DRAW_COUNT,
        "seed": SEED,
    }


@torch.inference_mode()
def evaluate(pin: str, authorized: bool) -> None:
    if not authorized or len(pin) != 64:
        raise PermissionError("Independent approval and a pinned binding are required")
    verify(pin)
    contrast = json.loads(BINDING.read_text())["primary"]
    left, right = contrast["left"], contrast["right"]
    table = json.loads((ROOT / "validation.json").read_text())["table"]
    m = receiver()
    tok = tokenizer(RECEIVER)
    base = m.get_output_embeddings().weight.clone()
    reference = anchor_ppl(m)
    ratios = {}
    for arm in (left, right):
        merge(m, base, arm, table[arm]["scale"])
        ratio = anchor_ppl(m) / reference
        if not 0 < ratio <= 1.01 or not math.isclose(
            ratio, table[arm]["ratio"], abs_tol=1e-5
        ):
            raise ValueError("Anchor gate failed")
        ratios[arm] = ratio
    claim(STATE, pin)
    items = [render(i) for i in split_ids()["heldout"]]
    if hashes(items) & development_hashes():
        raise ValueError("Text overlap")
    teacher = score(model(TEACHER), tokenizer(TEACHER), items)
    pairs = {}
    for arm in (left, right):
        merge(m, base, arm, table[arm]["scale"])
        pairs[arm] = components(items, teacher, score(m, tok, items))
    write(
        STATE / OUTPUT,
        {
            "binding": pin,
            "ratios": ratios,
            "components": pairs,
            "primary": bootstrap(pairs[left], pairs[right]),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--authorized-single-use", action="store_true")
    args = parser.parse_args()
    evaluate(args.binding_sha256, args.authorized_single_use)
