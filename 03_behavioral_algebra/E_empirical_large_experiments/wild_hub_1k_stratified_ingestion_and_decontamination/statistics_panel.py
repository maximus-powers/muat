"""Deterministic replay of paired accuracy contrasts without model dependencies."""

from __future__ import annotations

import random
from typing import Any

ARMS = ("unquarantined", "oren", "min_k", "best_single_clean", "pareto_lcb")


def paired(a: list[int], b: list[int]) -> dict[str, Any]:
    if (
        len(a) != 128
        or len(b) != 128
        or any(type(x) is not int or x not in (0, 1) for x in a + b)
    ):
        raise ValueError("expected 128 binary pairs")
    delta = [x - y for x, y in zip(a, b)]
    # Resample paired units within the four equal domain strata. Rank is one-based.
    rng = random.Random(43491)
    samples = sorted(
        sum(sum(rng.choices(delta[j::4], k=32)) for j in range(4)) for _ in range(10000)
    )
    return {
        "delta": sum(delta),
        "n": 128,
        "paired_95_counts": [samples[249], samples[9749]],
    }


def report(curve: dict[str, dict[str, list[int]]]) -> dict[str, Any]:
    if sorted(curve, key=int) not in (
        ["100", "300", "500"],
        ["100", "300", "500", "1000"],
    ):
        raise ValueError("unexpected prefixes")
    out: dict[str, Any] = {}
    previous = None
    for n in sorted(curve, key=int):
        arms = curve[n]
        if set(arms) != set(ARMS):
            raise ValueError("missing comparison")
        present = arms["pareto_lcb"]
        point: dict[str, Any] = {
            "correct": {name: sum(x) for name, x in arms.items()},
            "contrasts": {
                name: paired(present, x)
                for name, x in arms.items()
                if name != "pareto_lcb"
            },
        }
        if previous is not None:
            point["increment"] = paired(present, previous)
        out[n] = point
        previous = present
    return out
