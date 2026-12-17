"""Integer paired family bootstrap with fixed, one-sided simultaneous bounds."""

import math
from random import Random
from typing import Any

METHODS = {
    "dynamic",
    "native",
    "fuse",
    "fuse_chat",
    "shuffled",
    "terminal",
    "filler",
    "unchanged",
    "raw",
    "no_quotient",
    "no_cone",
    "smaller_teacher",
    "loreft",
    "svf",
    "arithmetic",
    "ties",
    "dare",
    "stock",
}
COMPARISONS = {"A": ["native", "fuse"], "B": ["terminal", "filler"]}


def summarize(rows: dict[str, Any], n: int) -> dict[str, Any]:
    if set(rows) != {"2", "4"} or n not in (8, 32):
        raise ValueError("receiver or family count")
    rng = Random(3407)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(10000)]
    result: dict[str, Any] = {}
    for rec, methods in rows.items():
        if set(methods) != METHODS:
            raise ValueError("incomplete methods")
        for row in methods.values():
            if (
                set(row) != {"ppl_ratio", "families", "bug_margin"}
                or not math.isfinite(row["bug_margin"])
                or not (0 < row["ppl_ratio"] < math.inf)
            ):
                raise ValueError("invalid measurement")
            if len(row["families"]) != n or any(
                len(f) != 5
                or f[4] > f[2]
                or any(type(k) is not int or not 0 <= k <= 4 for k in f)
                for f in row["families"]
            ):
                raise ValueError("invalid counts")
        for contrast, controls in COMPARISONS.items():
            for name in controls:
                target = methods["dynamic"]
                control = methods[name]
                for index, outcome in [(2, "reversal"), (3, "answer"), (4, "paired")]:
                    diff = [
                        a[index] - b[index]
                        for a, b in zip(
                            target["families"], control["families"], strict=True
                        )
                    ]
                    totals = sorted(sum(diff[j] for j in draw) for draw in draws)
                    # ceil(B * .05 / 24) as a one-based rank.
                    lower = totals[(len(draws) + 479) // 480 - 1]
                    feasible = max(target["ppl_ratio"], control["ppl_ratio"]) <= 1.010
                    result[f"{rec}/{contrast}/{name}/{outcome}"] = {
                        "difference": sum(diff),
                        "denominator": 4 * n,
                        "lower": lower,
                        "eligible": feasible,
                        "pass": feasible and lower > 0,
                    }
    return result
