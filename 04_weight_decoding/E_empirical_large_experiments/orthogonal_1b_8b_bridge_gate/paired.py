"""Offline family resampling. No model or question generator is needed."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import fmean
from typing import Any

DRAWS = 10000
TAIL = 0.025 / 3
SEED = 513071
Row = dict[str, Any]


def replay(rows: list[Row], small: list[int], expected: list[list[str]]) -> Row:
    if (
        len(rows) != 375
        or [[r["id"], r["cluster"]] for r in rows] != expected
        or len({r["id"] for r in rows}) != 375
    ):
        raise ValueError("Missing, duplicate or reordered observations")
    domains: dict[str, dict[str, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        domain, family = r["cluster"].split("/")
        values = [*r["donors"], r["router"], r["merged"], *r["kl"], *r["nll"]]
        if (
            len(r["donors"]) != 11
            or len(r["kl"]) != 3
            or len(r["nll"]) != 3
            or any(v not in (0, 1) for v in values[:13])
            or any(not math.isfinite(v) or v < -1e-10 for v in values)
        ):
            raise ValueError("Malformed paired observations")
        domains[domain][family].append(values)
    if len(domains) != 5 or any(
        sorted(map(len, f.values())) != [37, 38] for f in domains.values()
    ):
        raise ValueError("Wrong strata")

    def mean(v: list[list[float]]) -> list[float]:
        return [fmean(col) for col in zip(*v, strict=True)]

    def margins(v: list[float]) -> list[float]:
        return [
            v[11] - max(v[:11]),
            v[12] - max(v[j] for j in small),
            min(v[14:16]) - v[13],
            min(v[17:19]) - v[16],
        ]

    # Two families per domain. The three distinct multiplicity outcomes are
    # (2,0), (1,1) and (0,2) with probability 1/4, 1/2 and 1/4.
    choices = []
    for group in domains.values():
        a, b = group.values()
        choices.append([mean(a), mean(a + b), mean(a + b), mean(b)])
    point = margins(mean([v[1] for v in choices]))
    rng = random.Random(SEED)
    samples = [
        margins(mean([v[rng.randrange(4)] for v in choices])) for _ in range(DRAWS)
    ]
    result: Row = {"draws": DRAWS, "tail": TAIL, "seed": SEED}
    for j, k in enumerate(("A", "B", "C", "nll_descriptive")):
        ordered = sorted(s[j] for s in samples)
        lo = ordered[math.floor(TAIL * DRAWS)]
        hi = ordered[DRAWS - 1 - math.floor(TAIL * DRAWS)]
        result[k] = dict(gain=point[j], lower=lo, upper=hi)
        if k != "nll_descriptive":
            result[k]["passes"] = lo > 0
    return result
