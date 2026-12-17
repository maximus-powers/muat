"""Construct decisions from probe and fit information, then count successes."""

import math
from typing import Any

from pareto_lcb import prior, router, votes
from population import assignments, generate
from quarantine import Row, pick, reject
from quotient import quotient

FULL = "NonDiluting-ParetoLCB"
PRIOR = "Prior-ClusterLCB"
INV = "Inverse-Entropy-Pool"
FIX = "Fit-selected"
ORACLE = "Best-Single-Donor"
METHODS = [
    FULL,
    PRIOR,
    "No-Quotient-ParetoLCB",
    "No-Fallback-Simplex",
    INV,
    "Uniform-Pool",
    FIX,
]


def choose(row: list[Row], route: dict[str, Any], fixed: int) -> list[int]:
    confidence = {
        i: 1 / max(1e-12, -sum(x * math.log(x) for x in p if x))
        for i, p in enumerate(row)
    }
    return [
        votes(row, route["full"]["weights"]),
        votes(row, route["prior"], True),
        votes(row, route["raw"]["weights"]),
        votes(row, route["full"]["candidate"]),
        votes(row, confidence),
        votes(row, dict.fromkeys(range(len(row)), 1.0)),
        pick(row[fixed]),
    ]


def run(
    seed: int, regime: str, clusters: list[list[int]] | None = None
) -> dict[str, Any]:
    probe, fit, query = [
        generate(seed, regime, s) for s in ("probe", "fit", "validation")
    ]
    if clusters is None:
        clusters = assignments([probe, fit, query])
    reasons = [
        reject([v[i] for v in probe.panel], s) for i, s in enumerate(probe.strings)
    ]
    admitted = [i for i, reason in enumerate(reasons) if not reason]
    groups = quotient(probe.panel, admitted)
    fixed = max(
        range(100),
        key=lambda i: sum(pick(row[i]) == y for row, y in zip(fit.panel, fit.labels)),
    )
    routes = []
    for c in range(6):
        items = [t for t, x in enumerate(clusters[1]) if x == c]

        def build(ids: list[int], items: list[int] = items) -> dict[str, Any]:
            return router(fit.panel, fit.labels, fit.families, items, ids)

        routes.append(
            {
                "full": build([g[0] for g in groups]),
                "raw": build(admitted),
                "prior": prior(fit.panel, fit.labels, items),
            }
        )
    predictions = [
        choose(row, routes[c], fixed) + list(map(pick, row))
        for row, c in zip(query.panel, clusters[2], strict=True)
    ]
    return {
        "clusters": clusters,
        "reasons": reasons,
        "groups": groups,
        "fixed": fixed,
        "routes": [{"full": r["full"], "raw": r["raw"]} for r in routes],
        "correct": [
            [int(p == y) for p in row]
            for row, y in zip(predictions, query.labels, strict=True)
        ],
    }
