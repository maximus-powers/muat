"""Dependency-free replay of integer scores, optimality witnesses and decision rules."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

VIEWS = ("audio", "diffusion", "image", "text")
METHODS = (
    "active",
    "relative",
    "mutual_knn",
    "surface",
    "surface_rbf",
    "random_delta",
    "shuffled",
)
PAIRS = (
    "audio-diffusion",
    "audio-image",
    "audio-text",
    "diffusion-image",
    "diffusion-text",
    "image-text",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def paired(values: list[int]) -> int:
    rng = random.Random(34881)
    return sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))[99]


def witness_gap(matrix: list[list[int]], columns: list[int]) -> int:
    """Every alternate permutation decomposes into cycles. Find the cheapest cycle."""
    n = len(matrix)
    require(
        all(type(j) is int for j in columns) and sorted(columns) == list(range(n)),
        "bad assignment",
    )
    dist = [[row[columns[i]] - row[j] for j in columns] for i, row in enumerate(matrix)]
    for i in range(n):
        dist[i][i] = 10**12
    for k in range(n):
        via = dist[k]
        for row in dist:
            base = row[k]
            for j in range(n):
                row[j] = min(row[j], base + via[j])
    return min(row[i] for i, row in enumerate(dist))


def summarize(
    raw: dict[str, Any], n: int, lower_bound: Callable[[list[int]], int] = paired
) -> dict[str, Any]:
    families = raw["families"]
    require(
        len(families) == n
        and all(type(f) is int and 0 <= f < 8 for f in families)
        and len(set(families)) == 8,
        "invalid family panel",
    )
    require(sorted(raw["comparisons"]) == list(PAIRS), "invalid modality pairs")
    counts = {method: [[0] * 8, [0] * 8] for method in METHODS}
    gaps: dict[str, list[int]] = {method: [] for method in METHODS}
    detail = {}
    for name, entry in raw["comparisons"].items():
        require(set(entry["methods"]) == set(METHODS), "invalid method panel")
        require(
            set(entry["native"]) == {"linear", "rbf", "mutual_knn"}
            and all(-1e-8 <= x <= 1.000001 for x in entry["native"].values()),
            "invalid alignment",
        )
        detail[name] = {"native": entry["native"]}
        for method, record in entry["methods"].items():
            grid = record["grid"]
            require(
                len(grid) == n
                and all(
                    len(row) == n
                    and all(type(x) is int and abs(x) <= 1000000 for x in row)
                    for row in grid
                ),
                "invalid scores",
            )
            gap = witness_gap(grid, record["assignment"])
            require(gap >= 0 and gap == record["gap"], "invalid assignment certificate")
            hits = aligned = same_axis = 0
            for rows in (grid, list(zip(*grid))):
                for i, row in enumerate(rows):
                    hit = int(sum(x >= row[i] for x in row) <= 5)
                    align = int(row[i] > row[(i + 1) % n])
                    same_axis += int(row[i] > row[i + 5 if i + 5 < n else i % 5])
                    hits += hit
                    aligned += align
                    if name != "diffusion-image":
                        counts[method][0][families[i]] += hit
                        counts[method][1][families[i]] += align
            if name != "diffusion-image":
                gaps[method].append(gap)
            detail[name][method] = {
                "hits": hits,
                "aligned": aligned,
                "same_axis_wins": same_axis,
                "gap": gap,
            }
    totals = {
        method: {
            "recall5": sum(h) / (10 * n),
            "alignment": sum(a) / (10 * n),
            "min_gap": min(gaps[method]),
        }
        for method, (h, a) in counts.items()
    }
    lower = {
        method: [
            lower_bound([x - y for x, y in zip(a, b)])
            for a, b in zip(counts["active"], counts[method])
        ]
        for method in METHODS
        if method != "active"
    }
    ranks = raw["ranks"]
    require(
        sorted(ranks) == list(VIEWS) and sorted(raw["receipts"]) == list(VIEWS),
        "missing models",
    )
    for view, r in ranks.items():
        require(
            r["width"] == raw["receipts"][view]["width"]
            and len(r["spectrum"]) == 64
            and all(math.isfinite(v) and v >= 0 for v in r["spectrum"]),
            "invalid spectrum",
        )
        require(
            abs(sum(v**2 for v in r["spectrum"]) - 1) < 1e-7
            and abs(r["rank"] * sum(v**4 for v in r["spectrum"]) - 1) < 1e-7,
            "invalid rank",
        )
    planted = raw["planted"]
    require(
        planted["widths"] == [4, 8, 16, 32, 64] and len(planted["ranks"]) == 5,
        "missing width sweep",
    )
    drift = [r["drift"] for r in ranks.values()] + [
        planted["twin_drift"],
        raw["receipts"]["diffusion"]["mse_drift"],
    ]
    require(all(math.isfinite(v) and v >= 0 for v in drift), "invalid drift")
    encoders = [ranks[v] for v in ("audio", "image", "text")]
    monotone = all(
        x["rank"] <= y["rank"]
        for x in encoders
        for y in encoders
        if x["width"] < y["width"]
    )
    planted_ok = all(
        abs(rank - (width - 1)) < 1e-6
        for width, rank in zip(planted["widths"], planted["ranks"])
    )
    unique = min(gaps["active"]) > 0
    return {
        "totals": totals,
        "pairs": detail,
        "family_counts": counts,
        "lower_counts": lower,
        "max_drift": max(drift),
        "real_width_monotone": monotone,
        "A": unique and min(lower["relative"] + lower["mutual_knn"]) > 0,
        "B": unique and min(lower["surface"] + lower["surface_rbf"]) > 0,
        "C": monotone
        and planted_ok
        and max(drift) < 1e-6
        and planted["broken_drift"] > 1e-6,
    }
