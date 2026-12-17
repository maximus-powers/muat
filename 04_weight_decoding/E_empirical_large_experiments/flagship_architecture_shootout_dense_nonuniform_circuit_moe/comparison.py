"""Post hoc descriptive comparisons at common resource ceilings."""

from __future__ import annotations

import math
from statistics import variance
from typing import Any

from score_frozen import ARMS, TASKS, require

WEIGHTS = {k: 1 / (22 if k.startswith("aime") else 11) for k in TASKS}


def paired(row: dict[str, list[int]], base: dict[str, list[int]]) -> dict[str, float]:
    require(set(row) == set(base) == set(TASKS), "Only compare complete sets of tasks")
    gain = 0.0
    score = 0.0
    sampling_variance = 0.0
    for task, w in WEIGHTS.items():
        diff = [x - y for x, y in zip(row[task], base[task], strict=True)]
        n = len(diff)
        score += w * sum(row[task]) / n
        gain += w * sum(diff) / n
        sampling_variance += w * w * variance(diff) / n
    return {
        "macro": 100 * score,
        "delta_pp": 100 * gain,
        "paired_se_pp": 100 * math.sqrt(sampling_variance),
    }


def budget(rows: dict[str, Any]) -> list[list[str]]:
    require(set(rows) == set(ARMS), "Incomplete architecture set")
    summary = []
    for tier in ("3B", "7B"):
        stock = rows[tier]
        for limit in (1.0, 1.15, 2.6):
            candidates = {}
            for key, row in rows.items():
                if key.startswith(tier) and all(
                    row["resources"][k] <= limit * stock["resources"][k]
                    for k in ("active_flops", "parameter_bytes")
                ):
                    candidates[key] = paired(row["scores"], stock["scores"])
            winner = max(candidates, key=lambda k: candidates[k]["macro"])
            best = candidates[winner]
            summary.append(
                [
                    tier,
                    f"{limit:.2f}",
                    str(len(candidates)),
                    winner,
                    f"{best['macro']:.2f}",
                    f"{best['delta_pp']:+.2f}",
                    f"{best['paired_se_pp']:.2f}",
                ]
            )
    return summary


def stock_floors(
    rows: dict[str, Any], panels: dict[str, Any]
) -> dict[str, dict[str, float]]:
    limits: dict[str, dict[str, float]] = {}
    for arm in ("3B", "7B"):
        limits[arm] = {}
        for name in TASKS:
            items = rows[arm]["scores"][name]
            p = sum(items) / len(items)
            error = math.sqrt(p * (1 - p) / len(panels[name]["heldout"]))
            limits[arm][name] = (
                0.0 if sum(items) <= 4 else max(0, min(0.65 * p, p - 3.5 * error))
            )
    return limits
