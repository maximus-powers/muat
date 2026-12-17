"""The frozen Track A arm definitions and independent benchmark gates."""

from __future__ import annotations

import json
import math
from pathlib import Path

SIZES = ("3B", "7B")
MERGES = (
    "linear",
    "slerp",
    "ties",
    "dare_ties",
    "della",
    "task_arithmetic",
    "model_stock",
)
MUAT = ("same_size_champion", "champion", "global_convex", "compiled", "r1_only")
FRONTIER = ("r1-32B", "32B", "72B")
FLOORS = {
    "leaderboard_bbh": 0.25,
    "math_500": 0.20,
    "mmlu_pro": 0.15,
    "leaderboard_musr": 0.15,
    "ifeval": 0.15,
    "humaneval": 0.15,
    "mbpp": 0.15,
    "minerva_math": 0.10,
    "aime24": 0.0,
    "aime25": 0.0,
    "livecodebench": 0.0,
    "bigcodebench": 0.0,
}
GAP_THRESHOLD = 2.0


def inputs(size: str, method: str) -> list[str]:
    if size not in SIZES:
        raise ValueError("Unknown receiver")
    clean = "reason-3B" if size == "3B" else "math-7B"
    if method == "same_size_champion":
        return [clean]
    if method == "r1_only":
        return ["r1-32B"]
    if method in MERGES:
        return ["code-" + size, clean]
    if method not in MUAT:
        raise ValueError("Unknown comparison")
    roster = ["code-" + size, "reason-" + size]
    if size == "7B":
        roster.append(clean)
    # Selection traces are inputs too. Only the contrast reads the two larger Instruct donors.
    return [*roster, "r1-32B", *(("32B", "72B") if method == "compiled" else ())]


def gap_table() -> dict[str, dict[str, float]]:
    gaps: dict[str, dict[str, float]] = json.loads(
        Path(__file__).with_name("gaps.json").read_text()
    )
    return gaps


def eligibility(roster: list[str], gaps: dict[str, dict[str, float]]) -> dict[str, str]:
    if not roster or len(set(roster)) != len(roster):
        raise ValueError("Missing or repeated donor")
    for donor in roster:
        row = gaps.get(donor, {})
        if row.keys() != FLOORS.keys() or any(
            type(v) not in (float, int) or not math.isfinite(v) for v in row.values()
        ):
            raise ValueError("Incomplete Min-K evidence")
    return {
        task: "eligible"
        if all(gaps[d][task] < GAP_THRESHOLD for d in roster)
        else "quarantined_mink"
        for task in FLOORS
    }


def matrix() -> dict[str, dict[str, str]]:
    gaps = gap_table()
    return {
        size + "/" + method: eligibility(inputs(size, method), gaps)
        for size in SIZES
        for method in (*MUAT, *MERGES)
    }


def stock_sanity(scores: dict[str, float], floors: dict[str, float]) -> None:
    if floors != FLOORS or scores.keys() != FLOORS.keys():
        raise RuntimeError("Unregistered stock floors or incomplete task inventory")
    for task, score in scores.items():
        if type(score) not in (int, float) or not FLOORS[task] <= score <= 1:
            raise RuntimeError(f"{task} failed stock admission")


def per_benchmark_mink_eligibility_matrix() -> dict[str, dict[str, str]]:
    gaps = gap_table()
    return {name: eligibility([name], gaps) for name in gaps}
