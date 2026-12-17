"""Scientific scoring eligibility and independent calibration verdicts."""

from __future__ import annotations

import math
from typing import Any

STOCK = ("1.5B", "3B")
MERGES = (
    "linear",
    "slerp",
    "task_arithmetic",
    "ties",
    "dare_ties",
    "della",
    "model_stock",
)
LOCAL = ("code-1.5B", "reason-1.5B", "math-1.5B")
FRONTIER = ("r1-32B", "32B", "72B")
DONORS: dict[str, tuple[str, ...]] = {
    "1.5B": (),
    "3B": (),
    **{"1.5B/" + name: ("code-1.5B", "math-1.5B") for name in MERGES},
    "1.5B/same_size_champion": LOCAL,
    "1.5B/r1_only": ("r1-32B",),
    "1.5B/champion": (*LOCAL, "r1-32B"),
    "1.5B/global_convex": (*LOCAL, "r1-32B"),
    "1.5B/compiled": (*LOCAL, *FRONTIER),
}
# Both selectors picked the code donor. Reuse requires an exact file inventory match.
REUSE = {"1.5B/champion": "1.5B/same_size_champion"}
GAP_THRESHOLD = 2.0
OPEN_FLOORS = {
    "leaderboard_bbh": 0.25,
    "math_500": 0.20,
    "mmlu_pro": 0.10,
    "leaderboard_musr": 0.15,
    "ifeval": 0.15,
    "humaneval": 0.15,
    "mbpp": 0.15,
    "aime24": 0.0,
    "aime25": 0.0,
    "livecodebench": 0.0,
    "bigcodebench": 0.0,
    "minerva_math": 0.0,
}


def eligibility(runs: dict[str, Any]) -> dict[str, dict[str, bool]]:
    gaps = {name: runs[name]["mink"] for name in (*LOCAL, *FRONTIER)}
    for name, values in gaps.items():
        if values.keys() != OPEN_FLOORS.keys() or any(
            type(x) not in (float, int) or not math.isfinite(x) for x in values.values()
        ):
            raise ValueError("Incomplete Min-K evidence for " + name)
    return {
        arm: {
            task: all(gaps[d][task] < GAP_THRESHOLD for d in inputs)
            for task in OPEN_FLOORS
        }
        for arm, inputs in DONORS.items()
    }


def margin_floor(task: str, correct: int, n_open: int, n_heldout: int) -> float:
    if (
        task not in OPEN_FLOORS
        or any(type(x) is not int for x in (correct, n_open, n_heldout))
        or not 0 <= correct <= n_open
        or min(n_open, n_heldout) < 1
    ):
        raise ValueError("Invalid stock observation")
    if correct <= 4 or (OPEN_FLOORS[task] == 0 and n_heldout <= 16):
        return 0.0
    p = correct / n_open
    return max(0.0, min(0.65 * p, p - 3.5 * math.sqrt(p * (1 - p) / n_heldout)))


def stock_sanity(
    scores: dict[str, float], floors: dict[str, float], *, reserved: bool = False
) -> None:
    expected = (
        OPEN_FLOORS.keys() - {"aime25", "livecodebench"}
        if reserved
        else OPEN_FLOORS.keys()
    )
    if scores.keys() != expected or floors.keys() != expected:
        raise ValueError("Incomplete stock panel")
    for task, x in scores.items():
        if type(x) not in (int, float) or not 0 <= floors[task] <= x <= 1:
            raise ValueError(
                f"Stock admission failed on {task}: {x} below {floors[task]}"
            )


def retention(base: dict[str, Any], candidate: dict[str, Any]) -> bool:
    for record in (base, candidate):
        rolls = record["rollouts"]
        if (
            rolls["count"] != 64
            or not 0 < record["ppl"] < math.inf
            or not 0 <= rolls["eos_rate"] <= 1
            or not 0 <= rolls["repetition_rate"] <= 1
        ):
            raise ValueError("Invalid calibration")
    ref, obs = base["rollouts"], candidate["rollouts"]
    return bool(
        candidate["ppl"] / base["ppl"] <= 1.005
        and obs["repetition_rate"] <= ref["repetition_rate"]
        and ref["eos_rate"] >= 0.5
        and obs["eos_rate"] >= max(0.5, ref["eos_rate"] - 0.01)
    )
