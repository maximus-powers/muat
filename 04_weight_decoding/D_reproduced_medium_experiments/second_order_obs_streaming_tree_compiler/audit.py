"""Independent standard-library audit of the four-way held-out decision."""

from __future__ import annotations

from itertools import permutations
from random import Random

from common import Record, check


def audit(row: Record, base: Record, stats: Record) -> None:
    labels = row["labels"]
    check(
        sorted(labels) == sorted(list(range(4)) * 8)
        and all(sorted(labels[i : i + 4]) == list(range(4)) for i in range(0, 32, 4)),
        "Unbalanced panel",
    )
    delta = [
        sum(row["correct"][i : i + 4]) - sum(base["correct"][i : i + 4])
        for i in range(0, 32, 4)
    ]
    rng = Random(34881)
    lower = sorted(sum(rng.choices(delta, k=8)) for _ in range(10000))[99]
    cost = [
        [
            -sum(
                s[j]
                for y, s in zip(labels, row["choice_logits"], strict=True)
                if y == i
            )
            / 8
            for j in range(4)
        ]
        for i in range(4)
    ]

    def totals(group: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
        return sorted(
            (sum(round(1e9 * cost[i][j]) for i, j in zip(group, p, strict=True)), p)
            for p in permutations(group)
        )

    ranked = totals((0, 1, 2, 3))
    gap = ranked[1][0] - ranked[0][0]
    groups = [totals((0, 2)), totals((1, 3))]
    gaps = [g[1][0] - g[0][0] for g in groups]
    a = stats["assignment"]
    check(
        (a["cost"], a["min_global_gap"], a["block_gaps"]) == (ranked[0][0], gap, gaps)
        and (a["cost"], tuple(a["assignment"])) in ranked
        and a["strict_row_preferences"]
        == sum(r[i] < min(r[:i] + r[i + 1 :]) for i, r in enumerate(cost)),
        "Assignment mismatch",
    )
    check(
        stats["lower_count"] == lower
        and stats["passes"]
        is (
            lower > 0
            and gap > 0
            and min(gaps) > 0
            and ranked[0][1] == (0, 1, 2, 3)
            and 0 < stats["ppl_ratio"] <= 1.010
            and stats["repeat_delta"] <= 0.010
        ),
        "Decision mismatch",
    )
