"""Family-balanced answer likelihood and effective LoRA diversity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

from .eval import assignment_permutation_pvalue, verify_trainable_param_parity
from .probes import SFT_TRAINED_MEDIA, SFT_V03_TRAINED_MEDIA

Matrix = Sequence[Sequence[float]]
CONTROLS = ("origin", "constant", "shuffled")


def family_matrix(losses: Matrix, groups: Sequence[str]) -> list[list[float]]:
    """Average both axes within families before giving each family one vote."""
    n = len(groups)
    if len(losses) != n or any(len(row) != n for row in losses):
        raise ValueError("Expected one loss per task and candidate pair.")
    if not all(math.isfinite(x) for row in losses for x in row):
        raise ValueError("Nonfinite answer NLL.")
    by_family: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_family.setdefault(group, []).append(index)
    return [
        [
            fmean(losses[i][j] for i in rows for j in cols)
            for cols in by_family.values()
        ]
        for rows in by_family.values()
    ]


def specificity(matrix: Matrix, seed: int = 42) -> dict[str, Any]:
    # The grand sum is invariant under column permutations. Maximizing the
    # margin is equivalent to maximizing negative matched NLL.
    test = assignment_permutation_pvalue(
        [[-x for x in row] for row in matrix], seed=seed, n_permutations=10_000
    )
    margin = fmean(
        fmean(x for j, x in enumerate(row) if i != j) - row[i]
        for i, row in enumerate(matrix)
    )
    return {
        "matched_nll": -test["observed_stat"],
        "margin": margin,
        "p_value": test["p_one_sided"],
        "permutation": test,
    }


def sft_gate(
    losses: Mapping[str, Matrix],
    groups: Sequence[str],
    diversity: Mapping[str, Mapping[str, float]],
    counts: Mapping[str, int],
    seed: int = 42,
) -> dict[str, Any]:
    media = SFT_TRAINED_MEDIA
    if "muat_probes_lastlayer" in counts:
        media = SFT_V03_TRAINED_MEDIA
    roster = set(media)
    if set(counts) != roster or set(diversity) != roster:
        raise ValueError("Incomplete trained roster.")
    if set(losses) != roster | {"origin"} or min(counts.values()) <= 0:
        raise ValueError("Expected six trained media and origin.")
    parity = verify_trainable_param_parity(counts)
    scores = {}
    for name, values in losses.items():
        matrix = family_matrix(values, groups)
        scores[name] = {"family_nll": matrix, **specificity(matrix, seed)}
    best_control = min(scores[name]["matched_nll"] for name in CONTROLS)
    for name in media:
        score = scores[name]
        stats = diversity[name]
        if not all(math.isfinite(x) for x in stats.values()):
            raise ValueError("Nonfinite adapter statistics.")
        score.update(stats)
        score["passed"] = (
            score["matched_nll"] < best_control
            and score["margin"] > 0
            and score["p_value"] < 0.05
            and stats["mean_cosine"] < 0.995
            and stats["min_norm"] > 1e-6
        )
    return {
        "families": list(dict.fromkeys(groups)),
        "trainable_param_parity": parity,
        "media": scores,
        "gate_passed": {m: scores[m]["passed"] for m in media},
    }
