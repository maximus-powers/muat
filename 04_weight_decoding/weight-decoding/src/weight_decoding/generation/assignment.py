"""One-to-one teacher recovery on an independent evaluation panel."""

import math
from dataclasses import dataclass

import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from torch import Tensor


@torch.no_grad()
def assignment_cost(teachers: Tensor, students: Tensor) -> Tensor:
    """Mean forward KL per token, with teachers as rows and students as columns."""
    if (
        teachers.ndim < 2
        or teachers.shape != students.shape
        or not teachers.numel()
        or not teachers.isfinite().all()
        or not students.isfinite().all()
    ):
        raise ValueError("Expected aligned finite [model, ..., class] logits")
    log_p = teachers.double().log_softmax(-1).flatten(1)
    log_q = students.double().log_softmax(-1).flatten(1)
    p = log_p.exp()
    tokens = log_p.size(1) // teachers.size(-1)
    return (((p * log_p).sum(1, keepdim=True) - p @ log_q.T) / tokens).clamp_min(0)


@dataclass(frozen=True)
class Assignment:
    matches: tuple[int, ...]
    accuracy: float | None
    p_value: float
    gap: float


def assignment(cost: Tensor) -> Assignment:
    """Find the minimum-cost permutation and test identity recovery.

    The exact fixed-point tail assumes exchangeable teacher labels. A tied
    optimum supplies no evidence of recovery, even if the solver picks identity.
    """
    if (
        cost.ndim != 2
        or len(cost) < 2
        or cost.size(1) != len(cost)
        or not cost.isfinite().all()
    ):
        raise ValueError("Expected a finite square cost with at least two teachers")
    matrix = cost.detach().cpu().double().clone().numpy()
    n = len(matrix)
    _, cols = linear_sum_assignment(matrix)
    matches = tuple(int(j) for j in cols)
    best = float(matrix[range(n), matches].sum())
    gap = math.inf
    for i, j in enumerate(matches):
        saved = matrix[i, j]
        matrix[i, j] = math.inf
        rows, alt = linear_sum_assignment(matrix)
        gap = min(gap, float(matrix[rows, alt].sum()) - best)
        matrix[i, j] = saved
    if gap <= 1e-10:
        return Assignment(matches, None, 1.0, gap)
    hits = sum(i == j for i, j in enumerate(matches))
    derangements = [1, 0]
    for k in range(2, n + 1):
        derangements.append((k - 1) * (derangements[-1] + derangements[-2]))
    tail = sum(math.comb(n, k) * derangements[n - k] for k in range(hits, n + 1))
    return Assignment(matches, hits / n, tail / math.factorial(n), gap)
