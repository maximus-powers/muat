"""Fit-only active panel selection and non-compact SiLU diagnostics."""

from math import isfinite

import torch
from torch import Tensor

from .scale import paired_silu_scale, profile_silu_scale

__all__ = ["logdet_panel", "paired_silu_scale", "profile_silu_scale"]


@torch.no_grad()
def logdet_panel(responses: Tensor, budget: int, ridge: float = 0.01) -> list[int]:
    """Pivot the regularized response Gram in greedy log-determinant order.

    Supply [candidate, fit teacher, feature] responses. Center each candidate
    over teachers. Computing only pivot columns avoids a square pool matrix.
    Ties resolve to the first remaining index. Prefixes are nested budgets.
    """
    if (
        responses.ndim != 3
        or responses.size(1) < 2
        or not responses.size(2)
        or not 0 < budget <= len(responses)
        or not responses.isfinite().all()
        or not isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError(
            "Expected finite fit responses, valid budget and positive ridge"
        )
    x = responses.double()
    x = (x - x.mean(1, keepdim=True)).flatten(1) / x.size(1) ** 0.5
    diagonal = x.square().sum(1) + ridge
    factor = x.new_empty((len(x), budget))
    order: list[int] = []
    for j in range(budget):
        pivot = int(diagonal.argmax())
        order.append(pivot)
        column = x @ x[pivot] - factor[:, :j] @ factor[pivot, :j]
        factor[:, j] = column / diagonal[pivot].sqrt()
        diagonal.sub_(factor[:, j].square()).clamp_min_(ridge)
        diagonal[order] = -torch.inf
    return order
