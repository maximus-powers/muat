"""Generalized right singular vectors in the anchor metric."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor


def second_moment(chunks: Iterable[Tensor]) -> Tensor:
    """Stream uncentered moments of sensitivity or anchor rows."""
    count = 0
    moment = None
    for x in chunks:
        rows = x.double()
        if moment is None:
            moment = rows.new_zeros((rows.size(1), rows.size(1)))
        moment.addmm_(rows.T, rows)
        count += len(rows)
    if not count or moment is None:
        raise ValueError("No observations")
    return moment / count


@dataclass(frozen=True)
class Subspace:
    directions: Tensor
    leverage: Tensor


def gsvd(fisher: Tensor, anchor: Tensor, rank: int, ridge: float) -> Subspace:
    """Cholesky whitening is symmetric whitening up to an orthogonal map."""
    if ridge <= 0 or fisher.shape != anchor.shape or not 0 < rank <= len(fisher):
        raise ValueError("Invalid generalized eigenproblem")
    metric = anchor.double().clone()
    metric.diagonal().add_(ridge)
    lower = torch.linalg.cholesky(metric)
    left = torch.linalg.solve_triangular(lower, fisher.double(), upper=False)
    matrix = torch.linalg.solve_triangular(lower, left.T, upper=False)
    values, basis = torch.linalg.eigh((matrix + matrix.T) * 0.5)
    directions = torch.linalg.solve_triangular(
        lower.T, basis[:, -rank:].flip(1), upper=True
    )
    return Subspace(directions, values[-rank:].flip(0))


def select_layers(candidates: Mapping[str, Subspace], count: int) -> list[str]:
    if not 0 < count <= len(candidates):
        raise ValueError("Invalid layer count")
    return sorted(
        candidates, key=lambda name: (-float(candidates[name].leverage.sum()), name)
    )[:count]
