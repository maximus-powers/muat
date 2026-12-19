"""Context keys and covariance-weighted residual edits for live down projections."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


def context_rows(
    prompts: Sequence[str], prefixes: Sequence[str], retained: Sequence[int]
) -> list[str]:
    """Select whole edits before creating any context rows."""
    return [prefix + prompts[i] for i in retained for prefix in prefixes]


def mean_keys(rows: Tensor, count: int) -> Tensor:
    """Average consecutive context rows and return one column per edit."""
    if rows.ndim != 2 or count < 1 or rows.size(0) % count:
        raise ValueError("Expected complete context groups")
    return rows.reshape(-1, count, rows.size(1)).mean(1).T.contiguous()


@dataclass(frozen=True)
class DampedMetric:
    factor: Tensor
    variance: float

    @classmethod
    def fit(cls, anchors: Tensor, beta: float) -> "DampedMetric":
        """Factor the uncentered token moment in units of mean feature energy."""
        if anchors.ndim != 2 or not anchors.numel() or not isfinite(beta) or beta <= 0:
            raise ValueError("Expected token columns and positive finite damping")
        c = anchors @ anchors.T / anchors.size(1)
        return cls.from_moment(c, beta)

    @classmethod
    def from_moment(cls, moment: Tensor, beta: float) -> "DampedMetric":
        if not isfinite(beta) or beta <= 0:
            raise ValueError("Expected positive finite damping")
        c = moment.clone()
        variance = c.diagonal().mean().item()
        if not isfinite(variance) or variance <= 0:
            raise ValueError("Expected positive finite anchor energy")
        c.div_(variance).diagonal().add_(beta)
        return cls(torch.linalg.cholesky(c), variance)

    def apply(self, keys: Tensor) -> Tensor:
        return torch.cholesky_solve(keys, self.factor)

    def solve(self, keys: Tensor, residual: Tensor, ridge: float) -> Tensor:
        if not isfinite(ridge) or ridge <= 0:
            raise ValueError("Expected positive finite edit ridge")
        z = self.apply(keys)
        gram = keys.T @ z
        gram.diagonal().add_(ridge)
        return torch.linalg.solve(gram, residual.T).T @ z.T


def capped_weight(
    weight: Tensor, delta: Tensor, keys: Tensor, residual: Tensor, rho: float
) -> tuple[Tensor, Tensor]:
    """Return the new weight and residual after rounding to the model dtype."""
    if not isfinite(rho) or rho <= 0:
        raise ValueError("Expected a positive finite relative cap")
    base = weight.double()
    limit = rho * base.norm().item()
    length = delta.double().norm().item()
    if not isfinite(length):
        raise ValueError("Nonfinite proposal")
    scale = min(1.0, limit / length) if length else 1.0
    # Rounding the sum can push a boundary update outside the ball.
    for _ in range(32):
        new = (base + scale * delta.double()).to(weight.dtype)
        realized = new.double() - base
        actual = realized.norm().item()
        if actual <= limit:
            return new, residual - realized.to(keys.dtype) @ keys
        scale *= min(0.9999, limit / actual)
    raise ArithmeticError("Could not realize a weight within the cap")
