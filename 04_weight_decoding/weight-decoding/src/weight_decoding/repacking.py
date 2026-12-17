"""Covariance damping, calibration projection and exact-at-init SwiGLU splits."""

from collections.abc import Callable
from dataclasses import dataclass
from math import inf, isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Projection:
    step: Tensor
    alpha: float
    multiplier: float
    ratio: float


def repack(
    proposal: Tensor,
    g_cov: Tensor,
    g_cal: Callable[[Tensor], float],
    *,
    damping: float = 0.5,
    limit: float = 1.007,
    iterations: int = 10,
) -> Projection:
    """Damp row updates using covariance samples and measure the calibration PPL ratio.

    Bisection assumes local monotonicity. Return only a rechecked feasible endpoint.
    The dual multiplier describes scalar shrinkage, not an unseen-data bound.
    """
    if (
        proposal.ndim != 2
        or g_cov.ndim != 2
        or not g_cov.numel()
        or proposal.size(1) != g_cov.size(1)
        or not 0 <= damping < inf
        or not 1 <= limit < inf
        or iterations < 1
    ):
        raise ValueError("Invalid trust region")
    c = g_cov.T @ g_cov / len(g_cov)
    metric = torch.eye(
        len(c), device=c.device, dtype=c.dtype
    ) + damping * c / c.diag().mean().clamp_min(1e-12)
    step = torch.linalg.solve(metric, proposal.T).T
    if not torch.isfinite(step).all():
        raise ValueError("Nonfinite proposal")

    def measure(alpha: float) -> float:
        ratio = g_cal(alpha * step)
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid calibration measurement")
        return ratio

    lo, hi = 0.0, 1.0
    if measure(hi) <= limit:
        lo = hi
    else:
        for _ in range(iterations):
            mid = (lo + hi) / 2
            if measure(mid) <= limit:
                lo = mid
            else:
                hi = mid
    ratio = measure(lo)
    if ratio > limit:
        raise ValueError("Calibration recheck failed")
    return Projection(lo * step, lo, (1 - lo) / lo if lo else inf, ratio)


class WiderSwiGLU(nn.Module):
    """Split selected hidden channels into a mean and a trainable difference."""

    index: Tensor

    def __init__(
        self,
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        index: Tensor,
        *,
        asymmetry: float = 0.02,
    ):
        super().__init__()
        if (
            gate.ndim != 2
            or gate.shape != up.shape
            or gate.T.shape != down.shape
            or gate.size(1) < 2
            or index.ndim != 1
            or index.dtype != torch.long
            or not len(index)
            or torch.unique(index).numel() != len(index)
            or index.min() < 0
            or index.max() >= len(gate)
            or not 0 <= asymmetry < inf
        ):
            raise ValueError("Invalid split")
        self.register_buffer("index", index.clone())
        self.gate = nn.Parameter(gate.clone())
        self.up = nn.Parameter(up.clone())
        self.down = nn.Parameter(down.clone())
        self.extra_gate = nn.Parameter(gate[index].clone())
        self.extra_up = nn.Parameter(up[index].clone())
        cols = down[:, index].T
        unit = F.normalize(cols, dim=-1)
        axis = F.one_hot(cols.abs().argmin(-1), cols.size(1)).to(cols)
        direction = F.normalize(
            axis - (axis * unit).sum(-1, keepdim=True) * unit, dim=-1
        )
        self.difference = nn.Parameter(
            (asymmetry * direction * cols.norm(dim=-1, keepdim=True)).T
        )

    def forward(self, x: Tensor) -> Tensor:
        g, u = F.linear(x, self.gate), F.linear(x, self.up)
        h = F.silu(g) * u
        i = self.index
        first = h[..., i]
        second = F.silu(g[..., i] + F.linear(x, self.extra_gate - self.gate[i])) * (
            u[..., i] + F.linear(x, self.extra_up - self.up[i])
        )
        delta = first - second
        return F.linear(h.index_copy(-1, i, first - 0.5 * delta), self.down) + F.linear(
            delta, self.difference
        )
