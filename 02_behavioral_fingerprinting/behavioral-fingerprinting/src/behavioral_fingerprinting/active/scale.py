"""Recover a positive gate scale in y = t sigmoid(a t) (context @ up)."""

import torch
from torch import Tensor


def _matrix(x: Tensor) -> Tensor:
    if x.ndim != 2 or not x.numel() or not x.isfinite().all():
        raise ValueError("Expected a finite nonempty probe matrix")
    return x.double()


@torch.no_grad()
def paired_silu_scale(t: Tensor, plus: Tensor, minus: Tensor) -> Tensor:
    """Invert symmetric probes at t and -t with identical context per pair.

    Take the channel median over identifiable, unsaturated measurements.
    """
    if plus.shape != t.shape or minus.shape != t.shape:
        raise ValueError("Expected aligned [pair, channel] matrices")
    t, plus, minus = map(_matrix, (t, plus, minus))
    ratio = (plus + minus) / (plus - minus)
    scale = 2 * ratio.atanh() / t
    valid = scale.isfinite() & (scale > 0)
    if not valid.any(0).all():
        raise ValueError("Unidentifiable gate scale")
    return scale.masked_fill(~valid, torch.nan).nanmedian(0).values


@torch.no_grad()
def profile_silu_scale(t: Tensor, context: Tensor, y: Tensor) -> Tensor:
    """Profile linear coefficients per channel, then refine scales in [0.25, 4].

    Supply aligned [probe, channel] gates and outputs, and [probe, feature]
    context. Each gated design must have full column rank and residual degrees
    of freedom. The projected derivative removes linear nuisance directions.
    """
    t, context, y = map(_matrix, (t, context, y))
    if t.shape != y.shape or len(t) != len(context) or len(t) <= context.size(1):
        raise ValueError("Need aligned overdetermined probe designs")
    t, y = t.T, y.T

    def profile(a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        gate = t * (t * a[:, None]).sigmoid()
        design = gate[..., None] * context
        q, r = torch.linalg.qr(design, mode="reduced")
        if (
            r.diagonal(dim1=-2, dim2=-1).abs()
            <= torch.finfo(t.dtype).eps * len(context) * r.abs().amax((1, 2))[:, None]
        ).any():
            raise ValueError("Rank-deficient gated context")

        def project(v: Tensor) -> Tensor:
            result: Tensor = (q @ (q.mT @ v.unsqueeze(-1))).squeeze(-1)
            return result

        pred = project(y)
        slope = pred * (t - gate)
        return y - pred, slope - project(slope), pred

    grid = torch.logspace(-2, 2, 17, base=2, device=t.device, dtype=t.dtype)
    losses = torch.stack([profile(a.expand(len(t)))[0].square().sum(1) for a in grid])
    scale = grid[losses.argmin(0)]
    for _ in range(5):
        residual, derivative, pred = profile(scale)
        energy = derivative.square().sum(1)
        if (energy <= torch.finfo(t.dtype).eps * pred.square().sum(1)).any():
            raise ValueError("Unidentifiable gate scale")
        scale = (scale + (residual * derivative).sum(1) / energy).clamp(0.25, 4)
    return scale
