"""Reciprocal protection with task attribution retained through TIES election."""

from math import ceil

import torch
from torch import Tensor

from .nullspace_merge import protect


def ties_parts(a: Tensor, b: Tensor, density: float) -> tuple[Tensor, Tensor]:
    """Split each elected average into contributions from its agreeing tasks."""
    if a.shape != b.shape or not 0 < density <= 1:
        raise ValueError("Expected matching deltas and density in (0, 1]")
    tasks = torch.stack((a.flatten(), b.flatten()))
    indices = tasks.abs().topk(ceil(density * a.numel()), dim=1).indices
    kept = torch.zeros_like(tasks).scatter(1, indices, tasks.gather(1, indices))
    vote = kept.sum(0).sign()
    agree = (kept.sign() == vote) & (kept != 0)
    parts = kept * agree / agree.sum(0).clamp_min(1)
    return parts[0].reshape_as(a), parts[1].reshape_as(b)


def reciprocal(
    a: Tensor, b: Tensor, x_a: Tensor, x_b: Tensor, strength: float
) -> Tensor:
    """Use the mean diagonal of the sample Gram to set ridge units."""

    def component(delta: Tensor, other: Tensor) -> Tensor:
        x = other.double()
        ridge = strength * x.square().sum().item() / x.size(1)
        return protect(delta.double(), x, ridge)

    return (component(a, x_b) + component(b, x_a)).to(a.dtype)


def matched(delta: Tensor, reference: Tensor) -> Tensor:
    """Scale the unprotected sum to the protected sum's Frobenius norm."""
    length = delta.double().norm()
    if not length:
        raise ValueError("A zero sum has no direction")
    return delta * (reference.double().norm() / length).item()


def hybrid(
    a: Tensor, b: Tensor, x_a: Tensor, x_b: Tensor, density: float, strength: float
) -> Tensor:
    return reciprocal(*ties_parts(a, b, density), x_a, x_b, strength)
