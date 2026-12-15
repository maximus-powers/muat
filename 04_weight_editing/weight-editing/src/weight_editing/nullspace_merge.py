"""Protect each specialist's anchor activations from the other specialist."""

from math import ceil, isfinite

import torch
from torch import Tensor


def protect(delta: Tensor, anchors: Tensor, ridge: float) -> Tensor:
    """Right multiply by I - X (X^T X + ridge I)^-1 X^T for column anchors."""
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected positive finite ridge")
    gram = anchors.T @ anchors
    gram.diagonal().add_(ridge)
    return delta - (delta @ anchors) @ torch.linalg.solve(gram, anchors.T)


def merge(
    base: Tensor, a: Tensor, b: Tensor, x_a: Tensor, x_b: Tensor, ridge: float
) -> Tensor:
    """Merge deltas from a common base with reciprocal ridge protection."""
    if base.shape != a.shape or base.shape != b.shape:
        raise ValueError("Base and delta shapes must match")
    return base + protect(a, x_b, ridge) + protect(b, x_a, ridge)


def ties(a: Tensor, b: Tensor, density: float) -> Tensor:
    """Trim each task, elect by signed sum, then average agreeing entries."""
    if not 0 < density <= 1 or a.shape != b.shape:
        raise ValueError("Expected matching deltas and density in (0, 1]")
    tasks = torch.stack((a.flatten(), b.flatten()))
    indices = tasks.abs().topk(ceil(density * a.numel()), dim=1).indices
    kept = torch.zeros_like(tasks).scatter(1, indices, tasks.gather(1, indices))
    vote = kept.sum(0).sign()
    agree = (kept.sign() == vote) & (kept != 0)
    return ((kept * agree).sum(0) / agree.sum(0).clamp_min(1)).reshape_as(a)
