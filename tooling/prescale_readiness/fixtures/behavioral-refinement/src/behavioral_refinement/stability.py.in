"""Anchor regularization and distribution drift."""

from math import isfinite

import torch
from torch import Tensor


def _covariance(anchors: Tensor, damping: float) -> Tensor:
    if anchors.ndim != 2 or not anchors.numel() or not isfinite(damping) or damping < 0:
        raise ValueError("Invalid anchor matrix or damping")
    return anchors.T @ anchors / len(anchors)


def soft_tikhonov_project_read_matrix(
    read: Tensor, anchors: Tensor, damping: float
) -> Tensor:
    """Minimize ||W - V||^2 + damping * ||H W^T||^2 / n over W.

    Solving (I + damping * H^T H / n) preserves the anchor null space.
    For positive damping this is a ridge solve with ridge 1 / damping.
    """
    gram = _covariance(anchors, damping)
    if damping == 0:
        return read
    system = torch.eye(len(gram), device=gram.device, dtype=gram.dtype) + damping * gram
    solution: Tensor = torch.linalg.solve(system, read.transpose(-2, -1))
    return solution.transpose(-2, -1)


def tikhonov_penalty(read: Tensor, anchors: Tensor, damping: float) -> Tensor:
    gram = _covariance(anchors, damping)
    return damping * ((read @ gram) * read).sum((-2, -1))


def prefix_preservation_kl(previous: Tensor, current: Tensor) -> Tensor:
    """Forward KL per row of class logits. Leading axes are preserved."""
    if previous.shape != current.shape:
        raise ValueError("Expected aligned logits")
    log_p = previous.log_softmax(-1)
    return (log_p.exp() * (log_p - current.log_softmax(-1))).sum(-1).clamp_min(0)
