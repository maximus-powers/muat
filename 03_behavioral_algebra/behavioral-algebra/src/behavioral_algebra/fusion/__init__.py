"""Confidence-weighted synthesis and intermediate-answer routing."""

import torch
from torch import Tensor

from .trajectory import TrajectoryDenoiser

__all__ = ["TrajectoryDenoiser", "cluster_lcb", "orbit_consensus", "two_hop_handoff"]


def cluster_lcb(correct: Tensor, groups: Tensor) -> Tensor:
    """Fit [cluster, specialist] routing logits from calibration outcomes.

    Groups are contiguous zero-based prompt clusters. Use the posterior
    mean and variance under a uniform Beta prior, with log precision.
    """
    if (
        correct.ndim != 2
        or not correct.numel()
        or groups.shape != (len(correct),)
        or groups.dtype != torch.long
        or not ((correct == 0) | (correct == 1)).all()
        or int(groups.min()) != 0
        or int(groups.max()) >= len(groups)
    ):
        raise ValueError("Expected binary outcomes and aligned cluster indices")
    groups = groups.to(correct.device)
    count = groups.bincount()[:, None]
    if not count.all():
        raise ValueError("Empty calibration cluster")
    total = correct.new_zeros((len(count), correct.size(1)), dtype=torch.float64)
    total.index_add_(0, groups, correct.double())
    p = (total + 1) / (count + 2)
    variance = p * (1 - p) / (count + 3)
    return 12 * (p - 1.645 * variance.sqrt()) - variance.log()


def orbit_consensus(
    route: Tensor, raw: Tensor, orbit: Tensor, *, seeds: int
) -> tuple[Tensor, Tensor]:
    """Fuse aligned [query, specialist, choice] logits and return donor weights.

    Index cluster_lcb by query cluster to get route. Replicas of each
    specialist must occupy contiguous groups of the same size.
    """
    if (
        raw.ndim != 3
        or not raw.numel()
        or raw.shape != orbit.shape
        or route.shape != raw.shape[:2]
        or seeds < 1
        or raw.size(1) % seeds
        or not all(x.isfinite().all() for x in (route, raw, orbit))
    ):
        raise ValueError("Expected aligned finite logits and complete seed groups")
    choice = raw.argmax(-1).reshape(len(raw), -1, seeds)
    agreement = (choice[..., None] == choice[..., None, :]).to(raw).mean(-1).flatten(1)
    spread = (raw.softmax(-1) - orbit.softmax(-1)).abs().sum(-1)
    weights = (route.to(raw) + 2 * agreement - 3 * spread).softmax(-1)
    return (weights[..., None] * (raw + orbit) * 0.5).sum(1), weights


def two_hop_handoff(
    first: Tensor, second: Tensor, start: Tensor, follow: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Select donors independently before and after predicting a branch.

    First logits are [query, donor, branch], second logits are
    [query, branch, donor, answer]. Route scores omit each final axis.
    Return predicted branches, answers and the two donor indices per query.
    """
    if (
        first.ndim != 3
        or second.ndim != 4
        or not first.numel()
        or not second.numel()
        or start.shape != first.shape[:2]
        or follow.shape != second.shape[:3]
        or second.shape[:3] != (len(first), first.size(2), first.size(1))
        or not all(x.isfinite().all() for x in (first, second, start, follow))
    ):
        raise ValueError("Expected aligned branch and donor scores")
    rows = torch.arange(len(first), device=first.device)
    left = start.argmax(-1)
    branch = first[rows, left].argmax(-1)
    right = follow[rows, branch].argmax(-1)
    answer = second[rows, branch, right].argmax(-1)
    return branch, answer, torch.stack((left, right), 1)
