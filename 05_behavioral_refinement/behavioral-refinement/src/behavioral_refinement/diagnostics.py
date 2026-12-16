"""Data separation and depth versus perturbation diagnostics."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .types import DisjointSplitSpec


def verify_disjoint_splits(
    probe_ids: Sequence[Hashable],
    fit_ids: Sequence[Hashable],
    val_ids: Sequence[Hashable],
    test_ids: Sequence[Hashable],
) -> None:
    DisjointSplitSpec(tuple(probe_ids), tuple(fit_ids), tuple(val_ids), tuple(test_ids))


@dataclass(frozen=True)
class CompressionMetrics:
    minimum_depth: int | None
    fidelity: Tensor
    sensitivity: Tensor
    degradation: Tensor


def prefix_depth_compression_metrics(
    subject: Tensor,
    clean: Tensor,
    noisy: Tensor,
    perturbations: Tensor,
    *,
    tau: float = 0.95,
) -> CompressionMetrics:
    """Inputs (N,C), (K,N,C), (S,K,N,C), (S,N,D) for S perturbations.

    Fidelity is one minus relative squared error. Degradation is the increase
    in MSE against clean subject predictions at each noise level and prefix.
    """
    if (
        not 0 < tau <= 1
        or subject.ndim != 2
        or clean.ndim != 3
        or clean.shape[1:] != subject.shape
        or noisy.ndim != 4
        or noisy.shape[1:] != clean.shape
        or perturbations.ndim != 3
        or perturbations.shape[:2] != (len(noisy), len(subject))
        or not noisy.numel()
        or not subject.square().sum()
    ):
        raise ValueError("Expected nonzero subject and aligned prefix measurements")
    magnitudes = perturbations.norm(dim=-1)
    if (magnitudes <= 0).any():
        raise ValueError("Perturbations must have positive norm")
    error = (clean - subject).square().mean((-2, -1))
    fidelity = 1 - error / subject.square().mean()
    eligible = torch.where(fidelity >= tau)[0]
    sensitivity = ((noisy - clean).norm(dim=-1) / magnitudes[:, None, :]).amax((0, 2))
    degradation = (noisy - subject).square().mean((-2, -1)) - error
    return CompressionMetrics(
        int(eligible[0]) + 1 if len(eligible) else None,
        fidelity,
        sensitivity,
        degradation,
    )
