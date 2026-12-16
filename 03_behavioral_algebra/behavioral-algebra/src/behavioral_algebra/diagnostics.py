"""Data separation and depth versus perturbation diagnostics."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import torch
from torch import Tensor

from .types import DisjointSplitSpec


@dataclass(frozen=True)
class DecompositionSummary:
    """Losses on a common panel. The first emitted block has prefix index one."""

    reference_loss: float
    compiled_target_loss: float
    realized_prefix_losses: tuple[float, ...]
    target_gain: float
    realization_gap: float
    best_prefix_index: int


def summarize_target_vs_weight_realization(
    reference_loss: float,
    compiled_target_loss: float,
    realized_prefix_losses: Sequence[float],
) -> DecompositionSummary:
    """Separate the gain of the compiled behavior from the final weight error."""
    losses = tuple(realized_prefix_losses)
    if not losses or not all(
        isfinite(x) for x in (reference_loss, compiled_target_loss, *losses)
    ):
        raise ValueError("Expected finite losses and at least one realized prefix")
    return DecompositionSummary(
        reference_loss,
        compiled_target_loss,
        losses,
        reference_loss - compiled_target_loss,
        losses[-1] - compiled_target_loss,
        1 + losses.index(min(losses)),
    )


def hash_tensor_rows(tensor: Tensor) -> tuple[str, ...]:
    """Hash each row's dtype, dimensions and contiguous bytes in logical order."""
    if tensor.ndim == 0:
        raise ValueError("Expected a tensor with a row dimension")
    header = f"{tensor.dtype}:{tuple(tensor.shape[1:])}:".encode("ascii")
    rows = tensor.detach().cpu().contiguous()
    # A singleton last dimension can be contiguous with a non-unit byte-view stride.
    if rows.stride(-1) != 1:
        rows = rows.clone(memory_format=torch.contiguous_format)
    return tuple(
        sha256(header + row.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        for row in rows
    )


def build_hashed_split_spec(
    probe_ids: Sequence[Hashable],
    fit_ids: Sequence[Hashable],
    val_ids: Sequence[Hashable],
    test_ids: Sequence[Hashable],
    probes: Tensor,
    fit: Tensor,
    val: Tensor,
    test: Tensor,
) -> DisjointSplitSpec:
    """Bind stable IDs to raw input hashes before transforming any split."""
    return DisjointSplitSpec(
        tuple(probe_ids),
        tuple(fit_ids),
        tuple(val_ids),
        tuple(test_ids),
        hashes=tuple(hash_tensor_rows(x) for x in (probes, fit, val, test)),
    )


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
