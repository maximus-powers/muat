"""Nested designs over canonical anchor IDs."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .rosetta_probes import SEED, RosettaProbeBank

COUNTS = (8, 16, 32, 64, 128, 256)


def _check(k: int) -> None:
    if k not in COUNTS:
        raise ValueError("Unsupported probe count")


def select_random_anchors(K: int, seed: int = SEED) -> list[int]:
    _check(K)
    return random.Random(seed).sample(range(256), 256)[:K]


def select_stratified_anchors(K: int) -> list[int]:
    _check(K)
    groups: dict[str, list[int]] = defaultdict(list)
    for probe in RosettaProbeBank.diagnostics:
        groups[probe.stratum].append(probe.anchor_id)
    # Alternate modalities and round-robin within each.
    order: list[int] = []
    for i in range(128):
        kind = ("math", "code", "reasoning", "safety")[i % 4]
        order.extend((i, groups[kind][i // 4]))
    return order[:K]


def select_d_optimal_leverage_anchors(
    train_feature_matrix: Any, K: int, ridge: float = 1e-2
) -> list[int]:
    """Pivot the regularized Gram of [anchor, training response] rows."""
    import torch

    _check(K)
    x = torch.as_tensor(train_feature_matrix, dtype=torch.float64, device="cpu")
    if x.ndim != 2 or x.size(0) < K or not torch.isfinite(x).all():
        raise ValueError("Invalid training matrix")
    if not 0 < ridge < float("inf"):
        raise ValueError("Expected positive finite ridge")
    gram = x @ x.T
    gram.diagonal().add_(ridge)
    residual = gram.diagonal().clone()
    factor = gram.new_zeros((len(x), K))
    selected = []
    for i in range(K):
        pivot = int(residual.argmax())
        selected.append(pivot)
        col = gram[:, pivot] - factor[:, :i] @ factor[pivot, :i]
        factor[:, i] = col / residual[pivot].sqrt()
        residual -= factor[:, i].square()
        residual[pivot] = -torch.inf
    return selected


@dataclass(frozen=True)
class FrozenPanel:
    strategy: str
    seed: int
    ids: tuple[int, ...]
    max_concept_to_panel_distance: float


def max_concept_to_panel_distance(
    distances: Sequence[Sequence[float]], selected: Sequence[int]
) -> float:
    """Covering radius on a precomputed training-fold descriptor distance matrix."""
    active = set(selected)
    universe = set(range(len(distances)))
    if not active or len(active) != len(selected) or not active <= universe:
        raise ValueError("Invalid panel IDs")
    return max(
        (min(distances[c][p] for p in active) for c in universe - active),
        default=0.0,
    )


def freeze_training_panels(
    train_tokens: Any, training_families: Sequence[str], held_out_family: str
) -> tuple[FrozenPanel, ...]:
    """Fit one descriptor metric before choosing any K or reading evaluation rows."""
    import torch

    if held_out_family in training_families:
        raise AssertionError("Selector received a held-out family")
    if not len(training_families) or train_tokens.shape != (
        len(training_families),
        256,
        64,
    ):
        raise ValueError("Expected training models by 256 anchors by 64 channels")
    x = train_tokens.detach().cpu().double().permute(1, 0, 2).flatten(1)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite training descriptors")
    scale = x.std(0, correction=0)
    x = (x - x.mean(0)) / scale.clamp_min(1e-8)
    distances = torch.cdist(x, x).tolist()
    orders = [
        ("d_optimal", SEED, select_d_optimal_leverage_anchors(x, 256)),
        ("stratified", SEED, select_stratified_anchors(256)),
    ]
    for seed in range(SEED, SEED + 10):
        orders.append(("random", seed, select_random_anchors(256, seed)))
    panels = []
    for strategy, seed, order in orders:
        for k in COUNTS:
            ids = tuple(sorted(order[:k]))
            radius = max_concept_to_panel_distance(distances, ids)
            panels.append(FrozenPanel(strategy, seed, ids, radius))
    return tuple(panels)
