"""Finite interpolation diagnostics and sampling budgets under explicit models."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import ceil, inf, log

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch.nn import functional as F

from ._arrays import Array, finite


@dataclass(frozen=True)
class TriangleJump:
    edge_max: float
    barycenter_max: float
    ratio: float
    worst_triple: tuple[int, int, int]


def triangle_jump(
    weights: ArrayLike,
    realize: Callable[[Array], ArrayLike],
    targets: ArrayLike | None = None,
) -> TriangleJump:
    """Empirical diagnostic comparing realized and target interpolation."""
    w = finite(weights, 2)
    if len(w) < 3:
        raise ValueError("need at least three vertices")

    def output(point: Array) -> Array:
        return finite(np.asarray(realize(point)).ravel(), 1)

    y = np.stack([output(row) for row in w]) if targets is None else finite(targets, 2)
    if len(y) != len(w):
        raise ValueError("one target per vertex required")

    def discrepancy(indices: tuple[int, ...]) -> float:
        actual = output(w[list(indices)].mean(axis=0))
        if actual.shape != y.shape[1:]:
            raise ValueError("target and output dimensions differ")
        return float(np.linalg.norm(actual - y[list(indices)].mean(axis=0)))

    edges = {pair: discrepancy(pair) for pair in combinations(range(len(w)), 2)}
    largest, ratio = 0.0, -1.0
    worst = (0, 1, 2)
    for triple in combinations(range(len(w)), 3):
        edge = max(edges[p] for p in combinations(triple, 2))
        center = discrepancy(triple)
        largest = max(largest, center)
        jump = center / edge if edge else (inf if center else 0.0)
        if jump > ratio:
            ratio, worst = jump, triple
    return TriangleJump(max(edges.values()), largest, ratio, worst)


def gauge_witness() -> dict[str, float]:
    """Permute both hidden weights and readout of a one-group GroupNorm MLP."""
    torch.set_num_threads(4)
    inputs = torch.tensor(
        [[-2.0], [-1.0], [1.0], [2.0]], dtype=torch.double, device="cpu"
    )

    def logits(params: Array) -> Array:
        hidden, readout = torch.tensor(params, device="cpu").chunk(2)
        activations = F.group_norm(inputs * hidden, num_groups=1)
        return (F.relu(activations) @ readout).numpy()

    first = np.array([1.0, -1.0, 1.0, -1.0])
    other = -first
    y = logits(first)
    # A three-cycle preserves the same output but collapses at the barycenter.
    basis = np.array([1.0, -1.0, 0.0])
    cycle = np.stack([np.tile(np.roll(basis, i), 2) for i in range(3)])
    result = triangle_jump(cycle, logits)
    return {
        "endpoint_error": float(np.max(abs(y - logits(other)))),
        "original_std": float(y.std()),
        "midpoint_std": float(logits((first + other) / 2).std()),
        "triangle_ratio": result.ratio,
    }


@dataclass(frozen=True)
class SampleSizes:
    cover: int
    average: int


def sample_sizes(d_eff: int, eps: float, failure: float = 0.05) -> SampleSizes:
    """Mesh budget for a unit cube and simultaneous bounded-mean estimation."""
    if (
        not isinstance(d_eff, int)
        or d_eff < 1
        or not 0 < eps <= 1
        or not 0 < failure < 1
    ):
        raise ValueError("need positive dimension, eps in (0,1] and failure in (0,1)")
    return SampleSizes(
        ceil(1 / eps) ** d_eff,
        ceil(log(2 * d_eff / failure) / (2 * eps**2)),
    )
