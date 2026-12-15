"""Affine resource fits for matched measurements at several scales."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._arrays import finite


@dataclass(frozen=True)
class Receipt:
    scale: float
    peak_bytes: float
    throughput: float


@dataclass(frozen=True)
class Projection:
    peak_bytes: float
    throughput: float
    blocks: tuple[str, ...]
    observed_scale: tuple[float, float]
    extrapolated: bool
    memory_slope: float
    seconds_per_unit_slope: float


def project(
    receipts: Sequence[Receipt],
    target: float,
    memory_limit: float | None,
    min_throughput: float | None,
) -> Projection:
    """Least squares on peak bytes and seconds per unit of work versus scale."""
    values = finite([(r.scale, r.peak_bytes, r.throughput) for r in receipts], 2)
    limits = [v for v in (memory_limit, min_throughput) if v is not None]
    if np.any(values <= 0) or np.any(finite([target, *limits], 1) <= 0):
        raise ValueError("measurements, scale and limits must be positive")
    scale, memory, rate = values.T
    if np.unique(scale).size < 2:
        raise ValueError("at least two distinct scales required")
    offsets = scale - scale.mean()
    measurements = np.column_stack([memory, 1 / rate])
    slopes = offsets @ (measurements - measurements.mean(axis=0)) / (offsets @ offsets)
    peak, duration = measurements.mean(axis=0) + (target - scale.mean()) * slopes
    if min(peak, duration) <= 0 or not np.isfinite([peak, duration]).all():
        raise ValueError("nonphysical projection outside the fitted range")
    blocks = []
    if memory_limit is not None and peak > memory_limit:
        blocks.append("memory")
    if min_throughput is not None and 1 / duration < min_throughput:
        blocks.append("throughput")
    low, high = float(scale.min()), float(scale.max())
    return Projection(
        float(peak),
        float(1 / duration),
        tuple(blocks),
        (low, high),
        not low <= target <= high,
        float(slopes[0]),
        float(slopes[1]),
    )
