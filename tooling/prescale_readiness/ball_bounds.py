"""Paper 1 (6676e5fe), Section 6, Theorem 2. Exact sizing on a ball."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import Array, finite


@dataclass(frozen=True)
class BallBounds:
    observation_rank: int
    numerical_cutoff: float
    kernel_floor: float
    truncated_observation: dict[float, float]
    receiver_floor: float | None
    rank_tail: float
    dominant: tuple[str, ...]


def _residual(frame: Array, target: Array) -> float:
    return float(np.linalg.norm(target - frame @ (frame.T @ target), ord=2))


def ball_bounds(
    observation: ArrayLike,
    target: ArrayLike,
    rank: int,
    receiver: ArrayLike | None = None,
) -> BallBounds:
    """Paper 1 (6676e5fe), Section 6, Theorem 2, with numerical SVD rank."""
    a, b = finite(observation, 2), finite(target, 2)
    if len(a) != len(b) or not isinstance(rank, (int, np.integer)) or rank < 0:
        raise ValueError("expected matched rows and a nonnegative integer rank")
    for matrix in (a, b):
        if np.any(abs(matrix.mean(axis=0)) > 1e-10 * abs(matrix).max(axis=0)):
            raise ValueError("center all columns before computing the floors")
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    cutoff = float(s[0] * max(a.shape) * np.finfo(float).eps)
    observed = int(np.count_nonzero(s > cutoff))
    kernel = _residual(u[:, :observed], b)
    truncated = {
        ratio: _residual(u[:, s > ratio * s[0]], b) for ratio in (0.001, 0.01, 0.1)
    }
    spectrum = np.linalg.svd(b, compute_uv=False)
    tail = float(spectrum[rank]) if rank < len(spectrum) else 0.0
    floors = {"kernel": kernel, "rank": tail}
    if receiver is not None:
        v = finite(receiver, 2)
        if v.shape[0] != b.shape[1]:
            raise ValueError("receiver rows must match target columns")
        left, sigma, _ = np.linalg.svd(v, full_matrices=False)
        keep = sigma > sigma[0] * max(v.shape) * np.finfo(float).eps
        floors["receiver"] = _residual(left[:, keep], b.T)
    peak = max(floors.values())
    noise = np.finfo(float).eps * max(b.shape) * spectrum[0] * 8
    dominant = tuple(
        key for key, val in floors.items() if peak > noise and peak - val <= noise
    )
    return BallBounds(
        observed, cutoff, kernel, truncated, floors.get("receiver"), tail, dominant
    )
