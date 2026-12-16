"""Finite-panel diagnostics over models with grouped, fold-local prediction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def contrasts(byte_nll: Array) -> Array:
    values = np.asarray(byte_nll, dtype=float)
    if values.shape[-1] != 4 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite nonnegative four-choice losses")
    return np.asarray(values[..., 0:1] - values[..., 1:])


def centered(x: Array) -> Array:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite matrix")
    return np.asarray((matrix - matrix.mean(0)) / np.sqrt(matrix.shape[1]))


def spectra(
    observations: Array, target: Array, widths: Sequence[int]
) -> dict[str, Any]:
    """Spectral norms on signed coefficient balls with identical per-column scaling."""
    a, b = centered(observations), centered(target)
    if len(a) != len(b) or any(r < 0 for r in widths):
        raise ValueError("Check model axis and code widths")
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    t = np.linalg.svd(b, compute_uv=False)
    if not s[0] > 0 or not t[0] > 0:
        raise ValueError("Constant observation or target")
    eps = max(a.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(s > eps * s[0]))
    p = s[s > 0] ** 2
    p /= p.sum()
    records = {}
    for label, cutoff in (
        ("numerical", eps),
        ("truncated_0.001", 0.001),
        ("truncated_0.01", 0.01),
        ("truncated_0.1", 0.1),
    ):
        kept = u[:, s > cutoff * s[0]]
        floor = float(np.linalg.norm(b - kept @ (kept.T @ b), 2))
        records[label] = {"rank": kept.shape[1], "kernel_term": floor, "widths": {}}
        for width in widths:
            tail = float(t[width]) if width < len(t) else 0.0
            bound = max(floor, tail)
            records[label]["widths"][str(width)] = {
                "tail": tail,
                "bound": bound,
                "relative": bound / float(t[0]),
            }
    return {
        "rank": rank,
        "ceiling": min(len(a) - 1, a.shape[1]),
        "d_ent": float(np.exp(-p @ np.log(p))),
        "d_pr": float(1 / (p @ p)),
        "r95": int(np.searchsorted(p.cumsum(), 0.95) + 1),
        "target_norm": float(t[0]),
        "bounds": records,
    }


def slopes(
    log_grid: Array, ns: Sequence[int], ks: Sequence[int]
) -> tuple[float, float, float]:
    """Average log ranks over model and panel orders before fitting."""
    grid = np.asarray(log_grid, dtype=float)
    if (
        grid.ndim != 4
        or grid.shape[2:] != (len(ns), len(ks))
        or tuple(ks[-3:]) != (128, 256, 512)
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Expected [model orders, panel orders, N, K] log ranks")
    means = grid.mean((0, 1))
    return (
        float(np.polyfit(np.log(ns), means[:, -1], 1)[0]),
        float(np.polyfit(np.log(ks[-3:]), means[-1, -3:], 1)[0]),
        float(np.expm1(means[-1, -1] - means[-1, -2])),
    )


def verdict(
    covered: bool,
    gamma: float,
    eta: float,
    doubling: float,
    r2: float,
    delta: float,
    p: float,
) -> str:
    if (
        not covered
        or not np.isfinite([gamma, eta, doubling, r2, delta, p]).all()
        or not 0 <= p <= 1
    ):
        return "inconclusive_coverage"
    if gamma >= 0.70 or eta >= 0.50 or delta >= 0.02:
        return "falsified"
    if delta <= -0.02:
        return "degradation"
    if (
        gamma < 0.50
        and eta < 0.50
        and doubling < 0.15
        and r2 > 0
        and p < 0.01
        and abs(delta) < 0.02
    ):
        return "finite_grid_saturation"
    return "inconclusive"


def _predictors(x: Array, train: NDArray[Any], test: NDArray[Any]) -> Array:
    """Linear maps for all eight lambdas, conditional on this fold's inputs only."""
    a, b = x[train], x[test]
    mean = a.mean(0)
    scale = a.std(0)
    scale[scale < 1e-12] = 1
    a, b = (a - mean) / scale, (b - mean) / scale
    eigen, u = np.linalg.eigh(a @ a.T)
    damped = 1 / (np.maximum(eigen, 0)[None, :] + 10.0 ** np.arange(-4, 4)[:, None])
    h = ((b @ a.T @ u)[None, :, :] * damped[:, None, :]) @ u.T
    return np.asarray(h - h.mean(axis=-1, keepdims=True) + 1 / len(a))


def grouped_r2(
    observations: Array,
    targets: Array,
    families: Sequence[str] | NDArray[Any],
    parents: Sequence[str] | NDArray[Any],
) -> Array:
    """Refit inner selection separately for every target draw, with fixed input folds.

    The first axis of a 3D target is a draw. Sharing the fold-local ridge
    operators is exact because the design is invariant under target permutation.
    """
    x = np.asarray(observations, dtype=float)
    y = np.asarray(targets, dtype=float)
    if y.ndim == 2:
        y = y[None]
    groups = np.asarray(families)
    if (
        x.ndim != 2
        or y.ndim != 3
        or len(x) != y.shape[1]
        or len(x) != len(groups)
        or len(x) != len(parents)
        or len(set(families)) < 3
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid grouped design")
    for parent in set(parents):
        if len(set(groups[np.asarray(parents) == parent])) > 1:
            raise ValueError("Lineage crosses family boundary")
    error = np.zeros(len(y))
    baseline = np.zeros(len(y))
    for family in sorted(set(families)):
        outer = groups != family
        held = ~outer
        inner = np.zeros((8, len(y)))
        for other in sorted(set(groups[outer])):
            valid = outer & (groups == other)
            train = outer & ~valid
            pred = _predictors(x, train, valid)[:, None] @ y[None, :, train, :]
            inner += np.square(pred - y[None, :, valid, :]).sum((-1, -2))
        best = inner.argmin(0)
        predictions = _predictors(x, outer, held)[best] @ y[:, outer, :]
        error += np.square(predictions - y[:, held, :]).sum((1, 2))
        baseline += np.square(
            y[:, held, :] - y[:, outer, :].mean(1, keepdims=True)
        ).sum((1, 2))
    if np.any(baseline <= 0):
        raise ValueError("Undefined constant-target R2")
    return 1 - error / baseline


def lineage_draws(counts: Sequence[int], seed: int, draws: int = 1000) -> NDArray[Any]:
    """Use one representative per parent and preserve parameter-count terciles."""
    if len(counts) < 6:
        raise ValueError("Too few exchangeable lineages")
    blocks = np.array_split(np.argsort(counts, kind="stable"), 3)
    rng = np.random.default_rng(seed)
    order = np.tile(np.arange(len(counts)), (draws + 1, 1))
    for row in order[1:]:
        for block in blocks:
            row[block] = rng.permutation(block)
    return order
