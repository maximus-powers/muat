"""Bridge-only whitening for contrastive log odds and continuous chart matching."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

Matrix = NDArray[np.float64]


def _rows(x: ArrayLike) -> Matrix:
    rows = np.asarray(x, dtype=np.float64)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
        raise ValueError("Expected finite observations by features")
    return rows


@dataclass(frozen=True)
class IsotropicRosettaWhitener:
    mean: Matrix
    projection: Matrix
    zca: Matrix

    def transform(self, X_eval: ArrayLike) -> Matrix:
        return apply_zca_all_but_top(self, X_eval)


def fit_zca_all_but_top(
    X_bridge: ArrayLike, remove_top_k: int = 1, eps: float = 1e-6
) -> IsotropicRosettaWhitener:
    """Discard the leading PCs and whiten the supported bridge subspace."""
    x = _rows(X_bridge)
    if type(remove_top_k) is not int or remove_top_k < 0 or not 0 < eps < math.inf:
        raise ValueError("Invalid number of PCs or regularization")
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(x.shape) * np.finfo(float).eps))
    if remove_top_k >= rank:
        raise ValueError("No supported directions remain")
    top = vt[:remove_top_k]
    basis = vt[remove_top_k:rank]
    variances = s[remove_top_k:rank] ** 2 / (len(x) - 1)
    projection = np.eye(x.shape[1]) - top.T @ top
    zca = (basis.T / np.sqrt(variances + eps)) @ basis
    return IsotropicRosettaWhitener(mean, projection, zca)


def apply_zca_all_but_top(state: IsotropicRosettaWhitener, X_eval: ArrayLike) -> Matrix:
    x = _rows(X_eval)
    if x.shape[1] != state.mean.size:
        raise ValueError("Bridge and evaluation widths differ")
    result: Matrix = (x - state.mean) @ state.projection @ state.zca
    return result


def zca_all_but_top_whiten(
    X: ArrayLike, remove_top_k: int = 1, eps: float = 1e-6
) -> Matrix:
    """Bridge diagnostics only. Use the fitted state for all subsequent probes."""
    return fit_zca_all_but_top(X, remove_top_k, eps).transform(X)


def effective_ranks(X: ArrayLike) -> tuple[float, float]:
    """Participation ratio and exponential entropy of covariance eigenvalues."""
    x = _rows(X)
    eigenvalues = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
    if not eigenvalues.any():
        return 0.0, 0.0
    p = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
    return float(1 / (p @ p)), math.exp(float(-p @ np.log(p)))


def whitened_quantile_kernel_similarity(X_a: ArrayLike, X_b: ArrayLike) -> Matrix:
    """Compare already whitened rows on a common within-row quantile grid.

    A Cauchy kernel avoids rounding scores or fitting a bandwidth on test data.
    Identical distributions can still tie. Certify assignments separately.
    """
    a, b = _rows(X_a), _rows(X_b)
    levels = np.linspace(0.0, 1.0, max(a.shape[1], b.shape[1]))
    qa = np.quantile(a, levels, axis=1).T
    qb = np.quantile(b, levels, axis=1).T
    scores: Matrix = 1 / (1 + cdist(qa, qb, "sqeuclidean") / len(levels))
    return scores


def unique_hungarian_min_gap(similarity: ArrayLike) -> float:
    """Certify a unique bijection by forbidding each winning edge in turn."""
    scores = _rows(similarity).copy()
    n = len(scores)
    if scores.shape != (n, n) or n < 2:
        raise ValueError("Expected a square matching of size at least two")
    rows, chosen = linear_sum_assignment(scores, maximize=True)
    best = scores[rows, chosen]
    min_gap = math.inf
    for i, j in enumerate(chosen):
        scores[i, j] = -np.inf
        _, alt = linear_sum_assignment(scores, maximize=True)
        gap = math.fsum(best - scores[rows, alt])
        scores[i, j] = best[i]
        min_gap = min(min_gap, gap)
    if min_gap <= 0:
        raise ValueError("Assignment is ambiguous")
    return min_gap


def is_parent_surrogate_precision_eligible(quant_mode: str) -> bool:
    """Use an explicit allowlist. Four-bit checkpoints remain quantized leaves."""
    return quant_mode.strip().upper() in {"BF16", "FP16", "FP8", "INT8"}
