"""Prespecified task-level tests and interior-only nonnegative scaling fit."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
from design import FRONTIER, INTERIOR, SEED
from scipy.optimize import nnls


def paired(differences):
    """Live minus state-only task means. Two-sided exact test includes ties."""
    d = np.asarray(differences, dtype=np.float64)
    if d.shape != (8,) or not np.isfinite(d).all():
        raise ValueError("Expected eight independent task means")
    indices = np.random.default_rng(SEED).integers(8, size=(1000, 8))
    interval = np.quantile(d[indices].mean(1), [0.025, 0.975])
    signed = np.asarray(list(product((-1, 1), repeat=8))) * d
    return {
        "mean_difference": float(d.mean()),
        "bootstrap_95": interval.tolist(),
        "two_sided_p": float(np.mean(abs(signed.mean(1)) >= abs(d.mean()))),
    }


def assignment(costs):
    """Rows are evaluation tasks and columns are conditioning responses."""
    x = np.asarray(costs, dtype=np.float64)
    if x.shape != (8, 8, 3) or not np.isfinite(x).all():
        raise ValueError("Expected all 8 by 8 assignments across three graphs")
    matrix = x.mean(2)
    assignments = np.asarray(list(permutations(range(8))))
    losses = matrix[np.arange(8), assignments].mean(1)
    return {
        "identity": float(losses[0]),
        "strict_wins": int((losses[0] < losses).sum()),
        "p": float((losses <= losses[0]).mean()),
        "assignments": len(losses),
    }


def surface(interior):
    """Solve on nominal decimal capacities. Ties use the first grid point."""
    y = np.asarray(interior, dtype=np.float64)
    if y.shape != (20,) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected exactly 20 nonnegative interior means")
    x = np.asarray(INTERIOR + FRONTIER, dtype=np.float64)
    best = None
    for i, j in product(range(1, 31), repeat=2):
        alpha, beta = i / 20, j / 20
        matrix = np.column_stack((np.ones(len(x)), x[:, 0] ** -alpha, x[:, 1] ** -beta))
        scales = np.linalg.norm(matrix[:20], axis=0)
        coeff, resid = nnls(matrix[:20] / scales, y)
        if best is None or resid < best["residual"]:
            coeff = coeff / scales
            best = {
                "residual": float(resid),
                "alpha": alpha,
                "beta": beta,
                "intercept_a_b": coeff.tolist(),
                "predicted_frontier": (matrix[20:] @ coeff).tolist(),
                "frontier_order": list(FRONTIER),
            }
    return best
