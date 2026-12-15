"""Equal-weight profile comparisons for benchmark and offline replay."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RowMetrics:
    within_row_centered_r2: float | None
    pooled_row_centered_r2: float | None
    row_standardized_r2: float | None
    row_cosine: float | None
    valid_target_rows: int
    directional_valid_rows: int


def row_metrics(y: np.ndarray, pred: np.ndarray, std_tol: float = 1e-12) -> RowMetrics:
    """Use all varying targets for centered error and varying pairs for direction."""
    if (
        y.ndim != 2
        or not y.size
        or y.shape != pred.shape
        or not np.isfinite(y).all()
        or not np.isfinite(pred).all()
        or not np.isfinite(std_tol)
        or std_tol < 0
    ):
        raise ValueError("Expected finite paired matrices and nonnegative tolerance")
    a, b = (v - v.mean(1, keepdims=True) for v in (y, pred))
    sa, sb = (v.std(1, keepdims=True) for v in (a, b))
    valid = sa[:, 0] > std_tol
    if not valid.any():
        return RowMetrics(None, None, None, None, 0, 0)
    a, b, sa, sb = (v[valid] for v in (a, b, sa, sb))
    directional = sb[:, 0] > std_tol
    b[~directional] = 0
    err = ((a - b) ** 2).sum(1)
    ref = (a * a).sum(1)
    centered = float(np.mean(1 - err / ref))
    pooled = float(1 - err.sum() / ref.sum())
    n = len(a)
    if not directional.any():
        return RowMetrics(centered, pooled, None, None, n, 0)
    a, b, sa, sb = (v[directional] for v in (a, b, sa, sb))
    cosine = float(
        np.mean(
            (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        )
    )
    x, z = a / sa, b / sb
    zscore = float(np.mean(1 - ((x - z) ** 2).sum(1) / (x * x).sum(1)))
    return RowMetrics(centered, pooled, zscore, cosine, n, len(a))
