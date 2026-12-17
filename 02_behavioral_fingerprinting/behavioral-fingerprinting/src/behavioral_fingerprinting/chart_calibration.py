"""Fit a separate whitening transform and empirical CDF for each chart."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .precision import Twin

Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class ChartCalibration:
    center: Matrix
    whitener: Matrix
    reference: Matrix

    @classmethod
    def fit(cls, chart: Matrix, *, ridge: float = 1e-6) -> "ChartCalibration":
        """Fit only on calibration rows. Ridge keeps rank-deficient charts finite."""
        if (
            chart.ndim != 2
            or len(chart) < 2
            or not chart.shape[1]
            or not np.isfinite(chart).all()
            or not np.isfinite(ridge)
            or ridge <= 0
        ):
            raise ValueError("Expected a finite fit matrix and positive ridge")
        center = chart.mean(axis=0)
        x = chart - center
        values, vectors = np.linalg.eigh(x.T @ x / (len(x) - 1))
        whitener = (vectors / np.sqrt(values.clip(min=0) + ridge)) @ vectors.T
        return cls(center, whitener, np.sort(x @ whitener, axis=0))

    def transform(self, chart: Matrix) -> Matrix:
        """Mid-quantiles keep ties tied and never refit on query rows."""
        if (
            chart.ndim != 2
            or chart.shape[1:] != self.center.shape
            or not np.isfinite(chart).all()
        ):
            raise ValueError("Invalid query chart")
        white = (chart - self.center) @ self.whitener
        ranks = np.empty_like(white)
        for j, column in enumerate(self.reference.T):
            ranks[:, j] = (
                np.searchsorted(column, white[:, j], "left")
                + np.searchsorted(column, white[:, j], "right")
            ) / (2 * len(column))
        return ranks


def parent_surrogate(precision: str, match: Twin) -> bool:
    """Require a unique parent and less than 5% drift. Always exclude NF4."""
    return (
        precision.strip().lower() in {"fp16", "int8"}
        and match.hit
        and 0 <= match.relative < 0.05
    )
