"""Numerical input contracts shared by the diagnostics."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def finite(value: ArrayLike, ndim: int) -> Array:
    data = np.asarray(value, dtype=float)
    if data.ndim != ndim or not data.size or not np.isfinite(data).all():
        raise ValueError(f"expected a nonempty finite {ndim}-dimensional array")
    return data
