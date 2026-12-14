"""Orient unit vectors for optimal continuous generation of one squared linear form."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Orientation:
    """Use p @ directions as the output weight vector for mixture p."""

    directions: NDArray[np.float64]
    error: float
    limiting_pair: tuple[int, int]


def orient_lines(rows: ArrayLike) -> Orientation:
    """Compute the minimax orientation of real lines with the complete graph.

    Normalize the given directions to unit length. The returned error is the
    floating-point value of the exact formula in Section 7, in unit-input
    uniform norm. This models a single bias-free square and all mixtures.
    """
    if np.iscomplexobj(rows):
        raise ValueError("expected real directions")
    vectors = np.asarray(rows, dtype=np.float64)
    if vectors.ndim != 2 or not vectors.size or not np.isfinite(vectors).all():
        raise ValueError("expected a finite nonempty matrix")
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("each direction must be nonzero")
    unit = vectors / scale
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    n = len(unit)
    gram = unit @ unit.T
    # Prim's algorithm, with the largest absolute dot product preferred.
    signs = np.ones(n)
    included = np.zeros(n, dtype=bool)
    best = np.full(n, -1.0)
    parent = np.zeros(n, dtype=int)
    current = 0
    for _ in range(n - 1):
        included[current] = True
        weights = np.abs(gram[current])
        improved = (~included) & (weights > best)
        best[improved] = weights[improved]
        parent[improved] = current
        best[current] = -1.0
        current = int(np.argmax(best))
        source = parent[current]
        signs[current] = signs[source] * (-1 if gram[source, current] < 0 else 1)
    directions = unit * signs[:, None]
    # Compute distances directly to preserve small errors for nearby lines.
    error = 0.0
    pair = (0, 0)
    for i in range(n - 1):
        costs = np.sum((directions[i + 1 :] - directions[i]) ** 2, axis=1) / 4
        j = int(np.argmax(costs))
        if costs[j] > error:
            error, pair = float(costs[j]), (i, i + 1 + j)
    return Orientation(directions, error, pair)
