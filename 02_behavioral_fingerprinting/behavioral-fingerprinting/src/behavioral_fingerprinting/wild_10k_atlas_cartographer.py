"""Bridge-fitted coordinates, paired identification and empirical architecture search."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from .isotropic_rosetta_whitening import (
    IsotropicRosettaWhitener,
    effective_ranks,
    fit_zca_all_but_top,
    unique_hungarian_min_gap,
)

Matrix = NDArray[np.float64]
Architecture = tuple[int, int, int, int]


@dataclass(frozen=True)
class BridgeChart:
    whitener: IsotropicRosettaWhitener
    support: Matrix

    @classmethod
    def fit(cls, bridge: Matrix) -> BridgeChart:
        state = fit_zca_all_but_top(bridge)
        return cls(state, np.sort(state.transform(bridge), axis=0))

    def transform(self, values: Matrix) -> Matrix:
        """Signed empirical mid-ranks under the fixed bridge distributions."""
        z = self.whitener.transform(values)
        result = np.empty_like(z)
        for i, col in enumerate(self.support.T):
            lo = np.searchsorted(col, z[:, i], "left")
            hi = np.searchsorted(col, z[:, i], "right")
            result[:, i] = (lo + hi) / len(col) - 1
        return result


def normalized(x: Matrix) -> Matrix:
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("invalid chart")
    out: Matrix = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-14)
    return out


def identify(scores: Matrix) -> dict[str, Any]:
    """Count top-five boundary ties against identification. Reject ambiguous bijections."""
    if (
        scores.ndim != 2
        or scores.shape[0] != scores.shape[1]
        or len(scores) < 6
        or not np.isfinite(scores).all()
    ):
        raise ValueError("square retrieval required")
    # Keep integer assignment sums exactly representable at both panel sizes.
    grid = np.rint(scores * 1e12).astype(np.int64)
    hits = [
        (np.sum(s >= np.diag(s)[:, None], axis=1) <= 5).astype(int).tolist()
        for s in (grid, grid.T)
    ]
    _, cols = linear_sum_assignment(grid, maximize=True)
    try:
        gap = unique_hungarian_min_gap(grid)
    except ValueError:
        gap = 0.0
    return {
        "grid": grid.tolist(),
        "assignment": cols.tolist(),
        "hits": hits,
        "unique": gap > 0,
        "min_gap": gap / 1e12,
        "correct": int(np.count_nonzero(cols == np.arange(len(cols))))
        if gap > 0
        else None,
    }


def benchmark(data: dict[str, Any]) -> dict[str, Any]:
    charts: dict[str, dict[str, Matrix]] = {}
    active, random = (data["panel"][k] for k in ("active", "passive"))
    if any(len(set(p)) != 64 or min(p) < 0 or max(p) >= 128 for p in (active, random)):
        raise ValueError("bridge anchors")
    for name in ("text", "image", "audio"):
        view = data["views"][name]
        contrast = np.asarray(view["contrast"], dtype=float)[:, active]
        delta = np.asarray(view["difference"], dtype=float)[128:]
        relative = np.asarray(view["relative"], dtype=float)[128:, random]
        if len(delta) != len(contrast) - 128 or len(delta) != len(relative):
            raise ValueError("pair mismatch")
        neighbors = np.zeros_like(relative)
        np.put_along_axis(
            neighbors, np.argsort(-relative, axis=1, kind="stable")[:, :10], 1, axis=1
        )
        charts[name] = {
            "active": delta[:, active],
            "random": delta[:, random],
            "relative": relative,
            "mutual_knn": neighbors,
            "contrast": contrast[128:],
            "isotropic": BridgeChart.fit(contrast[:128]).transform(contrast[128:]),
        }
    result = {}
    for method in charts["text"]:
        rank = {name: effective_ranks(c[method])[0] for name, c in charts.items()}
        pairs = {
            a + "-" + b: identify(
                normalized(charts[a][method]) @ normalized(charts[b][method]).T
            )
            for a, b in combinations(sorted(charts), 2)
        }
        result[method] = {
            "rank": rank,
            "pairs": pairs,
            "recall": float(np.mean([p["hits"] for p in pairs.values()])),
        }
    return result


def minimum_viable(
    target: Matrix,
    library: Matrix,
    architectures: list[Architecture],
    tolerance: float,
    *,
    costs: list[int],
) -> int | None:
    """Minimum observed stored scalar count within a cosine distance."""
    if (
        target.shape != (library.shape[1],)
        or len(library) != len(architectures)
        or len(costs) != len(architectures)
        or not 0 <= tolerance < 1
    ):
        raise ValueError("invalid catalog")
    distances = 1 - normalized(library) @ normalized(target[None])[0]

    def size(i: int) -> int:
        layers, d, ff, kv = architectures[i]
        if min(layers, d, ff, kv) < 1 or kv > d:
            raise ValueError("invalid architecture")
        if costs[i] <= 0:
            raise ValueError("invalid parameter count")
        return costs[i]

    return min(
        (int(i) for i in np.flatnonzero(distances <= tolerance)), key=size, default=None
    )
