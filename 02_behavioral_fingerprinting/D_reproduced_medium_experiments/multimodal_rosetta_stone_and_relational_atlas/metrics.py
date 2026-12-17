"""Matched-budget measurements, with a replayable integer score grid."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import torch
from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    Matrix,
    MultiChartRosettaFingerprinter,
    SingleStepDiffusionELBOChart,
    assignment_gap,
    cka,
    effective_rank,
    jacobian_spectrum,
    mutual_knn,
    neighbors,
    unit,
)
from collect import deltas
from models import CONFIG
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]


def planted() -> dict[str, Any]:
    """Known isotropic linear charts and an analytically conjugate denoiser."""
    widths = [4, 8, 16, 32, 64]
    ranks = []
    for width in widths:
        basis = np.eye(width)
        ranks.append(effective_rank(jacobian_spectrum(basis[:1], basis)))
    chart = SingleStepDiffusionELBOChart()
    clean = torch.linspace(-1, 1, 96, dtype=torch.float64).reshape(2, 3, 4, 4)
    noisy, noise = chart.corrupt(clean, 0.8)

    # Signed change of coordinates R. D'(z) = R D(R^-1 z).
    def rotate(x: torch.Tensor) -> torch.Tensor:
        return -x.flip(-1)

    def denoise(x: torch.Tensor) -> torch.Tensor:
        return x.square() + 0.2 * x

    first = chart.losses(denoise(noisy), noise)
    rotated_input = rotate(noisy)
    twin = chart.losses(rotate(denoise(rotate(rotated_input))), rotate(noise))
    wrong = chart.losses(denoise(rotate(noisy)), rotate(noise))
    return {
        "widths": widths,
        "ranks": ranks,
        "twin_drift": float(abs(first - twin).max()),
        "broken_drift": float(abs(first - wrong).max()),
    }


def gauge(query: Matrix, anchors: Matrix) -> dict[str, Any]:
    spectrum = jacobian_spectrum(query[:1], anchors)
    transformed = jacobian_spectrum(-3 * query[:1, ::-1], -7 * anchors[:, ::-1])
    rank = effective_rank(spectrum)
    return {
        "width": query.shape[1],
        "rank": rank,
        "spectrum": spectrum.tolist(),
        "drift": max(
            float(np.max(abs(spectrum - transformed))),
            abs(rank - effective_rank(transformed)),
        ),
    }


def radial_surface(surface: Matrix, indices: list[int], offset: int) -> Matrix:
    """Retain amplitude information lost by cosine on scalar controls."""
    endpoints = surface.reshape(len(surface) // 2, -1)
    anchors = endpoints[indices]
    distances = np.sum((anchors[:, None] - anchors[None, :]) ** 2, axis=2)
    positive = distances[distances > 0]
    if not len(positive):
        return np.ones((len(endpoints) - offset, len(indices)))
    diff = endpoints[offset:, None] - anchors[None, :]
    return np.asarray(
        np.exp(-np.sum(diff**2, axis=2) / (2 * np.median(positive))), dtype=np.float64
    )


def measure(
    data: dict[str, Any], panel: dict[str, list[int]], families: list[int]
) -> dict[str, Any]:
    k = CONFIG["anchors"]
    atlas = MultiChartRosettaFingerprinter(k)
    a, p = (
        [panel["union"].index(i) for i in panel[method]]
        for method in ("active", "passive")
    )
    offset = len(panel["union"])
    charts: dict[str, dict[str, Matrix]] = {}
    raw = {}
    ranks = {}
    for view, matrix in data["representations"].items():
        change = deltas(matrix)
        queries = change[offset:]
        raw[view] = queries
        ranks[view] = gauge(queries, change[a])
        # Baseline applies the original cosine map independently to each endpoint.
        relative = (
            atlas.chart(matrix[2 * offset :: 2], matrix[::2][p])
            + atlas.chart(matrix[2 * offset + 1 :: 2], matrix[1::2][p])
        ) / 2
        active = atlas.chart(queries, change[a])
        surface = data["surface"][view]
        low = (
            atlas.chart(surface[2 * offset :: 2], surface[::2][a])
            + atlas.chart(surface[2 * offset + 1 :: 2], surface[1::2][a])
        ) / 2
        charts[view] = {
            "relative": relative,
            "active": active,
            "random_delta": atlas.chart(queries, change[p]),
            "mutual_knn": neighbors(relative, CONFIG["neighbors"]),
            "surface": low,
            "surface_rbf": radial_surface(surface, a, offset),
            "shuffled": active,
        }
    comparisons = {}
    for left, right in combinations(sorted(raw), 2):
        x, y = raw[left], raw[right]
        native = {
            "linear": cka(x, y),
            "rbf": cka(x, y, rbf=True),
            "mutual_knn": mutual_knn(x, y, CONFIG["neighbors"]),
        }
        methods = {}
        for method in CONFIG["methods"]:
            u, v = charts[left][method], charts[right][method]
            if method == "shuffled":
                v = np.roll(v, 1, axis=1)
            scores = unit(u) @ unit(v).T
            grid = np.rint(1e6 * scores).astype(np.int64)
            _, cols = linear_sum_assignment(grid, maximize=True)
            methods[method] = {
                "grid": grid.tolist(),
                "assignment": cols.tolist(),
                "gap": assignment_gap(scores),
            }
        comparisons[left + "-" + right] = {"native": native, "methods": methods}
    return {
        "comparisons": comparisons,
        "families": families,
        "ranks": ranks,
        "receipts": data["receipts"],
        "planted": planted(),
    }
