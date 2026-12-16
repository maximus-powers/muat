"""Dimensionless spectrum of a panel of paired perturbations."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from statistics_panel import basis

Array = NDArray[np.float64]
LOADS = (0.5, 1, 2, 4, 8)
ROOT = Path(__file__).resolve().parent


def spectrum(jac: Array) -> list[float]:
    s = np.linalg.svd(jac, compute_uv=False)
    size = s.shape[-1]
    if size < 2 or np.any(s.sum(-1) == 0):
        raise ValueError("degenerate Jacobian")
    p = s / s.sum(-1, keepdims=True)
    h = -(p * np.log(np.maximum(p, 1e-300))).sum(-1)
    pr = (s**2).sum(-1) ** 2 / (s**4).sum(-1)
    return [float(np.mean(x)) for x in (np.exp(h) / size, h / np.log(size), pr / size)]


def teacher(d: int, load: float, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    m = int(d * load)
    gate, value, readout = [
        rng.standard_normal((8 * d, d))[:m] / d**0.5 for _ in range(3)
    ]
    anchors = rng.standard_normal((12, d))
    delta = np.eye(d) * 0.01
    x = np.concatenate(
        [anchors[:, None, :] + delta, anchors[:, None, :] - delta], axis=1
    )
    z = x @ gate.T
    act = z / (1 + np.exp(-z))

    def observe(scale: Array) -> Array:
        y = (act * (x @ (value * scale[:, None]).T)) @ (readout / scale[:, None])
        return np.asarray((y[:, :d] - y[:, d:]) / 0.02, dtype=np.float64)

    raw = observe(np.ones(m))
    twin = observe(np.asarray(2.0 ** ((np.arange(m) % 7) - 3), dtype=np.float64))
    return {
        "width": d,
        "load": load,
        "seed": seed,
        "features": spectrum(raw),
        "twin": spectrum(twin),
        "max_delta": float(np.max(abs(raw - twin))),
    }


def cohort(d: int, start: int, n: int) -> list[dict[str, Any]]:
    return [
        teacher(d, load, seed) for seed in range(start, start + n) for load in LOADS
    ]


def fit(rows: list[dict[str, Any]]) -> list[float]:
    x = np.array([basis(row["features"]) for row in rows])
    y = np.log2([row["load"] for row in rows])
    penalty = np.diag([0] + [0.0001] * (x.shape[1] - 1))
    return [float(v) for v in np.linalg.solve(x.T @ x + penalty, x.T @ y)]


def calibrate() -> None:
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise RuntimeError("set OPENBLAS_NUM_THREADS=1")
    rows = cohort(16, 1100, 12) + cohort(64, 2200, 12)
    coefs = fit(rows)
    path = ROOT / "results"
    (path / "calibration.json").write_text(
        json.dumps({"fit": rows, "coefficients": coefs}, indent=2) + "\n"
    )
    (path / "validation_teachers.json").write_text(
        json.dumps(cohort(128, 3300, 8), indent=2) + "\n"
    )


if __name__ == "__main__":
    calibrate()
