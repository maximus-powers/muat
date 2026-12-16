"""Fit on nominal million-parameter rungs. Extrapolations use arithmetic only."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from corpus import BUDGETS, MODES, SCALES, T, V

Row = dict[str, Any]
Params = dict[str, float]
KEYS = ("c_0", "A", "alpha", "beta", "B", "gamma", "delta", "active_multiplier")
EPS = (1.0, 1.5, 2.0, 3.0, 4.0)
RANKS = (16, 64, 256, V)
CLOSED = "closed_form_anchor_seeded_varpro_backfitting"


def bandwidth(k: Params, mode: str) -> float:
    return (
        3.0
        if mode == MODES[0]
        else 63 * T * (k["active_multiplier"] if mode == MODES[2] else 1.0)
    )


def predict_kl(k: Params, n: int, p: float, mode: str, r: int) -> float:
    return float(
        k["c_0"]
        + k["A"] * n ** k["alpha"] / (p * bandwidth(k, mode)) ** k["beta"]
        + k["B"] * n ** k["gamma"] / r ** k["delta"]
    )


def threshold(k: Params, n: int, eps: float, mode: str, r: int) -> int | None:
    room = eps - k["c_0"] - k["B"] * n ** k["gamma"] / r ** k["delta"]
    if room <= 0:
        return None
    log_p = (math.log(k["A"] / room) + k["alpha"] * math.log(n)) / k["beta"] - math.log(
        bandwidth(k, mode)
    )
    return max(1, math.ceil(math.exp(log_p))) if log_p < 700 else None


def frontier(k: Params, n: int, c: int, mode: str) -> Row:
    # C = P R in panel-rank units, at fixed architecture and observation channel.
    best = min((predict_kl(k, n, c // r, mode, r), r) for r in RANKS if r <= c)
    return {"C": c, "probes": c // best[1], "rank": best[1], "kl": best[0]}


def paired_multiplier(rows: list[Row]) -> float:
    """Horizontal log-budget shift, controlling for scale and rank by pairing."""
    dense = [d for d in rows if d["mode"] != MODES[0]]
    x = np.log([d["probes"] for d in dense])
    y = np.array([d["kl"] for d in dense])
    active = np.array([d["mode"] == MODES[2] for d in dense])
    # The complete factorial grid balances scale, rank and arm at every budget.
    slope = float((x - x.mean()) @ y / ((x - x.mean()) ** 2).sum())
    if slope >= 0:
        raise ValueError("no decreasing dense trend")
    return math.exp(float(y[active].mean() - y[~active].mean()) / slope)


def fit(rows: list[Row], *, joint: bool = False) -> Params:
    fixed = paired_multiplier(rows)
    n, p, b, r, a, y = np.array(
        [
            (
                d["scale"],
                d["probes"],
                3 if d["mode"] == MODES[0] else T * 63,
                d["rank"],
                int(d["mode"] == MODES[2]),
                d["kl"],
            )
            for d in rows
        ],
        dtype=float,
    ).T

    def residual(x: Any) -> Any:
        c, amp, alpha, beta, rep, gamma, delta = x[:7]
        k = x[7] if joint else fixed
        return (
            c + amp * n**alpha / (p * b * k**a) ** beta + rep * n**gamma / r**delta - y
        )

    fits = [
        least_squares(
            residual,
            [0.1, 10, 0.05, beta, 1, 0.05, 0.5, 1][: 8 if joint else 7],
            bounds=(
                [0, 1e-9, -3, 0.001, 1e-9, -3, 0.001, 0.125][: 8 if joint else 7],
                [10, 1e5, 3, 3, 1e5, 3, 3, 8][: 8 if joint else 7],
            ),
            max_nfev=4000,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        for beta in (0.05, 0.3, 0.8)
    ]
    best = min((f for f in fits if f.success), key=lambda f: f.cost)
    return dict(
        zip(KEYS, map(float, best.x if joint else [*best.x, fixed]), strict=True)
    )


def estimate(k: Params, d: Row) -> float:
    return predict_kl(k, d["scale"], d["probes"], d["mode"], d["rank"])


def quality(rows: list[Row], forecast: list[float]) -> Params:
    y = np.array([d["kl"] for d in rows])
    diff = y - forecast
    return {
        "r2": float(1 - (diff**2).sum() / ((y - y.mean()) ** 2).sum()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.abs(diff).mean()),
    }


def develop() -> Row:
    rows = []
    for n in SCALES:
        report = json.loads(Path(f"results/val_{n}.json").read_text())
        for d in report["rows"]:
            if d["scale"] != n:
                raise ValueError("unexpected rung")
            if d["method"] == CLOSED:
                rows.append(d)
    expected = {
        (n, p, m, r) for n in SCALES for p in BUDGETS for m in MODES for r in RANKS
    }
    if (
        len(rows) != len(expected)
        or {(d["scale"], d["probes"], d["mode"], d["rank"]) for d in rows} != expected
    ):
        raise ValueError("incomplete grid")
    k = fit(rows)
    residuals: dict[str, list[float]] = {m: [] for m in MODES}
    cv = []
    observed = []
    for n in SCALES:
        partial = fit([d for d in rows if d["scale"] != n])
        for d in rows:
            if d["scale"] == n:
                v = estimate(partial, d)
                residuals[d["mode"]].append(abs(d["kl"] - v))
                cv.append(v)
                observed.append(d)
    widths = {
        m: float(np.quantile(e, 0.95, method="higher")) for m, e in residuals.items()
    }
    curve = []
    for mode in MODES:
        for p in BUDGETS[1:]:
            for r in RANKS:
                point = predict_kl(k, 72, p, mode, r)
                curve.append(
                    {
                        "mode": mode,
                        "probes": p,
                        "rank": r,
                        "point": point,
                        "interval": [
                            max(0, point - widths[mode]),
                            point + widths[mode],
                        ],
                    }
                )
    projections = [
        {
            "scale": n,
            "epsilon": eps,
            "rank": r,
            **{m: threshold(k, n, eps, m, r) for m in MODES},
        }
        for n in (72, 100, 1000, 7000)
        for r in RANKS
        for eps in EPS
    ]
    return {
        "coefficients": k,
        "joint_fit_sensitivity": fit(rows, joint=True),
        "by_mode": {
            m: quality(
                [d for d in rows if d["mode"] == m],
                [estimate(k, d) for d in rows if d["mode"] == m],
            )
            for m in MODES
        },
        "coverage_cost_ratio": 1 / k["active_multiplier"],
        "fit": quality(rows, [estimate(k, d) for d in rows]),
        "leave_scale_out": quality(observed, cv),
        "interval_half_width": widths,
        "prediction_curve": curve,
        "projections": projections,
        "primary_active_minus_scalar": predict_kl(k, 72, 65536, MODES[2], V)
        - predict_kl(k, 72, 65536, MODES[0], V),
        "frontier": [
            {"mode": m, "scale": n, **frontier(k, n, c, m)}
            for n in (1, 10, 35, 72, 100, 1000, 7000)
            for m in MODES
            for c in (4096, 65536, 1048576, 33554432)
        ],
    }
