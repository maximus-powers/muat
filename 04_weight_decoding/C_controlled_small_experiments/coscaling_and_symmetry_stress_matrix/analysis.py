"""Validation surface, dense linear algebra FLOP model and paired inference."""

import math

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from circuits import D, H, K
from decoder import BUDGETS, RANKS

# Standalone dense compilation. Charge a multiply-add as two operations.
PER_PROBE = 2 * (2 * (3 * D * H + D * K + K * H) + 4 * D * H + 2 * D * D)
PER_RANK = 6 * (H * H + 2 * H * D)
FIXED = 2 * (15 * H**3) + 6 * (
    2 * H * H * D + 2 * H * H * D + 4 * H * H * D + 8 * H**3 + 2 * D**3
)


def cost(p: int, r: int) -> int:
    return FIXED + PER_PROBE * p + PER_RANK * r


def fit(values: list[float]) -> dict[str, float]:
    p = np.repeat(np.asarray(BUDGETS, dtype=float), len(RANKS))
    r = np.tile(np.asarray(RANKS, dtype=float), len(BUDGETS))
    y = np.array(values, dtype=float)
    if y.shape != p.shape or not np.all(np.isfinite(y)):
        raise ValueError("Incomplete surface")

    def residual(
        x: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        c, a, b, beta, delta = x
        return np.asarray(
            c + a * p ** (-beta) + b * r ** (-delta) - y, dtype=np.float64
        )

    results = [
        least_squares(
            residual,
            [0.0, y.max(), y.max(), v, v],
            bounds=([0, 0, 0, 0.01, 0.01], [np.inf, np.inf, np.inf, 4, 4]),
            gtol=1e-14,
            ftol=1e-14,
            xtol=1e-14,
            max_nfev=4000,
        )
        for v in (0.1, 0.5, 1.0)
    ]
    opt = min(results, key=lambda z: z.cost)
    if not opt.success:
        raise ArithmeticError(opt.message)
    c, a, b, beta, delta = map(float, opt.x)
    return {
        "c0": c,
        "A": a,
        "B": b,
        "beta": beta,
        "delta": delta,
        "rmse": float(np.mean(opt.fun**2) ** 0.5),
        "rank_vs_probe_exponent": (1 + beta) / (1 + delta),
        "rank_vs_probe_scale": (b * delta * PER_PROBE / (a * beta * PER_RANK))
        ** (1 / (delta + 1)),
        "probe_asymptotic_exponent": min(1.0, (1 + delta) / (1 + beta)),
        "rank_asymptotic_exponent": min(1.0, (1 + beta) / (1 + delta)),
    }


def forecast(law: dict[str, float], p: float, r: float) -> float:
    return float(
        law["c0"] + law["A"] * p ** -law["beta"] + law["B"] * r ** -law["delta"]
    )


def allocations(law: dict[str, float]) -> dict[str, list[tuple[int, int, float]]]:
    # One rank step at fixed cost is 46 channels for 24 probes.
    # Center the test near R=64 and enforce feasibility of both controls.
    candidates = []
    for r in range(48, 83, 2):
        ideal = (r / law["rank_vs_probe_scale"]) ** (1 / law["rank_vs_probe_exponent"])
        p = max(56, min(16360, round(ideal)))
        gap = abs(math.log(p / ideal))
        if forecast(law, p, r) <= min(
            forecast(law, p - 24, r + 46), forecast(law, p + 24, r - 46)
        ):
            candidates.append((gap > 0.02, abs(r - 64), gap, p, r))
    if not candidates:
        raise ValueError("No interior iso-cost allocation supported by validation")
    _, _, _, p, r = min(candidates)
    return {
        "optimal": [(p, r, 1.0)],
        "low_probes": [(p - 24, r + 46, 1.0)],
        "low_rank": [(p + 24, r - 46, 1.0)],
    }


def bootstrap(deltas: list[float]) -> dict[str, float]:
    if len(deltas) != 32 or not np.isfinite(deltas).all():
        raise ValueError("Expected 32 finite paired differences")
    ids = np.random.default_rng(17893).integers(0, 32, size=(10000, 32))
    x = np.asarray(deltas)
    means = x[ids].mean(1)
    return {
        "mean": float(x.mean()),
        "lower": float(np.quantile(means, 0.0125)),
        "upper": float(np.quantile(means, 0.9875)),
    }


def frontier(law: dict[str, float], budget: int) -> tuple[float, float]:
    """Invert the interior optimality condition on the feasible cost line."""
    if not cost(32, 2) <= budget <= cost(16384, 128):
        raise ValueError("Cost outside the fitted rectangle")
    available = budget - FIXED
    lo = max(32.0, (available - 128 * PER_RANK) / PER_PROBE)
    hi = min(16384.0, (available - 2 * PER_RANK) / PER_PROBE)
    for _ in range(64):
        p = (lo + hi) / 2
        r = law["rank_vs_probe_scale"] * p ** law["rank_vs_probe_exponent"]
        if PER_PROBE * p + PER_RANK * r < available:
            lo = p
        else:
            hi = p
    p = (lo + hi) / 2
    return p, max(2.0, min(128.0, (available - PER_PROBE * p) / PER_RANK))
