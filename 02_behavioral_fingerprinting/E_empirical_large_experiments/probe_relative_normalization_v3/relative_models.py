"""Ridge smoothers on the frozen 2B penalty grid."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from dev_inputs import prior

GRID = prior.readout.PENALTIES


def operators(x: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    return prior.readout._operators(x, train, test, "ridge", np.empty(0))


EPS_SCALE = 1e-3
ALPHA = 1e-3
OPEN = "Repro2B-OpenRelative"
COMBINED = "Repro2B-CombinedRelative"
MASK = "Repro2B-MaskOnly"
CONTROL = "RowCentered-UncenteredSelectedOpen"
DIRECT = "DirectDomainContrast"
RAW = "RawNLLOnly-OpenRidge"
SCALE = "ScaleNormalizedNLLOnly-OpenRidge"
LOG = "LogCenteredNLLOnly-OpenRidge"
STACK = "NestedOOF-3ChannelStack"
BASES = (SCALE, "internal", "trajectory")
CANDIDATES = (DIRECT, RAW, SCALE, LOG, STACK)
ARMS = (OPEN, COMBINED, MASK, CONTROL, *CANDIDATES)
RIDGES = (OPEN, COMBINED, MASK, CONTROL, RAW, LOG, *BASES)
MATCHED = {
    OPEN: "open/ridge",
    CONTROL: "open/ridge",
    COMBINED: "combined/ridge",
    MASK: prior.CONTROL,
    "internal": "internal/ridge",
    "trajectory": "trajectory/ridge",
}


def center(y: np.ndarray) -> np.ndarray:
    return y - y.mean(-1, keepdims=True)


@dataclass
class Observations:
    raw: np.ndarray
    normalized: np.ndarray
    log: np.ndarray
    direct: np.ndarray
    scale: np.ndarray
    floor: np.ndarray
    sd: np.ndarray


def observations(values: np.ndarray, valid: np.ndarray) -> Observations:
    raw = np.where(valid, values, np.nan).astype(float)
    count = valid.sum(1)

    def deviations(x):
        return x - (np.nansum(x, axis=1) / np.maximum(count, 1))[:, None]

    delta = deviations(raw)
    sd = np.sqrt(np.nansum(delta**2, axis=1) / np.maximum(count, 1))
    scale = np.maximum(sd, EPS_SCALE)
    counts = valid.reshape(-1, 8, 12).sum(2)
    means = np.nansum(raw.reshape(-1, 8, 12), axis=2) / np.maximum(counts, 1)
    offset = means.sum(1) / np.maximum((counts > 0).sum(1), 1)
    direct = np.where(counts > 0, means - offset[:, None], 0.0)
    direct[sd == 0] = 0
    return Observations(
        raw,
        delta / scale[:, None],
        deviations(np.log(raw + 1e-4)),
        direct,
        scale,
        sd < EPS_SCALE,
        sd,
    )


def observed(panel: prior.Panel) -> Observations:
    values = panel.x["open"][:, ::3]
    return observations(values, np.isfinite(values))


def design(
    panel: prior.Panel, obs: Observations, arm: str, train: np.ndarray
) -> np.ndarray:
    if arm in MATCHED:
        return panel.design(MATCHED[arm], train)
    return prior.impute({RAW: obs.raw, SCALE: obs.normalized, LOG: obs.log}[arm], train)


class Targets:
    def __init__(self, raw: np.ndarray, draws: np.ndarray, scale: np.ndarray):
        self.raw = raw[draws]
        self.relative = center(self.raw)
        self.normalized = self.relative / scale[None, :, None]

    def responses(self, arm: str) -> np.ndarray:
        if arm == CONTROL:
            return self.raw
        return self.normalized if arm == SCALE else self.relative


def weights(bases: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve each three-variable NNLS exactly by minimizing on every face."""
    x = bases.reshape(len(y), -1, 3)
    b = y.reshape(len(y), -1, 1)
    gram = x.transpose(0, 2, 1) @ x + ALPHA * np.eye(3)
    cross = x.transpose(0, 2, 1) @ b
    best = np.zeros(len(y))
    result = np.zeros((len(y), 3))
    for size in (1, 2, 3):
        for subset in combinations(range(3), size):
            rhs = cross[:, subset]
            w = np.linalg.solve(gram[:, subset][:, :, subset], rhs)
            gain = (w * rhs).sum((1, 2))
            take = (w >= 0).all((1, 2)) & (gain > best)
            best[take] = gain[take]
            result[take] = 0
            result[np.ix_(take, subset)] = w[take, :, 0]
    return result
