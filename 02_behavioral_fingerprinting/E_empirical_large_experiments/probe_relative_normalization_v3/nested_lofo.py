"""Evaluate a family split once per excluded set, in order of decreasing depth."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import relative_models as m
from dev_inputs import prior, require


@dataclass
class Evaluation:
    pred: dict
    reference: np.ndarray
    truth: np.ndarray
    folds: dict
    penalties: dict
    final_weights: list
    identity_error: float

    def scores(self) -> dict:
        base = np.square(self.truth - self.reference).sum((1, 2))
        require((base > 0).all(), "Undefined reference")
        return {
            a: 1 - np.square(v - self.truth).sum((1, 2)) / base
            for a, v in self.pred.items()
        }


def apply_grid(h: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Columns contain individual draws and domains. No label enters H."""
    rhs = y.transpose(1, 0, 2).reshape(y.shape[1], -1)
    values = h.reshape(-1, len(rhs)) @ rhs
    return values.reshape(len(h), h.shape[1], len(y), 8).transpose(0, 2, 1, 3)


def evaluate(panel: prior.Panel, draws: np.ndarray) -> Evaluation:
    obs = m.observed(panel)
    targets = m.Targets(panel.y["open_domain"], draws, obs.scale)
    y = targets.relative
    families, group = np.unique(panel.groups, return_inverse=True)
    require(len(families) >= 4, "Need at least four families")
    require(
        np.array_equal(draws[0], np.arange(len(group))), "First draw must be observed"
    )
    risk = {}
    # oof[f] covers only the training rows of outer fold f. The unused slice stays NaN.
    oof = np.full((len(families), *y.shape, 3), np.nan)
    pred = {a: np.empty_like(y) for a in (*m.ARMS, *m.BASES[1:])}
    pred[m.DIRECT][:] = obs.direct
    ref = np.empty_like(y)
    final_losses = {a: np.zeros(len(m.GRID)) for a in m.RIDGES}
    folds = {}
    error = 0.0
    for depth in (3, 2, 1):
        # At depth three, validate each excluded family for the other two.
        # At depth two, tune the outer fit and emit fully nested OOF predictions.
        # At depth one, score the outer fold and tune the final development fit.
        for held in combinations(range(len(families)), depth):
            excluded = np.isin(group, held)
            train, test = np.flatnonzero(~excluded), np.flatnonzero(excluded)
            if depth == 1:
                family = str(families[held[0]])
                ref[:, test] = y[:, train].mean(1, keepdims=True)
                folds[family] = {
                    "train_floor_hits": int(obs.floor[train].sum()),
                    "test_floor_hits": int(obs.floor[test].sum()),
                    "penalties": {},
                }
            for arm in m.BASES if depth == 3 else m.RIDGES:
                if arm != m.CONTROL:
                    h = m.operators(m.design(panel, obs, arm, train), train, test)
                    if arm == m.OPEN:
                        open_h = h
                else:
                    h = open_h
                    diff = m.center(h @ targets.raw[0, train]) - h @ y[0, train]
                    error = max(error, float(np.abs(diff).max()))
                    require(error < 1e-11, "Centering identity failed")
                grid = apply_grid(h, targets.responses(arm)[:, train])
                if arm == m.SCALE:
                    grid = m.center(grid * obs.scale[test, None])
                truth = targets.raw if arm == m.CONTROL else y
                if depth > 1:
                    for validation in held:
                        subset = tuple(g for g in held if g != validation)
                        mask = group[test] == validation
                        loss = np.square(grid[:, :, mask] - truth[:, test[mask]]).sum(
                            (2, 3)
                        )
                        key = (subset, arm)
                        if key in risk:
                            risk[key] += loss
                        else:
                            risk[key] = loss
                else:
                    final_losses[arm] += np.square(grid[:, 0] - truth[0, test]).sum(
                        (1, 2)
                    )
                if depth == 3 or (depth == 2 and arm not in m.BASES):
                    continue
                best = risk.pop((held, arm)).argmin(0)
                chosen = grid[best, np.arange(len(draws))]
                if depth == 2:
                    for outer in held:
                        mask = group[test] != outer
                        block = oof[outer, ..., m.BASES.index(arm)]
                        block[:, test[mask]] = chosen[:, mask]
                else:
                    folds[family]["penalties"][arm] = float(m.GRID[best[0]])
                    pred[arm][:, test] = (
                        m.center(chosen) if arm == m.CONTROL else chosen
                    )
            if depth == 1:
                inner = oof[held[0]][:, train]
                require(np.isfinite(inner).all(), "Missing OOF prediction")
                w = m.weights(inner, y[:, train])
                folds[family]["weights"] = w[0].tolist()
                bases = np.stack([pred[a][:, test] for a in m.BASES], axis=-1)
                pred[m.STACK][:, test] = np.einsum("dijk,dk->dij", bases, w)
    base_oof = np.stack([pred[a][:1] for a in m.BASES], axis=-1)
    final = m.weights(base_oof, y[:1])[0]
    penalties = {a: float(m.GRID[v.argmin()]) for a, v in final_losses.items()}
    return Evaluation(
        {a: pred[a] for a in m.ARMS}, ref, y, folds, penalties, final.tolist(), error
    )
