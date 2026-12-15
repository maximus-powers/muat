"""Grouped inner and outer losses for fixed-design ridge and kernel smoothers."""

from dataclasses import dataclass

import numpy as np
from behavioral_fingerprinting import readout_hillclimb as readout
from channels import ARMS, CONTROL, Panel, arms
from protocol import guard, require

GRID = readout.PENALTIES


def permutations(
    ids: list[int], strata: list[list[int]], seed: int, n: int
) -> np.ndarray:
    require(sorted(ids) == sorted(i for cell in strata for i in cell), "Invalid strata")
    cells = [[ids.index(i) for i in cell] for cell in strata]
    draws = np.tile(np.arange(len(ids)), (n + 1, 1))
    rng = np.random.default_rng(seed)
    for draw in draws[1:]:
        for cell in cells:
            draw[cell] = rng.permutation(cell)
    return draws


def pvalue(scores: np.ndarray) -> dict:
    exceed = int((scores[1:] >= scores[0]).sum())
    return {"r2": float(scores[0]), "exceed": exceed, "p": (1 + exceed) / len(scores)}


def operators(
    panel: Panel, arm: str, train: np.ndarray, test: np.ndarray
) -> np.ndarray:
    kind = "ridge" if arm == CONTROL else arm.split("/")[1]
    require(kind in {"ridge", "cosine", "rbf"}, "Unsupported frozen readout")
    return readout._operators(panel.design(arm, train), train, test, kind, np.empty(0))


def quadratic(
    panel: Panel, arm: str, train: np.ndarray, test: np.ndarray
) -> np.ndarray:
    h = operators(panel, arm, train, test)
    return readout._quadratic(h, train, test, len(panel.indices))


@dataclass
class Losses:
    inner: np.ndarray
    outer: np.ndarray
    base: np.ndarray
    grid_loss: np.ndarray

    @classmethod
    def empty(cls, groups: int, draws: int) -> "Losses":
        return cls(*np.zeros((3, groups, draws)), np.zeros(len(GRID)))

    def add(
        self, fold: int, risks: np.ndarray, losses: np.ndarray, base: np.ndarray
    ) -> None:
        best = risks.argmin(0)
        self.inner[fold] = risks.min(0)
        self.outer[fold] = losses[best, np.arange(len(best))]
        self.base[fold] = base
        self.grid_loss += losses[:, 0]

    def scores(self) -> np.ndarray:
        require(np.all(self.base.sum(0) > 0), "Constant target")
        return 1 - self.outer.sum(0) / self.base.sum(0)

    def report(self, groups: np.ndarray) -> dict:
        require(np.all(self.base[:, 0] > 0), "Undefined family R2")
        ratios = 1 - self.outer[:, 0] / self.base[:, 0]
        return {
            "pooled_grouped_r2": float(self.scores()[0]),
            "macro_family_r2": float(ratios.mean()),
            "by_family": dict(zip(groups.tolist(), ratios.tolist(), strict=True)),
        }


def evaluate(panel: Panel, first: dict, draws: np.ndarray) -> dict:
    """Share only label-independent residual operators across targets and draws.

    For a prediction residual matrix R the SSE is tr(R' R Y Y'). Every
    permutation reindexes Y Y' and minimizes its own inner-fold loss.
    """
    n = len(panel.indices)
    groups = np.unique(panel.groups)
    fits = {
        name: {
            arm: Losses.empty(len(groups), len(draws))
            for arm in [*arms(first, name).values(), *ARMS, CONTROL]
        }
        for name in panel.y
    }
    grams = {name: y.astype(float) @ y.astype(float).T for name, y in panel.y.items()}
    for fold, group in enumerate(groups):
        guard()
        train = np.flatnonzero(panel.groups != group)
        test = np.flatnonzero(panel.groups == group)
        average = np.full((1, len(test), len(train)), 1 / len(train))
        baseline = readout._quadratic(average, train, test, n)
        matrices = {}
        for arm in dict.fromkeys(a for choices in fits.values() for a in choices):
            inner = np.zeros((len(GRID), n, n))
            for other in np.unique(panel.groups[train]):
                fit = train[panel.groups[train] != other]
                valid = train[panel.groups[train] == other]
                inner += quadratic(panel, arm, fit, valid)
            matrices[arm] = np.vstack([inner, quadratic(panel, arm, train, test)])
        for name, choices in fits.items():
            q = np.vstack([baseline, *(matrices[arm] for arm in choices)])
            q = q.reshape(len(q), -1)
            gram = grams[name]
            values = np.empty((len(q), len(draws)))
            for start in range(0, len(draws), 128):
                ids = draws[start : start + 128]
                yy = gram[ids[:, :, None], ids[:, None, :]]
                values[:, start : start + len(ids)] = q @ yy.reshape(len(ids), -1).T
            errors = values[1:].reshape(len(choices), 2, len(GRID), -1)
            for result, (risk, loss) in zip(choices.values(), errors, strict=True):
                result.add(fold, risk, loss, values[0])
    return fits


def summarize(fits: dict[str, Losses], groups: np.ndarray) -> dict:
    risks = np.stack([fits[a].inner for a in ARMS])
    picks = risks.argmin(0)
    fold, draw = np.indices(picks.shape)
    errors = np.stack([fits[a].outer for a in ARMS])[picks, fold, draw]
    nested = Losses(risks.min(0), errors, fits[ARMS[0]].base, np.empty(0))
    scores = {a: f.scores() for a, f in fits.items()}
    return {
        "winner": max(ARMS, key=lambda a: scores[a][0]),
        "ladder": {
            a: f.report(groups)
            | {
                "penalty": float(GRID[f.grid_loss.argmin()]),
                "lofo_sse": f.grid_loss.tolist(),
            }
            for a, f in fits.items()
        },
        "nested": nested.report(groups),
        "nested_choices": np.array(ARMS)[picks[:, 0]].tolist(),
        "permutations": {
            "by_arm": {a: pvalue(s) for a, s in scores.items()},
            "nested": pvalue(nested.scores()),
            "max_over_2b": pvalue(np.max([scores[a] for a in ARMS], axis=0)),
        },
    }
