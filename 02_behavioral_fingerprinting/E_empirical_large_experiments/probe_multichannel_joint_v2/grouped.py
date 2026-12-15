"""Grouped inner and outer losses for fixed-design ridge and kernel smoothers."""

from dataclasses import dataclass, field

import numpy as np
from behavioral_fingerprinting import readout_hillclimb as readout
from channels import ARMS, CONTROL, Panel, arms
from protocol import guard, require
from slice_metrics import family_macro, finite, metrics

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
    if scores.dtype == object and any(s is None for s in scores):
        finite([s for s in scores if s is not None])
        return {
            "r2": scores[0],
            **({"r2_reason": "zero_reference_sse"} if scores[0] is None else {}),
            "exceed": None,
            "p": None,
            "p_value": None,
            "p_value_reason": "undefined_statistic",
        }
    scores = np.asarray(scores, dtype=float)
    finite(scores)
    exceed = int((scores[1:] >= scores[0] - 1e-15).sum())
    p = (1 + exceed) / len(scores)
    return {"r2": float(scores[0]), "exceed": exceed, "p": p, "p_value": p}


def operators(
    panel: Panel, arm: str, train: np.ndarray, test: np.ndarray
) -> np.ndarray:
    kind = "ridge" if arm == CONTROL else arm.split("/")[1]
    require(kind in {"ridge", "cosine", "rbf"}, "Unsupported frozen readout")
    design = panel.design(arm, train)
    finite(design)
    h = readout._operators(design, train, test, kind, np.empty(0))
    finite(h)
    return h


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
    observed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=list
    )

    @classmethod
    def empty(cls, groups: int, draws: int) -> "Losses":
        return cls(*np.zeros((3, groups, draws)), np.zeros(len(GRID)))

    def add(
        self, fold: int, risks: np.ndarray, losses: np.ndarray, base: np.ndarray
    ) -> None:
        finite(risks, losses, base)
        best = risks.argmin(0)
        self.inner[fold] = risks.min(0)
        self.outer[fold] = losses[best, np.arange(len(best))]
        self.base[fold] = base
        self.grid_loss += losses[:, 0]

    def scores(self) -> np.ndarray:
        finite(self.base, self.outer)
        base = self.base.sum(0)
        valid = base > 0
        scores = 1 - self.outer.sum(0)[valid] / base[valid]
        finite(scores)
        if valid.all():
            return scores
        result = np.full(len(base), None, dtype=object)
        result[valid] = scores
        return result

    def report(self, groups: np.ndarray) -> dict:
        families = {
            group: metrics(*values)
            for group, values in zip(groups.tolist(), self.observed, strict=True)
        }
        pooled = metrics(*(np.vstack(v) for v in zip(*self.observed, strict=True)))
        # Use the same fold sums for ranking, reporting and permutation tests.
        pooled["r2"] = self.scores()[0]
        macro = family_macro(families)
        return {
            **pooled,
            **macro,
            "pooled_grouped_r2": pooled["r2"],
            "macro_family_r2": macro["macro_r2"],
            "by_family": {g: m["r2"] for g, m in families.items()},
            "by_family_metrics": families,
        }


def evaluate(panel: Panel, first: dict, draws: np.ndarray) -> dict:
    """Share only label-independent residual operators across targets and draws.

    For a prediction residual matrix R the SSE is tr(R' R Y Y'). Every
    permutation reindexes Y Y' and minimizes its own inner-fold loss.
    """
    n = len(panel.indices)
    finite(*panel.y.values())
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
        matrices, outer_ops = {}, {}
        for arm in dict.fromkeys(a for choices in fits.values() for a in choices):
            inner = np.zeros((len(GRID), n, n))
            for other in np.unique(panel.groups[train]):
                fit = train[panel.groups[train] != other]
                valid = train[panel.groups[train] == other]
                inner += quadratic(panel, arm, fit, valid)
            outer_ops[arm] = operators(panel, arm, train, test)
            outer = readout._quadratic(outer_ops[arm], train, test, n)
            matrices[arm] = np.vstack([inner, outer])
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
            y = panel.y[name].astype(float)
            # Compute the observed reference directly to avoid Gram cancellation.
            ref = y[train].mean(0)
            if np.all(y[train] == y[train[0]]):
                ref = y[train[0]]
            values[0, 0] = np.square(y[test] - ref).sum()
            if np.all(y == y[0]):
                values[0] = 0.0
            else:
                # Resolve ambiguous quadratic denominators without moving any
                # held-out label into the training loss calculation.
                for j in np.flatnonzero(values[0, 1:] <= 0) + 1:
                    permuted = y[draws[j]]
                    reference = permuted[train].mean(0)
                    values[0, j] = np.square(permuted[test] - reference).sum()
            for (arm, result), (risk, loss) in zip(
                choices.items(), errors, strict=True
            ):
                predictions = outer_ops[arm] @ y[train]
                finite(predictions)
                pred = predictions[risk[:, 0].argmin()].copy()
                loss[:, 0] = np.square(predictions - y[test]).sum((1, 2))
                result.observed.append(
                    (y[test], pred, np.broadcast_to(ref, pred.shape))
                )
                result.add(fold, risk, loss, values[0])
    return fits


def summarize(fits: dict[str, Losses], groups: np.ndarray) -> dict:
    risks = np.stack([fits[a].inner for a in ARMS])
    picks = risks.argmin(0)
    fold, draw = np.indices(picks.shape)
    errors = np.stack([fits[a].outer for a in ARMS])[picks, fold, draw]
    nested = Losses(risks.min(0), errors, fits[ARMS[0]].base, np.empty(0))
    nested.observed = [fits[ARMS[i]].observed[j] for j, i in enumerate(picks[:, 0])]
    scores = {a: f.scores() for a, f in fits.items()}
    defined = scores[ARMS[0]][0] is not None
    maxima = scores[ARMS[0]].copy()
    valid = nested.base.sum(0) > 0
    maxima[valid] = np.max([scores[a][valid] for a in ARMS], axis=0)
    return {
        "winner": max(ARMS, key=lambda a: scores[a][0]) if defined else None,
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
            "max_over_2b": pvalue(maxima),
        },
    }
