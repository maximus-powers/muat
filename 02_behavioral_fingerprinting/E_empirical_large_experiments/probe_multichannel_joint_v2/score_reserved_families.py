"""One paired follow-up, conditional on the development fits."""

import json

import numpy as np
import protocol
from channels import (
    CONTROL,
    OPEN,
    PRIMARY,
    SENSITIVITY,
    Panel,
    arms,
    load_panel,
    support,
    supports,
)
from grouped import GRID, operators, permutations, pvalue
from joint_unseal_verifier import start
from protocol import COHORTS, START, Study, production, require, save, sha


def metrics(y: np.ndarray, pred: np.ndarray, mean: np.ndarray) -> dict:
    base = np.square(y - mean).sum()
    require(base > 0, "Undefined reserved R2")
    norms = np.linalg.norm(y, axis=1) * np.linalg.norm(pred, axis=1)
    return {
        "r2": float(1 - np.square(y - pred).sum() / base),
        "mae": float(np.abs(y - pred).mean()),
        "cosine": float(((y * pred).sum(1) / np.maximum(norms, 1e-15)).mean()),
    }


def report(
    y: np.ndarray,
    pred: np.ndarray,
    mean: np.ndarray,
    groups: np.ndarray,
    reps: list[int],
    draws: np.ndarray,
) -> dict:
    by_family = {}
    for family in np.unique(groups):
        mask = groups == family
        by_family[str(family)] = metrics(y[mask], pred[mask], mean)
    macro = {
        key: float(np.mean([m[key] for m in by_family.values()]))
        for key in ("r2", "mae", "cosine")
    }
    truth, predicted = y[reps], pred[reps]
    base = np.square(truth - mean).sum()
    require(base > 0, "Constant representative target")
    errors = np.square(truth[:, None, :] - predicted).sum(2)
    scores = 1 - errors[draws, np.arange(len(reps))].sum(1) / base
    return {
        "pooled": metrics(y, pred, mean),
        "macro_family": macro,
        "by_family": by_family,
        "permutation": pvalue(scores),
    }


def score_targets(
    panel: Panel, dev: dict, choices: dict, ids: list[int], scope: dict, seed: int
) -> dict:
    held = scope["allowed_indices"]
    if (
        scope["status"] == "unavailable"
        or not ids
        or any(f.get("status") == "unavailable" for f in choices.values())
    ):
        return {name: {"status": "unavailable"} for name in choices}
    part = panel.subset(ids + held, choices)
    train, test = np.arange(len(ids)), np.arange(len(ids), len(ids) + len(held))
    reps = scope["representatives"]
    draws = permutations(reps, scope["strata"], seed, protocol.DRAWS)
    positions = [held.index(i) for i in reps]
    targets = {}
    for name, selection in choices.items():
        y = part.y[name].astype(float)
        mean = y[train].mean(0)
        comparisons = arms(dev, name) | {
            "wave2b": selection["winner"],
            CONTROL: CONTROL,
        }
        predictions = {}
        targets[name] = {}
        for label, arm in comparisons.items():
            penalty = selection["ladder"][arm]["penalty"]
            if arm not in predictions:
                h = operators(part, arm, train, test)
                predictions[arm] = h[np.flatnonzero(GRID == penalty)[0]] @ y[train]
            targets[name][label] = {
                "arm": arm,
                "penalty": penalty,
                **report(
                    y[test], predictions[arm], mean, part.groups[test], positions, draws
                ),
            }
    return targets


def cohort(
    data: Study, panel: Panel, dev: dict, frozen: dict, held: list[int], seed: int
) -> dict:
    b1 = support(data.rows, panel.meta, held, "b1")
    choices = {k: v for k, v in frozen["targets"].items() if k not in OPEN}
    targets = score_targets(panel, dev, choices, dev["allowed_indices"], b1, seed)
    scopes = supports(data.rows, panel.meta, held)
    result = {
        "targets": targets,
        "reserved_indices": held,
        "representatives": b1["representatives"],
        "strata": b1["strata"],
        "open_support": scopes,
    }
    if SENSITIVITY in frozen:
        scopes.setdefault(SENSITIVITY, scopes[PRIMARY])
    for mode, scope in scopes.items():
        train = frozen["open_support"].get(mode, frozen["open_support"][PRIMARY])
        selections = frozen.get(mode, frozen["targets"])
        scores = score_targets(
            panel,
            dev,
            {k: selections[k] for k in OPEN},
            train["allowed_indices"],
            scope,
            seed,
        )
        if mode == PRIMARY:
            targets.update(scores)
        else:
            result[mode] = scores
    return result


def score(data: Study) -> dict:
    inputs, first, second, proof = start(data)
    raw = (data.output / START).read_bytes()
    require(json.loads(raw)["inputs"] == inputs, "Joint inputs changed")
    save(data.output / "joint_score_claim.json", {"start_sha256": sha(raw)})
    panel = load_panel(data, proof, data.orders["full"])
    results = {
        "scope": "B1 previously evaluated all 16 families. Four were reserved for this paired follow-up.",
        "start_sha256": sha(raw),
        "cohorts": {
            key: cohort(
                data,
                panel,
                first["cohorts"][key],
                second["cohorts"][key],
                inputs["reserved"][key],
                first["protocol"]["seed"],
            )
            for key in COHORTS
        },
    }
    save(data.output / "joint_results.json", results)
    return results


if __name__ == "__main__":
    score(production())
