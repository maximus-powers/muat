"""One paired follow-up, conditional on the development fits."""

import json

import numpy as np
import protocol
from channels import Panel, arms, load_panel
from grouped import GRID, operators, permutations, pvalue
from joint_unseal_verifier import lock, verify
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


def cohort(
    data: Study, panel: Panel, dev: dict, frozen: dict, held: list[int], seed: int
) -> dict:
    ids = dev["allowed_indices"]
    part = panel.subset(ids + held)
    train, test = np.arange(len(ids)), np.arange(len(ids), len(ids) + len(held))
    parents = {}
    for i in sorted(held):
        parents.setdefault(data.rows[i]["parent_lineage_id"], i)
    reps = list(parents.values())
    sizes = sorted(reps, key=lambda i: data.rows[i]["parameters"])
    strata = [a.tolist() for a in np.array_split(sizes, 3)]
    draws = permutations(reps, strata, seed, protocol.DRAWS)
    positions = [held.index(i) for i in reps]
    targets = {}
    for name, selection in frozen["targets"].items():
        y = part.y[name].astype(float)
        mean = y[train].mean(0)
        choices = arms(dev, name) | {"wave2b": selection["winner"]}
        predictions = {}
        targets[name] = {}
        for label, arm in choices.items():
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
    return {
        "targets": targets,
        "reserved_indices": held,
        "representatives": reps,
        "strata": strata,
    }


def score(data: Study) -> dict:
    with lock(data):
        raw = (data.output / START).read_bytes()
        inputs, first, second, proof = verify(data)
        require(json.loads(raw)["inputs"] == inputs, "Joint inputs changed")
        save(data.output / "joint_score_claim.json", {"start_sha256": sha(raw)})
        panel = load_panel(data, proof, data.orders["full"])
        results = {
            "scope": "Reserved for this paired follow-up. Wave-0 B1 evaluated all "
            "16 families, so this is not a fresh cohort.",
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
