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
from joint_unseal_verifier import lock, start, verify
from protocol import COHORTS, START, Study, production, require, save, sha
from slice_metrics import family_macro, finite, metrics, unavailable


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
    macro = family_macro(by_family)
    macro["r2"] = macro["macro_r2"]
    for key in ("mae", "rmse", "cosine"):
        values = [m[key] for m in by_family.values()]
        macro[key] = float(np.mean(values)) if values and None not in values else None
    if macro["cosine"] is None:
        macro["cosine_reason"] = "zero_norm" if by_family else "empty_slice"

    pooled = metrics(y, pred, mean)
    truth, predicted = y[reps], pred[reps]
    representative = metrics(truth, predicted, mean)
    errors = np.square(truth[:, None, :] - predicted).sum(2)
    shuffled = errors[draws, np.arange(len(reps))].sum(1)
    finite(shuffled)
    # Identical predictions make every assignment equal, independent of sum order.
    if len(reps) and np.all(predicted == predicted[0]):
        shuffled.fill(shuffled[0])
    fixed = np.ones(len(y), dtype=bool)
    fixed[reps] = False
    for result, rows, offset in (
        (representative, truth, 0.0),
        (pooled, y, np.square(y[fixed] - pred[fixed]).sum()),
    ):
        base = np.square(rows - mean).sum()
        scores = (
            1 - (shuffled + offset) / base
            if base > 0
            else np.full(len(draws), None, dtype=object)
        )
        test = pvalue(scores)
        for key in ("exceed", "p", "p_value", "p_value_reason"):
            if key in test:
                result[key] = test[key]
    pooled["permutation_scope"] = "representatives_only_other_rows_fixed"
    return {
        "pooled": pooled,
        "macro_family": macro,
        "by_family": by_family,
        "permutation": representative,
    }


def score_targets(
    panel: Panel, dev: dict, choices: dict, ids: list[int], scope: dict, seed: int
) -> dict:
    held = scope["allowed_indices"]
    targets = {}
    active = {}
    for name, selection in choices.items():
        if selection.get("available") is False:
            targets[name] = unavailable(selection["reason"])
        elif not ids or not held:
            targets[name] = unavailable("empty_eligible_support")
        elif scope["status"] == "unavailable":
            targets[name] = unavailable("insufficient_eligible_families")
        else:
            active[name] = selection
    if not active:
        return targets
    part = panel.subset(ids + held, active)
    train, test = np.arange(len(ids)), np.arange(len(ids), len(ids) + len(held))
    reps = scope["representatives"]
    draws = permutations(reps, scope["strata"], seed, protocol.DRAWS)
    positions = [held.index(i) for i in reps]
    for name, selection in active.items():
        y = part.y[name].astype(float)
        finite(y)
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
    with lock(data):
        for name in (START, "joint_score_claim.json", "joint_results.json"):
            if (data.output / name).exists():
                raise FileExistsError(data.output / name)
        inputs, first, second, proof = verify(data)
        start(data, inputs)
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
