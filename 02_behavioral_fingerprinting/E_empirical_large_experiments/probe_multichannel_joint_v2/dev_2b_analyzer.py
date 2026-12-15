"""Freeze the development ladder without opening any reserved response."""

from dataclasses import replace

import numpy as np
import protocol
from archives import completion
from channels import OPEN, PRIMARY, SENSITIVITY, Panel, load_panel, supports
from grouped import evaluate, permutations, summarize
from protocol import COHORTS, FREEZE, Study, first_freeze, production, require, save
from slice_metrics import unavailable


def validate_dev(data: Study, first: dict) -> None:
    for key in COHORTS:
        cohort = first["cohorts"][key]
        ids = cohort["allowed_indices"]
        rows = [data.rows[i] for i in ids]
        families = {r["model_type"] for r in rows}
        require(families == set(first["protocol"]["development"]), "Wrong families")
        reps = {}
        for i in sorted(ids):
            reps.setdefault(data.rows[i]["parent_lineage_id"], i)
        require(list(reps.values()) == cohort["representatives"], "Wrong parents")
        ordered = sorted(reps.values(), key=lambda i: data.rows[i]["parameters"])
        require(
            [a.tolist() for a in np.array_split(ordered, 3)] == cohort["strata"],
            "Wrong strata",
        )


def fit_targets(panel: Panel, first: dict, seed: int, scope: dict, names: list) -> dict:
    ids = scope["allowed_indices"]
    reps = scope["representatives"]
    if not ids:
        return {name: unavailable("empty_eligible_support") for name in names}
    if len({panel.groups[panel.indices.index(i)] for i in ids}) < 3:
        return {name: unavailable("insufficient_eligible_families") for name in names}
    targets = {}
    for subset in [ids, reps] if len(ids) != len(reps) else [ids]:
        part = panel.subset(subset, names)
        sampled = len(subset) == len(reps)
        draws = (
            permutations(subset, scope["strata"], seed, protocol.DRAWS)
            if sampled
            else np.arange(len(ids))[None, :]
        )
        fits = evaluate(part, first, draws)
        for name, arms in fits.items():
            summary = summarize(arms, np.unique(part.groups))
            tests = summary.pop("permutations")
            if subset == ids:
                targets[name] = (
                    unavailable("undefined_pooled_dev_objective")
                    if summary["winner"] is None
                    else {"available": True, **summary}
                )
            if sampled and targets[name]["available"]:
                targets[name]["permutations"] = tests
                targets[name]["representative_ladder"] = summary["ladder"]
                targets[name]["representative_nested"] = summary["nested"]
    return targets


def report(panel: Panel, rows: dict, first: dict, seed: int) -> dict:
    ids = first["allowed_indices"]
    result = {k: first[k] for k in ("allowed_indices", "representatives", "strata")}
    scopes = supports(rows, panel.meta, ids)
    result["open_support"] = scopes
    primary = scopes[PRIMARY]
    if primary["allowed_indices"] == ids:
        targets = fit_targets(panel, first, seed, primary, list(protocol.TARGETS))
    else:
        targets = fit_targets(panel, first, seed, first, list(panel.y))
        targets.update(fit_targets(panel, first, seed, primary, OPEN))
    result["targets"] = targets
    if SENSITIVITY in scopes:
        result[SENSITIVITY] = fit_targets(panel, first, seed, scopes[SENSITIVITY], OPEN)
    return result


def develop(data: Study) -> dict:
    path = data.output / FREEZE
    side = path.with_suffix(".sha256")
    if path.exists() or side.exists() or (data.output / protocol.START).exists():
        raise FileExistsError(path)
    first = first_freeze()
    ids = first["cohorts"]["full"]["allowed_indices"]
    data = replace(data, rows={i: data.rows[i] for i in ids}, orders={})
    proof, binding = completion(data)
    validate_dev(data, first)
    panel = load_panel(data, proof, ids)
    frozen = {
        "protocol": data.protocol(first, binding),
        "cohorts": {
            k: report(panel, data.rows, first["cohorts"][k], first["protocol"]["seed"])
            for k in COHORTS
        },
    }
    checksum = save(path, frozen)
    with side.open("x") as handle:
        handle.write(f"{checksum}  {path.name}\n")
    return frozen


if __name__ == "__main__":
    develop(production(development=True))
