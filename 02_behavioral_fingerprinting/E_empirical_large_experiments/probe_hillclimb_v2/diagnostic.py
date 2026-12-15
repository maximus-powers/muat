"""Freeze development choices before opening the four-family test split."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from behavioral_fingerprinting import readout_hillclimb as readout
from behavioral_fingerprinting.probe_saturation import (
    contrasts,
    lineage_draws,
)
from study_data import (
    HERE,
    PANEL_SHA,
    RESPONSE_SHA,
    SUMMARY_SHA,
    disk_guard,
    load_rows,
    panel,
    sha,
    verified,
)

CONFIG = HERE.parents[1] / "behavioral-fingerprinting/configs/readout_hillclimb.json"
RULES = json.loads(CONFIG.read_text())
SEED = RULES["seed"]
COHORTS = ("full", "parent_deduplicated")


def partition(families: np.ndarray) -> tuple[list, list]:
    counts = Counter(families.tolist())
    if len(counts) != 16:
        raise ValueError("Expected 16 families")
    options = list(combinations(sorted(counts), 4))
    random.Random(SEED).shuffle(options)
    held = min(
        options, key=lambda s: abs(sum(counts[f] for f in s) - len(families) / 4)
    )
    return sorted(set(counts) - set(held)), list(held)


def retrieval(pred, y, groups, parents, held):
    """Match predicted profiles against the entire cohort, including training distractors."""

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15)

    hits = {f"{name}@{k}": [] for name in ("model", "lineage") for k in (1, 5)}
    for mask in (
        [held] if held is not None else [groups == f for f in np.unique(groups)]
    ):
        mean = y[~mask].mean(0)
        scores = unit(pred[mask] - mean) @ unit(y - mean).T
        order = np.argsort(-scores, axis=1, kind="stable")
        for k in (1, 5):
            top = order[:, :k]
            hits[f"model@{k}"].extend((top == np.flatnonzero(mask)[:, None]).any(1))
            hits[f"lineage@{k}"].extend((parents[top] == parents[mask, None]).any(1))
    return {name: float(np.mean(values)) for name, values in hits.items()}


def reliability(accuracy, halves):
    def corr(a, b):
        if min(a.std(), b.std()) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "mean": float(accuracy.mean()),
        "above_chance": float(accuracy.mean() - 0.25),
        "domain_means": accuracy.mean(0).tolist(),
        "split_half_overall": corr(*halves.mean(1).T),
        "split_half_by_domain": [corr(*pair.T) for pair in halves.transpose(1, 0, 2)],
    }


class Cohort:
    def __init__(self, rows, bank):
        self.families = np.array([row["model_type"] for row in rows])
        self.parents = np.array([row["parent_lineage_id"] for row in rows])
        self.counts = np.array([row["parameters"] for row in rows])
        loss = load_rows(rows)
        answers = np.array([item["target"] for item in bank["items"]])
        self.responses, self.halves = readout.targets(loss, answers)
        ids = np.array(bank["observation_orders"][0])
        self.raw = contrasts(loss[:, ids])
        obs = np.sort(ids)
        self.designs = {
            "raw": self.raw.reshape(len(rows), -1),
            "blind": readout.features(loss[:, obs]),
            "calibrated": readout.features(loss[:, obs], answers[obs]),
        }
        self.order = lru_cache(None)(self._order)

    def _order(self, train, method):
        return readout.panel_order(self.raw[list(train)], method)

    def fit(self, name, arm, draws=None, held=None):
        feature, kind = arm.split("/")

        def design(train):
            if feature in self.designs:
                return self.designs[feature]
            method, k = feature.split("_")
            order = (
                np.arange(512)
                if method == "random"
                else self.order(tuple(train), method)
            )
            return self.raw[:, order[: int(k)]].reshape(len(self.raw), -1)

        y = self.responses[name]
        return readout.evaluate(design, kind, y, self.families, draws, held)

    def report(self, name, fit, held=None):
        y = self.responses[name]
        ratios = {}
        for family in np.unique(self.families if held is None else self.families[held]):
            mask = self.families == family
            train = ~mask if held is None else ~held
            base = np.square(y[mask] - y[train].mean(0)).sum()
            ratios[str(family)] = float(
                1 - np.square(y[mask] - fit.predicted[mask]).sum() / base
            )
        result = {
            "r2": float(fit.scores[0]),
            "parameters": fit.parameters,
            "macro_family_r2": float(np.mean(list(ratios.values()))),
            "by_family": ratios,
        }
        if name.startswith("T3"):
            result["recall"] = retrieval(
                fit.predicted, y, self.families, self.parents, held
            )
        return result

    def diagnostics(self):
        return reliability(self.responses["T1_accuracy_8d"], self.halves)


def arms():
    yield RULES["baseline"]
    yield "blind/ridge"
    yield RULES["calibrated_diagnostic"]
    for kind in RULES["readouts"][1:]:
        for feature in ("raw", "blind"):
            yield f"{feature}/{kind}"
    for method in RULES["panels"]:
        for k in RULES["sizes"]:
            yield f"{method}_{k}/ridge"


def candidates():
    # At 512 all panel permutations are the identical design up to column order.
    return [
        a for a in arms() if a != RULES["calibrated_diagnostic"] and "_512/" not in a
    ]


def permutation_tests(cohort):
    draws = lineage_draws(cohort.counts, SEED, RULES["draws"])

    def test(stat):
        exceed = int((stat[1:] >= stat[0]).sum())
        return {"r2": float(stat[0]), "exceed": exceed, "p": (1 + exceed) / len(stat)}

    results = {}
    for name in cohort.responses:
        fits = {}
        for arm in candidates():
            disk_guard()
            if arm.endswith("/pls"):
                print("refitting", name, arm, flush=True)
            fits[arm] = cohort.fit(name, arm, draws)
        nested, selected = readout.nested_search(fits, cohort.families)
        scores = {arm: fit.scores for arm, fit in fits.items()}
        best = np.max(list(scores.values()), axis=0)
        results[name] = {
            "baseline": test(scores[RULES["baseline"]]),
            "max_over_blind_arms": test(best),
            "nested": test(nested.scores),
            "nested_selected": selected[:, 0].tolist(),
            "null_choices": [dict(Counter(row.tolist())) for row in selected[:, 1:]],
            "representative_winner": max(scores, key=lambda key: scores[key][0]),
        }
        print(name, results[name], flush=True)
    return results


def development(rows, bank):
    cohort = Cohort(rows, bank)
    results, diagnostics = {}, {}
    for name in cohort.responses:
        fits = {arm: cohort.fit(name, arm) for arm in arms()}
        nested, selections = readout.nested_search(
            {arm: fits[arm] for arm in candidates()}, cohort.families
        )
        ladder = {arm: cohort.report(name, fit) for arm, fit in fits.items()}
        diagnostics[name] = ladder.pop(RULES["calibrated_diagnostic"])
        winner = max(candidates(), key=lambda a: ladder[a]["r2"])
        results[name] = {
            "winner": winner,
            "ladder": ladder,
            "nested": cohort.report(name, nested),
            "nested_selected": dict(
                zip(
                    np.unique(cohort.families).tolist(),
                    selections[:, 0].tolist(),
                    strict=True,
                )
            ),
        }
        print("development", name, winner, ladder[winner]["r2"], flush=True)
    first = {}
    for row in sorted(rows, key=lambda row: row["index"]):
        first.setdefault(row["parent_lineage_id"], row)
    reps = list(first.values())
    return {
        "n": len(rows),
        "accuracy": cohort.diagnostics(),
        "targets": results,
        "answer_key_diagnostic": diagnostics,
        "allowed_indices": [row["index"] for row in rows],
        "representatives": [row["index"] for row in reps],
        "strata": [
            [reps[i]["index"] for i in ids]
            for ids in np.array_split(
                np.argsort([row["parameters"] for row in reps], kind="stable"), 3
            )
        ],
        "permutations": permutation_tests(Cohort(reps, bank)),
    }


def check_second_freeze(folder, dev, locked):
    path = folder / "dev_2b_freeze_manifest.json"
    digest = path.with_suffix(".sha256").read_text().split()[0]
    frozen = verified(path, digest)
    protocol = frozen.get("protocol", {})
    if (
        protocol.get("development") != dev
        or protocol.get("lockbox") != locked
        or protocol.get("responses_sha256") != RESPONSE_SHA
        or not frozen.get("cohorts")
    ):
        raise ValueError("Second freeze must bind matching inputs, split and choices")
    return digest


def score(rows, bank, locked, choices):
    """Use frozen choices for the lockbox and reselect for each 16-family fold."""
    cohort = Cohort(rows, bank)
    mask = np.isin(cohort.families, locked)
    result = {"accuracy": cohort.diagnostics(), "lockbox": {}, "nested_lofo": {}}
    for name, choice in choices.items():
        disk_guard()
        result["lockbox"][name] = {
            arm: cohort.report(name, cohort.fit(name, arm, held=mask), mask)
            for arm in dict.fromkeys([RULES["baseline"], choice["winner"]])
        }
        fits = {arm: cohort.fit(name, arm) for arm in candidates()}
        nested, selected = readout.nested_search(fits, cohort.families)
        result["nested_lofo"][name] = {
            "baseline": cohort.report(name, fits[RULES["baseline"]]),
            "nested": cohort.report(name, nested),
            "selected": selected[:, 0].tolist(),
        }
    first = {}
    for row in sorted(rows, key=lambda r: r["index"]):
        first.setdefault(row["parent_lineage_id"], row)
    reps = Cohort(list(first.values()), bank)
    result["lofo_parent_permutations"] = permutation_tests(reps)
    return result


def sources():
    paths = [
        Path(__file__),
        HERE / "study_data.py",
        Path(readout.__file__),
        Path(readout.__file__).with_name("probe_saturation.py"),
        CONFIG,
    ]
    return {p.name: sha(p) for p in paths}


def save(path, data):
    disk_guard()
    with path.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print(path.name, sha(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "score"])
    parser.add_argument("--unseal-after-2b-freeze", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.phase == "score" and not args.unseal_after_2b_freeze:
        parser.error(
            "Scoring requires --unseal-after-2b-freeze and both verified freezes"
        )
    torch.set_num_threads(4)
    rows, bank, summary = panel()
    dev, locked = partition(np.array([row["model_type"] for row in rows]))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "dev_2a_freeze_manifest.json"
    checksum = manifest.with_suffix(".sha256")
    protocol = {
        "phase": "dev_only",
        "primary": {
            "target": "T1_accuracy_8d",
            "k": 512,
            "arm": "raw/ridge",
            "cohort": "parent_deduplicated",
            "metric": "pooled_grouped_r2",
        },
        "exclusions": "24 nonaccepted records per pinned panel; four entire families withheld from development",
        "development": dev,
        "lockbox": locked,
        "seed": SEED,
        "responses_sha256": RESPONSE_SHA,
        "panel_sha256": PANEL_SHA,
        "summary_sha256": SUMMARY_SHA,
        "sources": sources(),
        "rules": RULES,
    }
    orders = {key: summary[key]["orders"][0] for key in COHORTS}
    if args.phase == "develop":
        if manifest.exists() or checksum.exists():
            raise FileExistsError(manifest)
        choices = {}
        for key, ids in orders.items():
            subset = [rows[i] for i in ids if rows[i]["model_type"] in dev]
            choices[key] = development(subset, bank)
        save(manifest, {"protocol": protocol, "cohorts": choices})
        checksum.write_text(f"{sha(manifest)}  {manifest.name}\n")
    else:
        second = check_second_freeze(args.output, dev, locked)
        frozen = verified(manifest, checksum.read_text().split()[0])
        if frozen["protocol"] != protocol:
            raise ValueError("Frozen inputs or code changed")
        result = args.output / "results.json"
        if result.exists():
            raise FileExistsError(result)
        with (args.output / "score_started.sha256").open("x") as handle:
            handle.write(f"{sha(manifest)}  {manifest.name}\n")
        reports = {}
        for key, ids in orders.items():
            reports[key] = score(
                [rows[i] for i in ids], bank, locked, frozen["cohorts"][key]["targets"]
            )
        save(
            result,
            {
                "freeze_sha256": sha(manifest),
                "second_freeze_sha256": second,
                "cohorts": reports,
            },
        )


if __name__ == "__main__":
    main()
