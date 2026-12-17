"""CPU-only, question-only confirmation draw. No predictions or labels enter selection."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from behavioral_fingerprinting.decontamination import (
    _grams,
    _normalize,
    hashed_lexical_projection,
)

from pilot.audit_split import compare
from pilot.canaries import RENAMES
from pilot.custody import canonical, sha
from pilot.instances import groups, instance, instances, navigation
from pilot.legacy import previous
from pilot.panel import SOURCES, banks, questions, trajectory
from pilot.replay import read, screen_complete
from pilot.similarity import encoders, vectors
from pilot.split import Bank, order, spans
from reserved_data import PILOT, digest, release
from reserved_guard import PROSE, prompts

HERE = Path(__file__).parent
Record = dict[str, Any]
Texts = dict[str, list[str]]
Partition = dict[str, dict[str, list[int]]]


def development_prose() -> list[str]:
    tree = ast.parse((PILOT / "capture.py").read_text())
    (node,) = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "prose"
    ]
    result = list(ast.literal_eval(node))
    if len(result) != 4 or not all(isinstance(t, str) and t for t in result):
        raise ValueError("Unknown development passages")
    return result


def training_banks() -> Texts:
    from retention_bank import PROMPTS, SPENT_PROSE
    from retention_bank import PROSE as blueprint_prose

    return {
        "worked": [s for group in banks().values() for s in group],
        "development_prose": development_prose(),
        "spent_retention": [trajectory(i)[0] for i in range(449, 513)]
        + list(SPENT_PROSE),
        "frozen_vocabulary_retention": prompts() + list(PROSE),
        "blueprint_retention": list(PROMPTS.values()) + list(blueprint_prose),
    }


def features(text: str) -> set[tuple[Any, ...]]:
    return spans(text) | {("gram", *g) for g in _grams(_normalize(text))}


class Screen:
    def __init__(self, texts: list[str]):
        self.keys = set().union(*(features(t) for t in texts))
        self.lexical = np.stack([hashed_lexical_projection(t) for t in texts])
        self.dense = vectors(sorted(texts, key=len))

    def check(self, texts: list[str]) -> Record:
        lexical = np.stack([hashed_lexical_projection(t) for t in texts])
        return {
            "count": len(texts),
            "lexical": float((self.lexical @ lexical.T).max()),
            "dense": float((self.dense @ vectors(sorted(texts, key=len)).T).max()),
            "overlaps": sum(len(self.keys & features(t)) for t in texts),
        }


def clean(check: Record) -> bool:
    return bool(
        check["overlaps"] == 0
        and -1 <= check["lexical"] < 0.50
        and -1 <= check["dense"] < 0.50
    )


def panel(texts: Texts, partition: Partition, split: Record, side: str) -> list[str]:
    return [
        texts[task][indices[i]]
        for task, subs in partition.items()
        for sub, indices in subs.items()
        for i in split[task][sub][side]
    ]


def draw(
    raw: Texts,
    partition: Partition,
    historical: Texts,
    failed: set[int],
    mbpp: list[str],
) -> tuple[Record, Record]:
    report = read(HERE / "results/prompt_screen.json")
    screen_complete(report)
    if raw.keys() != report.keys() or len(encoders()[2]) != 3:
        raise ValueError("Incomplete sources")
    for task, rows in raw.items():
        if (
            hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            != report[task]["input_sha256"]
        ):
            raise ValueError("Source drift")
    old = read(PILOT / "split.json")
    texts = {k: [instance(k, t) for t in v] for k, v in raw.items()}
    bbh = "leaderboard_bbh"
    texts[bbh] = instances(raw[bbh], partition[bbh])
    legacy = [
        navigation(t) if k == "navigate" else t
        for k, rows in historical.items()
        for t in rows
    ]
    opened = panel(texts, partition, old, "open")
    spent = panel(texts, partition, old, "reserved")
    bank = Bank(legacy + opened + spent)
    training = training_banks()
    complete = Screen([t for group in training.values() for t in group])
    old_mbpp = old["mbpp"]["mbpp"]
    release_bank = Bank([mbpp[i] for i in old_mbpp["open"] + old_mbpp["reserved"]])
    split: Record = {}
    eliminated: dict[str, dict[str, int]] = {}
    math = set(raw["math_500"])
    for task, subs in partition.items():
        split[task] = {}
        for sub, indices in subs.items():
            prior = old[task][sub]
            reason = eliminated[sub] = {
                "prior": 0,
                "canary": 0,
                "math_500": 0,
                "reference": 0,
                "features": 0,
                "similarity": 0,
                "release": 0,
                "training": 0,
            }
            selected: list[int] = []
            split[task][sub] = {"open": prior["open"], "reserved": selected}
            for local in order(task, len(indices)):
                if len(selected) == len(prior["open"]):
                    break
                i = indices[local]
                if local in prior["open"] + prior["reserved"]:
                    reason["prior"] += 1
                    continue
                if i == RENAMES[task][0]:
                    reason["canary"] += 1
                    continue
                if task == "minerva_math" and raw[task][i] in math:
                    reason["math_500"] += 1
                    continue
                if task == "bigcodebench" and i in failed:
                    reason["reference"] += 1
                    continue
                text = texts[task][i]
                if not bank.keys.isdisjoint(spans(text)):
                    reason["features"] += 1
                    continue
                if not bank.clean(text, vectors([text])):
                    reason["similarity"] += 1
                    continue
                if task == "mbpp" and (
                    raw[task][i].strip() not in mbpp[i]
                    or not release_bank.clean(mbpp[i], vectors([mbpp[i]]))
                    or not clean(complete.check([mbpp[i]]))
                ):
                    reason["release"] += 1
                    continue
                if clean(complete.check([raw[task][i]])):
                    selected.append(local)
                else:
                    reason["training"] += 1
        print(task, sum(len(r["reserved"]) for r in split[task].values()), flush=True)
    print("Hard IDs", split["bigcodebench"], flush=True)
    held = panel(texts, partition, split, "reserved")
    held_raw = panel(raw, partition, split, "reserved")
    opened_raw = panel(raw, partition, old, "open")
    checks: Record = {}
    for name, group in training.items():
        screen = Screen(group)
        checks[name] = {
            "sha256": digest(group),
            "size": len(group),
            "open": screen.check(opened_raw),
            "reserved": screen.check(held_raw),
        }
        if not all(clean(checks[name][side]) for side in ("open", "reserved")):
            raise ValueError("Training overlap: " + name)
    fresh = training.pop("blueprint_retention")
    retention = Screen(
        [t for group in training.values() for t in group]
        + legacy
        + panel(raw, partition, old, "reserved")
    ).check(fresh)
    if len(set(fresh)) != 68 or not clean(retention):
        raise ValueError(f"Reused retention material {retention}")
    return split, {
        "split_sha256": digest(split),
        "excluded_before_quota": eliminated,
        "prior_sha256": sha(PILOT / "split.json"),
        "legacy_sha256": digest(historical),
        "screened": sum(map(len, raw.values())),
        "tokenizers": 3,
        "counts": {
            k: {
                s: {side: len(ids) for side, ids in row.items()} for s, row in v.items()
            }
            for k, v in split.items()
        },
        "cross_split": compare(opened, held),
        "cross_version": compare(legacy, held),
        "spent": compare(spent, held),
        "mbpp_release": compare(
            [mbpp[i] for i in old_mbpp["open"] + old_mbpp["reserved"]],
            [mbpp[i] for i in split["mbpp"]["mbpp"]["reserved"]],
        ),
        "screens": checks,
        "fresh_retention": retention,
    }


def main() -> None:
    import sys

    from pilot.custody import B

    sys.path.insert(1, str(HERE.parent / B))
    refs = read(HERE / "results/hard_references.json")
    raw = {k: list(questions(k, v)) for k, v in read(SOURCES).items()}
    split, audit = draw(
        raw,
        groups(raw),
        previous(raw),
        set(refs["excluded_indices"]),
        [json.loads(row)["prompt"] for row in release("mbpp")],
    )
    if canonical(split) != (HERE / "split.json").read_bytes() or audit != read(
        HERE / "results/confirmation_audit.json"
    ):
        raise ValueError("Confirmation draw drift")
    print("Confirmation draw verified.")


if __name__ == "__main__":
    main()
