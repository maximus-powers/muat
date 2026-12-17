"""Independently recheck published split indices using only prompt fields."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .canaries import RENAMES
from .custody import canonical, sha
from .instances import groups, instance, instances, navigation
from .legacy import previous
from .panel import SOURCES, banks, questions
from .replay import read, screen_complete
from .similarity import encoders, vectors, windows
from .split import spans

HERE = Path(__file__).parent


def compare(left: list[str], right: list[str]) -> dict[str, Any]:
    seen: set[tuple[Any, ...]] = set()
    for text in left:
        seen.update(spans(text))
    for text in right:
        overlap = seen.intersection(spans(text))
        if overlap:
            raise ValueError(f"Shared instance features: {len(overlap)}")
    a = vectors(sorted(left, key=len))
    b = vectors(sorted(right, key=len))
    maximum = float((a @ b.T).max())
    if not -1 <= maximum < 0.85:
        raise ValueError("Semantic overlap")
    return {
        "left": len(left),
        "right": len(right),
        "exact": 0,
        "token8": 0,
        "word8": 0,
        "verbatim50": 0,
        "ast": 0,
        "max_cosine": maximum,
    }


def audit() -> dict[str, Any]:
    report = read(HERE.parents[0] / "results/prompt_screen.json")
    screen_complete(report)
    prompts = {k: list(questions(k, v)) for k, v in read(SOURCES).items()}
    bank = [t for group in banks().values() for t in group]
    for task, rows in prompts.items():
        if (
            hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            != report[task]["input_sha256"]
        ):
            raise ValueError("Wrong prompts")
    for tok in encoders()[2]:
        keys = windows(tok, bank)
        for rows in prompts.values():
            for start in range(0, len(rows), 128):
                if not keys.isdisjoint(windows(tok, rows[start : start + 128])):
                    raise ValueError("Shared bank tokens")
    old = previous(prompts)
    legacy = [
        navigation(t) if k == "navigate" else t for k, rows in old.items() for t in rows
    ]
    partition = groups(prompts)
    bbh = "leaderboard_bbh"
    prompts[bbh] = instances(prompts[bbh], partition[bbh])
    split = read(HERE / "split.json")
    if split.keys() != partition.keys():
        raise ValueError("Missing tasks")
    sides: dict[str, list[str]] = {"open": [], "reserved": []}
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for task, subs in partition.items():
        if subs.keys() != split[task].keys():
            raise ValueError("Subtask mismatch")
        counts[task] = {}
        for sub, ids in subs.items():
            row = split[task][sub]
            if set(row) != sides.keys():
                raise ValueError("Wrong splits")
            counts[task][sub] = {}
            for side, values in row.items():
                if (
                    len(values) != len(set(values))
                    or len(values) > 8
                    or not values
                    and task != bbh
                ):
                    raise ValueError("Invalid split size")
                counts[task][sub][side] = len(values)
                for local in values:
                    if type(local) is not int or not 0 <= local < len(ids):
                        raise ValueError("Invalid source index")
                    i = ids[local]
                    raw = prompts[task][i]
                    if i == RENAMES[task][0] or (
                        task == "minerva_math" and raw in prompts["math_500"]
                    ):
                        raise ValueError("Forbidden question")
                    sides[side].append(instance(task, raw))
    return {
        "split_sha256": sha(HERE / "split.json"),
        "legacy_sha256": hashlib.sha256(canonical(old)).hexdigest(),
        "legacy_counts": {k: len(v) for k, v in old.items()},
        "counts": counts,
        "worked_bank_token8": 0,
        "tokenizers": 3,
        "screened": sum(map(len, prompts.values())),
        "cross_version": compare(legacy, sides["open"] + sides["reserved"]),
        "cross_split": compare(sides["open"], sides["reserved"]),
    }


if __name__ == "__main__":
    result = audit()
    (HERE.parent / "results/split_audit.json").write_bytes(canonical(result))
    print(result["cross_version"], result["cross_split"])
