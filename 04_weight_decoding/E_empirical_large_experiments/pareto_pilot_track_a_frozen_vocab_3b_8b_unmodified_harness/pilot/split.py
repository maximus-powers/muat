"""Select paired upstream item IDs before reading responses, labels or metrics."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import _normalize, _syntax, _windows

from .canaries import RENAMES
from .custody import canonical
from .instances import groups, instance, instances, navigation
from .legacy import previous
from .panel import SOURCES, questions
from .replay import read
from .similarity import encoders, vectors

LIMIT = 0.85


def spans(text: str) -> set[tuple[Any, ...]]:
    norm = _normalize(text)
    out: set[tuple[Any, ...]] = {("exact", norm)}
    out.update(("verbatim", s) for s in _windows(norm))
    out.update(("ast", s) for s in _syntax(text))
    words = norm.split()
    out.update(("word", *words[i : i + 8]) for i in range(len(words) - 7))
    for k, tok in enumerate(encoders()[2]):
        ids = tok.encode(text, add_special_tokens=False)
        out.update((k, *ids[i : i + 8]) for i in range(len(ids) - 7))
    return out


class Bank:
    def __init__(self, texts: list[str]):
        self.keys = set().union(*(spans(t) for t in texts))
        self.emb = vectors(sorted(texts, key=len))

    def clean(self, text: str, embedding: torch.Tensor) -> bool:
        return float((self.emb @ embedding.T).max()) < LIMIT and self.keys.isdisjoint(
            spans(text)
        )


def order(task: str, n: int) -> list[int]:
    ids = list(range(n))
    if task == "mbpp":
        return [i for i in ids if i not in range(7, 13) and i != 0]
    if task in ("aime24", "aime25", "math_500"):
        random.Random(42).shuffle(ids)
    else:
        ids = ids[1:] + ids[:1]
    return ids


def choose(
    prompts: dict[str, list[str]], previous_texts: dict[str, list[str]]
) -> dict[str, Any]:
    partition = groups(prompts)
    legacy = [
        navigation(t) if k == "navigate" else t
        for k, rows in previous_texts.items()
        for t in rows
    ]
    bank = Bank(legacy)
    math = set(prompts["math_500"])
    texts = {
        **prompts,
        "leaderboard_bbh": instances(
            prompts["leaderboard_bbh"], partition["leaderboard_bbh"]
        ),
    }
    for k in ("leaderboard_musr", "livecodebench", "bigcodebench"):
        texts[k] = [instance(k, t) for t in prompts[k]]

    def emb(task: str, i: int) -> torch.Tensor:
        return vectors([texts[task][i]])

    result: dict[str, Any] = {}
    opened = []
    for task, subs in partition.items():
        result[task] = {}
        for sub, indices in subs.items():
            selected = []
            for local in order(task, len(indices)):
                i = indices[local]
                if i == RENAMES[task][0] or (
                    task == "minerva_math" and prompts[task][i] in math
                ):
                    continue
                if not bank.clean(texts[task][i], emb(task, i)):
                    continue
                selected.append(local)
                opened.append(texts[task][i])
                if len(selected) == 8:
                    break
            if len(selected) != 8 and task != "leaderboard_bbh":
                raise ValueError("Insufficient open items " + sub)
            result[task][sub] = {"open": selected}
            print("open", sub, selected, flush=True)
    union = Bank(legacy + opened)
    for task, subs in partition.items():
        for sub, indices in subs.items():
            selected = []
            row = result[task][sub]
            for local in order(task, len(indices)):
                i = indices[local]
                if (
                    local in row["open"]
                    or i == RENAMES[task][0]
                    or (task == "minerva_math" and prompts[task][i] in math)
                ):
                    continue
                if not union.clean(texts[task][i], emb(task, i)):
                    continue
                selected.append(local)
                if len(selected) == 8:
                    break
            if not selected and task != "leaderboard_bbh":
                raise ValueError("Missing reserved items " + sub)
            if task == "leaderboard_bbh":
                row["open"] = row["open"][: len(selected)]
            row["reserved"] = selected[: len(row["open"])]
            print("reserved", sub, selected, flush=True)
    return result


def main() -> None:
    report = read(Path(__file__).parents[1] / "results/prompt_screen.json")
    prompts = {task: list(questions(task, s)) for task, s in read(SOURCES).items()}
    for task, rows in prompts.items():
        if (
            hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            != report[task]["input_sha256"]
        ):
            raise ValueError("Source drift")
    result = choose(prompts, previous(prompts))
    Path(__file__).with_name("split.json").write_bytes(canonical(result))


if __name__ == "__main__":
    main()
