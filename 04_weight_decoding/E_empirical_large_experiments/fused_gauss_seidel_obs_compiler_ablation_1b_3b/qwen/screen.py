"""Prompt-only CPU replay of the fixed development and fresh reserved panels."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
from behavioral_fingerprinting.decontamination import (
    _grams,
    _normalize,
    _syntax,
    _windows,
    blinded_preclaim_cpu_decontamination_check,
    hashed_lexical_projection,
)
from tokenizers import Tokenizer

from upstream import banks as archive

from . import banks
from .banks import digest, prompt, records, semantic
from .custody import Row, read, require, verify_screen

DEVELOPMENT = ("open", "selection", "covariance", "calibration", "fit")
Gram = tuple[int, ...]


def tokenizers(study: Path) -> list[Tokenizer]:
    models = json.loads((study / "models.json").read_bytes())
    result = []
    for model in models:
        r = requests.get(
            f"https://huggingface.co/{model['model']}/resolve/{model['revision']}/tokenizer.json",
            timeout=60,
        )
        r.raise_for_status()
        result.append(Tokenizer.from_str(r.content.decode("utf-8")))
    require(len(result) == 4, "Missing tokenizer")
    return result


def grams(tok: Tokenizer, text: str, n: int) -> set[Gram]:
    ids = tok.encode(text, add_special_tokens=False).ids
    return {tuple(ids[j : j + n]) for j in range(len(ids) - n + 1)}


def documents(panel: Row, split: str, *, archived: bool = False) -> list[str]:
    source = archive if archived else banks
    docs = []
    for task in source.SOURCES:
        for i in panel[split]["indices"].get(task, []):
            row = source.records(task)[i]
            text = prompt(row)
            if split in {"fit", "selection"}:
                text += "\n" + row["answer"]
            docs.append(text)
    require(
        digest(json.dumps(docs)) == panel[split]["prompts_sha256"], "Changed prompts"
    )
    return docs


def references(study: Path) -> tuple[dict[str, list[str]], set[tuple[str, int]]]:
    original = read(study / "historical/development/splits.json")
    historical = read(study / "historical/splits.json")
    groups: dict[str, list[str]] = {}
    ids: set[tuple[str, int]] = set()
    for name, panel in (("active", original), ("archive", historical)):
        for split in (*DEVELOPMENT, "reserved"):
            key = f"{name}/{split}"
            groups[key] = documents(panel, split, archived=name == "archive")
            for task, indices in panel[split]["indices"].items():
                ids.update((task, i) for i in indices)
                if split in {"fit", "selection"}:
                    groups[key + "_questions"] = [
                        prompt(records(task)[i]) for i in indices
                    ]
    groups["active/prose"] = (study / "prose.txt").read_text().splitlines()
    groups["archive/prose"] = (
        (study / "historical/development/prose.txt").read_text().splitlines()
    )
    return groups, ids


def unit(x: Any) -> Any:
    vector = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(vector)
    require(bool(0 < norm < np.inf), "Invalid embedding")
    return vector / norm


class Exclusions:
    """Index every reference once. Test candidates without using their answers."""

    def __init__(self, groups: dict[str, list[str]], encoders: list[Tokenizer]):
        self.encoders = encoders
        self.tokens: list[set[Gram]] = [set() for _ in encoders]
        self.words: set[tuple[str, ...]] = set()
        self.exact: set[str] = set()
        self.windows: set[str] = set()
        self.syntax: set[str] = set()
        benchmark: list[str] = []
        development: list[str] = []
        for key, docs in groups.items():
            target = benchmark if key.endswith(("/open", "/reserved")) else development
            target.extend(docs)
        texts = list(dict.fromkeys(benchmark + development))
        for text in texts:
            norm = _normalize(text)
            self.words.update(_grams(norm))
            self.windows.update(_windows(norm))
            self.exact.add(norm)
            self.syntax.update(_syntax(text))
            for tok, seen in zip(encoders, self.tokens, strict=True):
                seen.update(grams(tok, text, 8))
        self.lexical = np.stack([hashed_lexical_projection(s) for s in self.exact])
        self.pairs = np.stack([unit(archive.word_pairs(s)) for s in self.exact])
        self.normalized = np.stack([unit(semantic(s)) for s in self.exact])
        self.bench = np.stack([unit(semantic(s)) for s in benchmark])
        self.dev = np.stack([unit(semantic(s)) for s in development])

    def clean(self, text: str) -> bool:
        s = _normalize(text)
        if (
            s in self.exact
            or self.words & _grams(s)
            or self.windows & _windows(s)
            or self.syntax & _syntax(text)
            or any(
                grams(t, text, 8) & seen
                for t, seen in zip(self.encoders, self.tokens, strict=True)
            )
        ):
            return False
        if max(self.lexical @ hashed_lexical_projection(s)) >= 0.5:
            return False
        if max(self.pairs @ unit(archive.word_pairs(s))) >= 0.5:
            return False
        if max(self.normalized @ unit(semantic(s))) >= 0.5:
            return False
        dense = unit(semantic(text))
        return bool(max(self.bench @ dense) < 0.85 and max(self.dev @ dense) < 0.50)


def development_audit(groups: dict[str, list[str]], encoders: list[Tokenizer]) -> Row:
    """Replay the original development-only screen without drawing new IDs."""
    prior: dict[str, list[str]] = {}
    occupied: list[set[Gram]] = [set() for _ in encoders]
    reports: Row = {}
    for name in (*DEVELOPMENT, "prose"):
        docs = groups["active/" + name]
        counts = []
        for tok, seen in zip(encoders, occupied, strict=True):
            current = set().union(*(grams(tok, s, 10) for s in docs))
            counts.append(len(current & seen))
            seen.update(current)
        require(not any(counts), "Development tokenizer overlap")
        if prior:
            report = blinded_preclaim_cpu_decontamination_check(
                {name: docs}, prior, claims=0, embed=semantic
            )
            reports[name] = dict(
                asdict(report), token_overlap_counts=counts, count=len(docs)
            )
        prior[name] = docs
    return reports


def draw(study: Path, claims: int, encoders: list[Tokenizer]) -> tuple[Row, Row]:
    require(claims == 0 and len(encoders) == 4, "Invalid custody or tokenizers")
    groups, blocked = references(study)
    index = Exclusions(groups, encoders)
    rng = random.Random(132971)
    selected: dict[str, list[int]] = {}
    questions: list[str] = []
    examined: dict[str, int] = {}
    for task in banks.SOURCES:
        pool = records(task)
        order = list(range(len(pool)))
        rng.shuffle(order)
        # Preserve the original odd-index preference, exhausting the pool if needed.
        if task in {"train", "gsm8k_cot", "math_500"}:
            order.sort(key=lambda i: i % 2 == 0)
        ids: list[int] = []
        for pos, i in enumerate(order, 1):
            if (task, i) in blocked:
                continue
            text = prompt(pool[i])
            if text in questions or not index.clean(text):
                continue
            ids.append(i)
            if task != "train":
                questions.append(text)
            if len(ids) == (64 if task == "train" else 16):
                break
        require(bool(ids), "No eligible prompts for " + task)
        examined[task] = pos
        selected[task] = ids
    rollout_ids = selected.pop("train")
    rollouts = [prompt(records("train")[i]) for i in rollout_ids]
    passages = (study / "reserved_prose.txt").read_text().splitlines()
    docs = questions + rollouts + passages
    require(
        len(rollouts) == 64 and len(passages) == 7 and len(set(docs)) == len(docs),
        "Incomplete panel",
    )
    report = blinded_preclaim_cpu_decontamination_check(
        {"reserved": docs}, groups, claims=claims, embed=semantic
    )
    tokens = [
        len(seen & set().union(*(grams(tok, s, 8) for s in docs)))
        for tok, seen in zip(encoders, index.tokens, strict=True)
    ]
    picked = {(t, i) for t, indices in selected.items() for i in indices}
    picked.update(("train", i) for i in rollout_ids)
    require(
        all(index.clean(s) for s in docs) and not any(tokens) and not blocked & picked,
        "Reserved contamination",
    )
    audit = development_audit(groups, encoders)
    vectors = np.stack([unit(semantic(s)) for s in docs])
    lexical = np.stack([hashed_lexical_projection(_normalize(s)) for s in docs])
    pairs = np.stack([unit(archive.word_pairs(_normalize(s))) for s in docs])
    audit["reserved"] = dict(
        asdict(report),
        count=len(docs),
        id_overlap_count=len(blocked & picked),
        token_overlap_counts=tokens,
        token_min=8,
        max_lexical=float((lexical @ index.lexical.T).max()),
        max_word_pairs=float((pairs @ index.pairs.T).max()),
        max_dense_benchmark=float((vectors @ index.bench.T).max()),
        max_dense_development=float((vectors @ index.dev.T).max()),
        banks={k: len(v) for k, v in groups.items()},
        examined=examined,
        pool_sizes={t: len(records(t)) for t in banks.SOURCES},
    )
    reserved = {
        "indices": selected,
        "prompts_sha256": digest(json.dumps(questions)),
        "rollout_indices": rollout_ids,
        "rollout_sha256": digest(json.dumps(rollouts)),
        "screen": asdict(report),
    }
    return reserved, audit


def screen(study: Path, claims: int) -> None:
    require(claims == 0, "Spent evaluation")
    verify_screen(study)
    reserved, audit = draw(study, claims, tokenizers(study))
    expected = read(study / "splits.json")["reserved"]
    recorded = read(study / "results/overlap.json")
    # CPU kernels can change the last few digits of float32 embeddings.
    for got, want in [
        (reserved["screen"], expected["screen"]),
        *((audit[k], recorded[k]) for k in audit),
    ]:
        for key in list(got):
            if key.startswith("max_"):
                require(abs(got[key] - want[key]) < 1e-5, "Changed similarity")
                got[key] = want[key]
    require(reserved == expected and audit == recorded, "Changed panel audit")
