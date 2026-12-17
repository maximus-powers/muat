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
from .custody import Row, encode, read, require, verify_screen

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
    prior = study / "historical/prior_confirmation"
    panel = read(prior / "splits.json")
    require(
        dict(panel, reserved=original["reserved"]) == original, "Changed development"
    )
    groups["prior/reserved"] = documents(panel, "reserved")
    held = panel["reserved"]
    for task, indices in held["indices"].items():
        ids.update((task, i) for i in indices)
    rollout_ids = held["rollout_indices"]
    ids.update(("train", i) for i in rollout_ids)
    rollouts = [prompt(records("train")[i]) for i in rollout_ids]
    require(digest(json.dumps(rollouts)) == held["rollout_sha256"], "Changed rollouts")
    groups["prior/rollouts"] = rollouts
    groups["prior/prose"] = (prior / "reserved_prose.txt").read_text().splitlines()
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
        self.normalized_bench = np.stack(
            [unit(semantic(_normalize(s))) for s in benchmark]
        )
        self.normalized_dev = np.stack(
            [unit(semantic(_normalize(s))) for s in development]
        )
        self.bench = np.stack([unit(semantic(s)) for s in benchmark])
        self.dev = np.stack([unit(semantic(s)) for s in development])

    def benchmark_cosine(self, text: str) -> float | None:
        """Return the larger benchmark cosine only after all hard exclusions."""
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
            return None
        if max(self.lexical @ hashed_lexical_projection(s)) >= 0.5:
            return None
        if max(self.pairs @ unit(archive.word_pairs(s))) >= 0.5:
            return None
        normalized = unit(semantic(s))
        if max(self.normalized_dev @ normalized) >= 0.50:
            return None
        dense = unit(semantic(text))
        if max(self.dev @ dense) >= 0.50:
            return None
        return float(
            max(max(self.bench @ dense), max(self.normalized_bench @ normalized))
        )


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


def select(
    task: str,
    order: list[int],
    blocked: set[tuple[str, int]],
    index: Exclusions,
    extra: Exclusions | None = None,
) -> tuple[list[int], Row]:
    pool = (
        banks.rollout_pool()
        if task == "train"
        else [prompt(row) for row in records(task)]
    )
    limit = 64 if task == "train" else 16
    strict: list[tuple[float, int]] = []
    alternatives: list[tuple[float, int]] = []
    for pos, i in enumerate(order, 1):
        if (task, i) in blocked:
            continue
        sim = index.benchmark_cosine(pool[i])
        if sim is None or sim >= 0.85:
            continue
        if extra is not None:
            cross = extra.benchmark_cosine(pool[i])
            if cross is None or cross >= 0.50:
                continue
        (strict if sim < 0.50 else alternatives).append((sim, i))
        if len(strict) == limit and task != "mbpp":
            break
    # Exhaust the pool before filling a shortfall. Never mix MBPP+ thresholds.
    use_alternatives = (task == "mbpp" and not strict) or (
        task == "gsm8k_cot" and len(strict) < limit
    )
    threshold = {"gsm8k_cot": 0.51, "mbpp": 0.85}[task] if use_alternatives else 0.50
    alternatives = [pair for pair in alternatives if pair[0] < threshold]
    eligible = strict + sorted(alternatives) if use_alternatives else strict
    take = eligible[:limit]
    require(bool(take) and (len(take) == limit or task == "mbpp"), "Incomplete " + task)
    return [i for _, i in take], {
        "examined": pos,
        "strict": len(strict),
        "eligible": len(eligible),
        "benchmark_threshold": threshold,
        "max_benchmark": max(sim for sim, _ in take),
    }


def draw(
    study: Path, claims: int, encoders: list[Tokenizer]
) -> tuple[Row, Row, list[str]]:
    require(claims == 0 and len(encoders) == 4, "Invalid custody or tokenizers")
    groups, blocked = references(study)
    index = Exclusions(groups, encoders)
    rng = random.Random(132971)
    selected: dict[str, list[int]] = {}
    questions: list[str] = []
    selection: Row = {}
    train_order: list[int] = []
    for task in banks.SOURCES:
        order = list(range(len(records(task))))
        rng.shuffle(order)
        if task in {"train", "gsm8k_cot", "math_500"}:
            order.sort(key=lambda i: i % 2 == 0)
        if task == "train":
            train_order = order
            continue
        ids, selection[task] = select(task, order, blocked, index)
        selected[task] = ids
        questions.extend(prompt(records(task)[i]) for i in ids)
    candidates = (study / "confirmation/passages.txt").read_text().splitlines()
    passages = [
        s
        for s in candidates
        if (v := index.benchmark_cosine(s)) is not None and v < 0.50
    ][:7]
    additional = Exclusions(
        {"confirmation/open": questions, "confirmation/prose": passages}, encoders
    )
    supplement = list(range(len(train_order), len(banks.rollout_pool())))
    rng.shuffle(supplement)
    rollout_ids, selection["train"] = select(
        "train", train_order + supplement, blocked, index, additional
    )
    rollouts = [banks.rollout_pool()[i] for i in rollout_ids]
    docs = questions + rollouts + passages
    require(
        len(rollouts) == 64 and len(passages) == 7 and len(set(docs)) == len(docs),
        "Incomplete panel",
    )
    report = blinded_preclaim_cpu_decontamination_check(
        {"reserved": docs},
        groups,
        claims=claims,
        embed=semantic,
        tau_decontam=max(row["benchmark_threshold"] for row in selection.values()),
    )
    tokens = [
        len(seen & set().union(*(grams(tok, s, 8) for s in docs)))
        for tok, seen in zip(encoders, index.tokens, strict=True)
    ]
    picked = {(t, i) for t, indices in selected.items() for i in indices}
    picked.update(("train", i) for i in rollout_ids)
    require(not any(tokens) and not blocked & picked, "Reserved contamination")
    audit = development_audit(groups, encoders)
    vectors = np.stack([unit(semantic(s)) for s in docs])
    normalized = np.stack([unit(semantic(_normalize(s))) for s in docs])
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
        max_normalized_development=float((normalized @ index.normalized_dev.T).max()),
        max_prose_benchmark=float(
            max(
                (vectors[-7:] @ index.bench.T).max(),
                (normalized[-7:] @ index.normalized_bench.T).max(),
            )
        ),
        banks={k: len(v) for k, v in groups.items()},
        selection=selection,
        pool_sizes={
            **{t: len(records(t)) for t in banks.SOURCES},
            "train": len(banks.rollout_pool()),
        },
    )
    reserved = {
        "indices": selected,
        "prompts_sha256": digest(json.dumps(questions)),
        "rollout_indices": rollout_ids,
        "rollout_sources": {
            "gsm8k_train": 0,
            "math_prealgebra_train": len(train_order),
        },
        "rollout_sha256": digest(json.dumps(rollouts)),
        "screen": asdict(report),
        "selection": selection,
    }
    return reserved, audit, passages


def generate(study: Path, claims: int) -> dict[str, bytes]:
    """Recreate the panel in memory without modifying any historical records."""
    require(claims == 0, "Spent evaluation")
    reserved, audit, passages = draw(study, claims, tokenizers(study))
    panel = read(study / "historical/development/splits.json")
    splits = encode(dict(panel, reserved=reserved))
    prose = ("\n".join(passages) + "\n").encode()
    proof = read(study / "results/screen.json")
    proof.update(
        prior_splits_sha256=proof["splits_sha256"],
        prior_prose_sha256=proof["prose_sha256"],
        splits_sha256=digest(splits.decode()),
        prose_sha256=digest(prose.decode()),
    )
    return {
        "splits.json": splits,
        "reserved_prose.txt": prose,
        "confirmation/overlap.json": encode(audit),
        "confirmation/screen.json": encode(proof),
    }


def screen(study: Path, claims: int) -> None:
    require(claims == 0, "Spent evaluation")
    verify_screen(study)

    def compare(got: Row, want: Row) -> None:
        for k, value in got.items():
            if isinstance(value, dict):
                compare(value, want[k])
            elif k.startswith("max_"):
                # CPU kernels can change the last few digits of float32 embeddings.
                require(abs(value - want[k]) < 1e-5, "Changed similarity")
                got[k] = want[k]

    for name, data in generate(study, claims).items():
        if name == "reserved_prose.txt":
            require((study / name).read_bytes() == data, "Changed prose")
        elif name != "confirmation/screen.json":
            actual = json.loads(data)
            expected = read(study / name)
            compare(actual, expected)
            require(actual == expected, "Changed panel audit")
