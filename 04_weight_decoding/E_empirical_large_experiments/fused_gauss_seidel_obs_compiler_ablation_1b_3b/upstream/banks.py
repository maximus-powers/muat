"""Pinned prompt-only screening. The plan contains row numbers, never reserved answers."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
import random
from dataclasses import asdict
from functools import cache
from typing import Any

import requests
from behavioral_fingerprinting.decontamination import (
    blinded_preclaim_cpu_decontamination_check,
    scan_overlap,
)

GSM = "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/"
MINERVA = "EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/"
SOURCES = {
    "gsm8k_cot": GSM + "test-00000-of-00001.parquet",
    "train": GSM + "train-00000-of-00001.parquet",
    "math_500": "HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
    "ifeval": "google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
    "mbpp": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
    **{
        "leaderboard_musr_"
        + k: "TAUR-Lab/MuSR/resolve/7c365b439a222150f317764d4f16ae6c96d7d94a/"
        + v
        + ".csv"
        for k, v in [
            ("murder_mysteries", "murder_mystery"),
            ("team_allocation", "team_allocation"),
            ("object_placements", "object_placements"),
        ]
    },
    **{
        "minerva_math_" + k: MINERVA + v + "/test-00000-of-00001.parquet"
        for k, v in zip(
            [
                "algebra",
                "counting_and_prob",
                "geometry",
                "intermediate_algebra",
                "num_theory",
                "prealgebra",
                "precalc",
            ],
            [
                "algebra",
                "counting_and_probability",
                "geometry",
                "intermediate_algebra",
                "number_theory",
                "prealgebra",
                "precalculus",
            ],
            strict=True,
        )
    },
}
Row = dict[str, Any]


@cache
def records(task: str) -> list[Row]:
    import pyarrow.parquet as pq

    url = SOURCES[task]
    if not url.startswith("https:"):
        url = "https://huggingface.co/datasets/" + url
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    raw = response.content
    if task == "mbpp":
        raw = gzip.decompress(raw)
    if url.endswith(".parquet"):
        return list(pq.read_table(io.BytesIO(raw)).to_pylist())
    if url.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(raw.decode())))
    return [json.loads(line) for line in raw.splitlines() if line]


def prompt(row: Row) -> str:
    return str(
        row.get("narrative")
        or row.get("question")
        or row.get("prompt")
        or row["problem"]
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@cache
def word_pairs(text: str) -> Any:
    import re

    import numpy as np

    words = re.findall(r"\w+", text)
    v = np.zeros(2048)
    for pair in itertools.pairwise(words):
        i = int(digest(" ".join(pair))[:8], 16)
        v[i % 2048] += 1 if i & 2048 else -1
    if not v.any():
        v[int(digest(text)[:8], 16) % 2048] = 1
    return v


def blind(frontier: bool, claims: int, tokenizers: list[Any]) -> Row:
    if claims != 0 or not tokenizers:
        raise RuntimeError("Screen requires fresh custody and tokenizers")
    rng = random.Random(638210 if frontier else 132971)
    banks: dict[str, list[str]] = {}
    plan: Row = {}
    occupied: list[set[tuple[int, ...]]] = [set() for _ in tokenizers]
    # Keep the split rule independent of outcomes. Resolve duplicate wording before scoring.
    for split in ("open", "reserved", "fit", "selection", "covariance", "calibration"):
        tasks = (
            ["train"]
            if split not in {"open", "reserved"}
            else [
                t
                for t in SOURCES
                if t != "train" and (not frontier or t in {"gsm8k_cot", "math_500"})
            ]
        )
        rows: dict[str, list[int]] = {}
        chosen: list[str] = []
        for task in tasks:
            n = {
                "fit": 64 if frontier else 256,
                "selection": 16,
                "covariance": 8,
                "calibration": 64,
            }.get(
                split,
                (
                    2
                    if task.startswith("minerva")
                    else 4
                    if task.startswith("leaderboard")
                    else 8
                    if task == "mbpp"
                    else 16
                )
                * (2 if split == "reserved" else 1),
            )
            pool = records(task)
            order = list(range(len(pool)))
            rng.shuffle(order)
            ids: list[int] = []
            for i in order:
                r = pool[i]
                s = prompt(r)
                if task == "train" and (
                    r["answer"].count("\n") < 3 or len(s) + len(r["answer"]) > 510
                ):
                    continue
                if (
                    task in ("train", "gsm8k_cot", "math_500")
                    and (i % 2 == 0) != frontier
                ):
                    continue
                if task == "train" and split in {"fit", "selection"}:
                    s += "\n" + r["answer"]
                grams = []
                for tok in tokenizers:
                    tokens = tok.encode(s, add_special_tokens=False)
                    grams.append(
                        {tuple(tokens[j : j + 8]) for j in range(len(tokens) - 7)}
                    )
                if any(
                    not a.isdisjoint(b) for a, b in zip(grams, occupied, strict=True)
                ):
                    continue
                if s in chosen:
                    continue
                if (
                    banks
                    and not scan_overlap(
                        {"candidate": [s]},
                        banks,
                        embed=None if frontier else word_pairs,
                    ).passed
                ):
                    continue
                ids.append(i)
                chosen.append(s)
                if len(ids) == n:
                    break
            if len(ids) != n:
                raise RuntimeError(
                    f"Too few eligible {split} {task} prompts: {len(ids)}"
                )
            rows[task] = ids
        report = (
            asdict(
                blinded_preclaim_cpu_decontamination_check(
                    {split: chosen},
                    banks,
                    claims=claims,
                    embed=None if frontier else word_pairs,
                )
            )
            if banks
            else None
        )
        plan[split] = {
            "indices": rows,
            "prompts_sha256": digest(json.dumps(chosen)),
            "screen": report,
        }
        banks[split] = chosen
        for tok, seen in zip(tokenizers, occupied, strict=True):
            for s in chosen:
                tokens = tok.encode(s, add_special_tokens=False)
                seen.update(tuple(tokens[j : j + 8]) for j in range(len(tokens) - 7))
        print(split, len(chosen), report, flush=True)
    return plan
