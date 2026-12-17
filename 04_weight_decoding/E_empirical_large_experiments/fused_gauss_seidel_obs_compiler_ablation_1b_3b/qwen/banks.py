"""Pinned prompt-only screening. The plan contains row numbers, never reserved answers."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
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
    "arc_challenge": "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet",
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
def encoder() -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    name = os.environ.get("SCREEN_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rev = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    return AutoTokenizer.from_pretrained(name, revision=rev), AutoModel.from_pretrained(
        name, revision=rev
    ).eval()


@cache
def semantic(text: str) -> Any:
    import torch

    tok, model = encoder()
    with torch.inference_mode():
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        return model(**batch).last_hidden_state.mean(1)[0].numpy()


def blind(frontier: bool, claims: int, tokenizers: list[Any]) -> Row:
    if claims != 0 or not tokenizers:
        raise RuntimeError("Screen requires fresh custody and tokenizers")
    rng = random.Random(638210 if frontier else 132971)
    banks: dict[str, list[str]] = {}
    plan: Row = {}
    occupied: list[set[tuple[int, ...]]] = [set() for _ in tokenizers]
    # Keep the split rule independent of outcomes. Resolve duplicate wording before scoring.
    for split in ("open", "reserved", "selection", "covariance", "calibration", "fit"):
        tasks = (
            ["train"]
            if split not in {"open", "reserved"}
            else [
                t
                for t in SOURCES
                if t != "train" and (not frontier or t in {"gsm8k_cot", "math_500"})
            ]
        )
        import numpy as np
        from behavioral_fingerprinting.decontamination import _normalize

        vectors = np.asarray(
            [semantic(_normalize(t)) for bank in banks.values() for t in bank]
        )
        if banks:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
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
                if (
                    task == "train"
                    and split in {"fit", "selection"}
                    and (
                        r["answer"].count("\n") < 3
                        or len(s) + len(r["answer"]) > (920 if split == "fit" else 510)
                    )
                ):
                    continue
                if (
                    task in ("train", "gsm8k_cot", "math_500")
                    and split != "fit"
                    and (i % 2 == 0) != frontier
                ):
                    continue
                if task == "train" and split in {"fit", "selection"}:
                    s += "\n" + r["answer"]
                if banks:
                    vector = semantic(_normalize(s))
                    if (vectors @ vector).max() >= 0.5 * np.linalg.norm(vector):
                        continue
                grams = []
                for tok in tokenizers:
                    tokens = tok.encode(s, add_special_tokens=False)
                    grams.append(
                        {tuple(tokens[j : j + 10]) for j in range(len(tokens) - 9)}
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
                        embed=semantic,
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
                    embed=semantic,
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
                seen.update(tuple(tokens[j : j + 10]) for j in range(len(tokens) - 9))
        print(split, len(chosen), report, flush=True)
    return plan
