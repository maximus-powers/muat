"""Pinned prompt-only screening. The plan contains row numbers, never reserved answers."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from functools import cache
from typing import Any

import requests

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

    name = "sentence-transformers/all-MiniLM-L6-v2"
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


@cache
def rollout_pool() -> list[str]:
    """Preserve GSM8K training IDs and append the pinned MATH prealgebra train split."""
    import pyarrow.parquet as pq

    url = (
        "https://huggingface.co/datasets/"
        + MINERVA
        + "prealgebra/train-00000-of-00001.parquet"
    )
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    math = pq.read_table(io.BytesIO(response.content), columns=["problem"])
    gsm = [prompt(row) for row in records("train")]
    if len(gsm) != 7473 or len(math) != 1205:
        raise ValueError("Changed rollout pool")
    return gsm + list(math["problem"].to_pylist())
