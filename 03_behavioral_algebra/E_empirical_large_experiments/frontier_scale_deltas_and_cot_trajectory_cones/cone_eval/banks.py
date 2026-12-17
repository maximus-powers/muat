"""Reconstruct fixed banks from pinned public datasets. Never score reserved rows."""

from __future__ import annotations

import hashlib
import io
import json
from functools import cache
from typing import Any

import requests

Row = dict[str, Any]
GSM = "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/"
SOURCES = {
    "gsm8k_cot": GSM + "test-00000-of-00001.parquet",
    "train": GSM + "train-00000-of-00001.parquet",
    "math_500": "HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
}


@cache
def records(task: str) -> list[Row]:
    import pyarrow.parquet as pq

    url = "https://huggingface.co/datasets/" + SOURCES[task]
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    if url.endswith(".parquet"):
        return list(pq.read_table(io.BytesIO(response.content)).to_pylist())
    return [json.loads(line) for line in response.content.splitlines() if line]


def prompt(row: Row) -> str:
    return str(row.get("question") or row["problem"])


def banks(panel: Row) -> dict[str, list[str]]:
    result = {}
    for split in ("open", "reserved", "fit", "selection", "covariance", "calibration"):
        texts = []
        for task, ids in panel[split]["indices"].items():
            for i in ids:
                r = records(task)[i]
                texts.append(
                    prompt(r)
                    + ("\n" + r["answer"] if split in ("fit", "selection") else "")
                )
        if (
            hashlib.sha256(json.dumps(texts).encode()).hexdigest()
            != panel[split]["prompts_sha256"]
        ):
            raise ValueError("Changed prompt bank " + split)
        result[split] = texts
    return result
