"""Fetch prompt fields for public canaries and two disjoint retrieval diagnostics."""

from __future__ import annotations

import csv
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from catalog import ROOT, Row
from headers import digest

SOURCES = {
    "math_500": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "test.jsonl",
        "problem",
    ),
    "aime_2024_2025": (
        "HuggingFaceH4/aime_2024",
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "data/train-00000-of-00001.parquet",
        "problem",
    ),
    "minerva_math": (
        "EleutherAI/hendrycks_math",
        "21a5633873b6a120296cce3e2df9d5550074f4a3",
        "algebra/train-00000-of-00001.parquet",
        "problem",
    ),
    "mmlu_pro": (
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "data/validation-00000-of-00001.parquet",
        "question",
    ),
    "ifeval": (
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
        "prompt",
    ),
    "leaderboard_bbh": (
        "lukaemon/bbh",
        "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
        "boolean_expressions/test-00000-of-00001.parquet",
        "input",
    ),
    "leaderboard_musr": (
        "TAUR-Lab/MuSR",
        "7c365b439a222150f317764d4f16ae6c96d7d94a",
        "all.csv",
        "narrative",
    ),
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "full/validation-00000-of-00001.parquet",
        "text",
    ),
    "humaneval": (
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
        "prompt",
    ),
    "livecodebench": (
        "livecodebench/code_generation_lite",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "test.jsonl",
        "question_content",
    ),
    "bigcodebench": (
        "bigcode/bigcodebench",
        "b74c0d0bf70d2c0bc459be537895cca163007f1a",
        "data/train-00000-of-00001.parquet",
        "instruct_prompt",
    ),
    "mmmu": (
        "MMMU/MMMU",
        "876ce5cb130f7f7e290ce4d9984357737d4db5cf",
        "Accounting/validation-00000-of-00001.parquet",
        "question",
    ),
    "mathvista": (
        "AI4Math/MathVista",
        "2b6ad69445fbb5695c9b165475e8decdbeb97747",
        "data/testmini-00000-of-00001-725687bf7a18d64b.parquet",
        "question",
    ),
    "chartqa": (
        "HuggingFaceM4/ChartQA",
        "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
        "data/val-00000-of-00001-0f11003c77497969.parquet",
        "query",
    ),
    "docvqa": (
        "lmms-lab/DocVQA",
        "539088ef8a8ada01ac8e2e6d4e372586748a265e",
        "DocVQA/validation-00000-of-00006.parquet",
        "question",
    ),
}


def read(suite: str) -> Row:
    repo, sha, file, field = SOURCES[suite]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{file}"
    with requests.get(
        url,
        headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
        timeout=90,
        stream=True,
    ) as r:
        r.raise_for_status()
        if file.endswith(".parquet"):
            import pyarrow.parquet as pq

            vals = (
                pq.ParquetFile(io.BytesIO(r.content))
                .read_row_group(0, columns=[field])[field]
                .to_pylist()
            )
        elif file.endswith(".csv"):
            vals = [
                row[field] for row in csv.DictReader(io.StringIO(r.content.decode()))
            ]
        else:
            from itertools import islice

            vals = [json.loads(x)[field] for x in islice(r.iter_lines(), 20)]
    texts: dict[str, int] = {}
    for i, x in enumerate(vals):
        if isinstance(x, str) and len(x.strip()) > 25:
            texts.setdefault(x[:240], i)
        if len(texts) >= 3:
            break
    original, selection, diagnostic = texts
    words = re.findall(r"\b[A-Za-z_]\w*\b", original)
    key = next(
        (w for w in words if len(w) == 1 and w not in ("I", "a", "A")),
        max(words, key=len),
    )
    twin = re.sub(
        r"\b" + re.escape(key) + r"\b",
        "varK" if len(key) == 1 else "surrogate",
        original,
    )
    if twin == original:
        raise ValueError(suite)
    return dict(
        source=SOURCES[suite],
        ids=list(texts.values()),
        texts=[original, twin, selection, diagnostic],
    )


def main() -> None:
    with ThreadPoolExecutor(3) as pool:
        results = dict(zip(SOURCES, pool.map(read, SOURCES), strict=True))
    (ROOT / "prompts.json").write_text(json.dumps(results, sort_keys=True) + "\n")
    print("screening register", digest(results))


if __name__ == "__main__":
    main()
