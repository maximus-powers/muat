"""Fetch pinned benchmark prompts and model metadata without executing remote code."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

SUITES = {
    "math": ("HuggingFaceH4/MATH-500", "test.jsonl", "problem"),
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "question"),
    "arc": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "question"),
    "ifeval": ("google/IFEval", "ifeval_input_data.jsonl", "prompt"),
    "humaneval": (
        "evalplus/humanevalplus",
        "data/test-00000-of-00001-5973903632b82d40.parquet",
        "prompt",
    ),
    "mbpp": (
        "evalplus/mbppplus",
        "data/test-00000-of-00001-d5781c9c51e02795.parquet",
        "prompt",
    ),
}
RECEIVER = "Qwen/Qwen2.5-1.5B-Instruct"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
DONORS = [
    "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen2.5-Math-1.5B",
    "Qwen/Qwen2.5-Coder-1.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-Coder-0.5B",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-Coder-3B",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-Math-7B-Instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "Qwen/Qwen2.5-Math-7B",
    "Qwen/Qwen2.5-Coder-7B",
    "liumy2010/Qwen2.5-1.5B-kk_logic-SFT-RFT",
    "Malikeh1375/Qwen2.5-1.5B-QA-And-Logical-Reasoning-Distilled-8Clusters-25K",
    "agentica-org/DeepScaleR-1.5B-Preview",
    "Qwen/Qwen2.5-1.5B",
]


def pin(model: str) -> dict[str, Any]:
    info = HfApi().model_info(model)
    return dict(
        id=model,
        sha=info.sha,
        license=info.card_data.get("license") if info.card_data is not None else None,
        weights=sum(
            1
            for x in info.siblings or []
            if x.rfilename.startswith("model") and x.rfilename.endswith(".safetensors")
        ),
    )


def benchmarks(pins: dict[str, Any]) -> dict[str, list[str]]:
    import pyarrow.parquet as pq

    output = {}
    for name, (repo, file, col) in SUITES.items():
        path = Path(
            hf_hub_download(repo, file, repo_type="dataset", revision=pins[name])
        )
        if file.endswith("jsonl"):
            rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
        else:
            rows = pq.read_table(path).to_pylist()
        print(name, len(rows), list(rows[0]), flush=True)
        output[name] = [r[col] for r in rows]
    return output


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        models = list(pool.map(pin, [RECEIVER, MINILM, *DONORS]))
    print([(r["id"], r["weights"]) for r in models], flush=True)
    pins = {s: HfApi().dataset_info(v[0]).sha for s, v in SUITES.items()}
    Path("sources.json").write_text(
        json.dumps(dict(models=models, data=pins), indent=2) + "\n"
    )
    benchmarks(pins)
