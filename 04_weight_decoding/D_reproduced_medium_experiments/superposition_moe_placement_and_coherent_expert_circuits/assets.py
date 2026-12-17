"""Immutable upstream sources. Download only in the Modal workspace."""

from pathlib import Path
from typing import Final

CACHE = Path("/cache")
MODELS: Final = {
    "1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "3B": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "math": (
        "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
    ),
    "code": (
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "488639f1ff808d1d3d0ba301aef8c11461451ec5",
    ),
    "deduction": (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "916b56a44061fd5cd7d6a8fb632557ed4f724f60",
    ),
    "instruction": (
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    "math7": (
        "Qwen/Qwen2.5-Math-7B-Instruct",
        "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d",
    ),
    "code1": (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "2e1fd397ee46e1388853d2af2c993145b0f1098a",
    ),
    "deduction1": (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
    ),
    "instruction3": (
        "NousResearch/Hermes-3-Llama-3.2-3B",
        "7f1a6bec8cdce6551014fd5bbeb4cd8c0f1fbeab",
    ),
    "encoder": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
}
DATA = {
    "math_500": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "test.jsonl",
        "problem",
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
        "question",
    ),
    "arc_challenge": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge/test-00000-of-00001.parquet",
        "question",
    ),
    "ifeval": (
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
        "prompt",
    ),
}
SUITES = (*DATA, "humaneval", "mbpp")
DONORS = (
    "math",
    "code",
    "deduction",
    "instruction",
    "math7",
    "code1",
    "deduction1",
    "instruction3",
)
RECEIVERS = ("1.5B", "3B")


def checkpoint(name: str) -> Path:
    return CACHE / "models" / MODELS[name][1]


def fetch(name: str) -> None:
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[name]
    snapshot_download(
        repo,
        revision=rev,
        local_dir=checkpoint(name),
        max_workers=3,
        allow_patterns=[
            "*.json",
            "*.txt",
            "model*.safetensors",
            "*.jinja",
            "LICENSE*",
            "README.md",
        ],
    )
    print("Cached", name, rev, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(3) as executor:
        list(executor.map(fetch, ("encoder", *RECEIVERS, *DONORS)))
