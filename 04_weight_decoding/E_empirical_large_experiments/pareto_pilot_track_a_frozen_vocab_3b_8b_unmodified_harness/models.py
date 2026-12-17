"""Resolve upstream safetensors and metadata without loading model code."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPOS = {
    "small_math": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "small_reason": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "small_code": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "small_instruction": "Qwen/Qwen2.5-0.5B-Instruct",
    "large_base": "Qwen/Qwen2.5-32B",
    "large_reason": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "3_math": "Darth-Coder/Qwen2.5-3B-Instruct-SFT-Math",
    "3_reason": "eggbiscuit/DeepSeek-R1-Distill-Qwen2.5-3B-Instruct-BS17K",
    "7_math": "Qwen/Qwen2.5-Math-7B-Instruct",
    "7_reason": "open-r1/OpenR1-Distill-7B",
}
for size in ("3", "7"):
    REPOS[size + "_base"] = f"Qwen/Qwen2.5-{size}B"
    REPOS[size + "_completion"] = f"Qwen/Qwen2.5-Coder-{size}B"
    REPOS[size + "_code"] = f"Qwen/Qwen2.5-Coder-{size}B-Instruct"
    REPOS[size + "_instruction"] = f"Qwen/Qwen2.5-{size}B-Instruct"


def resolve(key: str) -> dict[str, Any]:
    repo = REPOS[key]
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60
    ) as src:
        data = json.load(src)
    rev = data["sha"]
    hashes = {}
    for f in data["siblings"]:
        name = f["rfilename"]
        if "/" in name:
            continue
        if name.startswith("model") and name.endswith(".safetensors"):
            hashes[name] = f["lfs"]["sha256"]
        elif name in {
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "special_tokens_map.json",
            "added_tokens.json",
        }:
            with urllib.request.urlopen(
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}", timeout=90
            ) as src:
                hashes[name] = hashlib.sha256(src.read()).hexdigest()
    if "tokenizer.json" not in hashes or not any(
        x.endswith(".safetensors") for x in hashes
    ):
        raise ValueError(key)
    return {
        "repo": repo,
        "revision": rev,
        "license": data.get("cardData", {}).get("license"),
        "hashes": hashes,
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        rows = dict(zip(REPOS, pool.map(resolve, REPOS), strict=True))
    Path("models.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
