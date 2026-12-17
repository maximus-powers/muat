"""Split public Hub metadata before any file requests."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests

Row = dict[str, Any]
BASES = (
    [
        f"HuggingFaceTB/SmolLM2-{n}M{suffix}"
        for n in (135, 360)
        for suffix in ("", "-Instruct")
    ]
    + [f"EleutherAI/pythia-{n}m" for n in (70, 160, 410)]
    + ["Qwen/Qwen2.5-0.5B-Instruct"]
)
GIANTS = ["Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-72B"]
ROOT = Path(__file__).resolve().parent
QUOTAS = {
    "adapter": 900,
    "merge": 150,
    "causal": 950,
    "code": 350,
    "math": 350,
    "biomedical": 350,
    "language": 650,
    "image": 800,
    "audio": 490,
}


def fetch(path: str = "", **params: Any) -> Any:
    response = requests.get(
        "https://huggingface.co/api/models" + path, params=params, timeout=90
    )
    response.raise_for_status()
    return response.json()


def add_candidate(
    group: str, item: Row, used: set[str], groups: dict[str, list[Row]]
) -> None:
    name = item["id"]
    if (
        name.lower() in used
        or any(item.get(k) for k in ("private", "disabled", "gated"))
        or not re.fullmatch("[0-9a-f]{40}", item.get("sha", ""))
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII)
        or ".." in name
        or re.search("_v[2]", name, re.IGNORECASE)
    ):
        return
    files = {f["rfilename"] for f in item["siblings"]}
    file = next(
        (
            f
            for f in (
                "adapter_model.safetensors",
                "model.safetensors",
                "model.safetensors.index.json",
            )
            if f in files
        ),
        None,
    )
    if group == "adapter" and (
        file != "adapter_model.safetensors" or "adapter_config.json" not in files
    ):
        return
    if group in ("merge", "causal", "chat", "encoder") and (
        not file or file.startswith("adapter")
    ):
        return
    if group == "gguf" and (file or not any(f.endswith(".gguf") for f in files)):
        return
    if group == "missing" and (
        file or any(f.endswith((".gguf", ".safetensors")) for f in files)
    ):
        return
    if group == "chat" and not re.search("chat|instruct", name, re.IGNORECASE):
        return
    tags = item.get("tags", [])
    family = next(
        (
            t
            for t in tags
            if t
            in (
                "llama",
                "qwen2",
                "gpt_neox",
                "bert",
                "vit",
                "whisper",
                "mistral",
                "gemma",
                "qwen3",
                "gpt2",
            )
        ),
        "other",
    )
    precision = (
        ("NF4" if "nf4" in name.lower() else "4BIT_TAG")
        if re.search(
            "nf4|4bit|4-bit|int4|q4_", name + " " + " ".join(tags), re.IGNORECASE
        )
        else "unknown"
    )
    used.add(name.lower())
    groups[group].append(
        {
            "repo": name,
            "revision": item["sha"],
            "file": file,
            "stratum": group,
            "tokenizer": "tokenizer.json" in files,
            "family": family,
            "precision": precision,
            "trust_remote_code": False,
        }
    )


def discover() -> list[Row]:
    used: set[str] = set()
    groups: dict[str, list[Row]] = defaultdict(list)

    def add(group: str, item: Row) -> None:
        add_candidate(group, item, used, groups)

    for name in BASES + GIANTS:
        add("reference" if name in BASES else "giant", fetch("/" + name))
    if len(used) != 10:
        raise ValueError("Missing open references")
    rng = random.Random(771343)
    result = [dict(r, stage=1) for g in ("reference", "giant") for r in groups[g]]
    queries: dict[str, list[tuple[str, str]]] = {
        "adapter": [("filter", "base_model:adapter:" + b) for b in BASES]
        + [("filter", "peft"), ("filter", "lora")],
        "merge": [
            ("filter", "mergekit"),
            ("filter", "merge"),
            ("search", "merge"),
            ("search", "merged"),
        ],
        "causal": [
            ("search", s)
            for s in ("SmolLM2", "pythia", "Qwen2.5", "TinyLlama", "llama", "mistral")
        ],
        "code": [("search", "code"), ("search", "python")],
        "math": [("search", "math"), ("search", "gsm8k")],
        "biomedical": [("search", "medical"), ("search", "bio")],
        "language": [
            ("filter", "bert"),
            ("filter", "translation"),
            ("filter", "roberta"),
            ("filter", "text-classification"),
        ],
        "image": [
            ("filter", "image-classification"),
            ("filter", "text-to-image"),
            ("filter", "vit"),
        ],
        "audio": [
            ("filter", "automatic-speech-recognition"),
            ("filter", "audio-classification"),
            ("filter", "text-to-speech"),
        ],
    }
    for g, queries_for_group in queries.items():
        n = QUOTAS[g]
        for key, q in queries_for_group:
            url = "https://huggingface.co/api/models"
            for page in range(5):
                response = requests.get(
                    url,
                    params=dict(full="true", limit="1000", sort="downloads", **{key: q})
                    if page == 0
                    else None,
                    timeout=90,
                )
                response.raise_for_status()
                for item in response.json():
                    add(g, item)
                url = response.links.get("next", {}).get("url", "")
                if (
                    not url
                    or len(groups[g]) >= 2 * n + 10
                    or g == "adapter"
                    or (g == "causal" and q != "mistral")
                ):
                    break
            print(g, q, len(groups[g]), flush=True)
            if len(groups[g]) >= 2 * n + 10 and (
                g != "adapter" or q.endswith(BASES[-1])
            ):
                break
        rng.shuffle(groups[g])
        count = 2 * n + (10 if g == "audio" else 0)
        if len(groups[g]) < count:
            raise ValueError(g)
        for i, r in enumerate(groups[g][:count]):
            result.append(dict(r, stage=1 if i % 2 == 0 and i < 2 * n else 2))
    rng.shuffle(result)
    return result


if __name__ == "__main__":
    roster = discover()
    print(Counter(r["stage"] for r in roster))
    if Counter(r["stage"] for r in roster) != {1: 5000, 2: 5000}:
        raise ValueError("split")
    (ROOT / "manifest.json").write_text(
        json.dumps(roster, sort_keys=True, indent=1) + "\n"
    )
