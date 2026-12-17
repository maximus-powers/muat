"""Keep new reserved names outside both open catalogs and historical snapshots."""

from __future__ import annotations

import json
import random
import subprocess
from collections import Counter, defaultdict
from typing import Any

import requests
from catalog import BASES, ROOT, add_candidate

BASE = "17a6179465d3b91e15715950adb2d8c3308815c8"
SMALL = (
    ROOT.parents[2]
    / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/roster.json"
)
QUERIES = {
    "adapter": [
        ("filter", "base_model:adapter:" + name)
        for name in BASES + ["Qwen/Qwen2.5-0.5B"]
    ]
    + [("filter", "peft"), ("filter", "lora"), ("search", "lora")],
    "chat": [
        ("search", x)
        for x in (
            "SmolLM2-135M-Instruct",
            "Qwen2.5-0.5B-Instruct",
            "TinyLlama-1.1B-Chat",
        )
    ],
    "causal": [
        ("search", x)
        for x in (
            "SmolLM2-135M",
            "pythia-70m",
            "SmolLM2-360M",
            "pythia-160m",
            "Qwen2.5-0.5B",
            "llama",
            "mistral",
        )
    ],
    "encoder": [("filter", "bert"), ("filter", "roberta")],
    "merge": [("search", "merge"), ("search", "merged"), ("filter", "mergekit")],
    "gguf": [("filter", "gguf")],
    "missing": [("filter", "pytorch"), ("search", "gpt2"), ("filter", "tf")],
    "math": [("search", "math"), ("search", "gsm8k")],
    "code": [("search", "code"), ("search", "python")],
    "biomedical": [("search", "medical"), ("search", "bio")],
    "language": [("filter", "translation"), ("filter", "text-classification")],
    "image": [("filter", "image-classification"), ("filter", "text-to-image")],
    "audio": [
        ("filter", "automatic-speech-recognition"),
        ("filter", "audio-classification"),
        ("filter", "text-to-speech"),
    ],
}
Row = dict[str, Any]


def separate() -> None:
    paths = [SMALL, ROOT / "manifest.json"]
    rosters = [json.loads(p.read_bytes()) for p in paths]
    forbidden = {r["repo"].lower() for rows in rosters for r in rows if r["stage"] == 1}
    forbidden.update(
        r["repo"].lower() for r in json.loads((ROOT / "controls.json").read_bytes())
    )
    for p in paths:
        historical = json.loads(
            subprocess.check_output(
                ["git", "show", BASE + ":" + str(p.relative_to(ROOT.parents[2]))],
                cwd=ROOT,
            )
        )
        forbidden.update(r["repo"].lower() for r in historical)
    used = forbidden | {r["repo"].lower() for rows in rosters for r in rows}
    replacements = []
    for rows in rosters:
        for row in rows:
            if row["stage"] != 2:
                continue
            if row["repo"].lower() in forbidden:
                replacements.append(row)
            forbidden.add(row["repo"].lower())
    needs = Counter(r["stratum"] for r in replacements)
    groups: dict[str, list[Row]] = defaultdict(list)
    rng = random.Random(928747)
    for group, queries in QUERIES.items():
        for key, q in queries:
            if len(groups[group]) >= needs[group]:
                break
            url = "https://huggingface.co/api/models"
            for page in range(8):
                params = {"full": "true", "sort": "downloads", "limit": "1000", key: q}
                response = requests.get(
                    url, params=params if not page else None, timeout=90
                )
                response.raise_for_status()
                for item in response.json():
                    add_candidate(group, item, used, groups)
                url = response.links.get("next", {}).get("url", "")
                if not url or len(groups[group]) >= needs[group]:
                    break
        print(group, needs[group], len(groups[group]), flush=True)
        if len(groups[group]) < needs[group]:
            raise ValueError(group)
        rng.shuffle(groups[group])
    for row in replacements:
        source = dict(groups[row["stratum"]].pop(), stage=2)
        row.update({k: source[k] for k in row})
    for p, rows in zip(paths, rosters, strict=True):
        p.write_text(json.dumps(rows, sort_keys=p != SMALL, indent=1) + "\n")


if __name__ == "__main__":
    separate()
