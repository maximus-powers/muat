"""Take a stratified snapshot of public Hub metadata. Never resolve a floating revision downstream."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).parent
BASES = [
    f"{org}/{name}{suffix}"
    for org, name in [
        ("HuggingFaceTB", "SmolLM2-135M"),
        ("HuggingFaceTB", "SmolLM2-360M"),
        ("Qwen", "Qwen2.5-0.5B"),
        ("Qwen", "Qwen2.5-1.5B"),
    ]
    for suffix in ("", "-Instruct")
] + [
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    *[f"EleutherAI/pythia-{size}m" for size in (70, 160, 410)],
]
Row = dict[str, Any]


def snapshot() -> list[Row]:
    pools: dict[str, list[Row]] = {}
    used = set()

    def add(group: str, item: Row) -> None:
        name = item["id"]
        if (
            name.casefold() in used
            or item.get("private")
            or item.get("gated")
            or item.get("disabled")
            or not re.fullmatch("[0-9a-f]{40}", item.get("sha", ""))
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII)
            or re.search(r"_v[2]", name, re.IGNORECASE)
        ):
            return
        files = {s["rfilename"] for s in item["siblings"]}
        kind = next(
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
            kind != "adapter_model.safetensors" or "adapter_config.json" not in files
        ):
            return
        if group == "gguf" and (kind or not any(f.endswith(".gguf") for f in files)):
            return
        if group == "missing" and (
            kind or any(f.endswith((".safetensors", ".gguf")) for f in files)
        ):
            return
        if group in ("causal", "chat", "merge", "encoder") and (
            not kind or kind.startswith("adapter")
        ):
            return
        if group == "causal" and re.search("instruct|chat", name, re.IGNORECASE):
            group = "chat"
        used.add(name.casefold())
        pools.setdefault(group, []).append(
            {
                "repo": name,
                "trust_remote_code": False,
                "revision": item["sha"],
                "file": kind,
                "stratum": group,
                "tokenizer": "tokenizer.json" in files,
            }
        )

    def fetch(**kw: Any) -> list[Row]:
        params: Row = {"full": "true", "sort": "downloads", "limit": 500, **kw}
        response = requests.get(
            "https://huggingface.co/api/models", params=params, timeout=40
        )
        response.raise_for_status()
        return list(response.json())

    for name in BASES:
        r = requests.get("https://huggingface.co/api/models/" + name, timeout=30)
        r.raise_for_status()
        add("reference", r.json())
    for base in BASES[:6]:
        for x in fetch(filter="base_model:adapter:" + base, limit=180):
            add("adapter", x)
    for name in (
        "SmolLM2-135M",
        "pythia-70m",
        "SmolLM2-360M",
        "Qwen2.5-0.5B",
        "TinyLlama-1.1B",
        "pythia-160m",
        "pythia-410m",
        "Qwen2.5-1.5B",
    ):
        for x in fetch(search=name, limit=180):
            add("causal", x)
    queries: list[tuple[str, Row]] = [
        ("merge", {"filter": "mergekit"}),
        ("encoder", {"filter": "bert"}),
        ("gguf", {"filter": "gguf"}),
        ("missing", {"filter": "pytorch", "limit": 1000}),
    ]
    for group, query in queries:
        for x in fetch(**query):
            add(group, x)
    if len(pools.get("missing", [])) < 180:
        for x in fetch(search="gpt2", limit=1000):
            add("missing", x)
    print({k: len(v) for k, v in pools.items()})
    rng = random.Random(771341)
    result = []
    for group, count in {
        "reference": 6,
        "adapter": 120,
        "causal": 35,
        "chat": 35,
        "merge": 14,
        "encoder": 100,
        "gguf": 100,
        "missing": 90,
    }.items():
        rows = pools[group]
        if group == "reference":
            # Keep all shared adapter dependencies open, with no Stage 2 access.
            assert len(rows) == 12
        else:
            rng.shuffle(rows)
        assert len(rows) >= 2 * count, group
        for i, row in enumerate(rows[: 2 * count]):
            stage = 1 + i % 2
            if group == "reference":
                stage = 1
            if group == "missing" and i < 6:
                stage = 2
            result.append(row | {"stage": stage})
    rng.shuffle(result)
    # Move three more unsupported uploads to balance the open reference quota.
    for row in [x for x in result if x["stage"] == 1 and x["stratum"] == "missing"][:3]:
        row["stage"] = 2
    assert len(result) == 1000 and sum(x["stage"] == 1 for x in result) == 500
    return result


if __name__ == "__main__":
    (ROOT / "roster.json").write_text(json.dumps(snapshot(), indent=1) + "\n")
