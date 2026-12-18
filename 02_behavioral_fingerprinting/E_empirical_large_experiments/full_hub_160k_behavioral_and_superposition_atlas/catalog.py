"""Survey public Hub commits in download order. No model payload is cached."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import aiohttp

Row = dict[str, Any]
FAMILIES = (
    "causal_text_llm",
    "vision_language_vlm",
    "vision_encoder_diffusion",
    "audio_speech",
    "ssm_recurrent",
    "bidirectional_encoder",
)
TASKS = {
    "text-generation": (0, 94000),
    "image-text-to-text": (1, 12000),
    "image-classification": (2, 24000),
    "zero-shot-image-classification": (2, 2000),
    "text-to-image": (2, 2500),
    "automatic-speech-recognition": (3, 12000),
    "audio-classification": (3, 3500),
    "mamba": (4, 2000),
    "mamba2": (4, 1300),
    "rwkv": (4, 1300),
    "jamba": (4, 500),
    "feature-extraction": (5, 16000),
    "fill-mask": (5, 16000),
    "text-classification": (5, 18000),
}
ROOT = Path(os.environ.get("ATLAS_ROOT", "/atlas"))
HUB = "https://huggingface.co"
FIELDS = [
    "sha",
    "private",
    "disabled",
    "gated",
    "safetensors",
    "tags",
    "siblings",
    "pipeline_tag",
]


def clean(item: Row, index: int) -> Row | None:
    name = item["id"]
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII)
        or ".." in name
        or item.get("private") is not False
        or item.get("disabled")
        or not re.fullmatch("[a-f0-9]{40}", item.get("sha", ""))
    ):
        return None
    files = sorted(
        f["rfilename"]
        for f in item.get("siblings", [])
        if f["rfilename"].endswith(".safetensors")
        and re.fullmatch(r"[\w./-]+", f["rfilename"])
        and ".." not in f["rfilename"]
    )
    tags = item.get("tags", [])
    parents = sorted(
        {
            t.split(":")[-1].lower()
            for t in tags
            if t.startswith("base_model:")
            and "/" in t
            and t.split(":")[-1].lower() != name.lower()
        }
    )
    if set(tags) & {"mamba", "mamba2", "rwkv", "jamba", "falcon_mamba"}:
        index = 4
    elif item.get("pipeline_tag") in TASKS:
        index = TASKS[item["pipeline_tag"]][0]
    quant = sorted(
        {
            k
            for k in (
                "nf4",
                "4bit",
                "4-bit",
                "awq",
                "gptq",
                "int4",
                "fp8",
                "8-bit",
                "int8",
                "bitsandbytes",
                "gguf",
            )
            if k in (name + " " + " ".join(tags)).lower()
        }
    )
    return dict(
        repo=name,
        revision=item["sha"],
        family=FAMILIES[index],
        gated=item.get("gated", False),
        files=files,
        parents=parents,
        adapter="adapter_model.safetensors" in files or "peft" in tags,
        merge="mergekit" in tags or len(parents) > 1,
        quantization=quant,
        parameters=(item.get("safetensors") or {}).get("total"),
        tags=tags,
    )


async def fetch(
    session: aiohttp.ClientSession, url: str, **opts: Any
) -> tuple[Any, str]:
    for attempt in range(8):
        try:
            async with session.get(url, **opts) as r:
                if r.status == 429:
                    match = re.search(r"t=(\d+)", r.headers.get("ratelimit", ""))
                    await asyncio.sleep(int(match[1]) + 2 if match else 310)
                    continue
                if r.status < 500:
                    r.raise_for_status()
                    return await r.json(), str(
                        r.links["next"]["url"]
                    ) if "next" in r.links else ""
        except (
            aiohttp.ClientConnectionError,
            asyncio.TimeoutError,
            aiohttp.ClientPayloadError,
        ):
            pass
        await asyncio.sleep(2**attempt)
    raise RuntimeError("Hub listing retries exhausted")


async def survey(session: aiohttp.ClientSession, task: str, n: int) -> None:
    index, limit = TASKS[task]
    out = ROOT / "survey" / task
    out.mkdir(parents=True, exist_ok=True)
    url = HUB + "/api/models"
    seen: set[str] = set()
    i = 0
    while url and len(seen) < min(n, limit):
        dest = out / f"{i:04d}.json.gz"
        if dest.exists():
            content = json.loads(gzip.decompress(dest.read_bytes()))
            rows, url = content["rows"], content["next"]
        else:
            opts = (
                {
                    "filter": task,
                    "sort": "downloads",
                    "direction": "-1",
                    "limit": "1000",
                    "expand": FIELDS,
                }
                if not i
                else {}
            )
            items, url = await fetch(session, url, params=opts)
            rows = []
            for item in items:
                row = clean(item, index)
                if (
                    row
                    and row["family"] == FAMILIES[index]
                    and not row["gated"]
                    and row["parameters"]
                    and len(row["files"]) == 1
                ):
                    rows.append(row)
            temp = dest.with_suffix(".part")
            temp.write_bytes(
                gzip.compress(
                    json.dumps(dict(rows=rows, next=url), sort_keys=True).encode(),
                    mtime=0,
                )
            )
            temp.replace(dest)
        seen.update(row["repo"].lower() for row in rows)
        i += 1
        if i % 20 == 0:
            print(task, i, len(seen), flush=True)
    print("finished", task, i, len(seen), flush=True)


async def main(n: int) -> None:
    auth = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
    async with aiohttp.ClientSession(
        headers=auth, connector=aiohttp.TCPConnector(limit=5)
    ) as session:
        await asyncio.gather(*(survey(session, t, n) for t in TASKS))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
