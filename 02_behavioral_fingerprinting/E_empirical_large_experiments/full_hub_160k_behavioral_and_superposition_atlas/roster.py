"""Pin an a priori cohort by exact revision and weight file set."""

from __future__ import annotations

import asyncio
import json
import os
import re

import aiohttp

from catalog import HUB, ROOT, Row, clean, fetch
from headers import Reader, digest

TEXT = [
    *[
        f"Qwen/Qwen2.5-{kind}{size}B{suffix}"
        for kind, sizes in [
            ("", ("0.5", "1.5", "3", "7", "14", "32", "72")),
            ("Coder-", ("0.5", "1.5", "3", "7", "14", "32")),
            ("Math-", ("1.5", "7")),
        ]
        for size in sizes
        for suffix in ("", "-Instruct")
    ],
    *[f"deepseek-ai/DeepSeek-R1-Distill-Qwen-{n}B" for n in ("1.5", 7, 14, 32)],
    *[
        f"meta-llama/Llama-3.{v}-{n}B{s}"
        for v, n in ((2, 1), (2, 3), (1, 8))
        for s in ("", "-Instruct")
    ],
    *[f"{org}/gemma-2-2b{s}" for org in ("google", "unsloth") for s in ("", "-it")],
    "mistralai/Mistral-7B-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "mistralai/Mistral-7B-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.3",
    *[f"Qwen/Qwen3-{n}B{s}" for n in ("0.6", "1.7", 4, 8) for s in ("", "-Base")],
    *[
        f"HuggingFaceTB/SmolLM2-{n}{s}"
        for n in ("135M", "360M", "1.7B")
        for s in ("", "-Instruct")
    ],
    "microsoft/phi-1_5",
    "microsoft/phi-2",
    "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct",
    *[f"EleutherAI/pythia-{n}" for n in ("70m", "160m", "410m", "1b", "1.4b", "2.8b")],
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-2-0425-1B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
]
TEXT.extend(
    [
        "Qwen/Qwen2-0.5B",
        "Qwen/Qwen2-0.5B-Instruct",
        "Qwen/Qwen2-1.5B",
        "Qwen/Qwen2-1.5B-Instruct",
        "Qwen/Qwen2-7B",
        "Qwen/Qwen2-7B-Instruct",
        "HuggingFaceTB/SmolLM3-3B-Base",
        "HuggingFaceTB/SmolLM3-3B",
        "allenai/OLMo-2-1124-7B",
        "allenai/OLMo-2-1124-7B-Instruct",
        "microsoft/Phi-4-mini-instruct",
        "HuggingFaceTB/SmolLM-1.7B",
        "HuggingFaceTB/SmolLM-1.7B-Instruct",
        "tiiuae/Falcon3-1B-Base",
        "tiiuae/Falcon3-3B-Base",
        "tiiuae/Falcon3-7B-Base",
    ]
)
VLM = [
    *[f"Qwen/Qwen2.5-VL-{n}B-Instruct" for n in (3, 7)],
    *[f"Qwen/Qwen2-VL-{n}B{s}" for n in (2, 7) for s in ("", "-Instruct")],
    *[f"HuggingFaceTB/SmolVLM-{n}-Instruct" for n in ("256M", "500M")],
    "HuggingFaceTB/SmolVLM-Instruct",
    "HuggingFaceTB/SmolVLM-Base",
    "llava-hf/llava-1.5-7b-hf",
    "llava-hf/llava-v1.6-mistral-7b-hf",
    "HuggingFaceM4/idefics3-8b-llama3",
    "OpenGVLab/InternVL3-1B-hf",
    "OpenGVLab/InternVL3-2B-hf",
]
VISION = [
    *[
        f"google/siglip-{v}"
        for v in (
            "base-patch16-224",
            "base-patch16-256",
            "base-patch16-384",
            "base-patch16-512",
            "large-patch16-256",
            "large-patch16-384",
            "so400m-patch14-384",
            "so400m-patch14-224",
            "base-patch16-256-multilingual",
        )
    ],
    *[
        f"google/siglip2-{v}"
        for v in (
            "base-patch16-224",
            "base-patch16-256",
            "base-patch16-384",
            "base-patch16-512",
            "large-patch16-256",
            "large-patch16-384",
            "so400m-patch14-384",
        )
    ],
    *[
        f"openai/clip-vit-{v}"
        for v in ("base-patch32", "base-patch16", "large-patch14", "large-patch14-336")
    ],
    "google/vit-base-patch16-224",
    "google/vit-base-patch16-224-in21k",
    "facebook/dinov2-small",
    "facebook/dinov2-base",
    "facebook/convnext-tiny-224",
]
AUDIO = [
    "Qwen/Qwen2-Audio-7B",
    "Qwen/Qwen2-Audio-7B-Instruct",
    *[
        f"openai/whisper-{v}"
        for v in (
            "tiny",
            "tiny.en",
            "base",
            "base.en",
            "small",
            "small.en",
            "medium",
            "medium.en",
            "large-v2",
            "large-v3",
            "large-v3-turbo",
        )
    ],
    "facebook/wav2vec2-base-960h",
    "facebook/hubert-base-ls960",
]
SSM = [
    *[
        f"state-spaces/mamba-{v}-hf"
        for v in ("130m", "370m", "790m", "1.4b", "2.8b", "2.8b-slimpj")
    ],
    *[f"state-spaces/mamba2-{v}" for v in ("130m", "370m", "780m", "1.3b", "2.7b")],
    "tiiuae/falcon-mamba-7b",
    "tiiuae/falcon-mamba-7b-instruct",
    *[f"RWKV/rwkv-4-{v}-pile" for v in ("169m", "430m", "1b5", "3b")],
]
ENC = [
    "answerdotai/ModernBERT-base",
    "answerdotai/ModernBERT-large",
    "microsoft/deberta-v3-base",
    "microsoft/deberta-v3-small",
    "google-bert/bert-base-uncased",
    "google-bert/bert-base-cased",
    "FacebookAI/roberta-base",
    "FacebookAI/roberta-large",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-small-v2",
    "intfloat/e5-base-v2",
    "intfloat/e5-large-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
]
CONTEXT = [
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-V3",
    "Qwen/Qwen2.5-Math-72B",
    "Qwen/Qwen2.5-Math-72B-Instruct",
    "google/gemma-2-9b",
    "google/paligemma-3b-pt-224",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "black-forest-labs/FLUX.1-schnell",
]
GROUPS = [TEXT, VLM, VISION, AUDIO, SSM, ENC, CONTEXT]


async def pin(reader: Reader, name: str, family: int) -> Row:
    item, _ = await fetch(
        reader.client, HUB + "/api/models/" + name, params={"blobs": "true"}
    )
    row = clean(item, min(family, 5))
    if row is None:
        raise ValueError("invalid model")
    from catalog import FAMILIES

    if family < 6:
        row["family"] = FAMILIES[family]
    elif name.startswith(("stabilityai", "black-forest-labs")):
        row["family"] = FAMILIES[2]
    elif "paligemma" in name:
        row["family"] = FAMILIES[1]
    else:
        row["family"] = FAMILIES[0]
    objects = {
        x["rfilename"]: x["lfs"]["sha256"] for x in item["siblings"] if "lfs" in x
    }
    files = sorted(
        f for f in objects if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f)
    )
    if not files and family == 6:
        files = sorted(
            f
            for f in objects
            if f.startswith(("unet/", "transformer/"))
            and f.endswith(".safetensors")
            and "fp16" not in f
        )
    if not files:
        files = sorted(
            f for f in objects if re.fullmatch(r"pytorch_model(-\d+-of-\d+)?\.bin", f)
        )
    if not files:
        raise ValueError("no supported weights")
    shards = {f: objects[f] for f in files}
    row.update(
        files=files,
        shards=shards,
        lfs_oid=objects[files[0]]
        if len(files) == 1
        else digest(sorted(shards.values())),
        group=family,
    )
    if files[0].endswith(".safetensors"):
        header = await reader.inspect(row, files[0])
        if header["oid"] != objects[files[0]]:
            raise ValueError("object mismatch")
        row["header"] = header
    return row


async def main() -> None:
    out = ROOT / "pins"
    out.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(
        headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
        connector=aiohttp.TCPConnector(limit=8),
    ) as session:
        reader = Reader(session)

        async def work(name: str, family: int) -> None:
            path = out / (name.replace("/", "__") + ".json")
            if path.exists():
                return
            try:
                row = await pin(reader, name, family)
            except (ValueError, aiohttp.ClientError, KeyError) as e:
                print("excluded", name, str(e).split(",")[0][:50], flush=True)
                return
            path.write_text(json.dumps(row, sort_keys=True) + "\n")

        await asyncio.gather(
            *(work(name, i) for i, group in enumerate(GROUPS) for name in group)
        )


if __name__ == "__main__":
    asyncio.run(main())
