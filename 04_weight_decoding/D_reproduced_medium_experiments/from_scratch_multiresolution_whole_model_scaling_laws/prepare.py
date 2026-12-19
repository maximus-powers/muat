"""Stage public development inputs and verify pinned recurrent model bytes."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

ROOT = Path("/out")
MAMBA = {
    "1.4b": "6e46eae61c27280517feef46f536d16b91076f08",
    "2.8b": "96c48e0292b63f5346b6d30061af2551f7101e26",
}
WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
GSM = "740312add88f781978c0658806c59bc2815b9866"


def fetch(url: str, path: Path, digest: str | None = None) -> str:
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        h = hashlib.sha256()
        with path.open("wb") as output:
            for block in response.iter_content(4 << 20):
                output.write(block)
                h.update(block)
    if digest and digest != h.hexdigest():
        raise ValueError("Checkpoint content mismatch")
    return h.hexdigest()


def recurrent(size: str) -> None:
    repo = f"state-spaces/mamba-{size}-hf"
    folder = ROOT / size
    folder.mkdir(exist_ok=True)
    rows = (
        json.loads(line)
        for file in sorted(Path("/atlas").glob("catalog_*.jsonl.gz"))
        for line in gzip.open(file)
    )
    (target,) = [r for r in rows if r["repo"] == repo]
    if target["split"] != "heldout" or target["revision"] != MAMBA[size]:
        raise ValueError("Target identity")
    base = f"https://huggingface.co/{repo}/resolve/{MAMBA[size]}/"
    hashes = {}
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        *target["shards"],
    ]:
        hashes[name] = fetch(base + name, folder / name, target["shards"].get(name))
    (folder / "origin.json").write_text(
        json.dumps(
            {
                "repo": repo,
                "revision": MAMBA[size],
                "component": target["component"],
                "files": hashes,
            }
        )
    )
    print(repo, hashes, flush=True)


def panel() -> None:
    import pyarrow.parquet as pq
    import datasets

    source = Path("/open")
    selection = ROOT / "selection"
    if selection.is_symlink():
        raise ValueError("Expected an ordinary copy of the development panel")
    selection.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.is_file():
            shutil.copyfile(file, selection / file.name)
    raw = ROOT / "wiki.parquet"
    print(
        fetch(
            f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{WIKI}/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
            raw,
        )
    )
    rows: list[list[Any]] = []
    for i, text in enumerate(pq.read_table(raw)["text"].to_pylist()):
        words = text.split()
        if 85 <= len(words) <= 160 and "=" not in text and "<unk>" not in text:
            rows.append(
                [
                    i,
                    "Continue this passage in the same style.\n\n"
                    + " ".join(words[:30]),
                    " ".join(words[30:]),
                ]
            )
        if len(rows) == 128:
            break
    if len(rows) != 128:
        raise ValueError("Missing text")
    (ROOT / "prose.json").write_text(json.dumps(rows))
    ds = datasets.load_dataset(
        "openai/gsm8k", "main", revision=GSM, cache_dir=str(ROOT / "gsm")
    )
    print(ds)


def tokenizer() -> None:
    tok = ROOT / "tokenizer"
    tok.mkdir(exist_ok=True)
    for name in ("merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(Path("/token") / name, tok / name)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as executor:
        futures = [executor.submit(recurrent, size) for size in MAMBA]
        futures.append(executor.submit(panel))
        for future in futures:
            future.result()
