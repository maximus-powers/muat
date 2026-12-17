"""Build the question-only comparison banks before accessing model responses."""

from __future__ import annotations

import json
import random
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from sources import SUITES

DATA = Path("/cache/stage1/data")
RELEASES = {
    "humaneval": (
        "HumanEvalPlus",
        "v0.1.10",
        "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f",
    ),
    "mbpp": (
        "MbppPlus",
        "v0.2.0",
        "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad",
    ),
}


def read_rows(name: str, pins: dict[str, str]) -> list[dict[str, Any]]:
    if name in RELEASES:
        import gzip
        import urllib.request

        stem, version, digest = RELEASES[name]
        file = DATA / (stem + ".jsonl")
        if not file.exists():
            url = f"https://github.com/evalplus/{stem.lower()}_release/releases/download/{version}/{stem}.jsonl.gz"
            file.write_bytes(gzip.decompress(urllib.request.urlopen(url).read()))
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("EvalPlus data drift")
        return [json.loads(x) for x in file.read_text().splitlines() if x.strip()]
    repo, part, _ = SUITES[name]
    path = Path(hf_hub_download(repo, part, revision=pins[name], repo_type="dataset"))
    if part.endswith("jsonl"):
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return list(pq.read_table(path).to_pylist())


def twin(text: str) -> str:
    # Rename a code identifier, math variable or proper name consistently.
    match = re.search(
        r"\bdef (\w+)\(|\bassert (\w+)\(|\b([a-z])\b(?=[\^_+=])|(?<= )([A-Z][a-z]{2,})\b",
        text,
    )
    if match:
        old = next(x for x in match.groups() if x)
        new = (
            "z"
            if len(old) == 1 and old != "z"
            else "Juno"
            if old.istitle()
            else "omega"
        )
        if new not in text:
            return re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    return text.replace(" ", "  ", 1)


def prepare() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    pins = json.loads(Path("sources.json").read_text())["data"]
    canaries = {}
    for s, (_, _, key) in SUITES.items():
        rows = read_rows(s, pins)
        text = [r[key] for r in rows]
        ids = random.Random("canary43" + s).sample(range(len(rows)), 16)
        canaries[s] = [(i, text[i], twin(text[i])) for i in ids]
        if not all(a != b for _, a, b in canaries[s]):
            raise ValueError(s)
        (DATA / (s + ".json")).write_text(json.dumps(rows))
    (DATA / "canaries.json").write_text(json.dumps(canaries))
    prose = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    lines = [
        r["text"].strip()
        for r in pq.read_table(prose).to_pylist()
        if 300 < len(r["text"]) < 750
    ]
    (DATA / "prose.json").write_text(json.dumps(random.Random(43).sample(lines, 1400)))


if __name__ == "__main__":
    prepare()
