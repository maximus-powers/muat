"""Materialize only the four registered open code subsets for scoring."""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

from banks import read, rows
from weights import ROOT, digest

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


def extract(task: str, *, selection: list[int] | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = read("sources.json")[task]
    indices = (
        read("split.json")["panels"][task]["open"] if selection is None else selection
    )
    selected = []
    if task in RELEASES:
        name, tag, expected = RELEASES[task]
        url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{tag}/{name}.jsonl.gz"
        with urllib.request.urlopen(url, timeout=90) as response:
            data = gzip.decompress(response.read())
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected EvalPlus release")
        prompts = list(rows(task, spec))
        for i in indices:
            entry = json.loads(data.splitlines()[i])
            if prompts[i][1].split(" https://")[0].strip() not in entry["prompt"]:
                raise ValueError(f"{task} prompt mismatch at {i}")
            selected.append(entry)
    else:
        paths = [
            hf_hub_download(
                spec["dataset"], name, revision=spec["revision"], repo_type="dataset"
            )
            for name in spec["files"]
        ]
        if task == "bigcodebench":
            selected = pq.read_table(paths[0]).take(indices).to_pylist()
        elif task == "livecodebench":
            candidates = [
                json.loads(line)
                for p in paths
                for line in Path(p).read_bytes().splitlines()
            ]
            candidates = [
                r
                for r in candidates
                if "2025-02-01" <= r["contest_date"][:10] <= "2025-05-31"
            ]
            selected = [candidates[i] for i in indices]
    if len(selected) != len(indices) or not indices:
        raise ValueError("Incomplete code panel")
    return selected


if __name__ == "__main__":
    records = {}
    for task in ("bigcodebench", "livecodebench", "humaneval", "mbpp"):
        path = ROOT / f"{task}-open.jsonl"
        values = extract(task)
        path.write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in values))
        records[task] = {
            "sha256": digest(path),
            "ids": [v.get("task_id", v.get("question_id")) for v in values],
        }
        print(task, records[task]["sha256"])
    Path("code_ids.json").write_text(json.dumps(records, indent=2) + "\n")
