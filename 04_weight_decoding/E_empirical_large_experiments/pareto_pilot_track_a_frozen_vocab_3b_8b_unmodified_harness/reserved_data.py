"""Resolve only the registered confirmation IDs on the authorized coordinator."""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import pilot
from pilot.custody import VERSION, canonical, sha
from pilot.replay import read
from reserved_panel import REFERENCES, SPLIT, sizes

PILOT = Path(pilot.__file__).parent
ROOT = Path("/cache") / VERSION
STATE = ROOT / "stage2"
HELD_COUNTS = sizes(read(SPLIT))
LIGHT = tuple(t for t in ("aime24", "aime25", "math_500") if HELD_COUNTS[t])
CODE = ("humaneval", "mbpp", "bigcodebench")
LIVE = "livecodebench"
GROUPS = {
    "language": (
        "leaderboard_bbh",
        "leaderboard_musr",
        "ifeval",
        "mmlu_pro",
        "minerva_math",
    ),
    "math": LIGHT,
    "code": CODE,
    **({"live": (LIVE,)} if HELD_COUNTS[LIVE] else {}),
    "guard": (),
}


def digest(obj: object) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def selected(task: str) -> dict[str, list[int]]:
    groups = read(SPLIT)[task]
    result = {
        sub: sorted(row["reserved"]) for sub, row in groups.items() if row["reserved"]
    }
    if sum(map(len, result.values())) != HELD_COUNTS[task] or not result:
        raise ValueError("Incomplete reserved IDs")
    return result


def checkpoint(arm: str) -> Path:
    return ROOT / ("candidates" if "/" in arm else "sources") / arm


def release(task: str) -> list[bytes]:
    from evalplus_open import RELEASES

    name, tag, expected = RELEASES[task]
    url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{tag}/{name}.jsonl.gz"
    with urllib.request.urlopen(url, timeout=90) as stream:
        data = gzip.decompress(stream.read())
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("EvalPlus release drift")
    return data.splitlines()


def inputs(report: dict[str, Any]) -> dict[str, str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from pilot.panel import questions

    dest = STATE / "inputs"
    dest.mkdir(exist_ok=False)
    sources = read(PILOT / "sources.json")
    for task in (*LIGHT, *CODE, LIVE):
        if not HELD_COUNTS[task]:
            continue
        spec = sources[task]
        rows = list(questions(task, spec))
        if (
            hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            != report[task]["input_sha256"]
        ):
            raise ValueError("Screened question identity changed")
        ids = selected(task)[task]
        if task in LIGHT:
            lookup = {hashlib.sha256(rows[i].encode()).hexdigest(): i for i in ids}
            if len(lookup) != len(ids):
                raise ValueError("Duplicate contest problem")
            data = canonical(lookup)
        elif task in ("humaneval", "mbpp"):
            lines = release(task)
            for i in ids:
                if rows[i].strip() not in json.loads(lines[i])["prompt"]:
                    raise ValueError("EvalPlus question mismatch")
            data = b"".join(lines[i] + b"\n" for i in ids)
        else:
            paths = [
                hf_hub_download(
                    spec["dataset"],
                    name,
                    revision=spec["revision"],
                    repo_type="dataset",
                )
                for name in spec["files"]
            ]
            if task == LIVE:
                problems = []
                for file in paths:
                    with open(file, "rb") as stream:
                        for line in stream:
                            row = json.loads(line)
                            if "2025-02-01" <= row["contest_date"][:10] <= "2025-05-31":
                                problems.append(row)
                data = canonical([problems[i] for i in ids])
            else:
                (file,) = paths
                data = b"".join(
                    map(canonical, pq.read_table(file).take(ids).to_pylist())
                )
        if (
            task == "bigcodebench"
            and hashlib.sha256(data).hexdigest()
            != read(SPLIT.parent / REFERENCES)["selected"]["input_sha256"]
        ):
            raise ValueError("Offline reference subset changed")
        (dest / task).write_bytes(data)
    return {p.name: sha(p) for p in dest.iterdir()}
