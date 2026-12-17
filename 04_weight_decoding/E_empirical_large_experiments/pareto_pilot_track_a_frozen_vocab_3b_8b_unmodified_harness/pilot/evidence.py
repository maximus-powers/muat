"""Recover native scores from hash-checked upstream output, including cached subsets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .batch import selected
from .custody import canonical, sha
from .harness import LCB_COMMIT, PINS
from .open_run import package
from .paired import sample_items
from .replay import counts, read


def digest(data: object) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


def logs_for(folder: Path, r: dict[str, Any]) -> dict[str, Path]:
    files = {}
    for name, h in r["logs"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe log path")
        (p,) = folder.rglob(name)
        if p.is_symlink() or sha(p) != h:
            raise ValueError("Log changed " + name)
        files[name] = p
    return files


def language(
    folder: Path, r: dict[str, Any], out: dict[str, Any], cached: bool
) -> dict[str, float]:
    task = r["task"]
    logs = {
        name: [json.loads(line) for line in p.read_bytes().splitlines()]
        for name, p in logs_for(folder, r).items()
    }
    ids = selected(task)
    subset = {}
    for sub, indices in ids.items():
        (rows,) = [v for k, v in logs.items() if k.startswith("samples_" + sub + "_")]
        chosen = [row for row in rows if row["doc_id"] in indices]
        if sorted(row["doc_id"] for row in chosen) != indices:
            raise ValueError("Wrong documents for " + sub)
        subset[sub] = chosen
    if not cached and (
        len(logs) != len(subset)
        or sum(map(len, logs.values())) != sum(map(len, subset.values()))
    ):
        raise ValueError("Unexpected extra samples")
    items = sample_items(task, subset)
    raw = sample_items(task, logs)
    if task == "minerva_math":
        exact = {
            row["doc_hash"]: float(row["exact_match"])
            for rows in logs.values()
            for row in rows
        }
        out["exact_match"] = exact
        if "command" not in r:
            raw = exact
    if raw != r["items"] or r["score"] != sum(raw.values()) / len(raw):
        raise ValueError("Upstream receipt mismatch")
    return items


def light(folder: Path, r: dict[str, Any]) -> dict[str, float]:
    import pyarrow.parquet as pq

    (path,) = folder.rglob("details_*.parquet")
    if sha(path) != r["details_sha256"]:
        raise ValueError("Details drift")
    rows = pq.read_table(path).to_pylist()
    mapping = read(Path(__file__).with_name("light_ids.json"))[r["task"]]
    items = {}
    ids = []
    for row, metric in zip(rows, r["metrics"], strict=True):
        query = row["doc"]["query"].split("\n\n", 1)[1].strip()
        key = hashlib.sha256(query.encode()).hexdigest()
        ids.append(mapping[key])
        (score,) = [v for k, v in metric.items() if k.startswith("pass@k:k=1")]
        if (
            score not in (0, 1)
            or metric != row.get("metric", row.get("metrics"))
            or any(v != score for v in metric.values())
        ):
            raise ValueError("Invalid pass@1")
        items[key] = float(score)
    if ids != r["indices"] or sorted(ids) != selected(r["task"])[r["task"]]:
        raise ValueError("LightEval order drift")
    return items


def code(folder: Path, r: dict[str, Any]) -> dict[str, float]:
    import bigcode_open
    import evalplus_open
    import live_open

    task = r["task"]
    logs = logs_for(folder, r)
    if task == "livecodebench":
        row = read(logs["upstream.json"])
        items = {
            key: float(v) for key, (v,) in zip(row["ids"], row["grades"], strict=True)
        }
        if (
            r["revision"] != LCB_COMMIT
            or row["metrics"][0]["pass@1"] != r["score"]
            or r["input_subset_sha256"] != live_open.DIGEST
        ):
            raise ValueError("LCB drift")
    else:
        if (
            r["input_subset_sha256"] != evalplus_open.DIGESTS[task]
            or sorted(r["indices"]) != selected(task)[task]
        ):
            raise ValueError("Code problem drift")
        ids = list(r["items"])
        items = (
            bigcode_open.item_scores(folder, ids)
            if task == "bigcodebench"
            else evalplus_open.item_scores(read(logs[task + "_eval_results.json"]), ids)
        )
    if items != r["items"] or sum(items.values()) / len(items) != r["score"]:
        raise ValueError("Code scores changed")
    return items


def extract(
    root: Path,
    arm: str,
    task: str,
    files: dict[str, str],
    report: dict[str, Any],
    history: dict[str, Any],
) -> dict[str, Any]:
    runner = package(task)
    old = history.get(arm + "-" + ("bbh" if task == "leaderboard_bbh" else task))
    known = old["call_id"] if old else None
    paths = [
        p
        for p in (root / "open" / arm / task).glob("*/receipt.json")
        if not (task == "ifeval" and p.parent.name == known)
    ]
    if not paths:
        raise FileNotFoundError(f"Missing {arm} {task}")
    (path,) = paths
    r = read(path)
    folder = path.parent
    cached = known == folder.name
    if known and task != "ifeval" and not cached:
        raise ValueError("Historical receipt replaced")
    if cached and old is not None and any(r[k] != v for k, v in old.items()):
        raise ValueError("Historical evidence drift")
    if (
        r["arm"] != arm
        or r["task"] != task
        or r["call_id"] != folder.name
        or r["checkpoint_sha256"] != digest(files)
        or r["raw_output_sha256"] != sha(folder / "upstream.log")
        or r["version"] != PINS[runner]
    ):
        raise ValueError("Unbound upstream measurement " + str(path))
    out = {
        k: r[k]
        for k in (
            "started_utc",
            "finished_utc",
            "raw_output_sha256",
            "call_id",
            "version",
            "checkpoint_sha256",
        )
    }
    for field in (
        "gpu_seconds",
        "command",
        "logs",
        "details_sha256",
        "input_subset_sha256",
        "indices",
    ):
        if field in r:
            out[field] = r[field]
    out.update(
        receipt_sha256=sha(path),
        input_sha256=report[task]["input_sha256"],
        runner=runner,
    )
    if runner == "lm_eval":
        items = language(folder, r, out, cached)
    elif runner == "lighteval":
        items = light(folder, r)
    else:
        items = code(folder, r)
    if len(items) != counts("open")[task]:
        raise ValueError("Incomplete item set")
    out.update(items=items, score=sum(items.values()) / len(items))
    return out
