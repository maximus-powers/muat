"""Run a fixed open slice with the installed leaderboard group and native metrics."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .custody import RESOURCES, VERSION, canonical, preflight, sha, verify_checkpoint
from .harness import PINS, execute, plan
from .paired import sample_items
from .panel import SOURCES
from .replay import read, screen_complete


def indices(task: str) -> dict[str, list[int]]:
    from .batch import selected

    return selected(task)


def stock(
    study: str, arm: str, report: dict[str, Any], task: str = "leaderboard_bbh"
) -> dict[str, Any]:
    import modal
    from huggingface_hub import HfApi

    screen_complete(report)
    if arm not in ("1.5B", "3B", "7B") or any(preflight(study).values()):
        raise PermissionError("Expected stock with empty custody")
    volume = modal.Volume.from_name(RESOURCES[study][0])
    volume.reload()
    root = Path("/cache") / VERSION
    capture = read(root / "captures" / f"{arm}.json")
    if capture["screen"] != hashlib.sha256(canonical(report)).hexdigest():
        raise ValueError("Stock capture drift")
    checkpoint = root / "sources" / arm
    verify_checkpoint(checkpoint, capture["files"])
    spec = read(SOURCES)[task]
    if HfApi().dataset_info(spec["dataset"]).sha != spec["revision"]:
        raise ValueError("Benchmark revision drift")
    call_id = modal.current_function_call_id()
    if not call_id:
        raise RuntimeError("Detached worker required")
    work = root / "open" / arm / task / call_id
    work.mkdir(parents=True, exist_ok=False)
    if task in ("math_500", "aime24", "aime25"):
        # LightEval creates a model-hash cache under an absolute model path.
        # Keep that cache in a private worker copy, outside the bound inventory.
        import shutil

        local = Path("/tmp") / call_id / arm
        shutil.copytree(checkpoint, local)
        verify_checkpoint(local, capture["files"])
        checkpoint = local
    op = plan(checkpoint, task, work / "output")
    if task in ("math_500", "aime24", "aime25"):
        import random

        ids = sorted(indices(task)[task])
        random.Random(42).shuffle(ids)
        selected = {task: ids}
        op = replace(
            op,
            cli_argv=(
                *op.cli_argv[:3],
                task + "_open|0",
                *op.cli_argv[4:],
                "--custom-tasks",
                str(Path(__file__).with_name("light_slice.py")),
            ),
        )
    else:
        selected = indices(task)
        op = replace(
            op,
            cli_argv=(
                *op.cli_argv,
                "--samples",
                json.dumps(selected),
                "--batch_size",
                "4",
            ),
        )
    start = datetime.now(UTC)
    timer = time.monotonic()
    log = work / "upstream.log"
    try:
        execute(op, log)
    except Exception:
        print(log.read_text()[-1600:])
        raise
    if op.upstream_package == "lighteval":
        import pyarrow.parquet as pq

        paths = sorted((work / "output").rglob("details_*.parquet"))
        if len(paths) != 1:
            raise ValueError("Expected one LightEval details file")
        detail = pq.read_table(paths[0]).to_pylist()
        if len(detail) != 8:
            raise ValueError("Unexpected LightEval count")
        metrics = [r.get("metric", r.get("metrics")) for r in detail]
        receipt = {
            "arm": arm,
            "task": task,
            "metrics": metrics,
            "indices": selected[task],
            "started_utc": start.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "call_id": call_id,
            "raw_output_sha256": sha(log),
            "details_sha256": sha(paths[0]),
            "gpu_seconds": time.monotonic() - timer,
            "version": PINS["lighteval"],
            "checkpoint_sha256": hashlib.sha256(
                canonical(capture["files"])
            ).hexdigest(),
        }
        (work / "receipt.json").write_bytes(canonical(receipt))
        volume.commit()
        return receipt
    paths = sorted((work / "output").rglob("samples_*.jsonl"))
    if len(paths) != len(selected):
        raise ValueError("Missing sample logs")
    logs = {
        p.name: [json.loads(line) for line in p.read_bytes().splitlines()]
        for p in paths
    }
    for subtask, ids in selected.items():
        matches = [
            rows
            for name, rows in logs.items()
            if name.startswith("samples_" + subtask + "_")
        ]
        if len(matches) != 1 or sorted(row["doc_id"] for row in matches[0]) != ids:
            raise ValueError("Wrong open items for " + task)
    items = sample_items(task, logs)
    result = {
        "arm": arm,
        "task": task,
        "started_utc": start.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "score": sum(items.values()) / len(items),
        "items": items,
        "raw_output_sha256": sha(log),
        "logs": {p.name: sha(p) for p in paths},
        "call_id": modal.current_function_call_id(),
        "gpu_seconds": time.monotonic() - timer,
        "version": PINS["lm_eval"],
        "checkpoint_sha256": hashlib.sha256(canonical(capture["files"])).hexdigest(),
    }
    (work / "receipt.json").write_bytes(canonical(result))
    volume.commit()
    return result
