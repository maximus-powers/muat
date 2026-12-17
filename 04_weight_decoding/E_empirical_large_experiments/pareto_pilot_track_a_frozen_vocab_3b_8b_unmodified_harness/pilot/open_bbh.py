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

TASK = "leaderboard_bbh"


def indices() -> dict[str, list[int]]:
    spec = read(SOURCES)[TASK]
    # The BBH canary is local index 0 of tracking_shuffled_objects_five_objects.
    return {
        "leaderboard_bbh_" + path.split("/")[0]: list(range(1, 9))
        for path in spec["files"]
    }


def stock(study: str, arm: str, report: dict[str, Any]) -> dict[str, Any]:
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
    spec = read(SOURCES)[TASK]
    if HfApi().dataset_info(spec["dataset"]).sha != spec["revision"]:
        raise ValueError("BBH revision drift")
    call_id = modal.current_function_call_id()
    if not call_id:
        raise RuntimeError("Detached worker required")
    work = root / "open" / arm / TASK / call_id
    work.mkdir(parents=True, exist_ok=False)
    op = plan(checkpoint, TASK, work / "output")
    selected = indices()
    op = replace(
        op,
        cli_argv=(*op.cli_argv, "--samples", json.dumps(selected), "--batch_size", "4"),
    )
    start = datetime.now(UTC)
    timer = time.monotonic()
    log = work / "upstream.log"
    try:
        execute(op, log)
    except Exception:
        print(log.read_text()[-1600:])
        raise
    paths = sorted((work / "output").rglob("samples_*.jsonl"))
    if len(paths) != len(selected):
        raise ValueError("Missing sample logs")
    logs = {
        p.name: [json.loads(line) for line in p.read_bytes().splitlines()]
        for p in paths
    }
    for task, ids in selected.items():
        matches = [
            rows
            for name, rows in logs.items()
            if name.startswith("samples_" + task + "_")
        ]
        if len(matches) != 1 or sorted(row["doc_id"] for row in matches[0]) != ids:
            raise ValueError("Wrong open items for " + task)
    items = sample_items(TASK, logs)
    result = dict(
        arm=arm,
        task=TASK,
        started_utc=start.isoformat(),
        finished_utc=datetime.now(UTC).isoformat(),
        score=sum(items.values()) / len(items),
        items=items,
        raw_output_sha256=sha(log),
        logs={p.name: sha(p) for p in paths},
        call_id=modal.current_function_call_id(),
        gpu_seconds=time.monotonic() - timer,
        version=PINS["lm_eval"],
        checkpoint_sha256=hashlib.sha256(canonical(capture["files"])).hexdigest(),
    )
    (work / "receipt.json").write_bytes(canonical(result))
    volume.commit()
    return result
