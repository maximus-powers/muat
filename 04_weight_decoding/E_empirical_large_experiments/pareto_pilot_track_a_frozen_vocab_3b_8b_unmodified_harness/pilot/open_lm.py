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
    spec = read(SOURCES)[task]
    if task == "leaderboard_musr":
        return {
            "leaderboard_musr_" + split: list(range(1, 9))
            for split in ("murder_mysteries", "object_placements", "team_allocation")
        }
    if task == "ifeval":
        return {"ifeval": list(range(1, 9))}
    if task != "leaderboard_bbh":
        raise ValueError("No open sample plan")
    # The BBH canary is local index 0 of tracking_shuffled_objects_five_objects.
    return {
        "leaderboard_bbh_" + path.split("/")[0]: list(range(1, 9))
        for path in spec["files"]
    }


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
        # LightEval 0.13 shuffles with random.Random(42) before taking a prefix.
        import random

        from .canaries import RENAMES

        ids = list(range(report[task]["count"]))
        random.Random(42).shuffle(ids)
        if RENAMES[task][0] in ids[:8]:
            raise ValueError("Canary in open prefix")
        selected = {task: ids[:8]}
        argv = list(op.cli_argv)
        argv[2] = "batch_size=1,dtype=bfloat16,max_length=4096," + argv[2]
        op = replace(op, cli_argv=(*argv, "--max-samples", "8"))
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
