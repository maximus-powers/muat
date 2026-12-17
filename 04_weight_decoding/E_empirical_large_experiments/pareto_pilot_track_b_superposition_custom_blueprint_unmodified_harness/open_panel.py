"""Run a fixed open slice with the installed leaderboard group and native metrics."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pilot.custody import (
    RESOURCES,
    VERSION,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.harness import PINS, execute, plan
from pilot.paired import sample_items
from pilot.panel import SOURCES
from pilot.replay import read, screen_complete


def indices(task: str) -> dict[str, list[int]]:
    table = read(Path(__file__).with_name("split.json"))[task]
    selected = {k: v["open"] for k, v in table.items() if v["open"]}
    if not selected:
        raise ValueError("No admitted split")
    return selected


def score(
    study: str, arm: str, report: dict[str, Any], task: str = "leaderboard_bbh"
) -> dict[str, Any]:
    import modal
    from huggingface_hub import HfApi

    screen_complete(report)
    if any(preflight(study).values()):
        raise PermissionError("Expected empty custody")
    volume = modal.Volume.from_name(RESOURCES[study][0])
    volume.reload()
    root = Path("/cache") / VERSION
    if arm == "1.5B":
        capture = read(root / "captures/1.5B.json")
    else:
        capture = read(root / "builds" / (arm.replace("/", "-") + ".json"))
        if not capture.get("eligible", {}).get(task, arm == "1.5B/same_size_champion"):
            raise ValueError("Excluded task")
    if capture["screen"] != hashlib.sha256(canonical(report)).hexdigest():
        raise ValueError("Stock capture drift")
    checkpoint = root / ("sources" if arm == "1.5B" else "candidates") / arm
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
        if task in ("leaderboard_bbh", "leaderboard_musr"):
            args = list(op.cli_argv)
            i = args.index("--tasks") + 1
            args[i : i + 1] = sorted(selected)
            op = replace(op, cli_argv=tuple(args))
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
        "indices": selected,
        "call_id": modal.current_function_call_id(),
        "gpu_seconds": time.monotonic() - timer,
        "version": PINS["lm_eval"],
        "checkpoint_sha256": hashlib.sha256(canonical(capture["files"])).hexdigest(),
    }
    (work / "receipt.json").write_bytes(canonical(result))
    volume.commit()
    return result


def launch(study: Path, arms: list[str], tasks: list[str], limit: int) -> None:
    import os

    import modal
    from pilot.open_run import package, runtime

    from admission import eligibility

    if any(preflight(study.name).values()) or not 1 <= limit <= 5:
        raise PermissionError("Custody or worker limit")
    if len({package(t) for t in tasks}) != 1 or ("ifeval" in tasks and len(tasks) > 1):
        raise ValueError("Incompatible worker images")
    report = read(study / "results/prompt_screen.json")
    matrix = eligibility(read(study / "results/development_runs.json")["runs"])
    vol = modal.Volume.from_name(RESOURCES[study.name][0])
    im = runtime(study, tasks[0])
    if tasks == ["ifeval"]:
        im = (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("git", "build-essential")
            .pip_install(
                "lm-eval[hf,ifeval,math]==0.4.13",
                "transformers==4.57.3",
                "datasets==4.8.5",
                "scipy",
            )
            .env({"PYTHONPATH": "/opt/packages", "TOKENIZERS_PARALLELISM": "false"})
        )
        for src in [
            SOURCES.parent,
            *(study.parents[2] / "04_weight_decoding/weight-decoding/src").iterdir(),
            *(
                study.parents[2]
                / "02_behavioral_fingerprinting/behavioral-fingerprinting/src"
            ).iterdir(),
            *(
                study.parents[2] / "03_behavioral_algebra/behavioral-algebra/src"
            ).iterdir(),
        ]:
            if (src / "__init__.py").is_file():
                im = im.add_local_dir(
                    src, "/opt/packages/" + src.name, ignore=["**/__pycache__/**"]
                )
    for name in ("light_slice.py", "split.json", "light_ids.json", "open_panel.py"):
        im = im.add_local_file(study / name, "/opt/packages/" + name)
    app = modal.App("muat-blueprint-open-panel")
    fn = app.function(
        image=im,
        env={
            "HF_HUB_OFFLINE": "0",
            "HF_DATASETS_OFFLINE": "0",
            "HF_HOME": "/tmp/hf",
            "HF_HUB_DISABLE_XET": "1",
        },
        gpu="L4",
        cpu=4,
        memory=32768,
        volumes={"/cache": vol},
        timeout=18000,
        retries=0,
        max_containers=limit,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )(score)
    state = study.parents[2] / ".local_agent_state" / study.name / VERSION / "panel"
    state.mkdir(parents=True, exist_ok=True)
    with app.run(detach=True):
        calls = {}
        for arm in arms:
            for task in tasks:
                if not matrix[arm][task]:
                    continue
                stem = (
                    arm.replace("/", "-")
                    + "-"
                    + task
                    + "-"
                    + hashlib.sha256(canonical(indices(task))).hexdigest()[:12]
                )
                with (state / (stem + ".json")).open("xb") as out:
                    call = fn.spawn(study.name, arm, report, task)
                    out.write(canonical({"fc_id": call.object_id}))
                    out.flush()
                    os.fsync(out.fileno())
                    calls[stem] = call
                    print(stem, call.object_id, flush=True)
        for stem, call in calls.items():
            result = call.get()
            print(stem, result.get("score", result.get("metrics")), flush=True)
