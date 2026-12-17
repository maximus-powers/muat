"""Run a pinned EvalPlus subset in a network-disabled, read-only worker."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal

import bigcode_open
import spool
from pilot.custody import (
    RESOURCES,
    VERSION,
    A,
    B,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.replay import read, screen_complete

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
OPEN = {"humaneval": list(range(1, 9)), "mbpp": [1, 2, 4, 5, 6, 13, 14, 15]}
OPEN["bigcodebench"] = list(range(1, 9))
DIGESTS = {
    "bigcodebench": bigcode_open.DIGEST,
    "humaneval": "f0a2e5a866fdf2c9a301dc51e7fadaca8821310c0f2cde54fc072eedbabfff89",
    "mbpp": "39255c85ca17fd2ea6aeb1b13963a9256dab32ead6887278d9796b5a2305aea7",
}


def subset(task: str) -> bytes:
    if task == "bigcodebench":
        return bigcode_open.subset()
    name, tag, expected = RELEASES[task]
    url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{tag}/{name}.jsonl.gz"
    with urllib.request.urlopen(url, timeout=90) as stream:
        data = gzip.decompress(stream.read())
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("EvalPlus release drift")
    lines = data.splitlines()
    selected = b"".join(lines[i] + b"\n" for i in OPEN[task])
    if hashlib.sha256(selected).hexdigest() != DIGESTS[task]:
        raise ValueError("EvalPlus selection drift")
    return selected


def item_scores(results: dict[str, Any], ids: list[str]) -> dict[str, float]:
    rows = results["eval"]
    if set(rows) != set(ids) or not ids or len(ids) != len(rows):
        raise ValueError("Missing or duplicate EvalPlus result")
    scores = {}
    for key in ids:
        (row,) = rows[key]
        statuses = [row[k] for k in ("base_status", "plus_status")]
        if any(s not in {"pass", "fail", "timeout"} for s in statuses):
            raise ValueError("Invalid EvalPlus outcome")
        scores[key] = float(statuses == ["pass", "pass"])
    return scores


def evaluate(arm: str, task: str, files: dict[str, str], data: bytes) -> str:
    hard = task == "bigcodebench"
    package = "bigcodebench" if hard else "evalplus"
    if hashlib.sha256(data).hexdigest() != DIGESTS[task] or version(package) != (
        "0.2.5" if hard else "0.3.1"
    ):
        raise ValueError("EvalPlus input or version drift")
    ids = [json.loads(line)["task_id"] for line in data.splitlines()]
    root = Path("/cache") / VERSION
    checkpoint = root / ("sources" if "/" not in arm else "candidates") / arm
    verify_checkpoint(checkpoint, files)
    started = datetime.now(UTC)
    timer = time.monotonic()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        selected = work / "subset.jsonl"
        selected.write_bytes(data)
        env = {**os.environ, task.upper() + "_OVERRIDE_PATH": str(selected)}
        samples = task + ".jsonl"
        for name, cmd in (
            bigcode_open.commands(str(checkpoint))
            if hard
            else (
                ("generation.log", ["pilot.generate", str(checkpoint), task]),
                (
                    "upstream.log",
                    [
                        "evalplus.evaluate",
                        "--dataset",
                        task,
                        "--samples",
                        samples,
                        "--parallel",
                        "2",
                    ],
                ),
            )
        ):
            log = work / name
            with log.open("xb") as out:
                proc = subprocess.run(
                    [sys.executable, "-m", *cmd],
                    cwd=work,
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if proc.returncode:
                raise RuntimeError(log.read_text(errors="replace")[-2000:])
        artifact = work / (task + "_eval_results.json")
        items = (
            bigcode_open.item_scores(work, ids)
            if hard
            else item_scores(read(artifact), ids)
        )
        payload = {
            p.name: p.read_bytes()
            for p in work.iterdir()
            if p.is_file() and p != selected
        }
        receipt = {
            "arm": arm,
            "task": task,
            "version": version(package),
            "indices": OPEN[task],
            "items": items,
            "score": sum(items.values()) / len(items),
            "call_id": modal.current_function_call_id(),
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "gpu_seconds": time.monotonic() - timer,
            "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
            "raw_output_sha256": sha(work / "upstream.log"),
            "input_subset_sha256": sha(selected),
            "logs": {n: sha(work / n) for n in payload},
        }
        payload["receipt.json"] = canonical(receipt)
        return spool.emit(
            {name: gzip.compress(blob, mtime=0) for name, blob in payload.items()}
        )


def launch(
    study: Path,
    arms: list[str],
    tasks: list[str],
    checkpoints: dict[str, dict[str, str]] | None = None,
    limit: int = 1,
) -> None:
    from pilot.open_run import runtime

    screen_complete(read(study / "results/prompt_screen.json"))
    if any(preflight(study.name).values()) or study.name not in (A, B):
        raise PermissionError("Expected empty custody")
    volume = modal.Volume.from_name(RESOURCES[study.name][0])
    cache = {task: subset(task) for task in tasks}
    if "bigcodebench" in tasks and len(tasks) != 1:
        raise ValueError("Separate BigCodeBench image required")
    base = (
        bigcode_open.image()
        if tasks == ["bigcodebench"]
        else runtime(study, "humaneval").add_local_file(
            Path(__file__).with_name("bigcode_open.py"), "/opt/packages/bigcode_open.py"
        )
    )
    image = base.add_local_file(Path(__file__), "/opt/packages/evalplus_open.py")
    app = modal.App("pareto-evalplus-open")
    with modal.Volume.ephemeral() as scratch:
        fn = app.function(
            image=image.add_local_file(Path(spool.__file__), "/opt/packages/spool.py"),
            volumes={"/cache": volume.read_only(), "/spool": scratch},
            gpu="L4",
            block_network=True,
            restrict_modal_access=True,
            retries=0,
            single_use_containers=True,
            max_containers=limit,
            cpu=4,
            memory=32768,
            timeout=7200,
            serialized=True,
            include_source=False,
        )(evaluate)
        state = (
            study.parents[2] / ".local_agent_state" / study.name / VERSION / "evalplus"
        )
        state.mkdir(parents=True, exist_ok=True)
        completed = {
            e.path
            for e in volume.listdir(VERSION + "/open", recursive=True)
            if e.path.endswith("/receipt.json")
        }
        with app.run(detach=True):
            calls = {}
            for arm in arms:
                if checkpoints is None:
                    if arm not in ("1.5B", "3B", "7B"):
                        raise ValueError("Expected stock")
                    files = json.loads(
                        b"".join(volume.read_file(f"{VERSION}/captures/{arm}.json"))
                    )["files"]
                else:
                    files = checkpoints[arm]
                for task in tasks:
                    prefix = f"{VERSION}/open/{arm}/{task}/"
                    if any(path.startswith(prefix) for path in completed):
                        continue
                    handle = state / (
                        arm.replace("/", "-")
                        + "-"
                        + task
                        + "-"
                        + DIGESTS[task][:12]
                        + ".json"
                    )
                    with handle.open("xb") as out:
                        call = fn.spawn(arm, task, files, cache[task])
                        out.write(canonical({"fc_id": call.object_id}))
                        out.flush()
                        os.fsync(out.fileno())
                        print(arm, task, call.object_id, flush=True)
                        calls[call.object_id] = (prefix, call)
            for call_id, (prefix, call) in calls.items():
                data = {
                    name: gzip.decompress(blob)
                    for name, blob in spool.retrieve(
                        scratch, call.object_id, call.get()
                    ).items()
                }
                receipt = json.loads(data["receipt.json"])
                if receipt["call_id"] != call_id or any(preflight(study.name).values()):
                    raise PermissionError("Call or custody mismatch")
                with volume.batch_upload() as batch:
                    for filename, content in data.items():
                        if Path(filename).name != filename:
                            raise ValueError("Bad artifact path")
                        batch.put_file(
                            io.BytesIO(content), "/" + prefix + call_id + "/" + filename
                        )
                print(receipt["arm"], receipt["task"], receipt["score"], flush=True)
