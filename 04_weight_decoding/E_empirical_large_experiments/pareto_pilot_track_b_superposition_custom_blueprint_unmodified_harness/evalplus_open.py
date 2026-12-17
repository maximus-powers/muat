"""Run a pinned EvalPlus subset in a network-disabled, read-only worker."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal
from pilot.custody import (
    RESOURCES,
    VERSION,
    B,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.replay import read, screen_complete

import bigcode_open
import spool

NATIVE_VOCAB = "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"


def decoder_checkpoint(
    root: Path, checkpoint: Path, files: dict[str, str], work: Path
) -> Path:
    """Materialize the slow tokenizer's vocabulary only in a private directory."""
    verify_checkpoint(checkpoint, files)
    if "vocab.json" in files:
        return checkpoint
    source = root / "sources/1.5B/vocab.json"
    if (
        sha(source) != NATIVE_VOCAB
        or read(source) != read(checkpoint / "tokenizer.json")["model"]["vocab"]
    ):
        raise ValueError("Stock and exported vocabulary differ")
    local = work / "model"
    shutil.copytree(checkpoint, local)
    shutil.copyfile(source, local / "vocab.json")
    verify_checkpoint(local, {**files, "vocab.json": NATIVE_VOCAB})
    return local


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
    selected = release_subset(task, OPEN[task])
    if hashlib.sha256(selected).hexdigest() != DIGESTS[task]:
        raise ValueError("EvalPlus selection drift")
    return selected


def release_subset(task: str, indices: list[int]) -> bytes:
    name, tag, expected = RELEASES[task]
    url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{tag}/{name}.jsonl.gz"
    with urllib.request.urlopen(url, timeout=90) as stream:
        data = gzip.decompress(stream.read())
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("EvalPlus release drift")
    lines = data.splitlines()
    return b"".join(lines[i] + b"\n" for i in indices)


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


def check_display(log: str, items: dict[str, float]) -> None:
    """The final printed pass@1 is the rounded Base + Extra Tests value."""
    import re

    values = re.findall(r"pass@1:\s*([0-9.]+)", re.sub(r"\x1b\[[0-9;]*m", "", log))
    exact = sum(items.values()) / len(items)
    if values and float(values[-1]) not in {exact, round(exact, 3)}:
        raise ValueError("EvalPlus display disagrees with item statuses")


def evaluate(
    arm: str,
    task: str,
    files: dict[str, str],
    data: bytes,
    call_id: str,
    checkpoint: Path,
    *,
    indices: list[int] | None = None,
    expected: str | None = None,
) -> dict[str, bytes]:
    hard = task == "bigcodebench"
    package = "bigcodebench" if hard else "evalplus"
    if hashlib.sha256(data).hexdigest() != (expected or DIGESTS[task]) or version(
        package
    ) != ("0.2.5" if hard else "0.3.1"):
        raise ValueError("EvalPlus input or version drift")
    ids = [json.loads(line)["task_id"] for line in data.splitlines()]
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
        if not hard:
            check_display((work / "upstream.log").read_text(errors="replace"), items)
        payload = {
            p.name: p.read_bytes()
            for p in work.iterdir()
            if p.is_file() and p != selected
        }
        receipt = {
            "arm": arm,
            "task": task,
            "version": version(package),
            "indices": indices if indices is not None else OPEN[task],
            "items": items,
            "score": sum(items.values()) / len(items),
            "call_id": call_id,
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "gpu_seconds": time.monotonic() - timer,
            "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
            "raw_output_sha256": sha(work / "upstream.log"),
            "input_subset_sha256": sha(selected),
            "logs": {n: sha(work / n) for n in payload},
        }
        if "vocab.json" not in files:
            receipt["native_vocab_sha256"] = NATIVE_VOCAB
        payload["receipt.json"] = canonical(receipt)
        return {name: gzip.compress(blob, mtime=0) for name, blob in payload.items()}


def evaluate_group(arm: str, files: dict[str, str], subsets: dict[str, bytes]) -> str:
    root = Path("/cache") / VERSION
    checkpoint = root / ("candidates" if "/" in arm else "sources") / arm
    call_id = modal.current_function_call_id()
    if not call_id:
        raise RuntimeError("Detached call required")
    payload = {}
    with TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=3) as pool:
        local = decoder_checkpoint(root, checkpoint, files, Path(temp))
        pending = {
            pool.submit(evaluate, arm, task, files, data, call_id, local): task
            for task, data in subsets.items()
        }
        for job in as_completed(pending):
            task = pending[job]
            try:
                payload.update({task + "/" + k: v for k, v in job.result().items()})
            except (
                RuntimeError,
                ValueError,
                KeyError,
                OSError,
                modal.exception.Error,
            ) as exc:
                payload[task + "/error"] = gzip.compress(str(exc).encode(), mtime=0)
    return spool.emit(payload)


def launch(
    study: Path,
    arms: list[str],
    tasks: list[str],
    checkpoints: dict[str, dict[str, str]] | None = None,
    limit: int = 2,
) -> None:
    screen_complete(read(study / "results/prompt_screen.json"))
    if any(preflight(study.name).values()) or study.name != B or not 1 <= limit <= 8:
        raise PermissionError("Invalid study, custody or worker count")
    volume = modal.Volume.from_name(RESOURCES[B][0])
    cache = {task: subset(task) for task in tasks}
    image = bigcode_open.image().add_local_file(
        Path(__file__), "/opt/packages/evalplus_open.py"
    )
    app = modal.App("muat-blueprint-code")
    with modal.Volume.ephemeral() as scratch:
        fn = app.function(
            image=image.add_local_file(Path(spool.__file__), "/opt/packages/spool.py"),
            volumes={"/cache": volume.read_only(), "/spool": scratch},
            gpu="L40S" if len(tasks) > 1 else "L4",
            block_network=True,
            restrict_modal_access=True,
            retries=0,
            single_use_containers=True,
            max_containers=limit,
            cpu=8,
            memory=49152,
            timeout=10800,
            serialized=True,
            include_source=False,
        )(evaluate_group)
        state = study.parents[2] / ".local_agent_state" / B / VERSION / "evalplus"
        state.mkdir(parents=True, exist_ok=True)
        completed = {
            e.path.strip("/")
            for e in volume.listdir(VERSION + "/open", recursive=True)
            if e.path.endswith("/receipt.json")
        }
        with app.run(detach=True):
            calls = {}
            for arm in arms:
                if checkpoints is None:
                    if arm != "1.5B":
                        raise ValueError("Expected local stock")
                    files = json.loads(
                        b"".join(volume.read_file(f"{VERSION}/captures/{arm}.json"))
                    )["files"]
                else:
                    files = checkpoints[arm]
                inputs = {
                    k: v
                    for k, v in cache.items()
                    if not any(
                        f.startswith(f"{VERSION}/open/{arm}/{k}/") for f in completed
                    )
                }
                if not inputs:
                    continue
                handle = state / (
                    arm.replace("/", "-") + "-" + "-".join(sorted(inputs)) + ".json"
                )
                with handle.open("xb") as out:
                    call = fn.spawn(arm, files, inputs)
                    out.write(
                        canonical({"fc_id": call.object_id, "tasks": sorted(inputs)})
                    )
                    out.flush()
                    os.fsync(out.fileno())
                    print(arm, sorted(inputs), call.object_id, flush=True)
                    calls[call] = (arm, sorted(inputs))
            failures: list[Exception] = []
            for call, (arm, selected) in calls.items():
                try:
                    data = spool.retrieve(scratch, call.object_id, call.get())
                    for task in selected:
                        artifacts = {
                            name.split("/", 1)[1]: gzip.decompress(blob)
                            for name, blob in data.items()
                            if name.startswith(task + "/")
                        }
                        if "error" in artifacts:
                            failures.append(
                                RuntimeError(
                                    arm + " " + task + " " + artifacts["error"].decode()
                                )
                            )
                            print(failures[-1], flush=True)
                            continue
                        receipt = json.loads(artifacts["receipt.json"])
                        if (
                            receipt["call_id"] != call.object_id
                            or receipt["arm"] != arm
                            or receipt["task"] != task
                            or any(preflight(B).values())
                        ):
                            raise PermissionError("Call or custody mismatch")
                        with volume.batch_upload() as batch:
                            for filename, content in artifacts.items():
                                if Path(filename).name != filename:
                                    raise ValueError("Bad artifact path")
                                batch.put_file(
                                    io.BytesIO(content),
                                    f"/{VERSION}/open/{arm}/{task}/{call.object_id}/{filename}",
                                )
                        print(arm, task, receipt["score"], flush=True)
                except (
                    RuntimeError,
                    ValueError,
                    KeyError,
                    OSError,
                    modal.exception.Error,
                ) as exc:
                    failures.append(exc)
                    print(arm, exc, flush=True)
            if failures:
                raise ExceptionGroup("Code evaluations failed", failures)
