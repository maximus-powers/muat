"""Read-only GPU workers. Only the transfer digest crosses the return channel."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from pilot.custody import VERSION, canonical, sha, verify_checkpoint
from pilot.replay import read

import spool
from evidence import Record, digest
from execution import STATE, check_lock
from reserved import Plan, group_plan, shuffled


def light(
    arm: str,
    checkpoint: Path,
    files: dict[str, str],
    selection: Plan,
    mappings: Record,
    work: Path,
    call: str,
) -> None:
    import pyarrow.parquet as pq

    if version("lighteval") != "0.13.0" or version("xxhash") != "3.5.0":
        raise ValueError("LightEval version drift")
    model = work / "model"
    shutil.copytree(checkpoint, model)
    verify_checkpoint(model, files)
    index = work / "mapping.json"
    index.write_bytes(canonical(mappings))
    cmd = [
        "lighteval",
        "vllm",
        f"model_name={model},override_chat_template=True,dtype=bfloat16,max_model_length=4096,max_num_batched_tokens=4096,gpu_memory_utilization=0.9,generation_parameters={{max_new_tokens:2048,temperature:0}}",
        ",".join(t + "_reserved|0" for t in selection),
        "--output-dir",
        str(work / "output"),
        "--save-details",
        "--custom-tasks",
        str(Path(__file__).with_name("light_slice.py")),
    ]
    start = datetime.now(UTC)
    log = work / "upstream.log"
    with log.open("xb") as out:
        subprocess.run(
            cmd,
            cwd=work,
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, "RESERVED_MAPPING": str(index)},
            check=True,
        )
    end = datetime.now(UTC)
    for task, sub in selection.items():
        ids = shuffled(sub[task])
        (path,) = (work / "output").rglob(f"details_*{task}_reserved*.parquet")
        rows = pq.read_table(path).to_pylist()
        if len(rows) != len(ids) or sorted(mappings[task].values()) != sorted(ids):
            raise ValueError("LightEval reserved count drift")
        dest = work / task / call
        dest.mkdir(parents=True)
        shutil.copyfile(log, dest / log.name)
        shutil.copyfile(path, dest / path.name)
        receipt = {
            "arm": arm,
            "task": task,
            "call_id": call,
            "version": version("lighteval"),
            "command": cmd,
            "raw_output_sha256": sha(log),
            "details_sha256": sha(path),
            "checkpoint_sha256": digest(files),
            "started_utc": start.isoformat(),
            "finished_utc": end.isoformat(),
            "indices": ids,
            "metrics": [r.get("metric", r.get("metrics")) for r in rows],
        }
        (dest / "receipt.json").write_bytes(canonical(receipt))


def run(
    study: Path, arm: str, group: str, inputs: Record, record: dict[str, str]
) -> str:
    root = Path("/cache") / VERSION
    call = modal.current_function_call_id()
    check_lock(root / STATE, record, consumed=True)
    manifest = study / "dev_freeze_manifest.json"
    if (
        not call
        or sha(manifest) != record["manifest_sha256"]
        or sha(study / "scorer_binding.json") != record["binding_sha256"]
        or (root / STATE / "measurements.json").exists()
    ):
        raise PermissionError("Inactive confirmation")
    data = read(manifest)
    files = data["checkpoints"][arm]
    checkpoint = root / ("candidates" if "/" in arm else "sources") / arm
    verify_checkpoint(checkpoint, files)
    payload: dict[str, bytes] = {}
    with TemporaryDirectory(dir="/tmp") as tmp:
        work = Path(tmp)
        if group == "retention":
            from heldout import measure

            payload["retention.json"] = canonical(measure(checkpoint, files))
        else:
            selection = group_plan(data, arm, group)
            if not selection or set(inputs) != (
                set() if group == "lm_eval" else set(selection)
            ):
                raise ValueError("Excluded or missing task")
            if group == "code":
                from evalplus_open import decoder_checkpoint, evaluate

                local = decoder_checkpoint(root, checkpoint, files, work)
                for task, sub in selection.items():
                    subset = inputs[task]
                    blobs = evaluate(
                        arm,
                        task,
                        files,
                        subset,
                        call,
                        local,
                        indices=sub[task],
                        expected=hashlib.sha256(subset).hexdigest(),
                    )
                    payload.update(
                        {
                            task + "/" + name: gzip.decompress(blob)
                            for name, blob in blobs.items()
                        }
                    )
            elif group == "livecodebench":
                from live_open import live_payload

                blobs = live_payload(arm, files, inputs[group])
                payload.update(
                    {
                        group + "/" + name: gzip.decompress(blob)
                        for name, blob in blobs.items()
                    }
                )
            else:
                if group == "lm_eval":
                    from batch_lm import run_lm

                    for backend in ("hf", "vllm"):
                        tasks = {
                            t: s
                            for t, s in selection.items()
                            if t.startswith("leaderboard_") == (backend == "hf")
                        }
                        if tasks:
                            run_lm(arm, checkpoint, files, backend, tasks, work)
                else:
                    light(arm, checkpoint, files, selection, inputs, work, call)
                for task in selection:
                    for path in (work / task / call).iterdir():
                        payload[task + "/" + path.name] = path.read_bytes()
    verify_checkpoint(checkpoint, files)
    check_lock(root / STATE, record, consumed=True)
    return spool.emit(payload)
