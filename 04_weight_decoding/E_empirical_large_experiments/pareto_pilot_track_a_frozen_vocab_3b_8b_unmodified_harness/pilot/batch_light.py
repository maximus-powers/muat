"""Score the eligible Olympiad and MATH slices in a single upstream vLLM run."""

from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from pilot.custody import (
    RESOURCES,
    VERSION,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.replay import read


def light_group(
    study: str, arm: str, tasks: list[str], files: dict[str, str]
) -> dict[str, float]:
    import pyarrow.parquet as pq

    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or set(tasks) - {"aime24", "aime25", "math_500"}
    ):
        raise ValueError("Unknown or repeated LightEval task")
    if (
        version("lighteval") != "0.13.0"
        or version("xxhash") != "3.5.0"
        or any(preflight(study).values())
    ):
        raise PermissionError("Runner or custody drift")
    call = modal.current_function_call_id()
    if not call:
        raise RuntimeError("Detached call required")
    volume = modal.Volume.from_name(RESOURCES[study][0])
    volume.reload()
    root = Path("/cache") / VERSION
    checkpoint = root / ("candidates" if "/" in arm else "sources") / arm
    verify_checkpoint(checkpoint, files)
    here = Path(__file__).parent
    mapping = read(here / "light_ids.json")
    result = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        model = work / "model"
        shutil.copytree(checkpoint, model)
        verify_checkpoint(model, files)
        cmd = [
            "lighteval",
            "vllm",
            (
                f"model_name={model},override_chat_template=True,dtype=bfloat16,max_model_length=4096,max_num_batched_tokens=4096,gpu_memory_utilization=0.9,"
                "generation_parameters={max_new_tokens:2048,temperature:0}"
            ),
            ",".join(t + "_open|0" for t in tasks),
            "--output-dir",
            str(work / "output"),
            "--save-details",
            "--custom-tasks",
            str(here / "light_slice.py"),
        ]
        log = work / "upstream.log"
        start = datetime.now(UTC)
        with log.open("xb") as out:
            run = subprocess.run(
                cmd, cwd=work, stdout=out, stderr=subprocess.STDOUT, check=False
            )
        if run.returncode:
            raise RuntimeError(log.read_text(errors="replace")[-3000:])
        end = datetime.now(UTC)
        for task in tasks:
            (path,) = (work / "output").rglob(f"details_*{task}_open*.parquet")
            rows = pq.read_table(path).to_pylist()
            metrics = [r.get("metric", r.get("metrics")) for r in rows]
            ids = sorted(mapping[task].values())
            random.Random(42).shuffle(ids)
            if len(ids) != len(rows) or len(ids) != 8:
                raise ValueError("LightEval selection changed")
            values = []
            for metric in metrics:
                (value,) = [x for k, x in metric.items() if k.startswith("pass@k:k=1")]
                if value not in (0, 1):
                    raise ValueError("Expected pass@1")
                values.append(value)
            result[task] = sum(values) / len(values)
            dest = root / "open" / arm / task / call
            dest.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(log, dest / log.name)
            shutil.copyfile(path, dest / path.name)
            row = {
                "task": task,
                "arm": arm,
                "indices": ids,
                "metrics": metrics,
                "call_id": call,
                "version": version("lighteval"),
                "command": cmd,
                "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
                "raw_output_sha256": sha(log),
                "details_sha256": sha(path),
                "started_utc": start.isoformat(),
                "finished_utc": end.isoformat(),
                "gpu_seconds": (end - start).total_seconds() / len(tasks),
            }
            (dest / "receipt.json").write_bytes(canonical(row))
        volume.commit()
    return result
