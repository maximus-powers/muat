"""Execute unmodified EvalPlus without network, credentials or writeable mounts."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import modal


def grade() -> dict[str, Any]:
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import sys
    from importlib.metadata import version
    from pathlib import Path

    import modal

    local = Path("/tmp/humaneval")
    local.mkdir()
    inputs = Path("/input")
    for name in ("samples.jsonl", "tasks.jsonl"):
        shutil.copyfile(inputs / name, local / name)
    tasks = local / "tasks.jsonl"
    if (
        hashlib.sha256(tasks.read_bytes()).hexdigest()
        != "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
    ):
        raise ValueError("Dataset changed")
    args = [
        sys.executable,
        "-m",
        "evalplus.evaluate",
        "--dataset",
        "humaneval",
        "--samples",
        str(local / "samples.jsonl"),
        "--parallel",
        "3",
        "--i_just_wanna_run",
    ]
    p = subprocess.run(
        args,
        check=False,
        env={
            "PATH": os.environ["PATH"],
            "HOME": "/tmp",
            "HUMANEVAL_OVERRIDE_PATH": str(tasks),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        cwd=local,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if p.returncode:
        return {"error": p.stdout.decode(errors="replace")[-1250:]}
    out = (local / "samples_eval_results.json").read_bytes()
    if len(json.loads(out)["eval"]) != 164:
        raise RuntimeError("Expected exactly 164 results")
    return {
        "fc_id": modal.current_function_call_id(),
        "version": version("evalplus"),
        "argv": args,
        "sha256": hashlib.sha256(out).hexdigest(),
        "samples": hashlib.sha256((local / "samples.jsonl").read_bytes()).hexdigest(),
        "output": p.stdout.decode(errors="replace").strip().splitlines()[-4:],
        "statuses": {
            k: [(r["base_status"], r["plus_status"]) for r in rows]
            for k, rows in json.loads(out)["eval"].items()
        },
    }


def evaluate(image: Any, volume: Any, source: str, handles: Path) -> dict[str, Any]:
    from weight_decoding.detached_modal_runner import run_detached

    image = image.add_local_file(Path(__file__), "/root/code_evaluation.py")
    app = modal.App("muat-evalplus-open")
    fn = app.function(
        image=image,
        cpu=4.0,
        memory=8192,
        timeout=1500,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        block_network=True,
        volumes={"/input": volume.with_mount_options(read_only=True, sub_path=source)},
        serialized=True,
    )(grade)
    result: dict[str, Any] = run_detached(app, fn, handles / (str(uuid4()) + ".json"))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result
