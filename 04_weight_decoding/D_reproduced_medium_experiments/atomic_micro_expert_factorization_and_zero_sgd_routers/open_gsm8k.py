"""Replay just the open GSM8K panel against an existing Stage 1 inventory."""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from modal_open import image_spec
from score_frozen import (
    Record,
    canonical,
    read,
    require,
    separate_transcripts,
    validate,
)

ROOT = Path(__file__).resolve().parent


def measure(name: str) -> Record:
    import json
    import subprocess
    import time
    from pathlib import Path

    start = time.monotonic()
    dest = Path("/tmp/gsm8k.json")
    dest.unlink(missing_ok=True)
    line = """
    set -e
    exec 2>&1
    cd /study
    export PYTHONPATH=$(echo /cache/stage1/packages/02*/beh*/src):$(echo /cache/stage1/packages/03*/beh*/src):$(echo /cache/stage1/packages/04*/weight-*/src)
    python -u harness.py "$1" --gsm-only
    """
    run = subprocess.run(
        ["bash", "-lc", line, "measure", name], stdout=subprocess.PIPE, text=True
    )
    if run.returncode:
        raise RuntimeError(run.stdout[-2500:])
    return dict(
        name=name, elapsed=time.monotonic() - start, result=json.loads(dest.read_text())
    )


def store(volume: modal.Volume, results: dict[str, Record]) -> None:
    names = read(ROOT / "dev_freeze_manifest.json")["checkpoints"]
    require(
        set(results) == set(names) and len(names) == 163, "Incomplete checkpoint set"
    )
    indices = read(ROOT / "panels.json")["panels"]["open"]["gsm8k"]
    for name, row in results.items():
        require(row["name"] == name and Path(name).name == name, "Checkpoint mismatch")
        validate(row["result"], "gsm8k", indices, 24)
        separate_transcripts(dict(row["result"]), "gsm8k", 24)
    with volume.batch_upload(force=False) as upload:
        for name, row in results.items():
            upload.put_file(
                io.BytesIO(canonical(row["result"])),
                f"/stage1/v2/open/{name}/gsm8k.json",
            )


def run(volume_name: str) -> None:
    names = read(ROOT / "dev_freeze_manifest.json")["checkpoints"]
    volume = modal.Volume.from_name(volume_name, create_if_missing=False)
    app = modal.App("study43-open-gsm8k")
    workers: dict[bool, Any] = {}
    for wide in (False, True):
        image = image_spec(wide=wide)
        for f in ("harness.py", "controls.py", "metadata.py", "loader.py"):
            image = image.add_local_file(ROOT / f, "/study/" + f)
        workers[wide] = app.function(
            name="open_wide" if wide else "open_standard",
            image=image,
            volumes={"/cache": volume.with_mount_options(read_only=True)},
            cpu=5,
            memory=40960,
            gpu="L40S",
            retries=0,
            max_containers=12 if wide else 18,
            serialized=True,
            timeout=1200,
            scaledown_window=10,
        )(measure)

    def submit(name: str) -> Record:
        worker = workers[name == "stock_32" or "_1024_" in name]
        row: Record = worker.remote(name)
        print(name, row["elapsed"], sum(row["result"]["scores"]), flush=True)
        return row

    stock = ["stock", "stock_32"]
    others = [n for n in names if n not in stock]
    with modal.enable_output(), app.run(), ThreadPoolExecutor(45) as pool:
        rows = list(pool.map(submit, stock))
        rows.extend(pool.map(submit, others))
    store(volume, {row["name"]: row for row in rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", required=True)
    run(parser.parse_args().volume)
