"""Dispatch only open Transformer adaptation. Run with Modal credentials."""

import json
from pathlib import Path
from typing import Any

import modal

app = modal.App("muat-behavioral-refinement")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
IMAGE = modal.Image.debian_slim(python_version="3.13").pip_install(
    "torch==2.8.0", "transformers==4.57.3", "numpy", "safetensors==0.8.0"
)
FILES = (
    "capture.py",
    "panel.py",
    "sources.py",
    "revisions.py",
    "models.json",
    "books.json",
)


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    gpu="L40S",
    serialized=True,
    include_source=False,
    retries=0,
    single_use_containers=True,
    timeout=3600,
    max_containers=9,
)
def trajectory(job: tuple[int, int], bundle: dict[str, str]) -> dict[str, Any]:
    import importlib
    import os
    import sys

    VOL.reload()
    root = Path("/tmp/cross_architecture_manifold_transfer")
    root.mkdir(exist_ok=True)
    for name in FILES:
        (root / name).write_text(bundle[name])
    sys.path.insert(0, str(root))
    os.chdir(root)
    record: dict[str, Any] = importlib.import_module("capture").open_job(*job)
    VOL.commit()
    return record


def launch(bundle: dict[str, str]) -> list[dict[str, Any]]:
    jobs = [(i, d) for d in range(6) for i in range(3)]
    with app.run():
        records = []
        for result in trajectory.map(jobs, kwargs={"bundle": bundle}):
            print(result["model"], result["domain"], result["gpu"], flush=True)
            records.append(result)
        return records


if __name__ == "__main__":
    output = launch({name: Path(name).read_text() for name in FILES})
    Path("results/bank.json").write_text(json.dumps(output, indent=2) + "\n")
