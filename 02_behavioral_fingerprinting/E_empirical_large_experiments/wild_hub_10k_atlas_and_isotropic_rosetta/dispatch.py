"""Launch one open L4 batch and keep only the measurements."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import modal
from analyze import check_panel
from freeze import dependencies
from score_frozen import emit, read
from weight_decoding.detached_modal_runner import run_detached


def launch(root: Path, job: str, out: Path) -> None:
    check_panel(read(root / "manifest.json"), read(root / "headers.json"))
    if out.exists():
        raise FileExistsError(out)
    app = modal.App("muat-isotropic-open")
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "safetensors==0.8.0",
            "numpy==2.3.5",
            "scipy==1.16.3",
            "requests==2.32.5",
            "pillow==11.3.0",
            "modal==1.7.0",
        )
        .env(
            {
                "PYTHONPATH": "/opt/study:/opt/study/study:/opt/study/ingestion:/opt/study/rosetta",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
    )
    for p in dependencies(root):
        if p.parent.name in ("behavioral_algebra", "behavioral_fingerprinting"):
            folder = p.parent.name
        elif p.name in ("measure.py", "panel.py", "probes.py"):
            folder = "ingestion"
        elif p.name == "compare.py":
            folder = "study"
        elif p.name in ("scenes.py", "panel.json"):
            folder = "rosetta"
        else:
            continue
        image = image.add_local_file(p, "/opt/study/" + folder + "/" + p.name)
    for name in (
        "controls.json",
        "analyze.py",
        "worker.py",
        "parity.py",
        "charts.py",
        "stream.py",
        "headers.json",
    ):
        image = image.add_local_file(root / name, "/opt/study/study/" + name)

    @app.function(
        image=image,
        gpu="L4",
        memory=24576 if job == "giant72" else 16384,
        timeout={"giant32": 1600, "giant72": 2850, "charts": 300, "pilot": 180}.get(
            job, 1000
        ),
        serialized=True,
        include_source=False,
        retries=0,
        max_containers=1,
        single_use_containers=True,
    )
    def run_open(name: str) -> dict[str, Any]:
        import time

        start = time.monotonic()
        from worker import run

        result = run(name)
        result["fc_id"] = modal.current_function_call_id()
        result["worker_seconds"] = time.monotonic() - start
        return result

    start = time.monotonic()
    result: dict[str, Any] = run_detached(app, run_open, out.with_suffix(".call"), job)
    result["dispatch_seconds"] = time.monotonic() - start
    emit(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "job",
        choices=[
            "extended",
            "parity",
            "pilot",
            "charts",
            "giant32",
            "giant72",
            *[f"batch{i}" for i in range(6)],
        ],
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    launch(Path(__file__).resolve().parent, args.job, args.output)
