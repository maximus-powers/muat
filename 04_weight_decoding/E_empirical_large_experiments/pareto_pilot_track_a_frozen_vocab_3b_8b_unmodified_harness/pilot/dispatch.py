"""Detached CPU screening. Refuse new work if the claim register has changed."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import modal
from weight_decoding.detached_modal_runner import run_detached

from .custody import RESOURCES, VERSION, preflight


def screen_all(study: str) -> dict[str, Any]:
    from huggingface_hub.errors import GatedRepoError

    from pilot.panel import SOURCES, screen

    counts = preflight(study)
    if any(counts.values()):
        raise PermissionError("Expected an empty reservation namespace")
    result = {}
    for task in sorted(json.loads(SOURCES.read_text())):
        try:
            result[task] = screen(task, counts["claims"])
        except GatedRepoError:
            result[task] = {"error": "GatedRepoError"}
    if preflight(study) != counts:
        raise PermissionError("Custody changed during screening")
    return result


def image(study: Path) -> modal.Image:
    repo = study.parents[2]
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "huggingface-hub==0.36.0",
            "safetensors==0.6.2",
            "numpy==2.2.6",
            "scipy==1.15.3",
            "pyarrow==21.0.0",
        )
        .env(
            {
                "PYTHONPATH": "/opt/packages",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }
        )
    )
    for domain, package in [
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ]:
        src = repo / domain / package / "src"
        for module in src.iterdir():
            if (module / "__init__.py").exists():
                img = img.add_local_dir(
                    module, "/opt/packages/" + module.name, ignore=["**/__pycache__/**"]
                )
    return img.add_local_dir(
        Path(__file__).parent, "/opt/packages/pilot", ignore=["**/__pycache__/**"]
    )


def launch(study: Path) -> None:
    if study.name not in RESOURCES:
        raise ValueError(study)
    app = modal.App("pareto-prompt-screen")
    fn = app.function(
        image=image(study),
        cpu=4,
        memory=8192,
        gpu=None,
        secrets=[modal.Secret.from_name("zeno-hf-token")],
        retries=0,
        max_containers=1,
        single_use_containers=True,
        timeout=7200,
        serialized=True,
        include_source=False,
    )(screen_all)
    handle = (
        study.parents[2]
        / ".local_agent_state"
        / study.name
        / VERSION
        / (uuid.uuid4().hex + ".json")
    )
    result: dict[str, Any] = run_detached(app, fn, handle, study.name)
    path = study / "results" / "prompt_screen.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if any("error" in row for row in result.values()):
        raise SystemExit("Incomplete benchmark access. Stage 1 cannot freeze.")
