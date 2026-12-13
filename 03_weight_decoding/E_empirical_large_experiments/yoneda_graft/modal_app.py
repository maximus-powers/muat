"""Guarded entry points. All billable functions have explicit resource limits."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).resolve().parent
MOUNT = "/vol_yoneda"
STUDY = "lane2_full_weight_sane_probex"
app = modal.App("sane-probex-yoneda-graft")
volume = modal.Volume.from_name("yoneda-shared-atlas", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install(
        "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
        "transformers==4.53.3", "accelerate>=1.6,<2", "datasets==3.6.0",
        "huggingface-hub>=0.33,<1", "safetensors", "soundfile", "scipy",
        "sentencepiece", "protobuf", "pillow", "pytest", "ruff==0.12.4",
        "numpy>=1.26,<3", "plotly>=5,<7", "gradio==5.49.1",
    )
    .env({
        "PYTHONPATH": "/study:/space", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1", "GRADIO_ANALYTICS_ENABLED": "False",
    })
)
if modal.is_local() and len(HERE.parents) >= 3:
    space = HERE.parents[2] / "spaces" / "modality_transplant"
    skip = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**", "**/.ruff_cache/**"]
    image = (
        image.add_local_dir(HERE, "/study/yoneda_graft", ignore=skip)
        .add_local_dir(space, "/space", ignore=skip)
    )


@app.function(
    image=image, volumes={MOUNT: volume}, cpu=(2, 2), memory=(8192, 8192),
    timeout=600, startup_timeout=180, retries=0, max_containers=1, scaledown_window=2,
)
def preflight() -> str:
    roots = ["/study/yoneda_graft", "/space"]
    subprocess.run([
        "ruff", "check", "--select", "E9,F,I,B,UP,SIM,E501",
        "--target-version", "py311", "--config",
        'lint.isort.known-first-party = ["yoneda_graft", "security", "app"]', *roots,
    ], check=True)
    files = [str(p) for root in roots for p in Path(root).rglob("*.py")]
    subprocess.run([sys.executable, "-m", "py_compile", *files], check=True)
    subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-W", "error::RuntimeWarning",
        *(root + "/tests" for root in roots),
    ], check=True)
    return "Preflight passed"


@app.function(
    image=image, volumes={MOUNT: volume}, gpu="L40S", cpu=(2, 2), memory=(16384, 16384),
    timeout=840, startup_timeout=120, retries=0, max_containers=1, scaledown_window=2,
)
def micro_gate() -> dict[str, Any]:
    from yoneda_graft.pipeline import run

    volume.reload()
    return run(Path(MOUNT), True, volume.commit)


@app.function(
    image=image, volumes={MOUNT: volume}, gpu="L40S", cpu=(4, 4), memory=(24576, 24576),
    timeout=7200, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2,
)
def run_graft() -> dict[str, Any]:
    from yoneda_graft.pipeline import run

    volume.reload()
    return run(Path(MOUNT), False, volume.commit)


def registry(repo: Path) -> Path:
    override = os.getenv("MUAT_AUTHORITATIVE_BILLING_REGISTRY", "").strip()
    if override:
        return Path(override).resolve(strict=True)
    for base in (Path("/home/agent/projects/muat"), repo):
        path = base / ".local_agent_state/shared_project_billing_registry.json"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("Shared project billing registry required")


@app.local_entrypoint()
def main(mode: str = "preflight", confirm_gpu_approved: bool = False) -> None:
    workers = {
        "preflight": (preflight, 600, 180, 2, 8),
        "micro-gate": (micro_gate, 840, 120, 2, 16),
        "run-graft": (run_graft, 7200, 300, 4, 24),
    }
    if mode not in workers:
        raise ValueError("Invalid mode")
    gpu = mode != "preflight"
    if gpu and not confirm_gpu_approved:
        raise PermissionError("GPU approval required")
    repo = HERE.parents[2]
    sys.path.insert(0, str(repo))
    from tooling.harness.billing_guard import BatchReservationSpec, ProjectBillingGuard

    worker, timeout, startup, cpu, gib = workers[mode]
    rate = (0.000553 if gpu else 0) + cpu * 0.0000131 + gib * 0.00000222
    guard = ProjectBillingGuard(registry(repo))
    caps = guard.load_registry()["study_subcaps_usd"]
    spec = BatchReservationSpec(
        STUDY, mode, timeout, 1, rate * 3600, container_overhead_sec=float(startup)
    )
    if mode == "micro-gate" and spec.upper_bound_usd >= 0.60:
        raise PermissionError("Micro-gate exceeds approval limit")
    app_id = str(app.app_id or "")
    entry = guard.reserve_batch(
        spec, study_subcap_usd=float(caps[STUDY]),
        actual_worker_timeout_sec=timeout, app_id=app_id,
    )
    start = time.monotonic()
    success = False
    try:
        result = worker.remote()
        success = True
        print(result)
    finally:
        guard.finalize_batch(
            entry, succeeded=success, worker_elapsed_secs=[time.monotonic() - start],
            app_id=app_id,
        )
