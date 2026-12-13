"""Modal entry points for the sequential MultiCounterFact benchmark."""

import json
import os
import py_compile
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("muat-alphaedit")
volume = modal.Volume.from_name("muat-alphaedit-cache", create_if_missing=True)
ROOT = Path("/opt/alphaedit")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0", "transformers==4.44.2", "datasets==3.6.0",
        "pyarrow==20.0.0", "pandas==2.2.3", "huggingface-hub==0.31.4",
        "numpy==1.26.4", "scipy==1.12.0", "scikit-learn==1.5.2",
        "nltk==3.9.1", "matplotlib", "pyyaml", "pytest", "ruff==0.14.9",
    )
    .run_commands("python -m nltk.downloader -d /usr/share/nltk_data punkt_tab")
    .env({"HF_HOME": "/vol/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(
        Path(__file__).resolve().parent / "../../weight-editing/src/weight_editing",
        remote_path=str(ROOT / "weight_editing"),
        ignore=["**/__pycache__/**", "**/*.pyc"],
    )
    .add_local_dir(
        Path(__file__).resolve().parent, remote_path=str(ROOT),
        ignore=["**/__pycache__/**", "**/.pytest_cache/**", "**/.ruff_cache/**"],
    )
)


def initialize():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from muat.integrity import verify

    return verify()


@app.function(
    image=image, retries=0, timeout=1800, startup_timeout=600,
    cpu=(4, 4), memory=(16384, 16384),
)
def preflight():
    tree = initialize()
    files = list(ROOT.rglob("*.py"))
    for path in files:
        py_compile.compile(str(path), doraise=True)
    logs = []
    for command in (
        ["ruff", "check", "--line-length", "88", "muat", "tests", "modal_app.py"],
        [sys.executable, "-m", "pytest", "-q", "tests"],
    ):
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        print(result.stdout)
        result.check_returncode()
        logs.append(result.stdout)
    return {"tree": tree, "compiled": len(files), "checks": logs}


@app.function(
    image=image, gpu="L40S", memory=(49152, 49152), cpu=(8, 8),
    retries=0, timeout=6000, startup_timeout=600,
    volumes={"/vol": volume}, secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def evaluate(config: dict, confirm_gpu_approved: bool = False, resume_run: str = ""):
    if not confirm_gpu_approved:
        raise ValueError("GPU approval required")
    deadline = time.monotonic() + 5760
    tree = initialize()
    from muat.reporting import PauseRun, load_run, persist, validate
    from muat.sequential_runner import run

    validate(config)
    run_id = resume_run or uuid4().hex
    print("Run", run_id)
    report = dict(run_id=run_id, tree=tree, config=config, status="running")
    if resume_run:
        report = load_run(Path("/vol"), run_id, config, tree)
    root = Path("/vol") / run_id

    def save():
        data = persist(root, report)
        volume.commit()
        return data

    save()
    try:
        run(config, Path("/vol/cache/data"), report, save, root, deadline)
    except PauseRun:
        report["status"] = "paused"
        return save()
    except Exception:
        report["status"] = "failed"
        save()
        raise
    report["status"] = "frozen" if config["stop_before_test"] else "complete"
    if config["mode"] == "dev-timing":
        report["status"] = "timed"
    return save()


@contextmanager
def reservation(study_id, mode):
    """Resolve the shared ledger on the caller only."""
    repo = Path(__file__).resolve().parents[3]
    anchor = Path("/home/agent/projects/muat")
    name = "shared_project_billing_registry.json"
    candidates = [
        root / folder / name
        for root in (anchor, repo)
        for folder in ("milestones", ".local_agent_state")
    ]
    override = os.getenv("MUAT_AUTHORITATIVE_BILLING_REGISTRY", "").strip()
    if override:
        candidates.insert(0, Path(override))
    registry = next((p for p in candidates if p.is_file()), None)
    if registry is None:
        yield
        return

    sys.path.insert(0, str(repo))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec, ProjectBillingGuard,
    )

    guard = ProjectBillingGuard(registry)
    caps = guard.load_registry()["study_subcaps_usd"]
    if study_id not in caps:
        raise ValueError(f"No sub-cap for {study_id}")
    cpu_only = mode == "preflight"
    timeout, rate, overhead = (
        (1800, 0.40, 30.0) if cpu_only else (6000, 2.752, 600.0)
    )
    spec = BatchReservationSpec(
        study_id=study_id, stage=f"alphaedit_{mode}", n_workers=1,
        decorated_timeout_sec=timeout, rate_usd_per_hr=rate,
        container_overhead_sec=overhead,
    )
    app_id = str(app.app_id or "")
    entry = guard.reserve_batch(
        spec, study_subcap_usd=float(caps[study_id]),
        actual_worker_timeout_sec=timeout, app_id=app_id,
    )
    if not entry:
        raise RuntimeError("Reservation failed")
    start = time.monotonic()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        guard.finalize_batch(
            entry, succeeded=succeeded, app_id=app_id,
            worker_elapsed_secs=[time.monotonic() - start],
        )


@app.local_entrypoint()
def main(
    mode: str = "preflight", model: str = "gpt2-xl", num_edits: int = 100,
    num_batches: int = 10, dev_batches: int = 4, anchor_count: int = 1024,
    generation_cases: int = 200, mom2_samples: int = 0,
    stop_before_test: bool = False, confirm_gpu_approved: bool = False,
    arms: str = "", resume_run: str = "",
    study_id: str = "flagship2_editing_spectral_mri",
):
    config = dict(locals())
    config.pop("confirm_gpu_approved")
    config.pop("resume_run")
    config.pop("study_id")
    if mode == "preflight":
        with reservation(study_id, mode):
            result = preflight.remote()
        print(json.dumps(result, allow_nan=False))
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from muat.reporting import validate

    validate(config)
    if not confirm_gpu_approved:
        raise ValueError("Pass --confirm-gpu-approved to launch evaluation")
    with reservation(study_id, mode):
        result = evaluate.remote(config, True, resume_run)
    print(json.dumps(result, allow_nan=False))
