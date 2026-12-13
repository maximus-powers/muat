"""Run the SANE and ProbeX experiments on one device."""

import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

REMOTE = Path("/workspace/muat")
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else REMOTE
CPU_SECONDS = 600
GPU_SECONDS = 12600
TREES = ("sane", "probex")
GPU_MODES = ("reproduce", "muat", "ablations", "confirmatory", "functional")
DECODING = Path("03_weight_decoding/weight-decoding")
SANE_ZOOS = ("cnn", "resnet")
PINS = {
    "sane": "888543c3edccd97c3e113907f4988abe6efb1a83",
    "probex": "e0b29aa590a04a2443040a2704b7fdbfdcd06a68",
}
BUNDLES = {
    "sane": "0b4635b780fe7c150174f3192d31164a86dc1587706742c808c8284b5b2d37ad",
    "probex": "2aa5195a4c2f102c0e6bfe9e0e3ae2d7f8fe798c06c1b3697196a3897711a236",
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "lightning==2.5.1",
        "torchmetrics==1.6.3",
        "einops==0.8.1",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "scipy==1.15.2",
        "scikit-learn==1.6.1",
        "safetensors==0.5.3",
        "transformers==4.50.3",
        "pyarrow==19.0.1",
        "shortuuid==1.0.13",
        "pytest==8.3.5",
        "ruff==0.14.9",
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE}:{REMOTE}/experiments/sane/src",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
        }
    )
)
for package in (
    "02_behavioral_fingerprinting/behavioral-fingerprinting/src/"
    "behavioral_fingerprinting",
    "03_weight_decoding/weight-decoding/src/weight_decoding",
):
    image = image.add_local_dir(
        str(ROOT / package), remote_path=str(REMOTE / Path(package).name),
        ignore=["**/__pycache__/**", "**/*.pyc"],
    )
for source in (
    "model_zoo/muat_lib",
    "experiments/sane",
    "experiments/probex",
    DECODING / "configs",
    DECODING / "tests",
):
    image = image.add_local_dir(
        str(ROOT / source),
        remote_path=str(REMOTE / source),
        ignore=["**/__pycache__/**", "**/*.pyc", "**/.ruff_cache/**"],
    )

app = modal.App("full-weight-sane-probex", image=image)
volume = modal.Volume.from_name("muat-full-weights", create_if_missing=True)


def inspect_sources(root):
    authored, sources = [], []
    size = 0
    for name in TREES:
        tree = root / "experiments" / name
        origin = (tree / "UPSTREAM_ORIGIN.md").read_text()
        forbidden = ("file://", "sidecar://")
        if PINS[name] not in origin or any(s in origin for s in forbidden):
            raise ValueError("Invalid source attribution")
        checksum = hashlib.sha256()
        for path in sorted(tree.rglob("*")):
            if not path.is_file() or path.suffix == ".pyc":
                continue
            rel = path.relative_to(tree)
            if any(p.startswith(".") for p in rel.parts):
                continue
            if path.suffix not in (".py", ".sh", ".md", ".patch", ".yaml", ".yml"):
                raise ValueError(f"Unexpected file {rel}")
            size += path.stat().st_size
            if path.suffix == ".py":
                sources.append(str(path))
                if rel.parts[0] in {
                    "muat",
                    "tests",
                    "modal_app.py",
                    "muat_dropin.py",
                    "layer_names.py",
                    "__init__.py",
                }:
                    authored.append(str(path))
                    if rel.name != "layer_names.py":
                        continue
            checksum.update(str(rel).encode() + b"\0" + path.read_bytes())
        if checksum.hexdigest() != BUNDLES[name]:
            raise ValueError(f"Source, attribution or patch mismatch for {name}")
    if size >= 5 * 1024**2:
        raise ValueError("Source bundle exceeds size limit")
    return authored, sources


@app.function(
    cpu=(4, 4),
    memory=(8192, 8192),
    timeout=CPU_SECONDS,
    retries=0,
    scaledown_window=2,
)
def preflight():
    started = time.monotonic()
    authored, sources = inspect_sources(REMOTE)
    functional_tests = str(DECODING / "tests/test_functional_decoding.py")
    decoding = ["weight_decoding", functional_tests]
    commands = [
        ["ruff", "check", "--extend-select", "E501", *authored, *decoding],
        [sys.executable, "-m", "py_compile", *sources],
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-W",
            "error::RuntimeWarning",
            "experiments/sane/tests",
            "experiments/probex/tests",
            functional_tests,
        ],
    ]
    for cmd in commands:
        subprocess.run(cmd, check=True, cwd=REMOTE)
    return time.monotonic() - started, BUNDLES


@app.function(
    gpu="L4",
    cpu=(4, 4),
    memory=(32768, 32768),
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    timeout=GPU_SECONDS,
    retries=0,
    scaledown_window=2,
)
def evaluate(
    experiment: str,
    mode: str,
    confirm_gpu_approved: bool = False,
    zoo: str = "all",
):
    started = time.monotonic()
    if not confirm_gpu_approved or mode not in GPU_MODES:
        raise ValueError("Approved GPU run required")
    if mode == "functional" and experiment != "sane":
        raise ValueError("Functional mode requires --experiment sane")
    if mode == "confirmatory" and experiment != "probex":
        raise ValueError("Confirmatory mode requires --experiment probex")
    if zoo not in (*SANE_ZOOS, "all"):
        raise ValueError(f"Unsupported zoo {zoo!r}")
    if zoo != "all" and experiment != "sane":
        raise ValueError("--zoo selector requires --experiment sane")
    from experiments.probex.muat.runner import run as probex
    from experiments.sane.muat.runner import run as sane

    inspect_sources(REMOTE)
    base = Path("/vol").resolve(strict=True)
    folder = base / uuid.uuid4().hex
    folder.mkdir()
    if folder.resolve(strict=True).parent != base:
        raise ValueError("Unexpected output directory")
    result = {"folder": str(folder)}
    zoos = SANE_ZOOS if zoo == "all" else (zoo,)
    for name in TREES if experiment == "both" else (experiment,):
        records = (
            sane(mode, folder, zoos=zoos, on_commit=volume.commit)
            if name == "sane"
            else probex(mode, folder)
        )
        result[name] = {k: v["table"] for k, v in records.items()}
        volume.commit()
    return time.monotonic() - started, json.loads(json.dumps(result))


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    experiment: str = "both",
    zoo: str = "all",
    confirm_gpu_approved: bool = False,
):
    if experiment not in (*TREES, "both"):
        raise ValueError(experiment)
    if mode == "functional" and experiment != "sane":
        raise ValueError("Functional mode requires --experiment sane")
    if mode == "confirmatory" and experiment != "probex":
        raise ValueError("Confirmatory mode requires --experiment probex")
    if zoo not in (*SANE_ZOOS, "all"):
        raise ValueError(zoo)
    if zoo != "all" and experiment != "sane":
        raise ValueError("--zoo selector requires --experiment sane")
    cpu = mode == "preflight"
    if not cpu and (not confirm_gpu_approved or mode not in GPU_MODES):
        raise ValueError("Use an approved GPU mode and --confirm-gpu-approved")

    sys.path.insert(0, str(ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH,
        BatchReservationSpec,
        ProjectBillingGuard,
    )

    fallback = CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.parents[1] / (
        ".local_agent_state/shared_project_billing_registry.json"
    )
    reg_path = (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH
        if CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.exists()
        else fallback
    )
    registry = reg_path.resolve(strict=True)
    guard = ProjectBillingGuard(registry)
    seconds = CPU_SECONDS if cpu else GPU_SECONDS
    study = "lane2_full_weight_sane_probex"
    cap = float(guard.load_registry()["study_subcaps_usd"][study])
    stage_prefix = f"{experiment}_{zoo}" if zoo != "all" else experiment
    spec = BatchReservationSpec(
        study_id=study,
        stage=f"{stage_prefix}_{mode}",
        decorated_timeout_sec=seconds,
        n_workers=1,
        rate_usd_per_hr=0.40 if cpu else 1.35,
    )
    app_id = str(app.app_id or "")
    entry = guard.reserve_batch(
        spec, study_subcap_usd=cap, actual_worker_timeout_sec=seconds, app_id=app_id
    )
    try:
        elapsed, result = (
            preflight.remote()
            if cpu
            else evaluate.remote(experiment, mode, confirm_gpu_approved, zoo)
        )
    except BaseException as exc:
        guard.finalize_batch(
            entry, succeeded=False, app_id=app_id, error_summary=type(exc).__name__
        )
        raise
    guard.finalize_batch(
        entry, succeeded=True, worker_elapsed_secs=[elapsed], app_id=app_id
    )
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
