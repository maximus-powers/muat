"""Budgeted, serial Modal entry points. Run from the repository root."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

STUDY = "real_hf_pilot"
MOUNT = "/vol_yoneda"


@dataclass(frozen=True)
class Budget:
    gpu: str | None
    cpu: int
    memory: int
    timeout: int
    startup: int = 180

    @property
    def rate(self) -> float:
        gpu = {None: 0, "L40S": 0.000553, "L4": 0.000206}[self.gpu]
        return 3600 * (gpu + self.cpu * 0.0000131 + self.memory / 1024 * 0.00000222)

    @property
    def bound(self) -> float:
        return (self.timeout + self.startup) * self.rate / 3600


BUDGETS = {
    "preflight": Budget(None, 2, 8192, 600, 180),
    "verify-roster": Budget(None, 2, 8192, 1800, 180),
    "micro-gate": Budget("L40S", 2, 16384, 840, 120),
    "vision_embed_audio": Budget("L4", 2, 16384, 5400, 300),
    "llm_a": Budget("L40S", 2, 16384, 7200, 300),
    "llm_b": Budget("L40S", 2, 16384, 7200, 300),
    "analyze-atlas": Budget(None, 2, 8192, 270, 180),
}


def route(mode: str, shard: str, approved: bool) -> str:
    if mode == "probe-shard" and shard in ("vision_embed_audio", "llm_a", "llm_b"):
        key = shard
    elif not shard and mode in (
        "preflight", "verify-roster", "micro-gate", "analyze-atlas"
    ):
        key = mode
    else:
        raise ValueError("Invalid mode or shard")
    budget = BUDGETS[key]
    if budget.gpu and not approved:
        raise PermissionError("GPU approval required")
    if (mode == "micro-gate" and budget.bound >= 0.60) or (
        mode == "analyze-atlas" and budget.bound > 0.02
    ):
        raise ValueError("Budget exceeded")
    return key


def _registry_path(root: Path) -> Path:
    override = os.getenv("MUAT_AUTHORITATIVE_BILLING_REGISTRY", "").strip()
    if override:
        return Path(override).resolve(strict=True)
    anchor = Path("/home/agent/projects/muat")
    name = "shared_project_billing_registry.json"
    for base in (anchor, root):
        for folder in ("milestones", ".local_agent_state"):
            candidate = base / folder / name
            if candidate.is_file():
                return candidate.resolve(strict=True)
    raise FileNotFoundError(name)


def _dispatch(mode: str, shard: str, approved: bool):
    key = route(mode, shard, approved)
    budget = BUDGETS[key]
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from tooling.harness.billing_guard import BatchReservationSpec, ProjectBillingGuard

    guard = ProjectBillingGuard(_registry_path(root))
    caps = guard.load_registry()["study_subcaps_usd"]
    spec = BatchReservationSpec(
        STUDY, key, budget.timeout, 1, budget.rate, float(budget.startup)
    )
    app_id = str(app.app_id or "")
    reservation = guard.reserve_batch(
        spec, study_subcap_usd=float(caps[STUDY]),
        actual_worker_timeout_sec=budget.timeout, app_id=app_id,
    )
    start = time.monotonic()
    ok = False
    err = ""
    try:
        result = workers[key].remote(mode, shard)
        ok = True
        print(result)
    except BaseException as exc:
        err = type(exc).__name__
        raise
    finally:
        guard.finalize_batch(
            reservation, succeeded=ok, worker_elapsed_secs=[time.monotonic() - start],
            app_id=str(app.app_id or app_id), error_summary=err,
        )


def _run(key: str, mode: str, shard: str):
    deadline = time.monotonic() + BUDGETS[key].timeout
    from pipeline import execute

    volume.reload()
    return execute(mode, shard, volume.commit, deadline)


def yoneda_preflight(mode: str, shard: str):
    return _run("preflight", mode, shard)


def yoneda_verify_roster(mode: str, shard: str):
    return _run("verify-roster", mode, shard)


def yoneda_micro_gate(mode: str, shard: str):
    return _run("micro-gate", mode, shard)


def yoneda_vision_embed_audio(mode: str, shard: str):
    return _run("vision_embed_audio", mode, shard)


def yoneda_llm_a(mode: str, shard: str):
    return _run("llm_a", mode, shard)


def yoneda_llm_b(mode: str, shard: str):
    return _run("llm_b", mode, shard)


def yoneda_analyze_atlas(mode: str, shard: str):
    return _run("analyze-atlas", mode, shard)


def main(
    mode: str = "preflight", shard: str = "", confirm_gpu_approved: bool = False
):
    _dispatch(mode, shard, confirm_gpu_approved)


if importlib.util.find_spec("modal") is not None:
    import modal

    app = modal.App("yoneda-atlas")
    volume = modal.Volume.from_name("yoneda-shared-atlas", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libsndfile1")
        .pip_install(
            "torch==2.7.1", "torchvision==0.22.1", "transformers==4.53.3",
            "accelerate>=1.6,<2", "bitsandbytes==0.46.1", "datasets==3.6.0",
            "sentencepiece", "safetensors", "soundfile", "scipy", "scikit-learn",
            "pytest", "ruff==0.12.4", "pillow", "protobuf",
        )
        .env({
            "PYTHONPATH": "/package/src:/study:/space",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
        })
    )
    study = Path(__file__).resolve().parent
    if modal.is_local() and len(study.parents) >= 3:
        package = study.parents[1] / "behavioral-fingerprinting"
        space = study.parents[2] / "spaces" / "atlas_xray"
        skip = [
            "**/__pycache__/**", "**/*.pyc",
            "**/.pytest_cache/**", "**/.ruff_cache/**",
        ]
        image = (
            image.add_local_dir(package, "/package", ignore=skip)
            .add_local_dir(study, "/study", ignore=skip)
            .add_local_dir(space, "/space", ignore=skip)
        )
    _FUNCS = {
        "preflight": yoneda_preflight,
        "verify-roster": yoneda_verify_roster,
        "micro-gate": yoneda_micro_gate,
        "vision_embed_audio": yoneda_vision_embed_audio,
        "llm_a": yoneda_llm_a,
        "llm_b": yoneda_llm_b,
        "analyze-atlas": yoneda_analyze_atlas,
    }
    workers = {
        key: app.function(
            image=image, volumes={MOUNT: volume}, gpu=budget.gpu,
            cpu=(budget.cpu, budget.cpu), memory=(budget.memory, budget.memory),
            timeout=budget.timeout, startup_timeout=budget.startup, retries=0,
            max_containers=1, scaledown_window=2,
        )(fn)
        for key, (budget, fn) in (
            (k, (BUDGETS[k], _FUNCS[k])) for k in BUDGETS
        )
    }
    app.local_entrypoint()(main)
