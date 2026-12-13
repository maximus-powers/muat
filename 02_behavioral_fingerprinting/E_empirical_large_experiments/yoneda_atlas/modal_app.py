"""Budgeted, serial Modal entry points. Run from the repository root."""

from __future__ import annotations

import importlib.util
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

    @property
    def rate(self) -> float:
        gpu = {None: 0, "L40S": 0.000553, "L4": 0.000206}[self.gpu]
        return 3600 * (gpu + self.cpu * 0.0000131 + self.memory / 1024 * 0.00000222)

    @property
    def bound(self) -> float:
        return (self.timeout + 30) * self.rate / 3600


BUDGETS = {
    "preflight": Budget(None, 2, 8192, 600),
    "verify-roster": Budget(None, 2, 8192, 1800),
    "micro-gate": Budget("L40S", 2, 16384, 930),
    "vision_embed_audio": Budget("L4", 2, 16384, 5400),
    "llm_a": Budget("L40S", 2, 16384, 7200),
    "llm_b": Budget("L40S", 2, 16384, 7200),
    "analyze-atlas": Budget(None, 2, 8192, 420),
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


def _dispatch(mode: str, shard: str, approved: bool):
    key = route(mode, shard, approved)
    budget = BUDGETS[key]
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from tooling.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(root))
    state = guard.sync_all_sources(root)
    spec = BatchReservationSpec(STUDY, key, budget.timeout, 1, budget.rate)
    reservation = guard.reserve_batch(
        spec, study_subcap_usd=state["study_subcaps_usd"][STUDY],
        actual_worker_timeout_sec=budget.timeout, app_id=app.app_id,
    )
    start = time.monotonic()
    ok = False
    try:
        result = workers[key].remote(mode, shard)
        ok = True
        print(result)
    finally:
        guard.finalize_batch(
            reservation, succeeded=ok, worker_elapsed_secs=[time.monotonic() - start],
            app_id=app.app_id,
        )


def _register():
    import modal

    app = modal.App("yoneda-atlas")
    volume = modal.Volume.from_name("yoneda-shared-atlas", create_if_missing=True)
    study = Path(__file__).resolve().parent
    package = study.parents[1] / "behavioral-fingerprinting"
    space = study.parents[2] / "spaces" / "atlas_xray"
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
        .add_local_dir(package, "/package")
        .add_local_dir(study, "/study")
        .add_local_dir(space, "/space")
    )

    def register(key: str, budget: Budget):
        timeout = budget.timeout

        @app.function(
            name=f"yoneda_{key.replace('-', '_')}", image=image,
            volumes={MOUNT: volume}, gpu=budget.gpu,
            cpu=(budget.cpu, budget.cpu), memory=(budget.memory, budget.memory),
            timeout=budget.timeout, retries=0, max_containers=1,
            serialized=True, scaledown_window=2,
        )
        def worker(mode: str, shard: str):
            deadline = time.monotonic() + timeout
            from pipeline import execute

            volume.reload()
            return execute(mode, shard, volume.commit, deadline)

        return worker

    workers = {key: register(key, budget) for key, budget in BUDGETS.items()}

    @app.local_entrypoint()
    def main(
        mode: str = "preflight", shard: str = "", confirm_gpu_approved: bool = False
    ):
        _dispatch(mode, shard, confirm_gpu_approved)

    return app, workers


if importlib.util.find_spec("modal") is not None and Path("/study") != Path(
    __file__
).resolve().parent:
    app, workers = _register()
