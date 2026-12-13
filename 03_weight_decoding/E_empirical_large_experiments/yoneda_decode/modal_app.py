"""Resource-bounded Yoneda decoding experiments."""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
WORK = Path("/workspace")
PACKAGE = Path("03_weight_decoding/weight-decoding")
STUDY_DIR = Path("03_weight_decoding/E_empirical_large_experiments/yoneda_decode")
OUTPUT = Path("/vol_yoneda/decode_v1")
STUDY = "lane2_full_weight_sane_probex"
# CPU cores, memory MiB, execution seconds, startup seconds
LIMITS = {
    "preflight": (2, 8192, 600, 180),
    "micro-gate": (2, 16384, 840, 120),
    "run-vision": (4, 24576, 7200, 300),
    "run-pythia": (4, 24576, 7200, 300),
}
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1", "torchvision==0.22.1", "numpy>=1.26,<3",
        "datasets==3.6.0", "transformers==4.53.3", "accelerate>=1.6,<2",
        "huggingface-hub>=0.33,<1", "safetensors", "pytest",
        "ruff==0.14.9", "pillow",
    )
    .env({
        "PYTHONPATH": f"{WORK / PACKAGE}/src:{WORK / STUDY_DIR.parent}",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_XET": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    })
)
if modal.is_local() and len(HERE.parents) >= 3:
    for source in (PACKAGE, STUDY_DIR):
        image = image.add_local_dir(
            str(HERE.parents[2] / source), remote_path=str(WORK / source),
            ignore=["**/__pycache__/**", "**/*.pyc", "**/.*", "**/*.egg-info/**"],
        )

app = modal.App("sane-probex-yoneda-decode", image=image)
volume = modal.Volume.from_name("yoneda-shared-atlas", create_if_missing=True)


def resources(mode: str) -> dict:
    cpu, memory, seconds, startup = LIMITS[mode]
    return {
        "cpu": (cpu, cpu),
        "memory": (memory, memory),
        "timeout": seconds,
        "startup_timeout": startup,
        "retries": 0,
        "max_containers": 1,
        "scaledown_window": 2,
        **({} if mode == "preflight" else {
            "gpu": "L40S", "volumes": {"/vol_yoneda": volume},
        }),
    }


def stamp() -> str:
    from yoneda_decode.protocol import CIFAR_REVISION, PYTHIA_REVISION

    digest = hashlib.sha256(f"{CIFAR_REVISION}:{PYTHIA_REVISION}\0".encode())
    for folder in (PACKAGE / "src", STUDY_DIR):
        for path in sorted((WORK / folder).rglob("*.py")):
            digest.update(str(path.relative_to(WORK)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


@app.function(**resources("preflight"))
def preflight() -> tuple[float, dict]:
    started = time.monotonic()
    folders = [PACKAGE / "src", PACKAGE / "tests", STUDY_DIR]
    files = [str(p) for d in folders for p in sorted((WORK / d).rglob("*.py"))]
    authored = [
        str(p)
        for p in sorted((WORK / STUDY_DIR).rglob("*.py"))
    ] + [
        str(WORK / PACKAGE / rel)
        for rel in (
            "src/weight_decoding/coupled_vjp.py",
            "src/weight_decoding/coupled_decoder.py",
            "tests/test_coupled_vjp.py",
        )
    ]
    imports = 'lint.isort.known-first-party=["weight_decoding","yoneda_decode"]'
    for command in (
        ["ruff", "check", "--extend-select", "E501", *files],
        ["ruff", "check", "--select", "E9,F,I,B,UP,SIM,E501",
         "--target-version", "py310", "--config", imports, *authored],
        [sys.executable, "-m", "py_compile", *files],
        [sys.executable, "-c",
         "import datasets, torchvision, transformers; "
         "from transformers import AutoModelForCausalLM, AutoTokenizer"],
        [sys.executable, "-m", "pytest", "-q", "-W", "error::RuntimeWarning",
         str(PACKAGE / "tests"), str(STUDY_DIR / "tests")],
    ):
        subprocess.run(command, cwd=WORK, check=True)
    return time.monotonic() - started, {"stamp": stamp(), "passed": True}


def gradient_error() -> float:
    import torch
    from torch import nn
    from torch.func import functional_call

    from weight_decoding.coupled_vjp import functional_kl
    from yoneda_decode.training import Translator, translator_step_backward

    torch.manual_seed(20260413)
    worst = 0.0
    for head in ("2", None):
        net = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 4)).cuda().eval()
        if head is not None:
            with torch.no_grad():
                net[2].weight.zero_()
                net[2].bias.zero_()
        model = Translator(net, probes=6, rank=4, head=head).cuda()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        resp = torch.randn(6, 4, device="cuda")
        x = torch.randn(32, 8, device="cuda")
        y = torch.randn(32, 4, device="cuda")
        functional_kl(functional_call(net, model(resp), x), y, 2.0).backward()
        params = list(model.parameters())
        reference = [None if p.grad is None else p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        translator_step_backward(
            model, net, (x,), resp, y, coupled=True, temperature=2.0
        )
        for p, g in zip(params, reference, strict=True):
            if g is None:
                if p.grad is not None:
                    return math.inf
                continue
            if (
                p.grad is None
                or not torch.isfinite(g).all()
                or not torch.isfinite(p.grad).all()
            ):
                return math.inf
            worst = max(worst, (p.grad - g).abs().max().item())
    return worst


def check_gate(approved: bool) -> str:
    if not approved:
        raise ValueError("GPU approval required")
    volume.reload()
    gate = json.loads((OUTPUT / "micro_gate.json").read_text())
    if not gate["passed"] or gate["stamp"] != stamp():
        raise ValueError("Run the matching micro gate first")
    return gate["stamp"]


@app.function(**resources("micro-gate"))
def micro_gate(approved: bool) -> tuple[float, dict]:
    from statistics import mean

    import torch

    started = time.monotonic()
    if not approved:
        raise ValueError("GPU approval required")
    from yoneda_decode.training import accuracy, fit, record
    from yoneda_decode.vision_specialists import teachers

    volume.reload()
    version = stamp()
    error = gradient_error()
    if not math.isfinite(error) or not (error < 1e-5):
        gate = {
            "stamp": version,
            "passed": False,
            "failed_conditions": [f"max_abs_error={error}"],
            "max_abs_error": error if math.isfinite(error) else None,
            "holdout_access": "none_stopped_before_data",
        }
        record(OUTPUT / "micro_gate.json", gate, volume.commit)
        raise ValueError(f"Micro-gate GPU gradient parity failed: {error}")
    template, probes, tasks, _, report = teachers(
        OUTPUT / version, volume.commit, True
    )
    train_r = tasks["resnet"][:4]
    test_v = tasks["vit"][4:]
    pilot, stats = fit(template, train_r, (probes,), 16, "fc", epochs=20)
    with torch.no_grad():
        cross_acc = mean(accuracy(template, pilot(t.response), t) for t in test_v)
        const_state = pilot(torch.stack([t.response for t in train_r]).mean(0))
        const_acc = mean(accuracy(template, const_state, t) for t in test_v)
    failed = []
    for key, row in report["teachers"].items():
        if row["score"] <= 0.5:
            failed.append(f"{key}_score={row['score']:.4f}")
    if not (cross_acc > const_acc and cross_acc > 0.15):
        failed.append(f"pilot_cross={cross_acc:.4f}_vs_const={const_acc:.4f}")
    gate = {
        "stamp": version,
        "passed": not failed,
        "failed_conditions": failed,
        "holdout_access": report["probe_isolation"]["holdout_access"],
        "probe_isolation": report["probe_isolation"],
        "max_abs_error": error,
        "pilot_cross_arch_val_accuracy": cross_acc,
        "pilot_constant_code_val_accuracy": const_acc,
        "teachers": report["teachers"],
        "decoder": stats,
    }
    record(OUTPUT / "micro_gate.json", gate, volume.commit)
    if failed:
        raise ValueError(f"Micro-gate failed: {failed}")
    return time.monotonic() - started, gate


@app.function(**resources("run-vision"))
def vision(approved: bool) -> tuple[float, dict]:
    started = time.monotonic()
    version = check_gate(approved)
    from yoneda_decode.vision_specialists import run_vision

    result = run_vision(OUTPUT, volume.commit, version)
    return time.monotonic() - started, result["scaling"]


@app.function(**resources("run-pythia"))
def pythia(approved: bool) -> tuple[float, dict]:
    started = time.monotonic()
    version = check_gate(approved)
    from yoneda_decode.pythia_scaling import run_pythia

    result = run_pythia(OUTPUT, volume.commit, version)
    return time.monotonic() - started, {
        k: v["scaling"] for k, v in result["ranks"].items()
    }


def registry(repo: Path) -> Path:
    filename = ".local_agent_state/shared_project_billing_registry.json"
    override = os.environ.get("MUAT_AUTHORITATIVE_BILLING_REGISTRY")
    if override:
        return Path(override).resolve(strict=True)
    canonical = Path("/home/agent/projects/muat") / filename
    return (canonical if canonical.is_file() else repo / filename).resolve(strict=True)


def rate(mode: str) -> float:
    cpu, memory, _, _ = LIMITS[mode]
    gpu = 0 if mode == "preflight" else 0.000553
    return gpu + cpu * 0.0000131 + memory / 1024 * 0.00000222


@app.local_entrypoint()
def main(mode: str = "preflight", confirm_gpu_approved: bool = False) -> None:
    workers = {
        "preflight": preflight, "micro-gate": micro_gate,
        "run-vision": vision, "run-pythia": pythia,
    }
    if mode not in workers or (mode != "preflight" and not confirm_gpu_approved):
        raise ValueError("Select a valid mode and approve GPU use when applicable")
    parents = HERE.parents
    repo = parents[2] if len(parents) > 2 else parents[-1]
    sys.path.insert(0, str(repo))
    from tooling.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
    )

    guard = ProjectBillingGuard(registry(repo))
    caps = guard.load_registry()["study_subcaps_usd"]
    _, _, seconds, startup = LIMITS[mode]
    spec = BatchReservationSpec(
        study_id=STUDY, stage=f"yoneda_decode_{mode}", n_workers=1,
        decorated_timeout_sec=seconds, container_overhead_sec=float(startup),
        rate_usd_per_hr=rate(mode) * 3600,
    )
    if mode == "micro-gate" and spec.upper_bound_usd >= 0.60:
        raise PermissionError("Micro-gate exceeds $0.60 approval limit")
    app_id = str(app.app_id or "")
    entry = guard.reserve_batch(
        spec, study_subcap_usd=float(caps[STUDY]),
        actual_worker_timeout_sec=seconds, app_id=app_id,
    )
    try:
        args = () if mode == "preflight" else (confirm_gpu_approved,)
        elapsed, result = workers[mode].remote(*args)
    except BaseException as exc:
        guard.finalize_batch(
            entry, succeeded=False, app_id=app_id, error_summary=type(exc).__name__
        )
        raise
    guard.finalize_batch(
        entry, succeeded=True, worker_elapsed_secs=[elapsed], app_id=app_id
    )
    print(json.dumps(result, allow_nan=False, indent=2))
