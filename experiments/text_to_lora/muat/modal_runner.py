"""Modal runner for vendored Sakana Text-to-LoRA and MUAT drop-in experiments.

Runs Sakana's vendored `HyperModulator`, `recon_trainer`, and benchmark code
in isolated Modal containers (`retries=0`, hard CPU/memory limits, zero
Hugging Face Hub uploads). Job bodies live in `muat/remote_jobs.py`.

Modes:
- `preflight`: CPU container; `ruff check --select E9,F,I,B,UP,SIM`, the full
  pytest suite with `-W error::RuntimeWarning`, and the runner AST check.
- `eval-published`: the pinned released `SakanaAI/text-to-lora` checkpoint
  (`trained_t2l/mistral_7b_t2l/hypermod.pt`, SHA-256 checked). The default
  `--backend vllm` runs in a dedicated `vllm==0.5.4` image through the
  vendored `eval_hypermod_checkpoint(full_eval=True, use_icl=False)` on full
  splits (`--eval-limit 0`, every evaluation description) and is labelled
  `Exact Upstream Repro`; `--backend hf_peft` is the labelled HF/PEFT port.
  `--benchmarks` takes `all` or a comma-separated subset.
- `train-recon`: pinned Lots-of-LoRAs download, embedding caches, vendored
  `recon_trainer.train` per `--medium` (or `all`), dev gate receipts, and,
  with `--eval-benchmarks`, held-out benchmarks that open only if
  `muat_probes` passes its dev gate (then the full roster is scored).
- `train-generalist`: Qwen2.5-1.5B-Instruct generalist: one behavioral-decoded
  BF16 checkpoint over the whole training family bank, one dev freeze, and
  one quarantined confirmatory panel.

Every run reserves against the shared billing registry first; when that
registry exists and the reservation cannot be made, nothing is launched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - allows stdlib AST/import checks
    modal = None  # type: ignore[assignment]

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = (
    EXPERIMENT_ROOT.parents[1]
    if len(EXPERIMENT_ROOT.parents) > 1
    and (EXPERIMENT_ROOT.parents[1] / "model_zoo").exists()
    else Path("/workspace/muat")
)
REMOTE_REPO_ROOT = Path("/workspace/muat")
REMOTE_EXPERIMENT_ROOT = REMOTE_REPO_ROOT / "experiments" / "text_to_lora"
BILLING_REGISTRY_RELPATH = Path("milestones") / "shared_project_billing_registry.json"

APP_NAME = "muat-vendored-text-to-lora"
VOLUME_NAME = "muat-text-to-lora-runs"
VOLUME_ROOT = Path("/vol")
DEFAULT_STUDY_ID = "flagship1_stage1c_t2l_generalist"

PREFLIGHT_CPU = 4.0
PREFLIGHT_MEM_MB = 16384
PREFLIGHT_TIMEOUT_SEC = 1800
PREFLIGHT_RATE_USD_HR = 0.40

GPU_CPU = 8.0
GPU_MEM_MB = 65536
EVAL_PUBLISHED_TIMEOUT_SEC = 7200
TRAIN_RECON_TIMEOUT_SEC = 10800
GENERALIST_TIMEOUT_SEC = 10800
STARTUP_TIMEOUT_SEC = 900
A100_RATE_USD_HR = 3.50

EVALPLUS_PIN = (
    "evalplus @ git+https://github.com/evalplus/evalplus"
    "@1895d2f6aa8895044a7cf69defc24bd57695e885"
)
PYAIRPORTS_PIN = (
    "pyairports @ https://files.pythonhosted.org/packages/6e/75/"
    "b424aebc9f2fc5db319d5df5fff62fa19254c8ef974c254588d48c480df2/"
    "pyairports-2.1.1-py3-none-any.whl"
    "#sha256=3dfa0cc3e47696692ade92feccdc6b046968f2a75f5e30f65735d6db7251cb26"
)
PIP_PINS: tuple[str, ...] = (
    "accelerate>=1.0.0",
    "colorlog>=6.8.0",
    "datasets>=3.1.0,<4",
    "huggingface_hub>=0.26.0",
    "inflect>=7.0.0",
    "matplotlib>=3.8.0",
    "numpy>=1.26.4",
    "pandas>=2.2.0",
    "peft>=0.15.2",
    "pillow>=10.4.0",
    "pydantic>=2.6.0",
    "pytest>=8.2.0",
    "pyyaml>=6.0",
    "rouge-score>=0.1.2",
    "ruff>=0.14.9",
    "safetensors>=0.4.5",
    "scipy>=1.13.0",
    "termcolor>=2.4.0",
    "torch>=2.5.0",
    "torchmetrics>=1.4.0",
    "tqdm>=4.66.0",
    "transformers>=4.46.0,<5",
    "wandb>=0.18.0",
)

VLLM_PYTHON_VERSION = "3.11"
VLLM_PIP_PINS: tuple[str, ...] = (
    "vllm==0.5.4",
    "transformers==4.46.2",
    "peft==0.15.2",
    "accelerate==1.6.0",
    "datasets==3.5.1",
    "numpy==1.26.4",
    "pandas==2.2.3",
    "pyarrow==20.0.0",
    "setuptools==80.3.1",
    "colorlog>=6.8.0",
    "huggingface_hub>=0.26.0",
    "inflect>=7.0.0",
    "matplotlib>=3.8.0",
    "pytest>=8.2.0",
    "pyyaml>=6.0",
    "rouge-score>=0.1.2",
    "safetensors>=0.4.5",
    "scipy>=1.13.0",
    "termcolor>=2.4.0",
    "torchmetrics>=1.4.0",
    "tqdm>=4.66.0",
    "wandb>=0.18.0",
)
VALID_BACKENDS: tuple[str, ...] = ("vllm", "hf_peft")
DEFAULT_BENCHMARKS = "all"

VALID_MODES: tuple[str, ...] = (
    "preflight",
    "eval-published",
    "train-recon",
    "train-generalist",
)
VALID_SPLIT_MODES: tuple[str, ...] = ("published", "clean_family_disjoint")


def _setup_remote_paths() -> None:
    for entry in (
        str(REMOTE_REPO_ROOT),
        str(REMOTE_EXPERIMENT_ROOT),
        str(REMOTE_EXPERIMENT_ROOT / "src"),
        str(REMOTE_EXPERIMENT_ROOT / "src" / "fishfarm"),
    ):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def _run_dir(run_id: str, leaf: str) -> Path:
    if not run_id or "/" in run_id or run_id.startswith("."):
        raise ValueError(f"Invalid run_id {run_id!r}.")
    return VOLUME_ROOT / "runs" / run_id / leaf


def _volume_path(relpath: str) -> Path | None:
    """A path under `/vol` from a relative `--official-repro-receipt` value."""
    if not relpath:
        return None
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Receipt path {relpath!r} must be relative to /vol.")
    return VOLUME_ROOT / rel


def _commit() -> None:
    if run_volume is not None:
        run_volume.commit()


def _load_sibling(name: str) -> Any:
    """Load a stdlib-only sibling module by path (works in every mount layout)."""
    for base in (Path(__file__).resolve().parent, REMOTE_EXPERIMENT_ROOT / "muat"):
        path = base / f"{name}.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location(f"_t2l_{name}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"{name}.py not found next to the runner.")


def verify_runner_ast(runner_path: Path | None = None) -> dict[str, Any]:
    """AST-verify retries=0, hard resource tuples, 7B gate, and zero Hub uploads."""
    checker = _load_sibling("runner_ast")
    return checker.verify_runner_ast(runner_path or Path(__file__).resolve())


_IGNORE = ["**/__pycache__", "**/*.pyc", "**/runs/**", "**/train_outputs/**"]


def _build_modal_image() -> Any:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .uv_pip_install(*PIP_PINS, EVALPLUS_PIN)
        .env(
            {
                "PYTHONHASHSEED": "0",
                "TOKENIZERS_PARALLELISM": "false",
                "WANDB_MODE": "disabled",
            }
        )
        .add_local_dir(
            str(REPO_ROOT / "model_zoo"),
            remote_path=str(REMOTE_REPO_ROOT / "model_zoo"),
            ignore=_IGNORE,
        )
        .add_local_dir(
            str(EXPERIMENT_ROOT),
            remote_path=str(REMOTE_EXPERIMENT_ROOT),
            ignore=_IGNORE,
        )
    )


def _build_vllm_image() -> Any:
    """Upstream evaluation stack: `vllm==0.5.4` wheels exist for cp310/cp311."""
    return (
        modal.Image.debian_slim(python_version=VLLM_PYTHON_VERSION)
        .apt_install("git")
        .uv_pip_install(*VLLM_PIP_PINS, PYAIRPORTS_PIN, EVALPLUS_PIN)
        .env(
            {
                "PYTHONHASHSEED": "0",
                "TOKENIZERS_PARALLELISM": "false",
                "WANDB_MODE": "disabled",
            }
        )
        .add_local_dir(
            str(EXPERIMENT_ROOT),
            remote_path=str(REMOTE_EXPERIMENT_ROOT),
            ignore=_IGNORE,
        )
    )


if modal is not None:
    app = modal.App(APP_NAME, image=_build_modal_image())
    eval_vllm_image = _build_vllm_image()
    run_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_secret = modal.Secret.from_name("zeno-hf-token")
else:  # pragma: no cover

    class _NoopApp:
        def function(self, **_kwargs: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self) -> Any:
            return lambda fn: fn

    app = _NoopApp()
    eval_vllm_image = None
    run_volume = None
    hf_secret = None


@app.function(
    gpu=None,
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB),
    timeout=PREFLIGHT_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[],
)
def run_preflight_remote() -> dict[str, Any]:
    """Ruff, pytest (RuntimeWarnings as errors), and AST checks on CPU."""
    _setup_remote_paths()
    from muat.remote_jobs import preflight_job

    return preflight_job(REMOTE_REPO_ROOT, verify_runner_ast)


@app.function(
    image=eval_vllm_image,
    gpu=None,
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB),
    timeout=PREFLIGHT_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[],
)
def run_vllm_preflight_remote() -> dict[str, Any]:
    """Python 3.11 vllm==0.5.4 stack, PEFT corda_config, and checkpoint meta-bind."""
    _setup_remote_paths()
    from muat.remote_jobs import vllm_preflight_job

    return vllm_preflight_job()


@app.function(
    image=eval_vllm_image,
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=EVAL_PUBLISHED_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_eval_published_remote(
    run_id: str,
    *,
    approve_7b: bool,
    backend: str,
    benchmarks: str,
    descs_per_benchmark: int,
    eval_limit: int,
    batch_size: int,
    revision: str,
) -> dict[str, Any]:
    """Pinned released Mistral-7B T2L checkpoint on Sakana's benchmarks, plus base."""
    if not approve_7b:
        raise PermissionError("7B GPU evaluation requires --approve-7b.")
    _setup_remote_paths()
    from muat.remote_jobs import eval_published_job

    return eval_published_job(
        _run_dir(run_id, "eval_published"),
        VOLUME_ROOT / "cache",
        revision=revision or None,
        backend=backend,
        benchmarks=benchmarks,
        descs_per_benchmark=descs_per_benchmark,
        eval_limit=eval_limit,
        batch_size=batch_size,
        on_commit=_commit,
    )


@app.function(
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=TRAIN_RECON_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_train_recon_remote(
    run_id: str,
    *,
    medium: str,
    loss_mode: str,
    regime: str,
    split_mode: str,
    epochs: int,
    seed: int,
    n_descs: int,
    eval_benchmarks: bool,
    descs_per_benchmark: int,
    eval_limit: int,
    batch_size: int,
    official_repro_receipt: str,
    approve_7b: bool,
) -> dict[str, Any]:
    """Vendored `recon_trainer.train` on Lots-of-LoRAs, dev gate, benchmarks."""
    if not approve_7b:
        raise PermissionError("7B GPU training requires --approve-7b.")
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")
    _setup_remote_paths()
    from muat.remote_jobs import train_recon_job

    return train_recon_job(
        _run_dir(run_id, "recon"),
        VOLUME_ROOT / "cache",
        medium=medium,
        loss_mode=loss_mode,
        regime=regime,
        split_mode=split_mode,
        epochs=epochs,
        seed=seed,
        n_descs=n_descs,
        eval_benchmarks=eval_benchmarks,
        descs_per_benchmark=descs_per_benchmark,
        eval_limit=eval_limit,
        batch_size=batch_size,
        official_repro_receipt=_volume_path(official_repro_receipt),
        on_commit=_commit,
    )


@app.function(
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=GENERALIST_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_train_generalist_remote(
    run_id: str,
    *,
    seed: int,
    n_packs: int,
    lcb_items: int,
    lcb_revision: str,
) -> dict[str, Any]:
    """Qwen2.5-1.5B multi-domain generalist over the 32 verified sources."""
    _setup_remote_paths()
    from muat.remote_jobs import train_generalist_job

    return train_generalist_job(
        _run_dir(run_id, "generalist"),
        VOLUME_ROOT / "cache",
        seed=seed,
        n_packs=n_packs,
        lcb_items=lcb_items,
        lcb_revision=lcb_revision or None,
        runs_root=VOLUME_ROOT / "runs",
        on_commit=_commit,
    )


def _billing_guard(study_id: str) -> tuple[Any | None, Path | None]:
    """`(guard, registry)`; see `runner_billing.resolve_billing_guard`."""
    billing = _load_sibling("runner_billing")
    return billing.resolve_billing_guard(
        study_id, REPO_ROOT, BILLING_REGISTRY_RELPATH
    )


def _plan_spec(mode: str) -> tuple[str, int, float]:
    plans = {
        "preflight": (
            "run_preflight_remote", PREFLIGHT_TIMEOUT_SEC, PREFLIGHT_RATE_USD_HR
        ),
        "eval-published": (
            "run_eval_published_remote", EVAL_PUBLISHED_TIMEOUT_SEC, A100_RATE_USD_HR
        ),
        "train-recon": (
            "run_train_recon_remote", TRAIN_RECON_TIMEOUT_SEC, A100_RATE_USD_HR
        ),
        "train-generalist": (
            "run_train_generalist_remote", GENERALIST_TIMEOUT_SEC, A100_RATE_USD_HR
        ),
    }
    if mode not in plans:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    return plans[mode]


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    run_id: str = "local_run",
    medium: str = "gte",
    loss: str = "factor_l1",
    regime: str = "descriptions_only",
    split_mode: str = "clean_family_disjoint",
    epochs: int = 200,
    seed: int = 42,
    n_descs: int = 16,
    eval_benchmarks: bool = False,
    descs_per_benchmark: int = 3,
    eval_limit: int = 0,
    batch_size: int = 16,
    backend: str = "vllm",
    benchmarks: str = DEFAULT_BENCHMARKS,
    official_repro_receipt: str = "",
    revision: str = "",
    n_packs: int = 8,
    lcb_items: int = 40,
    lcb_revision: str = "",
    approve_7b: bool = False,
    study_id: str = "",
) -> None:
    """Dispatch one Text-to-LoRA or MUAT drop-in experiment mode on Modal."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported --mode {mode!r}; use {VALID_MODES}")
    if mode in ("eval-published", "train-recon") and not approve_7b:
        raise PermissionError(f"Mode {mode!r} uses a 7B GPU and requires --approve-7b.")
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported --backend {backend!r}; use {VALID_BACKENDS}")
    if mode == "eval-published" and backend == "vllm" and eval_limit != 0:
        raise ValueError("--backend vllm scores full splits; use --eval-limit 0.")

    ast_meta = verify_runner_ast()
    fn_name, timeout_sec, rate_usd = _plan_spec(mode)
    effective_study = study_id or os.environ.get("MUAT_STUDY_ID", DEFAULT_STUDY_ID)
    guard, registry = _billing_guard(effective_study)
    entry_id = ""
    aid = str(getattr(app, "app_id", "") or "")
    n_workers = 2 if mode == "preflight" else 1
    if guard is not None:
        from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

        cap = float(guard.load_registry()["study_subcaps_usd"][effective_study])
        spec = BatchReservationSpec(
            study_id=effective_study,
            stage=f"t2l_{mode.replace('-', '_')}",
            decorated_timeout_sec=timeout_sec,
            n_workers=n_workers,
            rate_usd_per_hr=rate_usd,
        )
        entry_id = guard.reserve_batch(
            spec,
            study_subcap_usd=cap,
            actual_worker_timeout_sec=int(ast_meta["timeouts"][fn_name]),
            app_id=aid,
        )
        if not entry_id:
            raise RuntimeError("Billing reservation returned no entry id.")
        print(f"Reserved {entry_id} against {registry} for {effective_study}.")

    common = {"eval_limit": eval_limit, "batch_size": batch_size}
    worker_elapsed: list[float] = []
    try:
        if mode == "preflight":
            py312_out = run_preflight_remote.remote()
            vllm_out = run_vllm_preflight_remote.remote()
            worker_elapsed = [
                float(py312_out.get("elapsed_sec", 0.0)),
                float(vllm_out.get("elapsed_sec", 0.0)),
            ]
            out = {
                **py312_out,
                "vllm_py311_preflight": vllm_out,
                "elapsed_sec": round(sum(worker_elapsed), 3),
            }
        elif mode == "eval-published":
            out = run_eval_published_remote.remote(
                run_id,
                approve_7b=approve_7b,
                backend=backend,
                benchmarks=benchmarks,
                descs_per_benchmark=descs_per_benchmark,
                revision=revision,
                **common,
            )
            worker_elapsed = [float(out.get("elapsed_sec", 0.0))]
        elif mode == "train-recon":
            out = run_train_recon_remote.remote(
                run_id,
                medium=medium,
                loss_mode=loss,
                regime=regime,
                split_mode=split_mode,
                epochs=epochs,
                seed=seed,
                n_descs=n_descs,
                eval_benchmarks=eval_benchmarks,
                descs_per_benchmark=descs_per_benchmark,
                official_repro_receipt=official_repro_receipt,
                approve_7b=approve_7b,
                **common,
            )
            worker_elapsed = [float(out.get("elapsed_sec", 0.0))]
        else:
            out = run_train_generalist_remote.remote(
                run_id,
                seed=seed,
                n_packs=n_packs,
                lcb_items=lcb_items,
                lcb_revision=lcb_revision,
            )
            worker_elapsed = [float(out.get("elapsed_sec", 0.0))]
        if guard is not None:
            guard.finalize_batch(
                entry_id,
                succeeded=True,
                worker_elapsed_secs=worker_elapsed,
                app_id=str(getattr(app, "app_id", "") or aid),
            )
    except Exception as exc:
        if guard is not None:
            guard.finalize_batch(
                entry_id,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or aid),
                error_summary=str(exc)[:2000],
            )
        raise

    print(json.dumps(out, indent=2, sort_keys=True))
