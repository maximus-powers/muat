"""Modal resources, billing and dispatch for Text-to-LoRA experiments."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - allows stdlib AST/import checks
    modal = None  # type: ignore[assignment]

REMOTE_REPO_ROOT = Path("/workspace/muat")
REMOTE_EXPERIMENT_ROOT = REMOTE_REPO_ROOT / "experiments" / "text_to_lora"
_LOCAL = Path(__file__).resolve().parent.parent
_IS_REPO = len(_LOCAL.parents) > 2 and (_LOCAL.parents[2] / "model_zoo").exists()
EXPERIMENT_ROOT = _LOCAL if _IS_REPO else REMOTE_EXPERIMENT_ROOT
REPO_ROOT = _LOCAL.parents[2] if _IS_REPO else REMOTE_REPO_ROOT
BILLING_REGISTRY_RELPATH = Path("milestones") / "shared_project_billing_registry.json"

APP_NAME = "muat-vendored-text-to-lora"
VOLUME_NAME = "muat-text-to-lora-runs"
VOLUME_ROOT = Path("/vol")
DEFAULT_STUDY_ID = "text_to_lora"

PREFLIGHT_CPU = 4.0
PREFLIGHT_MEM_MB = 16384
PREFLIGHT_TIMEOUT_SEC = 1800
PREFLIGHT_RATE_USD_HR = 0.40

GPU_CPU = 8.0
GPU_MEM_MB = 65536
EVAL_PUBLISHED_TIMEOUT_SEC = 7200
TRAIN_RECON_TIMEOUT_SEC = 10800
RESUME_SFT_TIMEOUT_SEC = 7800
GENERALIST_TIMEOUT_SEC = 10800
RESUME_GENERALIST_TIMEOUT_SEC = 12600
DEFAULT_SOURCE_RUN_ID = "qwen15b_generalist_10b67a8f"
STARTUP_TIMEOUT_SEC = 900
A100_RATE_USD_HR = 3.50

VALID_BACKENDS: tuple[str, ...] = ("vllm", "hf_peft")
DEFAULT_BENCHMARKS = "all"

VALID_SPLIT_MODES: tuple[str, ...] = ("published", "clean_family_disjoint")


def _setup_remote_paths() -> None:
    _settings.setup_remote_paths(REMOTE_REPO_ROOT, REMOTE_EXPERIMENT_ROOT)


def _run_dir(run_id: str, leaf: str) -> Path:
    _settings.validate_run_id(run_id)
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


_settings = _load_sibling("runner_settings")
VALID_MODES = _settings.VALID_MODES
_images = _load_sibling("runner_images")
PIP_PINS = _images.PIP_PINS
EVALPLUS_PIN = _images.EVALPLUS_PIN
VLLM_PYTHON_VERSION = _images.VLLM_PYTHON_VERSION
VLLM_PIP_PINS = _images.VLLM_PIP_PINS
PYAIRPORTS_PIN = _images.PYAIRPORTS_PIN


def _json_result(res: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(res, default=str))


if modal is not None:
    image = _images.build_modal_image(
        modal, REPO_ROOT, EXPERIMENT_ROOT, REMOTE_EXPERIMENT_ROOT
    )
    app = modal.App(APP_NAME, image=image)
    eval_vllm_image = _images.build_vllm_image(
        modal, EXPERIMENT_ROOT, REMOTE_EXPERIMENT_ROOT
    )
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

    return _json_result(preflight_job(REMOTE_REPO_ROOT, verify_runner_ast))


@app.function(
    gpu=None,
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB),
    timeout=PREFLIGHT_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[],
    volumes={"/vol": run_volume.read_only()} if run_volume is not None else {},
)
def run_diagnose_sft_bank_remote(source_run_id: str) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    _setup_remote_paths()
    from muat.remote_jobs import diagnose_sft_bank_job

    return diagnose_sft_bank_job(_run_dir(source_run_id, "sft"))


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

    return _json_result(vllm_preflight_job())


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
    run_id: str, *, approve_7b: bool, revision: str, **options: Any
) -> dict[str, Any]:
    if not approve_7b:
        raise PermissionError("7B GPU evaluation requires --approve-7b.")
    _setup_remote_paths()
    from muat.remote_jobs import eval_published_job

    result = eval_published_job(
        _run_dir(run_id, "eval_published"), VOLUME_ROOT / "cache",
        revision=revision or None, on_commit=_commit, **options,
    )
    return _json_result(result)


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
    run_id: str, *, approve_7b: bool, official_repro_receipt: str, **options: Any
) -> dict[str, Any]:
    if not approve_7b:
        raise PermissionError("7B GPU training requires --approve-7b.")
    if options["split_mode"] not in VALID_SPLIT_MODES:
        raise ValueError("Unsupported split mode.")
    _setup_remote_paths()
    from muat.remote_jobs import train_recon_job

    result = train_recon_job(
        _run_dir(run_id, "recon"), VOLUME_ROOT / "cache", on_commit=_commit,
        official_repro_receipt=_volume_path(official_repro_receipt), **options,
    )
    return _json_result(result)


@app.function(
    image=eval_vllm_image,
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=TRAIN_RECON_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_train_sft_remote(
    run_id: str, *, approve_7b: bool, official_repro_receipt: str, **options: Any
) -> dict[str, Any]:
    if not approve_7b:
        raise PermissionError("7B GPU training requires --approve-7b.")
    _setup_remote_paths()
    from muat.remote_jobs import train_sft_job

    if run_volume is not None:
        run_volume.reload()
    result = train_sft_job(
        _run_dir(run_id, "sft"), VOLUME_ROOT / "cache", on_commit=_commit,
        official_repro_receipt=_volume_path(official_repro_receipt), **options,
    )
    return _json_result(result)


@app.function(
    image=eval_vllm_image,
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=RESUME_SFT_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_resume_sft_remote(
    run_id: str, *, source_run_id: str, approve_7b: bool, official_repro_receipt: str,
    split_mode: str, backend: str, eval_limit: int, **options: Any,
) -> dict[str, Any]:
    if not approve_7b:
        raise PermissionError("7B GPU continuation requires --approve-7b.")
    _settings.validate_sft_resume(
        run_id, source_run_id, options["gate_medium"], split_mode, backend,
        eval_limit, options["seed"], options["sft_steps"], options["benchmarks"],
    )
    _setup_remote_paths()
    from muat.remote_jobs import train_sft_job

    options["benchmarks"] = "openbookqa"
    return _json_result(train_sft_job(
        _run_dir(run_id, "sft"), VOLUME_ROOT / "cache",
        source_dir=_run_dir(source_run_id, "sft"),
        official_repro_receipt=_volume_path(official_repro_receipt),
        on_commit=_commit, **options,
    ))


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
    run_id: str, *, seed: int, n_packs: int, lcb_items: int, lcb_revision: str,
) -> dict[str, Any]:
    """Qwen2.5-1.5B multi-domain generalist over the 32 verified sources."""
    _setup_remote_paths()
    from muat.remote_jobs import train_generalist_job

    result = train_generalist_job(
        _run_dir(run_id, "generalist"), VOLUME_ROOT / "cache", seed=seed,
        n_packs=n_packs, lcb_items=lcb_items, lcb_revision=lcb_revision or None,
        runs_root=VOLUME_ROOT / "runs", on_commit=_commit,
    )
    return _json_result(result)


@app.function(
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=RESUME_GENERALIST_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_resume_generalist_remote(
    run_id: str, *, source_run_id: str
) -> dict[str, Any]:
    """Verify the frozen reservation before loading any GPU weights."""
    _setup_remote_paths()
    from muat.generalist_resume import resume_generalist_job

    result = resume_generalist_job(
        VOLUME_ROOT, run_id, source_run_id, on_commit=_commit
    )
    return _json_result(result)


def _plan_spec(mode: str) -> tuple[str, int, float]:
    timeouts = {
        "preflight": PREFLIGHT_TIMEOUT_SEC,
        "diagnose-sft-bank": PREFLIGHT_TIMEOUT_SEC,
        "eval-published": EVAL_PUBLISHED_TIMEOUT_SEC,
        "train-sft": TRAIN_RECON_TIMEOUT_SEC,
        "resume-sft": RESUME_SFT_TIMEOUT_SEC,
        "train-recon": TRAIN_RECON_TIMEOUT_SEC,
        "train-generalist": GENERALIST_TIMEOUT_SEC,
        "resume-generalist": RESUME_GENERALIST_TIMEOUT_SEC,
    }
    cpu_only = mode in ("preflight", "diagnose-sft-bank")
    rate = PREFLIGHT_RATE_USD_HR if cpu_only else A100_RATE_USD_HR
    return f"run_{mode.replace('-', '_')}_remote", timeouts[mode], rate


@app.local_entrypoint()
def main(
    mode: str = "preflight", run_id: str = "local_run",
    source_run_id: str = "", medium: str = "gte",
    loss: str = "factor_l1", regime: str = "descriptions_only",
    split_mode: str = "clean_family_disjoint", epochs: int = 200,
    seed: int = 42, n_descs: int = 0,
    sft_version: str = "0.3.0", sft_steps: int = 0,
    gate_medium: str = "", arms: str = "all",
    eval_arms: str = "all", lr: float = 1e-4,
    warmup_frac: float = 0.1, checkpoint_every: int = 500,
    stop_before_benchmarks: bool = False, eval_benchmarks: bool = False,
    descs_per_benchmark: int = 3, eval_limit: int = 0,
    batch_size: int = 16, backend: str = "vllm",
    benchmarks: str = DEFAULT_BENCHMARKS, official_repro_receipt: str = "",
    revision: str = "", n_packs: int = 8,
    lcb_items: int = 40, lcb_revision: str = "",
    approve_7b: bool = False, study_id: str = "",
) -> None:
    """Dispatch one Text-to-LoRA or MUAT drop-in experiment mode on Modal."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported --mode {mode!r}; use {VALID_MODES}")
    if mode == "diagnose-sft-bank":
        _settings.validate_run_id(source_run_id)
        verify_runner_ast()
        out = run_diagnose_sft_bank_remote.remote(source_run_id=source_run_id)
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
        return
    uses_7b = mode in ("eval-published", "train-recon", "train-sft", "resume-sft")
    if uses_7b and not approve_7b:
        raise PermissionError(f"Mode {mode!r} requires --approve-7b.")
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported --backend {backend!r}; use {VALID_BACKENDS}")
    if mode == "eval-published" and backend == "vllm" and eval_limit != 0:
        raise ValueError("--backend vllm scores full splits; use --eval-limit 0.")

    if mode == "train-sft" and (
        split_mode != "clean_family_disjoint" or backend != "vllm" or eval_limit
    ):
        raise ValueError("SFT requires the clean split and full vLLM evaluation.")
    if sft_version not in ("0.2.0", "0.3.0"):
        raise ValueError("Unsupported --sft-version.")
    current = mode == "train-sft" and sft_version == "0.3.0"
    gate_medium = gate_medium or ("muat_probes" if current else "muat_probes_concat")
    sft_steps = sft_steps or (4000 if current else 2500)
    if mode == "resume-sft":
        _settings.validate_sft_resume(
            run_id, source_run_id, gate_medium, split_mode, backend, eval_limit,
            seed, sft_steps, benchmarks,
        )
    if mode == "resume-generalist":
        source_run_id = source_run_id or DEFAULT_SOURCE_RUN_ID
        _settings.validate_generalist_resume(
            run_id, source_run_id, DEFAULT_SOURCE_RUN_ID, seed, n_packs,
            lcb_items, lcb_revision,
        )

    ast_meta = verify_runner_ast()
    fn_name, timeout_sec, rate_usd = _plan_spec(mode)
    effective_study = study_id or os.environ.get("MUAT_STUDY_ID", DEFAULT_STUDY_ID)
    aid = str(getattr(app, "app_id", "") or "")
    guard, entry_id = _load_sibling("runner_billing").reserve_run(
        REPO_ROOT, BILLING_REGISTRY_RELPATH, effective_study, mode, timeout_sec,
        int(ast_meta["timeouts"][fn_name]), rate_usd, aid,
    )

    common = {"eval_limit": eval_limit, "batch_size": batch_size}
    worker_elapsed: list[float] = []
    try:
        if mode == "preflight":
            out = _settings.preflight_results(
                run_preflight_remote.remote(), run_vllm_preflight_remote.remote()
            )
            worker_elapsed = out.pop("worker_elapsed")
        elif mode == "eval-published":
            out = run_eval_published_remote.remote(
                run_id, approve_7b=approve_7b, backend=backend, benchmarks=benchmarks,
                descs_per_benchmark=descs_per_benchmark, revision=revision, **common,
            )
        elif mode in ("train-recon", "train-sft", "resume-sft"):
            options = dict(
                regime=regime, seed=seed, approve_7b=approve_7b,
                eval_benchmarks=eval_benchmarks,
                descs_per_benchmark=descs_per_benchmark,
                official_repro_receipt=official_repro_receipt,
            )
            if mode in ("train-sft", "resume-sft"):
                worker = run_train_sft_remote
                if current:
                    options.update(
                        sft_version=sft_version, arms=arms, eval_arms=eval_arms,
                        lr=lr, warmup_frac=warmup_frac,
                        checkpoint_every=checkpoint_every,
                    )
                    n_descs = n_descs or 4
                if mode == "resume-sft":
                    worker = run_resume_sft_remote
                    options.update(
                        source_run_id=source_run_id, split_mode=split_mode,
                        backend=backend, eval_limit=eval_limit,
                    )
                out = worker.remote(
                    run_id, sft_steps=sft_steps, gate_medium=gate_medium,
                    stop_before_benchmarks=stop_before_benchmarks,
                    benchmarks=benchmarks, n_descs=n_descs or 1, **options,
                )
            else:
                out = run_train_recon_remote.remote(
                    run_id, medium=medium, loss_mode=loss, split_mode=split_mode,
                    epochs=epochs, n_descs=n_descs or 16, **options, **common,
                )
        elif mode == "resume-generalist":
            out = run_resume_generalist_remote.remote(
                run_id, source_run_id=source_run_id
            )
        else:
            out = run_train_generalist_remote.remote(
                run_id, seed=seed, n_packs=n_packs, lcb_items=lcb_items,
                lcb_revision=lcb_revision,
            )
        if mode != "preflight":
            worker_elapsed = [float(out.get("elapsed_sec", 0.0))]
        if guard is not None:
            guard.finalize_batch(
                entry_id, succeeded=True, worker_elapsed_secs=worker_elapsed,
                app_id=str(getattr(app, "app_id", "") or aid),
            )
    except Exception as exc:
        if guard is not None:
            guard.finalize_batch(
                entry_id, succeeded=False,
                app_id=str(getattr(app, "app_id", "") or aid),
                error_summary=str(exc)[:2000],
            )
        raise

    print(json.dumps(out, indent=2, sort_keys=True))
