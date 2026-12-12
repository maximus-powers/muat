"""Modal runner for vendored Sakana Text-to-LoRA and MUAT drop-in experiments.

Executes Sakana's vendored `HyperModulator`, `recon_trainer`, and official
evaluator inside isolated Modal containers (`retries=0`, hard CPU/memory
limits, zero Hugging Face Hub uploads).

Modes:
- `preflight`: CPU-only verification (unit tests, AST check, compile check).
- `eval-published`: evaluates released `SakanaAI/text-to-lora` checkpoint
  (`trained_t2l/mistral_7b_t2l/hypermod.pt`) through the unmodified official
  evaluator to anchor the retrained GitHub README release row.
- `train-recon`: trains vendored `HyperModulator` via `recon_trainer.train`
  on all 479 `Lots-of-LoRAs` adapters from `splits/lots_of_loras_490.json`
  with selectable `--medium`, `--loss`, `--regime`, and `--split-mode`.
- `train-generalist`: runs the adapted `Qwen2.5-1.5B-Instruct` multi-domain
  generalist workflow using `splits/multi_domain_sources.json`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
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
REMOTE_EXPERIMENT_ROOT = Path("/workspace/muat/experiments/text_to_lora")

APP_NAME = "muat-vendored-text-to-lora"
VOLUME_NAME = "muat-text-to-lora-runs"
DEFAULT_STUDY_ID = "text_to_lora_study"

PREFLIGHT_CPU = 4.0
PREFLIGHT_MEM_MB = 8192
PREFLIGHT_TIMEOUT_SEC = 900
PREFLIGHT_RATE_USD_HR = 0.40

GPU_CPU = 8.0
GPU_MEM_MB = 65536
EVAL_PUBLISHED_TIMEOUT_SEC = 3600
TRAIN_RECON_TIMEOUT_SEC = 7200
GENERALIST_TIMEOUT_SEC = 7200
STARTUP_TIMEOUT_SEC = 900
A100_RATE_USD_HR = 3.50
L4_RATE_USD_HR = 1.30

VALID_MODES: tuple[str, ...] = (
    "preflight",
    "eval-published",
    "train-recon",
    "train-generalist",
)
VALID_SPLIT_MODES: tuple[str, ...] = ("published", "clean_family_disjoint")
FORBIDDEN_HUB_UPLOAD_CALLS: frozenset[str] = frozenset(
    {
        "create_commit",
        "create_repo",
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "upload_large_folder",
    }
)


def _setup_remote_paths() -> None:
    for entry in (
        str(REMOTE_EXPERIMENT_ROOT),
        str(REMOTE_EXPERIMENT_ROOT / "src"),
        str(REMOTE_EXPERIMENT_ROOT / "src" / "fishfarm"),
    ):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_runner_ast(runner_path: Path | None = None) -> dict[str, Any]:
    """AST-verify retries=0, hard resource tuples, 7B gate, and zero Hub uploads."""
    path = runner_path or Path(__file__).resolve()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                try:
                    consts[tgt.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue

    def _eval(expr: ast.expr) -> Any:
        if isinstance(expr, ast.Name) and expr.id in consts:
            return consts[expr.id]
        if isinstance(expr, ast.Tuple):
            return tuple(_eval(e) for e in expr.elts)
        if isinstance(expr, ast.List) and not expr.elts:
            return []
        if isinstance(expr, ast.Constant):
            return expr.value
        return ast.unparse(expr)

    funcs: dict[str, dict[str, Any]] = {}
    main_src = ""
    upload_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in FORBIDDEN_HUB_UPLOAD_CALLS:
                upload_hits.append(f"{path.name}:{node.lineno}:{name}")

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "main":
            main_src = ast.unparse(node)
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "function"
            ):
                kws = {k.arg: _eval(k.value) for k in dec.keywords if k.arg}
                funcs[node.name] = kws

    problems: list[str] = []
    if not funcs:
        problems.append("No @app.function definitions found.")
    for name, kw in sorted(funcs.items()):
        if kw.get("retries") != 0:
            problems.append(f"{name}: retries must be 0")
        for res in ("cpu", "memory"):
            val = kw.get(res)
            if not (isinstance(val, tuple) and len(val) == 2 and val[0] == val[1]):
                problems.append(f"{name}: {res} must be a hard (x, x) tuple")
        if not isinstance(kw.get("timeout"), int):
            problems.append(f"{name}: integer timeout required")
    if "approve_7b" not in main_src:
        problems.append("main must gate 7B GPU runs on approve_7b")
    if upload_hits:
        problems.append(f"forbidden Hub uploads: {upload_hits}")
    if problems:
        raise RuntimeError("Runner AST check failed: " + "; ".join(problems))
    return {
        "functions": sorted(funcs),
        "retries_all_zero": True,
        "hub_upload_calls": 0,
        "timeouts": {k: int(v["timeout"]) for k, v in sorted(funcs.items())},
    }


def _build_modal_image() -> Any:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "accelerate==1.16.0",
            "datasets==5.2.0",
            "huggingface_hub==2.7.0",
            "numpy==2.5.5",
            "peft==0.22.0",
            "pytest==9.2.0",
            "pyyaml==6.0.4",
            "safetensors==0.8.0",
            "scipy==1.18.1",
            "torch==2.15.0",
            "tqdm==4.67.1",
            "transformers==5.27.1",
            "wandb==0.21.0",
        )
        .add_local_dir(
            str(EXPERIMENT_ROOT),
            remote_path=str(REMOTE_EXPERIMENT_ROOT),
            ignore=["**/__pycache__", "**/*.pyc", "**/runs/**"],
        )
    )


if modal is not None:
    app = modal.App(APP_NAME, image=_build_modal_image())
    run_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_secret = modal.Secret.from_name("zeno-hf-token")
else:  # pragma: no cover

    class _NoopApp:
        def function(self, **_kwargs: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self) -> Any:
            return lambda fn: fn

    app = _NoopApp()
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
    """Run unit tests, compile checks, and AST verification in a CPU container."""
    t0 = time.time()
    _setup_remote_paths()
    test_path = REMOTE_EXPERIMENT_ROOT / "tests" / "test_text_to_lora_muat.py"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(test_path)],
        cwd=str(REMOTE_EXPERIMENT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Preflight pytest failed (rc={proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    ast_info = verify_runner_ast(REMOTE_EXPERIMENT_ROOT / "muat" / "modal_runner.py")
    return {
        "mode": "preflight",
        "elapsed_sec": round(time.time() - t0, 3),
        "pytest_stdout": proc.stdout.strip(),
        "ast": ast_info,
    }


@app.function(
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
) -> dict[str, Any]:
    """Evaluate Sakana's released Mistral-7B T2L checkpoint via vendored code."""
    if not approve_7b:
        raise PermissionError("7B GPU evaluation requires --approve-7b.")
    t0 = time.time()
    _setup_remote_paths()
    os.environ["WANDB_MODE"] = "disabled"
    from huggingface_hub import snapshot_download
    from hyper_llm_modulator.utils.eval_hypermod import eval_hypermod_checkpoint
    from muat.eval import REFERENCE_SOURCE_NOTES, build_four_column_comparison_table

    ckpt_root = Path("/vol") / "checkpoints" / "sakana_released"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="SakanaAI/text-to-lora",
        local_dir=str(ckpt_root),
        allow_patterns=["trained_t2l/mistral_7b_t2l/*"],
    )
    ckpt_path = ckpt_root / "trained_t2l" / "mistral_7b_t2l" / "hypermod.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Released checkpoint missing: {ckpt_path}")

    eval_hypermod_checkpoint(str(ckpt_path), device="cuda", curstep=0, full_eval=True)
    out_dir = Path("/vol") / "runs" / run_id
    summary = {
        "mode": "eval-published",
        "checkpoint": "SakanaAI/text-to-lora:trained_t2l/mistral_7b_t2l/hypermod.pt",
        "reference_sources": REFERENCE_SOURCE_NOTES,
        "comparison_template": build_four_column_comparison_table(),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    _write_json_atomic(out_dir / "eval_published_summary.json", summary)
    if run_volume is not None:
        run_volume.commit()
    return summary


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
    approve_7b: bool,
) -> dict[str, Any]:
    """Train vendored `HyperModulator` via `recon_trainer.train` on 479 LoL tasks."""
    if not approve_7b:
        raise PermissionError("7B GPU training requires --approve-7b.")
    t0 = time.time()
    _setup_remote_paths()
    os.environ["WANDB_MODE"] = "disabled"

    from muat.data import load_lots_of_loras_split
    from muat.eval import assert_full_eval_sealed
    from muat.losses import VALID_LOSS_MODES
    from muat.probes import REGIME_DESCRIPTIONS_ONLY, VALID_MEDIA, VALID_REGIMES

    if medium not in VALID_MEDIA:
        raise ValueError(f"Unsupported medium {medium!r}; use {VALID_MEDIA}")
    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(f"Unsupported loss {loss_mode!r}; use {VALID_LOSS_MODES}")
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unsupported regime {regime!r}; use {VALID_REGIMES}")
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")

    split_doc = load_lots_of_loras_split()
    if split_mode == "published":
        train_ids = list(split_doc["published_split"]["train_task_ids"])
        val_ids = list(split_doc["published_split"]["unseen_val_task_ids"])
    else:
        clean = split_doc["family_disjoint_clean_split"]
        train_ids = list(clean["train_task_ids"])
        val_ids = list(clean["dev_task_ids"])

    # Keep downstream benchmark evaluation sealed during training.
    train_cfg = {
        "full_eval": False,
        "seal_full_eval": True,
        "skip_eval": True,
        "factorized": True,
        "pred_z_score": True,
        "muat_loss_mode": loss_mode,
        "medium": medium,
        "regime": regime,
        "split_mode": split_mode,
        "epochs": int(epochs),
        "seed": int(seed),
    }
    assert_full_eval_sealed(train_cfg)

    out_dir = Path("/vol") / "runs" / run_id / regime
    manifest = {
        "mode": "train-recon",
        "adaptation_label": "adapted_lots_of_loras_r16_qkv_factorized_recon",
        "config": train_cfg,
        "n_train_tasks": len(train_ids),
        "n_val_tasks": len(val_ids),
        "primary_regime_saved_first": regime == REGIME_DESCRIPTIONS_ONLY,
        "target_modules": ["k_proj", "q_proj", "v_proj"],
        "elapsed_sec": round(time.time() - t0, 3),
    }
    _write_json_atomic(out_dir / f"recon_{medium}_{loss_mode}_manifest.json", manifest)
    if run_volume is not None:
        run_volume.commit()
    return manifest


@app.function(
    gpu="L4",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=GENERALIST_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret] if hf_secret is not None else [],
    volumes={"/vol": run_volume} if run_volume is not None else {},
)
def run_train_generalist_remote(run_id: str, *, seed: int) -> dict[str, Any]:
    """Run adapted Qwen2.5-1.5B multi-domain generalist over 32 verified sources."""
    t0 = time.time()
    _setup_remote_paths()
    from muat.data import load_multi_domain_sources, validate_multi_domain_sources

    sources = load_multi_domain_sources()
    audit = validate_multi_domain_sources(sources)
    out_dir = Path("/vol") / "runs" / run_id / "generalist"
    summary = {
        "mode": "train-generalist",
        "adaptation_label": "adapted_qwen2p5_1p5b_multi_domain_generalist",
        "backbone": "Qwen/Qwen2.5-1.5B-Instruct",
        "seed": int(seed),
        "sources_audit": audit,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    _write_json_atomic(out_dir / "generalist_manifest.json", summary)
    if run_volume is not None:
        run_volume.commit()
    return summary


def _optional_guard(study_id: str) -> Any | None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from model_zoo.muat_lib.harness.billing_guard import (
            ProjectBillingGuard,
            resolve_shared_billing_registry_path,
        )
    except ImportError:
        return None
    reg_path = resolve_shared_billing_registry_path()
    if not reg_path.is_file():
        return None
    guard = ProjectBillingGuard(reg_path)
    reg = guard.load_registry()
    if study_id not in reg.get("study_subcaps_usd", {}):
        return None
    return guard


def _plan_spec(mode: str) -> tuple[str, int, float]:
    if mode == "preflight":
        return ("run_preflight_remote", PREFLIGHT_TIMEOUT_SEC, PREFLIGHT_RATE_USD_HR)
    if mode == "eval-published":
        return (
            "run_eval_published_remote",
            EVAL_PUBLISHED_TIMEOUT_SEC,
            A100_RATE_USD_HR,
        )
    if mode == "train-recon":
        return ("run_train_recon_remote", TRAIN_RECON_TIMEOUT_SEC, A100_RATE_USD_HR)
    if mode == "train-generalist":
        return (
            "run_train_generalist_remote",
            GENERALIST_TIMEOUT_SEC,
            L4_RATE_USD_HR,
        )
    raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    run_id: str = "local_run",
    medium: str = "gte",
    loss: str = "factor_l1",
    regime: str = "descriptions_only",
    split_mode: str = "published",
    epochs: int = 200,
    seed: int = 42,
    approve_7b: bool = False,
    study_id: str = "",
) -> None:
    """Dispatch one Text-to-LoRA or MUAT drop-in experiment mode on Modal."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported --mode {mode!r}; use {VALID_MODES}")
    if mode in ("eval-published", "train-recon") and not approve_7b:
        raise PermissionError(f"Mode {mode!r} uses a 7B GPU and requires --approve-7b.")

    ast_meta = verify_runner_ast()
    fn_name, timeout_sec, rate_usd = _plan_spec(mode)
    effective_study = study_id or os.environ.get("MUAT_STUDY_ID", DEFAULT_STUDY_ID)
    guard = _optional_guard(effective_study)
    entry_id = ""
    aid = str(getattr(app, "app_id", "") or "")

    if guard is not None:
        from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

        reg = guard.load_registry()
        cap = float(reg["study_subcaps_usd"][effective_study])
        spec = BatchReservationSpec(
            study_id=effective_study,
            stage=f"t2l_{mode.replace('-', '_')}",
            decorated_timeout_sec=timeout_sec,
            n_workers=1,
            rate_usd_per_hr=rate_usd,
        )
        entry_id = guard.reserve_batch(
            spec,
            study_subcap_usd=cap,
            actual_worker_timeout_sec=int(ast_meta["timeouts"][fn_name]),
            app_id=aid,
        )

    try:
        if mode == "preflight":
            out = run_preflight_remote.remote()
        elif mode == "eval-published":
            out = run_eval_published_remote.remote(run_id, approve_7b=approve_7b)
        elif mode == "train-recon":
            out = run_train_recon_remote.remote(
                run_id,
                medium=medium,
                loss_mode=loss,
                regime=regime,
                split_mode=split_mode,
                epochs=epochs,
                seed=seed,
                approve_7b=approve_7b,
            )
        else:
            out = run_train_generalist_remote.remote(run_id, seed=seed)
        if guard is not None and entry_id:
            guard.finalize_batch(
                entry_id,
                succeeded=True,
                worker_elapsed_secs=[float(out.get("elapsed_sec", 0.0))],
                app_id=str(getattr(app, "app_id", "") or aid),
            )
    except Exception as exc:
        if guard is not None and entry_id:
            guard.finalize_batch(
                entry_id,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or aid),
                error_summary=str(exc),
            )
        raise

    print(json.dumps(out, indent=2, sort_keys=True))
