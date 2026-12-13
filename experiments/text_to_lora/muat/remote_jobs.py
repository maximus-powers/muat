"""Container-side bodies for the four Modal modes.

`modal_runner.py` keeps only Modal wiring (image, resources, billing guard);
each `@app.function` calls exactly one job here after `setup_import_paths()`.
Every job writes its JSON summary under `/vol/runs/<run_id>/` and commits the
volume through the `on_commit` callable it is given.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .runtime import EXPERIMENT_ROOT, write_json_atomic

RUFF_SELECT = "E9,F,I,B,UP,SIM"
RUFF_TARGET = "py310"
RUFF_THIRD_PARTY = (
    "fishfarm",
    "hyper_llm_modulator",
    "muat",
    "muat_dropin",
    "t2l_tiny",
)


def _tail(text: str, n: int = 6000) -> str:
    return text if len(text) <= n else text[-n:]


def _run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    proc = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd[2:5])} failed (rc={proc.returncode}):\n"
            f"{_tail(proc.stdout)}\n{_tail(proc.stderr)}"
        )
    return proc.stdout.strip()


def preflight_job(
    repo_root: Path, verify_ast: Callable[[Path], dict[str, Any]]
) -> dict[str, Any]:
    """Ruff, the full pytest suite (RuntimeWarnings are errors), AST checks."""
    t0 = time.time()
    rel = EXPERIMENT_ROOT.relative_to(repo_root)
    targets = [str(rel / "muat"), str(rel / "tests")]
    env = {**os.environ, "MUAT_REQUIRE_FULL_STACK": "1", "WANDB_MODE": "disabled"}
    ruff_out = _run_checked(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select",
            RUFF_SELECT,
            "--target-version",
            RUFF_TARGET,
            "--config",
            f"lint.isort.known-third-party = {list(RUFF_THIRD_PARTY)!r}",
            *targets,
        ],
        cwd=repo_root,
        env=env,
    )
    pytest_out = _run_checked(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-W",
            "error::RuntimeWarning",
            targets[1],
        ],
        cwd=repo_root,
        env=env,
    )
    return {
        "mode": "preflight",
        "ruff_select": RUFF_SELECT,
        "ruff_target": RUFF_TARGET,
        "ruff_stdout": ruff_out,
        "pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
        "ast": verify_ast(EXPERIMENT_ROOT / "muat" / "modal_runner.py"),
        "elapsed_sec": round(time.time() - t0, 3),
    }


def eval_published_job(
    run_dir: Path,
    cache_root: Path,
    *,
    revision: str | None,
    backend: str,
    benchmarks: str,
    descs_per_benchmark: int,
    eval_limit: int,
    batch_size: int,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Pinned released Mistral-7B T2L checkpoint on Sakana's benchmarks, plus base.

    `backend="vllm"` is the exact upstream path (full splits, every evaluation
    description); `backend="hf_peft"` is the labelled HF/PEFT port.
    """
    from huggingface_hub import snapshot_download

    from .benchmark_eval import parse_benchmarks
    from .released_checkpoint import (
        RELEASED_REPO,
        RELEASED_REVISION,
        RELEASED_SUBDIR,
        verify_released_digest,
    )

    t0 = time.time()
    if backend not in ("vllm", "hf_peft"):
        raise ValueError(f"Unsupported backend {backend!r}.")
    if backend == "vllm" and eval_limit != 0:
        raise ValueError("The official vllm path scores full splits (eval_limit=0).")
    resolved = revision or RELEASED_REVISION
    if resolved != RELEASED_REVISION:
        raise ValueError(f"Revision {resolved} is not the pinned {RELEASED_REVISION}.")
    selected = parse_benchmarks(benchmarks)
    local = Path(
        snapshot_download(
            repo_id=RELEASED_REPO,
            revision=resolved,
            local_dir=str(cache_root / "sakana_released" / str(resolved)),
            allow_patterns=[f"{RELEASED_SUBDIR}/*"],
        )
    )
    ckpt = local / RELEASED_SUBDIR / "hypermod.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Released checkpoint missing: {ckpt}")
    digest = verify_released_digest(ckpt)
    on_commit()
    if backend == "vllm":
        from .benchmark_eval import run_official_vllm_eval

        out = run_official_vllm_eval(ckpt.parent, run_dir, benchmarks=selected)
    else:
        from .benchmark_eval import run_released_checkpoint_eval

        out = run_released_checkpoint_eval(
            ckpt,
            run_dir,
            descs_per_benchmark=descs_per_benchmark,
            eval_limit=eval_limit,
            batch_size=batch_size,
            include_base=True,
            benchmarks=selected,
        )
    summary = {
        "mode": "eval-published",
        "checkpoint": f"{RELEASED_REPO}@{resolved}:{RELEASED_SUBDIR}/hypermod.pt",
        "checkpoint_sha256": digest,
        "eval_limit": eval_limit,
        "descs_per_benchmark": descs_per_benchmark,
        **out,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    write_json_atomic(run_dir / "eval_published_summary.json", summary)
    on_commit()
    return summary


def train_recon_job(
    run_dir: Path,
    cache_root: Path,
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
    official_repro_receipt: Path | None,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Lots-of-LoRAs reconstruction training, dev gate, gated benchmarks."""
    from .recon_runner import run_train_recon

    t0 = time.time()
    out = run_train_recon(
        run_dir,
        cache_root,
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
        official_repro_receipt=official_repro_receipt,
        on_commit=on_commit,
    )
    summary = {"mode": "train-recon", **out, "elapsed_sec": round(time.time() - t0, 3)}
    write_json_atomic(run_dir / "train_recon_summary.json", summary)
    on_commit()
    return summary


def train_generalist_job(
    run_dir: Path,
    cache_root: Path,
    *,
    seed: int,
    n_packs: int,
    lcb_items: int,
    lcb_revision: str | None,
    runs_root: Path,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Qwen2.5-1.5B multi-domain generalist: dev freeze, then one test pass."""
    from .generalist_entry import run_train_generalist

    t0 = time.time()
    out = run_train_generalist(
        run_dir,
        cache_root,
        seed=seed,
        n_packs=n_packs,
        lcb_items=lcb_items,
        lcb_revision=lcb_revision,
        runs_root=runs_root,
        on_commit=on_commit,
    )
    summary = {
        "mode": "train-generalist",
        **out,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    write_json_atomic(run_dir / "train_generalist_summary.json", summary)
    on_commit()
    return summary
