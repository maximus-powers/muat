"""Validate continuation settings before reserving compute or opening runs."""

import os
import sys
from pathlib import Path

VALID_MODES: tuple[str, ...] = (
    "preflight",
    "eval-published",
    "train-recon",
    "train-sft",
    "diagnose-sft-bank",
    "resume-sft",
    "train-generalist",
    "resume-generalist",
)


def validate_run_id(run_id: str) -> None:
    if not run_id.strip() or "/" in run_id or run_id.startswith("."):
        raise ValueError(f"Invalid run_id {run_id!r}.")


def validate_sft_resume(
    run_id: str,
    source_run_id: str,
    gate_medium: str,
    split_mode: str,
    backend: str,
    eval_limit: int,
    seed: int,
    sft_steps: int,
    benchmarks: str,
) -> None:
    validate_run_id(run_id)
    validate_run_id(source_run_id)
    if run_id in ("local_run", source_run_id):
        raise ValueError("Provide distinct --source-run-id and fresh --run-id.")
    if (split_mode, backend, eval_limit) != ("clean_family_disjoint", "vllm", 0):
        raise ValueError("Resume requires the clean split and full vLLM evaluation.")
    if (gate_medium, seed, sft_steps) != ("muat_probes_concat", 42, 2500):
        raise ValueError("Resume requires muat_probes_concat, seed 42 and 2500 steps.")
    if benchmarks not in ("all", "openbookqa"):
        raise ValueError("Resume can only open OpenBookQA.")


def validate_generalist_resume(
    run_id: str,
    source_run_id: str,
    expected_source: str,
    seed: int,
    n_packs: int,
    lcb_items: int,
    lcb_revision: str,
) -> None:
    validate_run_id(run_id)
    if run_id in ("local_run", source_run_id):
        raise ValueError("Provide a fresh --run-id distinct from --source-run-id.")
    if source_run_id != expected_source:
        raise ValueError("No frozen pins for this --source-run-id.")
    if (seed, n_packs, lcb_items) != (42, 8, 40) or lcb_revision not in (
        "",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    ):
        raise ValueError("Resume requires the original sampling settings.")


def setup_remote_paths(root: Path, experiment: Path) -> None:
    for entry in (
        str(root),
        str(experiment),
        str(experiment / "src"),
        str(experiment / "src" / "fishfarm"),
    ):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def preflight_results(primary: dict, vllm: dict) -> dict:
    times = [float(item.get("elapsed_sec", 0.0)) for item in (primary, vllm)]
    return {
        **primary,
        "vllm_py311_preflight": vllm,
        "elapsed_sec": round(sum(times), 3),
        "worker_elapsed": times,
    }
