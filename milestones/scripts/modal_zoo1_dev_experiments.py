"""Zoo-1 Phase 1: Checkpointed Dev Training, Freeze & Parallel `dev_val` Evaluation.

Mounts ONLY `muat-zoo1-dev` (`0` sealed mounts, `0` `P_audit_sealed` access):
1. Stage 1 (`fit_and_commit_dev_bundle`): Runs canonical repo-root Ruff checks,
   fits all MUAT behavioral encoders, `vmap`-accelerated native hypernetwork
   compilers, equivalently trained Raw-Prob / PCA signature-to-weight falsifiers,
   KRR / RepEng dev-selected baselines, and post-hoc `#2A` readouts, and
   immediately persists & SHA-256-locks `/vol/zoo1_dev/frozen_zoo1_methods_v1.pt`.
2. Stage 2 (`eval_dev_exp12_worker` + `6` parallel `eval_dev_exp3_shard` workers):
   Evaluates the frozen bundle end-to-end across `Exp #1`, `Exp #2A`, `Exp #2B`,
   and all `120` `Exp #3` cross-architecture episodes on `D_eval_dev`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

APPROVED_MANIFEST_SHA256 = (
    "25ee314f3bf2a05eb9b4ca59baa9008211fb9047e2f406a98a434d4acb7a0681"
)
ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256 = (
    "4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "matplotlib>=3.9.0",
        "ruff>=0.14.9",
    )
    .pip_install(
        "tensorboard>=2.13.0",
        "transformers>=4.32.0",
        "scikit-learn>=1.5.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyyaml>=6.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/repo/model_zoo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "dashboard"),
        remote_path="/repo/dashboard",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-phase1-dev-experiments", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=False)


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=1200,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def fit_and_commit_dev_bundle() -> dict[str, Any]:
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        fit_all_zoo1_methods_on_dev,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
    )

    zoo1_targets = [
        "model_zoo/dataset_generation/zoo1_phase1.py",
        "model_zoo/dataset_generation/zoo1_compilers.py",
        "model_zoo/dataset_generation/zoo1_evaluator.py",
        "milestones/scripts/modal_zoo1_sentinel_and_manifest.py",
        "milestones/scripts/modal_zoo1_train_cal_gen.py",
        "milestones/scripts/modal_zoo1_dev_and_sealed_gen.py",
        "milestones/scripts/modal_zoo1_dev_experiments.py",
    ]
    all_targets = [
        "model_zoo/dataset_generation/zoo_factory.py",
        "dashboard/modal_app.py",
        "milestones/scripts/ci_verify.py",
        "milestones/scripts/modal_zoo0_sprint0.py",
        "milestones/scripts/modal_m4_benchmarks_and_figures.py",
        *zoo1_targets,
    ]
    for cmd in (
        ["ruff", "check", *zoo1_targets],
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,W,UP,B,FURB,PLW",
            *all_targets,
        ],
    ):
        proc = subprocess.run(
            cmd, cwd="/repo", capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "stage": "ruff_check",
                "error": proc.stdout + "\n" + proc.stderr,
            }

    manifest = build_and_verify_zoo1_manifest()
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    assert hashlib.sha256(m_bytes).hexdigest() == APPROVED_MANIFEST_SHA256

    dev_root = Path("/vol/zoo1_dev")
    bundle_path = dev_root / "frozen_zoo1_methods_v1.pt"
    if bundle_path.exists():
        existing_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        existing_bundle = torch.load(
            bundle_path, map_location="cpu", weights_only=False
        )
        return {
            "ok": True,
            "reused_cached_bundle": True,
            "gpu_device_name": torch.cuda.get_device_name(0),
            "frozen_bundle_sha256": existing_sha,
            "setup_ledger": existing_bundle["setup_ledger"],
            "stage1_fit_elapsed_sec": round(time.perf_counter() - t0, 3),
            "num_exp3_dev_episodes": len(
                manifest["exp3_episodes"]["dev_val"]
            ),
        }

    banks_npz = np.load(dev_root / "banks_dev_v1.npz")
    banks = {k: banks_npz[k] for k in banks_npz.files}
    assert "P_audit_sealed" not in banks

    device = "cuda"
    assert torch.cuda.is_available(), "Expected L4 CUDA GPU"

    frozen_bundle = fit_all_zoo1_methods_on_dev(
        manifest=manifest,
        dev_root=dev_root,
        banks=banks,
        device=device,
        seed=202612,
    )

    torch.save(frozen_bundle, bundle_path)
    frozen_bundle_sha256 = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    dev_vol.commit()

    return {
        "ok": True,
        "reused_cached_bundle": False,
        "gpu_device_name": torch.cuda.get_device_name(0),
        "frozen_bundle_sha256": frozen_bundle_sha256,
        "setup_ledger": frozen_bundle["setup_ledger"],
        "stage1_fit_elapsed_sec": round(time.perf_counter() - t0, 3),
        "num_exp3_dev_episodes": len(manifest["exp3_episodes"]["dev_val"]),
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def eval_dev_exp12_worker(expected_bundle_sha: str) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
    )

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    bundle_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert (
        hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        == expected_bundle_sha
    )
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    banks_npz = np.load(dev_root / "banks_dev_v1.npz")
    banks = {k: banks_npz[k] for k in banks_npz.files}
    manifest = build_and_verify_zoo1_manifest()

    return evaluate_frozen_bundle_on_split(
        bundle=bundle,
        manifest=manifest,
        split_name="dev_val",
        ckpt_root=dev_root,
        banks=banks,
        eval_seqs=banks["D_eval_dev"],
        device="cuda",
        seed=202612,
        mode="exp1_and_exp2",
    )


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=900,
    max_containers=6,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def eval_dev_exp3_shard_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
    )

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    bundle_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert (
        hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        == payload["expected_bundle_sha"]
    )
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    banks_npz = np.load(dev_root / "banks_dev_v1.npz")
    banks = {k: banks_npz[k] for k in banks_npz.files}
    manifest = build_and_verify_zoo1_manifest()

    return evaluate_frozen_bundle_on_split(
        bundle=bundle,
        manifest=manifest,
        split_name="dev_val",
        ckpt_root=dev_root,
        banks=banks,
        eval_seqs=banks["D_eval_dev"],
        device="cuda",
        seed=202612,
        mode="exp3_shard",
        exp3_episode_indices=payload["episode_indices"],
    )


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=1200,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def orchestrate_stage2_dev_eval(stage1_meta: dict[str, Any]) -> dict[str, Any]:
    """Run parallel Stage 2 evaluation inside Modal (where `numpy` is installed)
    and return pure JSON-serializable results to the local entrypoint.
    """
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_evaluator import (
        finalize_exp3_from_shards,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
    )

    b_sha = stage1_meta["frozen_bundle_sha256"]
    n_ep3 = int(stage1_meta["num_exp3_dev_episodes"])

    exp12_call = eval_dev_exp12_worker.spawn(b_sha)
    all_idx = list(range(n_ep3))
    shards = [
        {
            "expected_bundle_sha": b_sha,
            "episode_indices": all_idx[sh_i::6],
        }
        for sh_i in range(6)
    ]
    exp3_shards = list(eval_dev_exp3_shard_worker.map(shards))
    exp12_res = exp12_call.get()

    manifest = build_and_verify_zoo1_manifest()
    exp3_summary = finalize_exp3_from_shards(
        exp3_shards,
        manifest=manifest,
        m13_eval_preds=exp12_res["m13_eval_preds"],
        split_name="dev_val",
        seed=202612,
    )
    sum_exp3_sec = round(
        sum(float(s["shard_elapsed_sec"]) for s in exp3_shards), 3
    )
    fit_sec = float(
        stage1_meta["setup_ledger"].get(
            "total_setup_wall_sec", stage1_meta["stage1_fit_elapsed_sec"]
        )
    )
    total_gpu_sec = round(
        fit_sec + float(exp12_res["eval_exp12_elapsed_sec"]) + sum_exp3_sec,
        3,
    )

    report = {
        "ok": True,
        "ruff_passed": True,
        "reused_cached_bundle": stage1_meta["reused_cached_bundle"],
        "gpu_device_name": stage1_meta["gpu_device_name"],
        "zero_sealed_access": {
            "sealed_volume_mounted": False,
            "p_audit_sealed_accessed": False,
            "astra_private_escrow_commitment_sha256": (
                ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
            ),
        },
        "approved_manifest_sha256": APPROVED_MANIFEST_SHA256,
        "frozen_bundle_path": "/vol/zoo1_dev/frozen_zoo1_methods_v1.pt",
        "frozen_bundle_sha256": b_sha,
        "setup_ledger": stage1_meta["setup_ledger"],
        "timing_and_cost": {
            "stage1_setup_wall_sec": fit_sec,
            "stage1_this_call_sec": stage1_meta["stage1_fit_elapsed_sec"],
            "stage2_exp12_eval_sec": exp12_res["eval_exp12_elapsed_sec"],
            "stage2_exp3_sum_6_shards_sec": sum_exp3_sec,
            "sum_l4_worker_sec": total_gpu_sec,
            "estimated_l4_run_usd": round((total_gpu_sec / 3600.0) * 1.00, 4),
        },
        "dev_val_evaluation": {
            "split": "dev_val",
            "eval_bank_rows": exp12_res["eval_bank_rows"],
            "exp1_surgical_editing": exp12_res["exp1_surgical_editing"],
            "exp2a_unsupervised_discovery": exp12_res[
                "exp2a_unsupervised_discovery"
            ],
            "exp2b_model_arithmetic": exp12_res["exp2b_model_arithmetic"],
            "exp3_cross_arch_translation": exp3_summary,
        },
    }
    dev_vol.reload()
    (Path("/vol/zoo1_dev") / "zoo1_dev_results_v1.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    dev_vol.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    s1 = fit_and_commit_dev_bundle.remote()
    if not s1.get("ok"):
        print(f"STAGE 1 FIT / LINT FAILED at {s1.get('stage')}:")
        print(s1.get("error"))
        raise SystemExit(1)

    print(
        f"[STAGE 1 READY] reused={s1['reused_cached_bundle']} "
        f"frozen_bundle_sha256={s1['frozen_bundle_sha256']} "
        f"({s1['stage1_fit_elapsed_sec']}s)! Running remote Stage 2 eval..."
    )
    report = orchestrate_stage2_dev_eval.remote(s1)
    out_path = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_dev_results.json"
    )
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
