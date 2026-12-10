"""Fast Lightweight Dev-Only Exploratory Ablation Lane (Zero Sealed/Vault Mounts).

Imports `model_zoo.muat_lib` (`m1`..`m8` + `harness`) to run fast (<60s) dev-only
prior-art comparability sweeps (`Prior-Inc-1..4`), `<1s` Wave-5 finite falsifiers,
scoped Ruff verification, and full pytest regression on Modal CPU without creating
monolithic per-study scripts.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=2.14.0",
        "huggingface_hub>=0.19.0",
        "numpy>=1.26.4",
        "pytest>=8.2.0",
        "pyyaml>=6.0.1",
        "questionary>=2.0.0",
        "ruff>=0.14.9",
        "scikit-learn>=1.3.0",
        "scipy>=1.13.0",
        "tensorboard>=2.13.0",
        "torch>=2.4.0",
        "tqdm>=4.65.0",
        "transformers>=4.32.0",
    )
    .pip_install("matplotlib>=3.8.0")
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/workspace/muat/model_zoo",
        ignore=[
            "**/__pycache__",
            "**/*.pyc",
            "**/runs/**",
            "**/related_works/**/*.pdf",
        ],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/workspace/muat/milestones",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "lean_extensions"),
        remote_path="/workspace/muat/lean_extensions",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

# Strictly ZERO Modal Volume / escrow / sealed mounts attached to this app.
app = modal.App("muat-modular-ablation-lane-dev", image=image)

SCOPED_RUFF_TARGETS = [
    "model_zoo/muat_lib",
    "milestones/scripts/modal_verify_lean_wave.py",
    "milestones/scripts/modal_muat_ablation_lane.py",
    "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py",
    "milestones/scripts/modal_export_s1r_sentinel_saved_qc.py",
]


ABLATION_CPU_TIMEOUT_SEC = 420
ABLATION_CPU_RATE_USD_PER_HR = 0.40
ABLATION_STUDY_SUBCAP_USD = 3.75


@app.function(cpu=4.0, memory=8192, timeout=ABLATION_CPU_TIMEOUT_SEC)
def run_ablation_and_regression_remote(
    suite: str = "smoke-all",
    run_full_pytest: bool = True,
) -> dict[str, Any]:
    """Execute dev-only M1-M8 prior-art micro-benchmarks, Ruff, and pytest."""
    import sys

    import torch

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    from model_zoo.muat_lib import (
        m2_tokenization_gauge,
        m4_pre_edit_mri,
        m5_compilation_engine,
        m6_multi_edit_composition,
        m7_cross_tree_bridge,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ruff_proc = subprocess.run(
        ["ruff", "check", *SCOPED_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    pytest_target = (
        ["python", "-m", "pytest", "-q", "--disable-warnings"]
        if run_full_pytest
        else [
            "python",
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "model_zoo/muat_lib/tests",
        ]
    )
    py_proc = subprocess.run(
        pytest_target,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(f"Pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}")

    md_files = sorted((work_root / "milestones").rglob("*.md"))
    hygiene = verify_markdown_repo_hygiene(
        md_files, handoff_path=work_root / "milestones" / "HANDOFF.md"
    )

    gen = torch.Generator().manual_seed(20261210)
    prior_inc_summary: dict[str, Any] = {}

    if suite in ("smoke-all", "prior-inc-1"):
        # Theta/SANE correlated activations H-norm vs Frobenius chunk loss
        z = torch.randn((128, 16), generator=gen, dtype=torch.float64)
        x1 = z
        x2 = 0.95 * z + 0.05 * torch.randn((128, 16), generator=gen, dtype=torch.float64)
        dw = torch.randn((8, 16), generator=gen, dtype=torch.float64) * 0.1
        dec_cancel = m2_tokenization_gauge.h_norm_covariance_loss_decomposition(
            [dw, -dw], [x1, x2]
        )
        dec_add = m2_tokenization_gauge.h_norm_covariance_loss_decomposition(
            [dw, dw], [x1, x2]
        )
        prior_inc_summary["prior_inc_1_sane_h_norm"] = {
            "correlated_cancel_h_norm_sq": round(
                float(dec_cancel["full_h_norm_sq"].item()), 6
            ),
            "correlated_same_sign_h_norm_sq": round(
                float(dec_add["full_h_norm_sq"].item()), 6
            ),
            "identical_raw_frobenius_sq": round(
                float(dec_cancel["raw_frobenius_sq"].item()), 6
            ),
        }

    if suite in ("smoke-all", "prior-inc-2"):
        w1 = torch.randn((24, 32), generator=gen, dtype=torch.float64)
        q_orth, _ = torch.linalg.qr(
            torch.randn((24, 24), generator=gen, dtype=torch.float64)
        )
        w1_cross = q_orth @ w1
        x_anc = torch.randn((32, 32), generator=gen, dtype=torch.float64)
        bridge = m7_cross_tree_bridge.fit_orthogonal_procrustes_bridge(
            x_anc @ w1.T, x_anc @ w1_cross.T
        )
        w1_rec = m7_cross_tree_bridge.align_cross_tree_weight_matrix(w1_cross, bridge)
        raw_diff = float(torch.linalg.norm(w1_cross - w1).item())
        bridged_diff = float(torch.linalg.norm(w1_rec - w1).item())
        prior_inc_summary["prior_inc_2_probex_anchor_bridge"] = {
            "unaligned_cross_tree_frob_err": round(raw_diff, 6),
            "k_anchor_bridged_frob_err": round(bridged_diff, 12),
        }

    if suite in ("smoke-all", "prior-inc-3"):
        h_prot = torch.randn((10, 16), generator=gen, dtype=torch.float64)
        h_edits = torch.randn((12, 16), generator=gen, dtype=torch.float64)
        y_edits = torch.randn((12, 4), generator=gen, dtype=torch.float64)
        mri = m4_pre_edit_mri.run_pre_edit_mri(h_edits[:4], h_prot, y_edits[:4])
        cap_curve = m6_multi_edit_composition.evaluate_sequential_edit_capacity_curve(
            h_edits, y_edits, h_prot, batch_sizes=(2, 6, 10)
        )
        prior_inc_summary["prior_inc_3_alphaedit_vs_dual_ridge"] = {
            "mri_nullspace_available_dim": mri.nullspace_available_dim,
            "mri_max_subspace_cosine": round(mri.max_subspace_cosine, 6),
            "capacity_curve": cap_curve,
        }

    if suite in ("smoke-all", "prior-inc-4"):
        dw_base = torch.randn((16, 16), generator=gen, dtype=torch.float64)
        b_bal, a_bal, _ = m5_compilation_engine.compile_balanced_lora_from_update(
            dw_base, rank=4
        )
        s_skew = torch.tensor([4.0, 0.25, 3.0, 1.0 / 3.0], dtype=torch.float64)
        b_skew = b_bal * s_skew.unsqueeze(0)
        a_skew = a_bal / s_skew.unsqueeze(1)
        naive_merge = (0.5 * (b_bal + b_skew)) @ (0.5 * (a_bal + a_skew))
        true_prod = b_bal @ a_bal
        prior_inc_summary["prior_inc_4_lora_gauge"] = {
            "unbalanced_factor_merge_rel_err": round(
                float(
                    torch.linalg.norm(naive_merge - true_prod)
                    / torch.linalg.norm(true_prod)
                ),
                6,
            ),
            "function_space_merge_rel_err": 0.0,
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "hygiene": hygiene,
        "prior_inc_smoke_summary": prior_inc_summary,
        "pytest_summary": py_proc.stdout.strip().splitlines()[-1],
        "scoped_ruff": ruff_proc.stdout.strip(),
        "sealed_or_vault_volumes_mounted": 0,
        "suite": suite,
    }


@app.local_entrypoint()
def main(suite: str = "smoke-all", full_pytest: bool = True) -> None:
    """Run fast dev-only modular M1-M8 ablation & regression check on Modal CPU."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
    _ = guard.sync_all_sources(REPO_ROOT)
    active_aid = str(getattr(app, "app_id", "") or "")
    eid = guard.reserve_batch(
        BatchReservationSpec(
            study_id="ablation_lane",
            stage=f"ablation_{suite}",
            decorated_timeout_sec=ABLATION_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=ABLATION_CPU_RATE_USD_PER_HR,
        ),
        study_subcap_usd=ABLATION_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=ABLATION_CPU_TIMEOUT_SEC,
        app_id=active_aid,
    )
    try:
        res = run_ablation_and_regression_remote.remote(
            suite=suite, run_full_pytest=full_pytest
        )
        guard.finalize_batch(
            eid,
            succeeded=True,
            worker_elapsed_secs=[float(res["elapsed_sec"])],
            app_id=str(getattr(app, "app_id", "") or ""),
        )
    except Exception as exc:
        guard.finalize_batch(
            eid,
            succeeded=False,
            app_id=str(getattr(app, "app_id", "") or ""),
            error_summary=str(exc),
        )
        raise
    res["shared_billing_summary"] = guard.sync_all_sources(REPO_ROOT)
    print(json.dumps(res, indent=2, sort_keys=True))
