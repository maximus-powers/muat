"""Fast Lightweight Dev-Only Exploratory Ablation Lane (Zero Sealed/Vault Mounts).

Imports `model_zoo.muat_lib` (`m1`..`m8`, `prior_art_comparability`, & `harness`) to
run controlled dev-only prior-art comparability sweeps (`Prior-Inc-1..4` on read-only
`S1-R v1.2` `muat-zoo1-s-c1e-dev`), `<1s` Wave-5 finite falsifiers, scoped Ruff
verification, and full pytest regression on Modal without monolithic scripts.
"""
from __future__ import annotations

import ast
import hashlib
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

# Strictly ZERO sealed or evaluator-vault mounts; dev volume is read-only ONLY on S1-R L4.
app = modal.App("muat-modular-ablation-lane-dev", image=image)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=False)

SCOPED_RUFF_TARGETS = [
    "model_zoo/muat_lib",
    "milestones/scripts/modal_verify_lean_wave.py",
    "milestones/scripts/modal_muat_ablation_lane.py",
    "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py",
    "milestones/scripts/modal_export_s1r_sentinel_saved_qc.py",
    "milestones/scripts/modal_real_hf_zoo_census.py",
    "milestones/scripts/modal_real_hf_zoo_v1_1_sidecar.py",
    "milestones/scripts/modal_real_hf_pilot_v1_2_driver.py",
]

ABLATION_CPU_TIMEOUT_SEC = 420
ABLATION_CPU_RATE_USD_PER_HR = 0.40
ABLATION_S1R_L4_TIMEOUT_SEC = 600
ABLATION_SIDECAR_L4_TIMEOUT_SEC = 300
ABLATION_S1R_L4_RATE_USD_PER_HR = 1.15
ABLATION_STUDY_SUBCAP_USD = 3.75
PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256 = (
    "60ffd92dd1594ddc7463953004e9b35f6552a0d487401150ce02b2dab656a4cf"
)


def verify_ablation_lane_ast_and_volume_hygiene(
    script_path: Path = _THIS_FILE,
) -> dict[str, int]:
    """Verify AST decorator timeouts, 0 sealed/vault refs, and read-only volume mounts."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    expected_fn_timeouts = {
        "run_ablation_and_regression_remote": (
            "ABLATION_CPU_TIMEOUT_SEC",
            ABLATION_CPU_TIMEOUT_SEC,
        ),
        "run_prior_inc_1_to_4_s1r_l4_remote": (
            "ABLATION_S1R_L4_TIMEOUT_SEC",
            ABLATION_S1R_L4_TIMEOUT_SEC,
        ),
        "run_export_prior_inc_sidecar_v1_1_l4_remote": (
            "ABLATION_SIDECAR_L4_TIMEOUT_SEC",
            ABLATION_SIDECAR_L4_TIMEOUT_SEC,
        ),
    }
    found: dict[str, int] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_txt = ast.unparse(node.func)
            if "Volume.from_name" in func_txt:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        low = arg.value.lower()
                        if "sealed" in low or "vault" in low:
                            raise RuntimeError(
                                f"Forbidden sealed/vault volume '{arg.value}'!"
                            )
        if isinstance(node, ast.FunctionDef) and node.name in expected_fn_timeouts:
            exp_const_name, exp_val = expected_fn_timeouts[node.name]
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                for kw in dec.keywords:
                    if kw.arg == "timeout":
                        if (
                            not isinstance(kw.value, ast.Name)
                            or kw.value.id != exp_const_name
                        ):
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_const_name}"
                            )
                        found[node.name] = exp_val
                    elif kw.arg == "volumes":
                        if not isinstance(kw.value, ast.Dict):
                            raise RuntimeError("volumes kwarg must be dict literal")
                        for v_node in kw.value.values:
                            if not (
                                isinstance(v_node, ast.Call)
                                and isinstance(v_node.func, ast.Attribute)
                                and v_node.func.attr == "read_only"
                            ):
                                raise RuntimeError(
                                    f"Volume mount in {node.name} must call .read_only()!"
                                )
    if set(found.keys()) != set(expected_fn_timeouts.keys()):
        raise RuntimeError(f"Missing AST-verified function timeouts: {found}")
    return found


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
        z = torch.randn((128, 16), generator=gen, dtype=torch.float64)
        x1 = z
        x2 = 0.95 * z + 0.05 * torch.randn(
            (128, 16), generator=gen, dtype=torch.float64
        )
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


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=ABLATION_S1R_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol.read_only()},
)
def run_prior_inc_1_to_4_s1r_l4_remote(
    modal_app_id: str = "",
) -> dict[str, Any]:
    """Execute controlled `Prior-Inc-1..4` sweeps on 150 read-only S1-R v1.2 slots."""
    import sys
    import tempfile

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.prior_art_comparability import (
        PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
        render_and_verify_prior_inc_1_to_4_report,
        run_full_prior_inc_1_to_4_s1r_suite,
    )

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

    results_doc = run_full_prior_inc_1_to_4_s1r_suite(
        ckpt_root=Path("/dev_vol/s1r_checkpoints"),
        expected_150slot_sha256=PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
        device="cuda",
        direct_steps=32,
        lora_gauge_steps=24,
        enforce_f0_dev_parity=True,
    )
    results_doc["modal_app_id"] = modal_app_id

    json_text = json.dumps(results_doc, indent=2, sort_keys=True) + "\n"
    json_sha256 = hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    report_md = render_and_verify_prior_inc_1_to_4_report(
        results_doc, json_receipt_sha256=json_sha256
    )

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_md = Path(tmpd) / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"
        tmp_md.write_text(report_md, encoding="utf-8")
        hygiene = verify_markdown_repo_hygiene([tmp_md])

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "hygiene": hygiene,
        "json_sha256": json_sha256,
        "json_text": json_text,
        "report_md": report_md,
        "scoped_ruff": ruff_proc.stdout.strip(),
        "sealed_or_vault_volumes_mounted": 0,
        "verified_150slot_sha256": results_doc["scope_and_isolation"][
            "verified_150slot_public_aggregate_sha256"
        ],
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=ABLATION_SIDECAR_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol.read_only()},
)
def run_export_prior_inc_sidecar_v1_1_l4_remote(
    modal_app_id: str = "",
) -> dict[str, Any]:
    """Export hash-bound `v1.1` sidecar & report while preserving `v1` receipt."""
    import sys
    import tempfile

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.prior_art_comparability import (
        PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256,
        PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
        build_prior_inc_1_to_4_sidecar_v1_1,
        render_and_verify_prior_inc_1_to_4_report,
    )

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

    base_json_path = (
        work_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "prior_inc_1_to_4_comparability_results.json"
    )
    base_bytes = base_json_path.read_bytes()
    base_sha256 = hashlib.sha256(base_bytes).hexdigest()
    if base_sha256 != PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256:
        raise RuntimeError(
            f"Immutable v1 receipt SHA-256 mismatch on remote image: "
            f"{base_sha256} != {PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256}"
        )
    base_doc = json.loads(base_bytes.decode("utf-8"))

    sidecar_doc = build_prior_inc_1_to_4_sidecar_v1_1(
        base_results_doc=base_doc,
        base_receipt_sha256=base_sha256,
        ckpt_root=Path("/dev_vol/s1r_checkpoints"),
        expected_150slot_sha256=PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
        device="cuda",
        direct_steps=32,
        lora_gauge_steps=24,
        enforce_f0_dev_parity=True,
        modal_app_id=modal_app_id,
    )

    sidecar_text = json.dumps(sidecar_doc, indent=2, sort_keys=True) + "\n"
    sidecar_sha256 = hashlib.sha256(sidecar_text.encode("utf-8")).hexdigest()
    report_md = render_and_verify_prior_inc_1_to_4_report(
        base_doc,
        json_receipt_sha256=base_sha256,
        sidecar_doc=sidecar_doc,
        sidecar_sha256=sidecar_sha256,
    )
    report_sha256 = hashlib.sha256(report_md.encode("utf-8")).hexdigest()

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_md = Path(tmpd) / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"
        tmp_md.write_text(report_md, encoding="utf-8")
        hygiene = verify_markdown_repo_hygiene([tmp_md])

    return {
        "base_receipt_sha256": base_sha256,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "hygiene": hygiene,
        "report_md": report_md,
        "report_sha256": report_sha256,
        "scoped_ruff": ruff_proc.stdout.strip(),
        "sealed_or_vault_volumes_mounted": 0,
        "sidecar_sha256": sidecar_sha256,
        "sidecar_text": sidecar_text,
        "verified_150slot_sha256": sidecar_doc["scope_and_isolation"][
            "verified_150slot_public_aggregate_sha256"
        ],
    }


@app.local_entrypoint()
def main(suite: str = "smoke-all", full_pytest: bool = True) -> None:
    """Run dev-only modular M1-M8 prior-art sweeps or full CPU regression on Modal."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ast_timeouts = verify_ablation_lane_ast_and_volume_hygiene(_THIS_FILE)
    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
    _ = guard.sync_all_sources(REPO_ROOT)
    active_aid = str(getattr(app, "app_id", "") or "")

    if suite == "export-prior-inc-sidecar-v1-1":
        m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
        base_json_path = m6_dir / "prior_inc_1_to_4_comparability_results.json"
        sidecar_path = m6_dir / "prior_inc_1_to_4_comparability_sidecar_v1_1.json"
        md_path = m6_dir / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"

        pre_sha = hashlib.sha256(base_json_path.read_bytes()).hexdigest()
        if pre_sha != PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256:
            raise RuntimeError(
                f"Pre-run immutable v1 receipt SHA {pre_sha} != "
                f"{PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256}"
            )

        eid = guard.reserve_batch(
            BatchReservationSpec(
                study_id="ablation_lane",
                stage="ablation_export_prior_inc_sidecar_v1_1_l4",
                decorated_timeout_sec=ABLATION_SIDECAR_L4_TIMEOUT_SEC,
                n_workers=1,
                rate_usd_per_hr=ABLATION_S1R_L4_RATE_USD_PER_HR,
            ),
            study_subcap_usd=ABLATION_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts[
                "run_export_prior_inc_sidecar_v1_1_l4_remote"
            ],
            app_id=active_aid,
        )
        try:
            out = run_export_prior_inc_sidecar_v1_1_l4_remote.remote(
                modal_app_id=active_aid
            )
            guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(out["elapsed_sec"])],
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

        sidecar_path.write_text(str(out["sidecar_text"]), encoding="utf-8")
        md_path.write_text(str(out["report_md"]), encoding="utf-8")

        post_sha = hashlib.sha256(base_json_path.read_bytes()).hexdigest()
        if post_sha != PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256:
            raise RuntimeError(
                f"Post-run immutable v1 receipt SHA {post_sha} != "
                f"{PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256}"
            )
        act_sidecar_sha = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
        if act_sidecar_sha != out["sidecar_sha256"]:
            raise RuntimeError(
                f"Written sidecar SHA {act_sidecar_sha} != {out['sidecar_sha256']}"
            )
        act_report_sha = hashlib.sha256(md_path.read_bytes()).hexdigest()
        if act_report_sha != out["report_sha256"]:
            raise RuntimeError(
                f"Written report SHA {act_report_sha} != {out['report_sha256']}"
            )

        md_files = sorted((REPO_ROOT / "milestones").rglob("*.md"))
        hygiene_all = verify_markdown_repo_hygiene(
            md_files, handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md"
        )
        billing_after = guard.sync_all_sources(REPO_ROOT)
        print(
            json.dumps(
                {
                    "base_receipt_path": str(base_json_path.relative_to(REPO_ROOT)),
                    "base_receipt_sha256_preserved": post_sha,
                    "elapsed_sec": out["elapsed_sec"],
                    "hygiene": hygiene_all,
                    "modal_app_id": str(getattr(app, "app_id", "") or active_aid),
                    "report_markdown_path": str(md_path.relative_to(REPO_ROOT)),
                    "report_sha256": act_report_sha,
                    "sealed_or_vault_volumes_mounted": 0,
                    "shared_billing_summary": billing_after,
                    "sidecar_json_path": str(sidecar_path.relative_to(REPO_ROOT)),
                    "sidecar_sha256": act_sidecar_sha,
                    "suite": suite,
                    "verified_150slot_sha256": out["verified_150slot_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if suite == "prior-inc-1-to-4-s1r":
        eid = guard.reserve_batch(
            BatchReservationSpec(
                study_id="ablation_lane",
                stage="ablation_prior_inc_1_to_4_s1r_l4",
                decorated_timeout_sec=ABLATION_S1R_L4_TIMEOUT_SEC,
                n_workers=1,
                rate_usd_per_hr=ABLATION_S1R_L4_RATE_USD_PER_HR,
            ),
            study_subcap_usd=ABLATION_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts[
                "run_prior_inc_1_to_4_s1r_l4_remote"
            ],
            app_id=active_aid,
        )
        try:
            out = run_prior_inc_1_to_4_s1r_l4_remote.remote(modal_app_id=active_aid)
            guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(out["elapsed_sec"])],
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

        m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
        json_path = m6_dir / "prior_inc_1_to_4_comparability_results.json"
        md_path = m6_dir / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"
        json_path.write_text(str(out["json_text"]), encoding="utf-8")
        md_path.write_text(str(out["report_md"]), encoding="utf-8")

        act_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()
        if act_sha != out["json_sha256"]:
            raise RuntimeError(f"Written JSON SHA {act_sha} != {out['json_sha256']}")

        md_files = sorted((REPO_ROOT / "milestones").rglob("*.md"))
        hygiene_all = verify_markdown_repo_hygiene(
            md_files, handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md"
        )
        billing_after = guard.sync_all_sources(REPO_ROOT)
        print(
            json.dumps(
                {
                    "elapsed_sec": out["elapsed_sec"],
                    "hygiene": hygiene_all,
                    "json_receipt_path": str(json_path.relative_to(REPO_ROOT)),
                    "json_receipt_sha256": act_sha,
                    "modal_app_id": str(getattr(app, "app_id", "") or active_aid),
                    "report_markdown_path": str(md_path.relative_to(REPO_ROOT)),
                    "sealed_or_vault_volumes_mounted": 0,
                    "shared_billing_summary": billing_after,
                    "suite": suite,
                    "verified_150slot_sha256": out["verified_150slot_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    eid = guard.reserve_batch(
        BatchReservationSpec(
            study_id="ablation_lane",
            stage=f"ablation_{suite}",
            decorated_timeout_sec=ABLATION_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=ABLATION_CPU_RATE_USD_PER_HR,
        ),
        study_subcap_usd=ABLATION_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=ast_timeouts["run_ablation_and_regression_remote"],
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
    res["modal_app_id"] = str(getattr(app, "app_id", "") or active_aid)
    res["shared_billing_summary"] = guard.sync_all_sources(REPO_ROOT)
    print(json.dumps(res, indent=2, sort_keys=True))
