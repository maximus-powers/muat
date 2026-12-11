"""Off-Pi Modal CPU Preflight & <1s Falsifier Driver for Lane C Full-Checkpoint Quant Transfer.

Executes strictly `--mode cpu-preflight` (`cpu=4.0`, `timeout=420`, `$0.40/hr`,
`$0.050000` worst-case reservation `< $0.10`, ZERO GPU dispatches, ZERO Modal Volume
mounts, ZERO `D_eval_dev` dataset queries on Real-HF, ZERO `sealed_test` looks).

Any future GPU mode is fail-closed behind `--confirm-neon-lane-c-spec-approved`
(default `False`) pending independent fresh-context `gemini-4-neon` spec & receipt audit.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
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

LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC = 420
LANE_C_CPU_RATE_USD_PER_HR = 0.40
LANE_C_STUDY_ID = "lane_c_full_quant_transfer"
LANE_C_STUDY_SUBCAP_USD = 2.50

SCOPED_LANE_C_RUFF_TARGETS = [
    "model_zoo/muat_lib/full_ckpt_quant_transfer.py",
    "model_zoo/muat_lib/tests/test_full_ckpt_quant_transfer.py",
    "milestones/scripts/modal_lane_c_full_ckpt_quant_transfer.py",
]

# Reuse identical base pip_install layers as Real-HF Stage-2 driver for 0s cached image hit!
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=3.1.0",
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.4",
        "peft>=0.13.0",
        "pillow>=10.4.0",
        "pytest>=8.2.0",
        "ruff>=0.14.9",
        "safetensors>=0.4.5",
        "scipy>=1.13.0",
        "timm>=1.0.11",
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "transformers>=4.46.0",
    )
    .pip_install(
        "matplotlib>=3.8.0",
        "questionary>=2.0.0",
        "scikit-learn>=1.3.0",
        "tensorboard>=2.13.0",
    )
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
)

# Strictly ZERO Modal Volume mounts!
app = modal.App("muat-lane-c-full-quant-transfer", image=image)


def verify_lane_c_driver_ast_and_zero_volumes(
    script_path: Path = _THIS_FILE,
) -> dict[str, int]:
    """Fail-closed AST check binding decorated timeout=420, 0 volume mounts, and 0 GPU decorators."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    expected = {
        "run_lane_c_cpu_preflight_remote": (
            "LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC",
            LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
        )
    }
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and "Volume.from_name" in ast.unparse(node.func):
            raise RuntimeError("Forbidden Volume.from_name in Lane C driver!")
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        raise RuntimeError(f"Forbidden volumes mount on {node.name}!")
                    if kw.arg == "gpu":
                        raise RuntimeError(
                            f"Forbidden GPU decorator on {node.name} during pre-Neon wave!"
                        )
                    if node.name in expected and kw.arg == "timeout":
                        exp_name, exp_val = expected[node.name]
                        if not isinstance(kw.value, ast.Name) or kw.value.id != exp_name:
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_name}"
                            )
                        found[node.name] = exp_val
    if set(found.keys()) != set(expected.keys()):
        raise RuntimeError(f"Missing AST timeout binding: {found}")
    return found


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_c_cpu_preflight_remote() -> dict[str, Any]:
    """Run Ruff, Markdown hygiene, pytest, <1s Wave-8 falsifiers, Cohort C1 grid, & Cohort C2 strict=True audits."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    from model_zoo.muat_lib.full_ckpt_quant_transfer import (
        ControlledFullCkptTransformer,
        ZeroFp32SubjectForwardGuard,
        audit_cohort_c2_strict_loads_zero_eval_queries,
        build_cohort_c1_independent_lineages,
        build_cohort_c1_probe_banks,
        evaluate_full_ckpt_multi_precision_retrieval,
        evaluate_multilayer_full_ckpt_7arm_stability,
        run_crossed_3x4_full_ckpt_efficiency_grid,
        run_subsecond_multilayer_quantization_falsifiers,
        tag_fp32_reference_subject,
        verify_cohort_c2_manifest_and_sidecar,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.real_hf_pilot import all_candidate_code_match_credit

    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prereg_path = m6_dir / "FULL_CKPT_QUANT_TRANSFER_PREREG.md"
    manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1.json"
    sidecar_path = m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    census_path = m6_dir / "real_hf_zoo_100k_10m_census.json"

    # 1. Scoped Ruff check across all new Lane-C Python modules
    ruff_proc = subprocess.run(
        ["ruff", "check", *SCOPED_LANE_C_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Lane-C Ruff check failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    # 2. Markdown repository hygiene check (0 file:/// links)
    md_hygiene = verify_markdown_repo_hygiene(
        [prereg_path, *sorted((work_root / "milestones").rglob("*.md"))],
        handoff_path=work_root / "milestones" / "HANDOFF.md",
    )

    # 3. Pytest suite on `test_full_ckpt_quant_transfer.py`
    py_proc = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "model_zoo/muat_lib/tests/test_full_ckpt_quant_transfer.py",
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(
            f"Lane-C pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}"
        )

    # 4. <1s Multi-Layer Quantization Propagation Falsifier & Wave-8 Candidate Law
    subsecond_falsifier_summary = run_subsecond_multilayer_quantization_falsifiers()

    # 5. Synthetic Full-Checkpoint Multi-Layer Transformer Cohort C1 Verification
    c1_banks = build_cohort_c1_probe_banks()
    c1_cohort = build_cohort_c1_independent_lineages(
        n_train_cal=8, n_dev_val=6, train_steps=85
    )
    c1_grid = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="cohort_c1_controlled_multilayer_transformer_29366p",
        train_subjects=c1_cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=c1_cohort["dev_val_subjects"],
        banks=c1_banks,
        primary_meta_hidden=64,
        meta_epochs=90,
    )
    c1_retrieval = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=c1_cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=c1_cohort["dev_val_subjects"],
        banks=c1_banks,
    )
    c1_7arm_stability = evaluate_multilayer_full_ckpt_7arm_stability(
        source_subject=c1_cohort["dev_val_subjects"][0],
        target_subject=c1_cohort["dev_val_subjects"][1],
        banks=c1_banks,
    )

    # Explicit runtime negative-trap check: verify FP32 forward raises RuntimeError
    trap_mod = tag_fp32_reference_subject(ControlledFullCkptTransformer())
    trap_blocked = False
    with ZeroFp32SubjectForwardGuard(
        [trap_mod], forbid_fp32_subject_forwards=True
    ):
        try:
            _ = trap_mod(torch.randint(0, 48, (2, 16)))
        except RuntimeError as exc:
            trap_blocked = "Zero-FP32-subject-forward violation" in str(exc)
    if not trap_blocked:
        raise RuntimeError("ZeroFp32SubjectForwardGuard failed to raise RuntimeError!")

    # Explicit 2-way code collision 1/k == 0.5 check
    tie_credit_2way, tie_mult_2way = all_candidate_code_match_credit(
        [b"c0", b"c_dup", b"c_dup", b"c3"], b"c_dup", 2
    )
    if tie_credit_2way != 0.5 or tie_mult_2way != 2:
        raise RuntimeError(
            f"2-way code collision check failed: {(tie_credit_2way, tie_mult_2way)}"
        )

    # 6. Cohort C2 Real-HF Manifest + Live CPU `strict=True` & `<= 10M` Audit (0 D_eval_dev / 0 sealed_test queries!)
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    c2_sidecar_check = verify_cohort_c2_manifest_and_sidecar(
        manifest_doc, sidecar_path=sidecar_path, census_path=census_path
    )
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    c2_live_strict_audit = audit_cohort_c2_strict_loads_zero_eval_queries(
        manifest_doc, token=token
    )

    elapsed_sec = round(time.perf_counter() - t0, 4)
    return {
        "candidate_wave8_theory_and_obstruction_summary": {
            "candidate_obstruction_id": "OBS-CAND-WAVE8-RELU-KINK",
            "candidate_obstruction_tag": "[HARD-IMPOSSIBILITY]",
            "candidate_theorem_id": "Wave-8 #76 (MultiLayerRequantizationDeadzoneVsJacobianCrossTermBoundStmt)",
            "exact_2layer_bilinear_cross_term_law": (
                "(f_{Q(W)+Delta}(x) - f_{Q(W)}(x)) - (f_{W+Delta}(x) - f_W(x)) = "
                "((Q(W_2) - W_2) Delta_1 + Delta_2 (Q(W_1) - W_1)) x"
            ),
            "relu_zero_margin_kink_counterexample": (
                "w_1 = -eps, Q_1(w_1) = 0, Delta_1 = +eps/2, w_2 = 1, Delta_2 = 0, x = 1 "
                "=> |mismatch| / (|Q_1(w_1) - w_1| * |Delta_1|) = 1 / eps -> +infinity as eps -> 0+"
            ),
            "smooth_c11_lip_jacobian_scaling_verified": True,
        },
        "code_collision_2way_tie_credit_verified": {
            "credit_returned": tie_credit_2way,
            "multiplicity_returned": tie_mult_2way,
        },
        "cohort_c1_synthetic_full_ckpt_transformer_verification": {
            "crossed_3x4_and_0p5x_grid": c1_grid,
            "fp32_forward_runtime_trap_raised_runtime_error": trap_blocked,
            "multilayer_7arm_post_edit_stability": c1_7arm_stability,
            "multi_precision_retrieval": c1_retrieval,
            "unique_params_by_data_ptr": c1_cohort["unique_params_per_subject"],
        },
        "cohort_c2_real_hf_live_strict_and_ceiling_audit": c2_live_strict_audit,
        "cohort_c2_sidecar_and_escrow_contract": c2_sidecar_check,
        "elapsed_sec": elapsed_sec,
        "gpu_dispatches_executed": 0,
        "markdown_repo_hygiene": md_hygiene,
        "manifest_v1_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "prereg_markdown_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "pytest_stdout": py_proc.stdout.strip(),
        "ruff_stdout": ruff_proc.stdout.strip(),
        "sealed_test_looks_executed": 0,
        "subsecond_multilayer_quantization_falsifiers": subsecond_falsifier_summary,
    }


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    confirm_neon_lane_c_spec_approved: bool = False,
) -> None:
    """Execute Lane-C off-Pi Modal CPU preflight (or block GPU execution pre-Neon review)."""
    import sys

    if mode != "cpu-preflight":
        if not confirm_neon_lane_c_spec_approved:
            raise RuntimeError(
                "Refusing non-CPU mode without --confirm-neon-lane-c-spec-approved "
                "(requires independent fresh-context gemini-4-neon spec & CPU receipt audit)!"
            )
        raise RuntimeError(
            "GPU execution is not enabled in this pre-Neon preflight wave (0 GPU runs allowed)."
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    ast_timeouts = verify_lane_c_driver_ast_and_zero_volumes()
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    prereg_local = m6_dir / "FULL_CKPT_QUANT_TRANSFER_PREREG.md"
    manifest_local = m6_dir / "full_ckpt_quant_transfer_manifest_v1.json"
    receipt_local = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1.json"

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")

    spec_cpu = BatchReservationSpec(
        study_id=LANE_C_STUDY_ID,
        stage="lane_c_full_ckpt_quant_cpu_preflight_v1",
        decorated_timeout_sec=LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
        n_workers=1,
        rate_usd_per_hr=LANE_C_CPU_RATE_USD_PER_HR,
    )
    if spec_cpu.upper_bound_usd >= 0.10:
        raise RuntimeError(
            f"CPU preflight worst-case ${spec_cpu.upper_bound_usd:.6f} exceeds $0.10 cap!"
        )

    eid = guard.reserve_batch(
        spec_cpu,
        study_subcap_usd=LANE_C_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=ast_timeouts["run_lane_c_cpu_preflight_remote"],
        app_id=active_aid,
    )
    try:
        res = run_lane_c_cpu_preflight_remote.remote()
        fin_aid = str(getattr(app, "app_id", "") or active_aid)
        fin_entry = guard.finalize_batch(
            eid,
            succeeded=True,
            worker_elapsed_secs=[float(res["elapsed_sec"])],
            app_id=fin_aid,
        )
    except Exception as exc:
        guard.finalize_batch(
            eid,
            succeeded=False,
            app_id=str(getattr(app, "app_id", "") or active_aid),
            error_summary=str(exc),
        )
        raise

    local_prereg_sha = hashlib.sha256(prereg_local.read_bytes()).hexdigest()
    local_manifest_sha = hashlib.sha256(manifest_local.read_bytes()).hexdigest()
    if (
        res["prereg_markdown_sha256"] != local_prereg_sha
        or res["manifest_v1_sha256"] != local_manifest_sha
    ):
        raise RuntimeError("Local vs remote prereg/manifest SHA-256 mismatch!")

    reg_snapshot = guard.load_registry()
    all_lane_c_entries = [
        dict(e)
        for e in reg_snapshot.get("entries", [])
        if e.get("study_id") == LANE_C_STUDY_ID
    ]
    cum_lane_c_usd = guard.compute_effective_spend(
        reg_snapshot, study_id=LANE_C_STUDY_ID
    )

    res["billing_ledger_handoff_for_carbon"] = {
        "all_lane_c_dispatches_incl_failed_attempts": all_lane_c_entries,
        "app_id": fin_aid,
        "container_overhead_sec": spec_cpu.container_overhead_sec,
        "cumulative_lane_c_local_effective_usd": cum_lane_c_usd,
        "decorated_timeout_sec": LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
        "elapsed_sec": float(res["elapsed_sec"]),
        "future_gpu_gate_cli_flag": "--confirm-neon-lane-c-spec-approved",
        "future_gpu_gate_default": False,
        "gpu_dispatches_executed": 0,
        "local_isolated_billing_registry_path": str(reg_path),
        "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
        "n_workers": 1,
        "rate_usd_per_hr": LANE_C_CPU_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": float(spec_cpu.upper_bound_usd),
        "study_id": LANE_C_STUDY_ID,
        "study_subcap_usd": LANE_C_STUDY_SUBCAP_USD,
    }
    res["modal_app_id"] = fin_aid
    res["schema_version"] = "muat_lane_c_full_ckpt_cpu_falsifier_receipt_v1"

    receipt_txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    receipt_local.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

    print(
        json.dumps(
            {
                "billing_ledger_handoff_for_carbon": res[
                    "billing_ledger_handoff_for_carbon"
                ],
                "manifest_v1_sha256": local_manifest_sha,
                "modal_app_id": fin_aid,
                "prereg_markdown_sha256": local_prereg_sha,
                "receipt_v1_sha256": receipt_sha,
            },
            indent=2,
            sort_keys=True,
        )
    )
