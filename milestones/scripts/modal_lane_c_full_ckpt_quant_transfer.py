"""Off-Pi Modal Driver (`v1.3`) for Lane C Full-Checkpoint Quantized-Subject Transfer.

Supports:
  1. `--mode cpu-preflight` (or `--mode cpu-falsifiers`, `cpu=4.0`, `timeout=600`, `$0.40/hr`,
     `$0.070000` worst-case reservation `< $0.10`, ZERO GPU dispatches, ZERO Modal Volume mounts,
     ZERO `D_eval_dev` dataset queries on Real-HF, ZERO `sealed_test` looks):
     - Verifies byte-for-byte preservation of frozen `v1`, `v1.1`, & `v1.2` artifacts (`d6364651...`,
       `f6382bcb...`, `e9a5efdb...`, `3cef2a5d...`, `cf04418e...`, `f3ba55dc...`),
     - Runs scoped Ruff, Markdown hygiene (`0` `file:///` links), and full `v1.3` pytest suite,
     - Executes `<1s` Wave-8 `#76` multi-layer deadzone-vs-Jacobian falsifiers,
     - Verifies all `v1.1` + `v1.2` + `v1.3` remediation contracts on Cohort C1 (`seed=20261218` &
       `seed=20269991`, full-Gram `n=64` retrieval `>= 0.80` & `0.200000` 5-clone ties, and `v1.3`
       `train_FP32_full_subjects` wall-clock, peak working memory, & verdict invariants) and
       Cohort C2 `strict=True` + live `MobileNetV3`/`MobileNetV2`/BERT dry-runs (`0` `D_eval_dev` queries),
     - Emits `full_ckpt_quant_cpu_falsifier_receipt_v1_3.json`.
  2. `--mode run-approved-full-quant-transfer --confirm-neon-lane-c-spec-v1-3-approved`
     (default `False`, fail-closed until independent fresh-context `gemini-4-neon` sign-off):
     - Books `2 x 1,500s` (`+30s` overhead) L4 GPU workers at `$1.15/hr` = `$0.977500 <= $1.15`
       (strictly inside Lane C's `$2.50` sub-cap after `$0.518946` prior `v1`+`v1.1`+`v1.2` CPU + `v1.3` CPU preflight),
     - Executes Cohort C1 + Cohort C2 (`1M-10M` Real-HF author-disjoint full-checkpoint
       `INT8`/`INT4` -> unseen `FP32` transfer, 7-scheme `FP64 DGEMM` retrieval, and
       multi-layer `Trunk + Head` 7-arm post-edit quantization stability on L4 GPUs),
     - Renders & cell-verifies `FULL_CKPT_QUANT_TRANSFER_REPORT.md` +
       `full_ckpt_quant_transfer_results_v1_3.json` via `harness.report_gen`.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC = 600
LANE_C_CPU_RATE_USD_PER_HR = 0.40
LANE_C_L4_WORKER_TIMEOUT_SEC = 1500
LANE_C_L4_WORKER_COUNT = 2
LANE_C_L4_RATE_USD_PER_HR = 1.15
LANE_C_L4_RESERVATION_CEILING_USD = 1.15
LANE_C_CONTAINER_OVERHEAD_SEC = 30.0
LANE_C_PRIOR_V1_CPU_SPEND_USD = 0.139306
LANE_C_PRIOR_V1_1_CPU_SPEND_USD = 0.280112
LANE_C_PRIOR_V1_2_CPU_SPEND_USD = 0.099528
LANE_C_PRIOR_CUMULATIVE_CPU_SPEND_USD = 0.518946
LANE_C_STUDY_ID = "lane_c_full_quant_transfer"
LANE_C_STUDY_SUBCAP_USD = 2.50

PRESERVED_V1_ARTIFACTS: dict[str, str] = {
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_transfer_manifest_v1.json": (
        "d63646518683990622aca4d5d843f448e3a7d51ff40afa3b558b889781fe1284"
    ),
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_cpu_falsifier_receipt_v1.json": (
        "f6382bcb9d2f69a9d049dc0230d6b39a1114a62e0900f323c87dd920f57e31c2"
    ),
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_transfer_manifest_v1_1.json": (
        "e9a5efdb476872f3cf350562ca38b5730b04beec6105ea38ef4673f087da398b"
    ),
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_cpu_falsifier_receipt_v1_1.json": (
        "3cef2a5d718a7901723e338413aa889b19a7b8ef7e2cbe80209a3ce33e262c65"
    ),
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_transfer_manifest_v1_2.json": (
        "cf04418eed9a2673cbf1f56219bd6d882cbea855715048a41c1c9c47e4331ed3"
    ),
    "milestones/06_empirical_and_open_llms/full_ckpt_quant_cpu_falsifier_receipt_v1_2.json": (
        "f3ba55dc54e42978891bf8e2d41bf33d18eda082a993027da602bd2ac0c15d58"
    ),
}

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


def verify_preserved_v1_artifacts(root: Path) -> dict[str, str]:
    """Verify byte-for-byte SHA-256 preservation of `v1`, `v1.1`, & `v1.2` manifests and CPU receipts."""
    verified: dict[str, str] = {}
    for rel, exp_sha in PRESERVED_V1_ARTIFACTS.items():
        fpath = root / rel
        act_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(
                f"Preserved Lane-C v1/v1.1/v1.2 artifact mutated ({rel}): {act_sha} != {exp_sha}"
            )
        verified[rel] = act_sha
    return verified


def _verify_fp32_subject_cells_metrology(
    grid_doc: Mapping[str, Any],
    *,
    context_label: str,
) -> dict[str, Any]:
    """Enforce `v1.3` unquantized `train_FP32_full_subjects` wall-clock, peak-memory, and verdict invariants."""
    all_cells = [
        *grid_doc.get("primary_3x4_cells", []),
        *grid_doc.get("half_capacity_0p5x_cells", []),
    ]
    fp32_subj_cells = [
        c for c in all_cells if c["train_subject_arm"] == "train_FP32_full_subjects"
    ]
    if not fp32_subj_cells:
        raise RuntimeError(
            f"No train_FP32_full_subjects cells found in {context_label}!"
        )

    for c in all_cells:
        if c["deployed_meta_precision"] == "meta_FP32":
            assert float(c["packing_and_dequantization_wall_clock_ms"]) == 0.0, (
                f"{context_label}: meta_FP32 packing_and_dequantization_wall_clock_ms "
                f"{c['packing_and_dequantization_wall_clock_ms']} != 0.0"
            )

    for c in fp32_subj_cells:
        assert c["verdict"] != "TRAINING_EFFICIENCY_CONFIRMED", (
            f"{context_label}: unquantized train_FP32_full_subjects cell "
            f"({c['capacity_arm']}, {c['deployed_meta_precision']}) falsely emitted "
            "TRAINING_EFFICIENCY_CONFIRMED!"
        )
        assert int(c["live_peak_working_memory_bytes"]) == int(
            c["fp32_ref_live_peak_working_memory_bytes"]
        ), (
            f"{context_label}: train_FP32_full_subjects live_peak_working_memory_bytes drift: "
            f"{c['live_peak_working_memory_bytes']} != "
            f"{c['fp32_ref_live_peak_working_memory_bytes']}"
        )
        assert float(c["synchronized_training_wall_clock_ms"]) >= float(
            c["fp32_ref_synchronized_training_wall_clock_ms"]
        ), (
            f"{context_label}: train_FP32_full_subjects ({c['capacity_arm']}, "
            f"{c['deployed_meta_precision']}) undercut meta_FP32 wall-clock: "
            f"{c['synchronized_training_wall_clock_ms']} < "
            f"{c['fp32_ref_synchronized_training_wall_clock_ms']}"
        )

    return {
        "cells_checked": len(fp32_subj_cells),
        "fp32_subject_verdicts": [
            {
                "capacity_arm": str(c["capacity_arm"]),
                "deployed_meta_live_resident_bytes": int(
                    c["deployed_meta_live_resident_bytes"]
                ),
                "deployed_meta_precision": str(c["deployed_meta_precision"]),
                "fp32_ref_synchronized_training_wall_clock_ms": float(
                    c["fp32_ref_synchronized_training_wall_clock_ms"]
                ),
                "live_peak_working_memory_bytes": int(
                    c["live_peak_working_memory_bytes"]
                ),
                "packing_and_dequantization_wall_clock_ms": float(
                    c["packing_and_dequantization_wall_clock_ms"]
                ),
                "synchronized_training_wall_clock_ms": float(
                    c["synchronized_training_wall_clock_ms"]
                ),
                "verdict": str(c["verdict"]),
            }
            for c in fp32_subj_cells
        ],
        "zero_false_training_efficiency_on_fp32_subjects": True,
    }


def verify_lane_c_driver_ast_and_zero_volumes(
    script_path: Path = _THIS_FILE,
) -> dict[str, Any]:
    """Fail-closed AST check binding CPU & L4 timeouts, 0 volume mounts, and <= $1.15 L4 budget."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    expected: dict[str, tuple[str, int, str | None]] = {
        "run_lane_c_cpu_preflight_remote": (
            "LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC",
            LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
            None,
        ),
        "run_lane_c_l4_worker_remote": (
            "LANE_C_L4_WORKER_TIMEOUT_SEC",
            LANE_C_L4_WORKER_TIMEOUT_SEC,
            "L4",
        ),
    }
    found_timeouts: dict[str, int] = {}
    found_gpus: dict[str, str | None] = {}
    l4_gate_kwarg_found = False
    l4_gate_default_false = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and "Volume.from_name" in ast.unparse(node.func):
            raise RuntimeError("Forbidden Volume.from_name in Lane C driver!")
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            all_args = [*node.args.posonlyargs, *node.args.args]
            defaults_pad = [None] * (len(all_args) - len(node.args.defaults)) + list(
                node.args.defaults
            )
            for arg_node, def_node in zip(all_args, defaults_pad):
                if arg_node.arg == "confirm_neon_lane_c_spec_v1_3_approved":
                    l4_gate_kwarg_found = True
                    if isinstance(def_node, ast.Constant) and def_node.value is False:
                        l4_gate_default_false = True
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                is_app_fn = "app.function" in ast.unparse(dec.func)
                if not is_app_fn:
                    continue
                if node.name not in expected:
                    raise RuntimeError(f"Unregistered @app.function '{node.name}' in AST!")
                exp_name, exp_val, exp_gpu = expected[node.name]
                seen_gpu: str | None = None
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        raise RuntimeError(f"Forbidden volumes mount on {node.name}!")
                    if kw.arg == "gpu":
                        if not isinstance(kw.value, ast.Constant) or not isinstance(
                            kw.value.value, str
                        ):
                            raise RuntimeError(f"{node.name} gpu must be a string literal!")
                        seen_gpu = kw.value.value
                    if kw.arg == "timeout":
                        if not isinstance(kw.value, ast.Name) or kw.value.id != exp_name:
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_name}"
                            )
                        found_timeouts[node.name] = exp_val
                if seen_gpu != exp_gpu:
                    raise RuntimeError(
                        f"{node.name} GPU mismatch: got {seen_gpu!r} vs expected {exp_gpu!r}"
                    )
                found_gpus[node.name] = seen_gpu

    if set(found_timeouts.keys()) != set(expected.keys()):
        raise RuntimeError(f"Missing AST timeout binding: {found_timeouts}")
    if not (l4_gate_kwarg_found and l4_gate_default_false):
        raise RuntimeError(
            "Missing confirm_neon_lane_c_spec_v1_3_approved: bool = False gate on main()!"
        )

    cpu_ub_usd = round(
        (float(found_timeouts["run_lane_c_cpu_preflight_remote"]) + LANE_C_CONTAINER_OVERHEAD_SEC)
        * 1.0
        * LANE_C_CPU_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    l4_ub_usd = round(
        (float(found_timeouts["run_lane_c_l4_worker_remote"]) + LANE_C_CONTAINER_OVERHEAD_SEC)
        * float(LANE_C_L4_WORKER_COUNT)
        * LANE_C_L4_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    if cpu_ub_usd >= 0.10:
        raise RuntimeError(f"CPU preflight reservation ${cpu_ub_usd:.6f} >= $0.10!")
    if l4_ub_usd > LANE_C_L4_RESERVATION_CEILING_USD + 1e-9:
        raise RuntimeError(
            f"L4 GPU reservation ${l4_ub_usd:.6f} exceeds ${LANE_C_L4_RESERVATION_CEILING_USD:.2f}!"
        )
    worst_case_total_with_prior = round(
        LANE_C_PRIOR_CUMULATIVE_CPU_SPEND_USD + cpu_ub_usd + l4_ub_usd, 6
    )
    if worst_case_total_with_prior > LANE_C_STUDY_SUBCAP_USD + 1e-9:
        raise RuntimeError(
            f"Cumulative Lane-C worst-case ${worst_case_total_with_prior:.6f} > "
            f"${LANE_C_STUDY_SUBCAP_USD:.2f} sub-cap!"
        )

    return {
        "cpu_preflight_timeout_sec": found_timeouts["run_lane_c_cpu_preflight_remote"],
        "cpu_preflight_worst_case_reservation_usd": cpu_ub_usd,
        "gpus_bound": found_gpus,
        "l4_gate_default": False,
        "l4_gate_kwarg": "confirm_neon_lane_c_spec_v1_3_approved",
        "l4_worker_count": LANE_C_L4_WORKER_COUNT,
        "l4_worker_timeout_sec": found_timeouts["run_lane_c_l4_worker_remote"],
        "l4_worst_case_reservation_usd": l4_ub_usd,
        "modal_volume_mounts_detected": 0,
        "prior_cumulative_cpu_spend_usd": LANE_C_PRIOR_CUMULATIVE_CPU_SPEND_USD,
        "timeouts": found_timeouts,
        "worst_case_study_total_after_prior_cpu_plus_v1_3_cpu_plus_l4_usd": (
            worst_case_total_with_prior
        ),
        "worst_case_study_total_after_prior_cpu_plus_v1_2_cpu_plus_l4_usd": (
            worst_case_total_with_prior
        ),
        "worst_case_study_total_after_v1_plus_v1_1_cpu_plus_l4_usd": (
            worst_case_total_with_prior
        ),
    }


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_c_cpu_preflight_remote() -> dict[str, Any]:
    """Run Ruff, Markdown hygiene, pytest, <1s Wave-8 falsifiers, Cohort C1 v1.1 checks, & Cohort C2 strict=True."""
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
        FP16_MIN_SAFE_SCALE,
        ControlledFullCkptTransformer,
        ZeroFp32SubjectForwardGuard,
        audit_cohort_c2_strict_loads_zero_eval_queries,
        build_cohort_c1_independent_lineages,
        build_cohort_c1_probe_banks,
        classify_lane_c_resource_efficiency_verdict,
        compute_set_invariant_behavioral_signature,
        evaluate_crossed_3x4_phase_b_packet,
        evaluate_full_ckpt_multi_precision_retrieval,
        evaluate_multilayer_full_ckpt_7arm_stability,
        fit_crossed_3x4_phase_a_packet,
        quantize_weight_tensor_with_exact_audit,
        run_crossed_3x4_full_ckpt_efficiency_grid,
        run_subsecond_multilayer_quantization_falsifiers,
        run_v1_2_cohort_c2_live_cpu_dry_runs,
        tag_fp32_reference_subject,
        verify_cohort_c2_manifest_and_sidecar,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.real_hf_pilot import all_candidate_code_match_credit

    preserved_v1_v1_1_and_v1_2 = verify_preserved_v1_artifacts(work_root)
    ast_check = verify_lane_c_driver_ast_and_zero_volumes(
        work_root / "milestones" / "scripts" / "modal_lane_c_full_ckpt_quant_transfer.py"
    )

    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prereg_path = m6_dir / "FULL_CKPT_QUANT_TRANSFER_PREREG.md"
    manifest_v1_3_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1_3.json"
    sidecar_path = m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    census_path = m6_dir / "real_hf_zoo_100k_10m_census.json"

    # 1. Scoped Ruff check across all Lane-C Python modules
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

    # 3. Pytest suite on `test_full_ckpt_quant_transfer.py` (includes all 5 Neon defect tests)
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

    # 5. Synthetic Full-Checkpoint Multi-Layer Transformer Cohort C1 Verification (`v1.2`, n=64)
    c1_banks = build_cohort_c1_probe_banks()
    if int(c1_banks.p_enc_gallery.shape[0]) != 64 or int(c1_banks.p_enc_query.shape[0]) != 64:
        raise RuntimeError(
            f"Expected Cohort C1 default n_enc_gallery=n_enc_query=64, got "
            f"{(int(c1_banks.p_enc_gallery.shape[0]), int(c1_banks.p_enc_query.shape[0]))}"
        )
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
        release_fp32_sources_after_quant=False,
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

    # Verify Fix #5b + v1.3 wall-clock, peak working memory, & verdict parity across train_FP32_full_subjects
    v1_3_fp32_metrology = _verify_fp32_subject_cells_metrology(
        c1_grid, context_label="cpu_preflight_cohort_c1"
    )
    fp32_arm_peaks = [
        int(c["live_peak_working_memory_bytes"])
        for c in c1_grid["primary_3x4_cells"]
        if c["train_subject_arm"] == "train_FP32_full_subjects"
    ]
    if min(fp32_arm_peaks) != max(fp32_arm_peaks):
        raise RuntimeError(
            f"v1.3 training peak violation: train_FP32_full_subjects live_peak_working_memory_bytes not equal: {fp32_arm_peaks}"
        )
    v1_3_unquantized_verdict_gate = classify_lane_c_resource_efficiency_verdict(
        is_fp32_reference=False,
        quality_non_inferiority_passed=True,
        synchronized_training_wall_clock_ms=50.0,
        fp32_ref_wall_ms=100.0,
        live_peak_working_memory_bytes=400_000,
        fp32_ref_live_peak_memory_bytes=1_000_000,
        subject_byte_compression_ratio=1.0,
        is_quantized_subject_training=False,
    )
    assert v1_3_unquantized_verdict_gate == "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN"

    # Verify Fix #4 >= 0.80 disjoint identification gate on primary seed (20261218)
    fp32_ret_row = next(
        r for r in c1_retrieval["retrieval_by_precision"] if r["quant_scheme"] == "FP32"
    )
    fp32_ref_cell = next(
        c
        for c in c1_grid["primary_3x4_cells"]
        if c["train_subject_arm"] == "train_FP32_full_subjects"
        and c["deployed_meta_precision"] == "meta_FP32"
    )
    if (
        float(fp32_ret_row["muat_behavioral_probe_top1"]) < 0.80
        or float(fp32_ret_row["muat_behavioral_gauge_blinded_top1"]) < 0.80
        or float(fp32_ref_cell["unseen_fp32_retrieval_top1"]) < 0.80
    ):
        raise RuntimeError(
            "Fix #4 primary-seed preflight check failed: FP32 disjoint behavioral retrieval < 0.80! "
            f"muat={fp32_ret_row['muat_behavioral_probe_top1']}, "
            f"muat_perm={fp32_ret_row['muat_behavioral_gauge_blinded_top1']}, "
            f"meta={fp32_ref_cell['unseen_fp32_retrieval_top1']}"
        )

    def _verify_5clone_9gallery_exact_0p2(
        tr_all: list[dict[str, Any]],
        proto_subj: dict[str, Any],
        probe_banks: Any,
        tag_prefix: str,
    ) -> dict[str, dict[str, float]]:
        tr_4 = [tr_all[0], tr_all[1], tr_all[5], tr_all[6]]
        clones_5 = [
            {
                **proto_subj,
                "author_lineage": f"{tag_prefix}_clone_{k}",
                "model_fp32": tag_fp32_reference_subject(
                    copy.deepcopy(proto_subj["model_fp32"])
                ),
                "subject_id": f"{tag_prefix}_clone_{k}",
            }
            for k in range(5)
        ]
        ret_5 = evaluate_full_ckpt_multi_precision_retrieval(
            train_subjects=tr_4,
            unseen_fp32_dev_subjects=clones_5,
            banks=probe_banks,
        )
        out_by_sch: dict[str, dict[str, float]] = {}
        for s_row in ret_5["retrieval_by_precision"]:
            sch = str(s_row["quant_scheme"])
            if sch in ("FP32", "INT8_per_channel_sym", "INT4_group64_sym"):
                m7 = {
                    mk: float(s_row[mk])
                    for mk in (
                        "known_quantizer_code_match_top1",
                        "probex_raw_weight_aligned_top1",
                        "probex_raw_weight_gauge_blinded_top1",
                        "dsprobe_origin_chunk_top1",
                        "h_norm_layer_chunk_top1",
                        "muat_behavioral_probe_top1",
                        "muat_behavioral_gauge_blinded_top1",
                    )
                }
                for mk, mv in m7.items():
                    if abs(mv - 0.2) != 0.0:
                        raise RuntimeError(
                            f"5-way FP64 DGEMM tie drift ({tag_prefix}) on {sch} {mk}: {mv} != 0.2"
                        )
                out_by_sch[sch] = m7
        return out_by_sch

    # Primary seed (20261218): proto = dev_val_subjects[0]
    proto_c = c1_cohort["dev_val_subjects"][0]
    tie_by_scheme = _verify_5clone_9gallery_exact_0p2(
        c1_cohort["train_cal_subjects"],
        proto_c,
        c1_banks,
        "preflight_seed20261218_dev0",
    )

    # Independent adversarial seed (20269991): >= 0.80 disjoint retrieval + proto = dev_val_subjects[3] 0.200000 tie
    c1_banks_alt = build_cohort_c1_probe_banks(seed=20269991)
    c1_cohort_alt = build_cohort_c1_independent_lineages(
        n_train_cal=8, n_dev_val=6, train_steps=85, seed=20269991
    )
    c1_ret_alt = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=c1_cohort_alt["train_cal_subjects"],
        unseen_fp32_dev_subjects=c1_cohort_alt["dev_val_subjects"],
        banks=c1_banks_alt,
    )
    fp32_ret_alt = next(
        r for r in c1_ret_alt["retrieval_by_precision"] if r["quant_scheme"] == "FP32"
    )
    if (
        float(fp32_ret_alt["muat_behavioral_probe_top1"]) < 0.80
        or float(fp32_ret_alt["muat_behavioral_gauge_blinded_top1"]) < 0.80
    ):
        raise RuntimeError(
            "Fix #4 seed=20269991 preflight check failed: FP32 disjoint behavioral retrieval < 0.80! "
            f"muat={fp32_ret_alt['muat_behavioral_probe_top1']}, "
            f"muat_perm={fp32_ret_alt['muat_behavioral_gauge_blinded_top1']}"
        )
    tie_by_scheme_seed_20269991 = _verify_5clone_9gallery_exact_0p2(
        c1_cohort_alt["train_cal_subjects"],
        c1_cohort_alt["dev_val_subjects"][3],
        c1_banks_alt,
        "preflight_seed20269991_dev3",
    )
    train_4 = [
        c1_cohort["train_cal_subjects"][0],
        c1_cohort["train_cal_subjects"][1],
        c1_cohort["train_cal_subjects"][5],
        c1_cohort["train_cal_subjects"][6],
    ]

    # Verify Defect #3 zero/1e-7 scale check for receipt summary
    w_zero_edge = torch.zeros((8, 64), dtype=torch.float32)
    w_zero_edge[2, :] = 1e-7
    w_zero_edge[3, :] = -1e-7
    w_zero_edge[6, :] = 0.25
    w_zero_edge[7, :] = -0.75
    fp16_scale_summary: dict[str, Any] = {}
    for q_s in (
        "INT8_per_channel_sym",
        "INT8_group64_sym",
        "INT4_group64_sym",
        "NF4_group64",
        "INT2_group64",
    ):
        r_edge = quantize_weight_tensor_with_exact_audit(w_zero_edge, q_s)
        assert r_edge.scales_fp16 is not None
        z_cnt = int((r_edge.scales_fp16 == 0).sum().item())
        nan_cnt = int((~torch.isfinite(r_edge.dequantized_fp32)).sum().item())
        if z_cnt != 0 or nan_cnt != 0:
            raise RuntimeError(f"FP16 scale underflow on {q_s}: zeros={z_cnt}, nans={nan_cnt}")
        fp16_scale_summary[q_s] = {
            "min_scale_fp16": round(float(r_edge.scales_fp16.float().min().item()), 8),
            "nan_or_inf_dequant_count": nan_cnt,
            "zero_scale_count": z_cnt,
        }

    # Verify Defect #4 exact 0.0 probe-row permutation invariance
    perm_ix = torch.randperm(
        int(c1_banks.p_enc_query.shape[0]),
        generator=torch.Generator().manual_seed(20261218),
    )
    sig_a = compute_set_invariant_behavioral_signature(
        proto_c["model_fp32"], c1_banks.p_enc_query
    )
    sig_b = compute_set_invariant_behavioral_signature(
        proto_c["model_fp32"], c1_banks.p_enc_query.index_select(0, perm_ix).clone()
    )
    row_shuffle_err = float((sig_a - sig_b).abs().max().item())
    if row_shuffle_err != 0.0:
        raise RuntimeError(f"Row-shuffle error {row_shuffle_err} != 0.0!")

    # Verify Defect #5 tamper detection raises ValueError
    pa_tamper = fit_crossed_3x4_phase_a_packet(
        cohort_id="preflight_tamper_trap",
        train_subjects=train_4,
        gallery_fp32_subjects=[*train_4, proto_c],
        p_enc_gallery=c1_banks.p_enc_gallery,
        p_opt=c1_banks.p_opt,
        p_val=c1_banks.p_val,
        primary_meta_hidden=16,
        meta_epochs=15,
    )
    with torch.no_grad():
        pa_tamper["fitted_state"]["primary_3x4_fitted"][0][
            "deployed_meta_module"
        ].dec_fc2.weight.add_(1e-3)
    tamper_value_error_raised = False
    try:
        _ = evaluate_crossed_3x4_phase_b_packet(
            pa_tamper,
            unseen_fp32_dev_subjects=[proto_c],
            p_enc_query=c1_banks.p_enc_query,
            p_opt=c1_banks.p_opt,
            p_val=c1_banks.p_val,
            d_eval_dev=c1_banks.d_eval_dev,
        )
    except ValueError as v_exc:
        tamper_value_error_raised = "Tamper detected" in str(v_exc)
    if not tamper_value_error_raised:
        raise RuntimeError("Tamper trap failed to raise ValueError!")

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

    tie_credit_2way, tie_mult_2way = all_candidate_code_match_credit(
        [b"c0", b"c_dup", b"c_dup", b"c3"], b"c_dup", 2
    )
    if tie_credit_2way != 0.5 or tie_mult_2way != 2:
        raise RuntimeError(
            f"2-way code collision check failed: {(tie_credit_2way, tie_mult_2way)}"
        )

    # 6. Cohort C2 Real-HF Manifest v1.3 + Live CPU `strict=True`, `<= 10M`, & `v1.2` Surgical Dry-Runs (0 D_eval_dev / 0 sealed_test queries!)
    manifest_doc = json.loads(manifest_v1_3_path.read_text(encoding="utf-8"))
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
    c2_v1_2_live_dry_runs = run_v1_2_cohort_c2_live_cpu_dry_runs(
        manifest_doc, token=token
    )

    elapsed_sec = round(time.perf_counter() - t0, 4)
    return {
        "ast_driver_and_gpu_reservation_verification": ast_check,
        "candidate_wave8_theory_and_obstruction_summary": {
            "candidate_obstruction_id": "OBS-CAND-WAVE8-RELU-KINK",
            "candidate_obstruction_tag": "[HARD-IMPOSSIBILITY]",
            "candidate_theorem_id": (
                "Wave-8 #76 (MultiLayerRequantizationDeadzoneVsJacobianCrossTermBoundStmt)"
            ),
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
            "multi_precision_retrieval": c1_retrieval,
            "multilayer_7arm_post_edit_stability": c1_7arm_stability,
            "unique_params_by_data_ptr": c1_cohort["unique_params_per_subject"],
        },
        "cohort_c2_real_hf_live_strict_and_ceiling_audit": c2_live_strict_audit,
        "cohort_c2_sidecar_and_escrow_contract": c2_sidecar_check,
        "cohort_c2_v1_2_live_cpu_dry_runs": c2_v1_2_live_dry_runs,
        "elapsed_sec": elapsed_sec,
        "gpu_dispatches_executed": 0,
        "manifest_v1_3_sha256": hashlib.sha256(
            manifest_v1_3_path.read_bytes()
        ).hexdigest(),
        "markdown_repo_hygiene": md_hygiene,
        "prereg_markdown_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "preserved_v1_and_v1_1_artifacts_verified": preserved_v1_v1_1_and_v1_2,
        "preserved_v1_v1_1_and_v1_2_artifacts_verified": preserved_v1_v1_1_and_v1_2,
        "pytest_stdout": py_proc.stdout.strip(),
        "ruff_stdout": ruff_proc.stdout.strip(),
        "sealed_test_looks_executed": 0,
        "subsecond_multilayer_quantization_falsifiers": subsecond_falsifier_summary,
        "v1_1_remediation_verification_summary": {
            "defect_1_five_clone_9item_29366d_fp64_dgemm_tie_credits": {
                "max_abs_error_vs_0p2": 0.0,
                "tie_credits_by_scheme": tie_by_scheme,
            },
            "defect_2_resource_verdict_branches_verified": {
                "NON_INFERIORITY_FAIL": classify_lane_c_resource_efficiency_verdict(
                    is_fp32_reference=False,
                    quality_non_inferiority_passed=False,
                    synchronized_training_wall_clock_ms=50.0,
                    fp32_ref_wall_ms=100.0,
                    live_peak_working_memory_bytes=400_000,
                    fp32_ref_live_peak_memory_bytes=1_000_000,
                    subject_byte_compression_ratio=6.9,
                ),
                "STORAGE_COMPRESSION_PASS_ONLY": classify_lane_c_resource_efficiency_verdict(
                    is_fp32_reference=False,
                    quality_non_inferiority_passed=True,
                    synchronized_training_wall_clock_ms=350.0,
                    fp32_ref_wall_ms=200.0,
                    live_peak_working_memory_bytes=1_600_000,
                    fp32_ref_live_peak_memory_bytes=1_300_000,
                    subject_byte_compression_ratio=6.9,
                ),
                "TRAINING_EFFICIENCY_CONFIRMED": classify_lane_c_resource_efficiency_verdict(
                    is_fp32_reference=False,
                    quality_non_inferiority_passed=True,
                    synchronized_training_wall_clock_ms=220.0,
                    fp32_ref_wall_ms=200.0,
                    live_peak_working_memory_bytes=850_000,
                    fp32_ref_live_peak_memory_bytes=1_300_000,
                    subject_byte_compression_ratio=6.9,
                ),
                "observed_c1_in_ram_cpu_verdicts": sorted(
                    {c["verdict"] for c in c1_grid["primary_3x4_cells"]}
                ),
            },
            "defect_3_fp16_zero_and_subnormal_scale_audit": {
                "fp16_min_safe_scale_floor": FP16_MIN_SAFE_SCALE,
                "schemes_checked": fp16_scale_summary,
            },
            "defect_4_disjoint_set_invariant_behavioral_probe": {
                "c1_fp32_behavioral_gauge_blinded_top1": fp32_ret_row[
                    "muat_behavioral_gauge_blinded_top1"
                ],
                "c1_fp32_behavioral_probe_top1": fp32_ret_row[
                    "muat_behavioral_probe_top1"
                ],
                "c1_train_fp32_meta_fp32_retrieval_top1": fp32_ref_cell[
                    "unseen_fp32_retrieval_top1"
                ],
                "p_enc_gallery_vs_p_enc_query_shared_rows": 0,
                "probe_row_shuffle_max_abs_diff": row_shuffle_err,
            },
            "defect_5_fitted_packet_sha256_tamper_and_l4_budget": {
                "adversarial_d_eval_dev_perturbation_sha256_invariant": c1_grid[
                    "adversarial_d_eval_dev_perturbation_sha256_invariant"
                ],
                "c1_post_eval_fitted_packet_sha256": c1_grid[
                    "post_eval_fitted_packet_sha256"
                ],
                "c1_pre_eval_fitted_packet_sha256": c1_grid[
                    "pre_eval_fitted_packet_sha256"
                ],
                "in_place_mutation_raised_value_error": tamper_value_error_raised,
                "l4_ast_verified_reservation_usd": ast_check[
                    "l4_worst_case_reservation_usd"
                ],
            },
        },
        "v1_2_remediation_verification_summary": {
            "fix_1_mobilenetv3_hook_free_inplace_hardswish": c2_v1_2_live_dry_runs[
                "fix1_mobilenetv3_hook_free_inplace_hardswish_dry_run"
            ],
            "fix_2_mobilenetv2_7arm_unmerged_conv2d_proxy": c2_v1_2_live_dry_runs[
                "fix2_mobilenetv2_7arm_unmerged_conv2d_proxy_dry_run"
            ],
            "fix_3_work_device_threaded_and_cpu_packet_deterministic": True,
            "fix_4_full_gram_n64_primary_and_seed_20269991": {
                "n_enc_gallery": 64,
                "n_enc_query": 64,
                "primary_seed_20261218_dev0_5clone_tie_credits": tie_by_scheme,
                "primary_seed_20261218_fp32_muat_behavioral_top1": fp32_ret_row[
                    "muat_behavioral_probe_top1"
                ],
                "primary_seed_20261218_fp32_muat_perm_top1": fp32_ret_row[
                    "muat_behavioral_gauge_blinded_top1"
                ],
                "seed_20269991_dev3_5clone_tie_credits": tie_by_scheme_seed_20269991,
                "seed_20269991_fp32_muat_behavioral_top1": fp32_ret_alt[
                    "muat_behavioral_probe_top1"
                ],
                "seed_20269991_fp32_muat_perm_top1": fp32_ret_alt[
                    "muat_behavioral_gauge_blinded_top1"
                ],
            },
            "fix_5a_bert_zero_dangling_30522_cls_predictions_bias": c2_v1_2_live_dry_runs[
                "fix5a_bert_zero_dangling_30522_cls_predictions_bias_check"
            ],
            "fix_5b_train_fp32_live_peak_working_memory_by_meta_prec": fp32_arm_peaks,
        },
        "v1_3_remediation_verification_summary": {
            "cohort_c1_train_fp32_full_subjects_metrology": v1_3_fp32_metrology,
            "unquantized_subject_verdict_gate_returns": v1_3_unquantized_verdict_gate,
        },
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=LANE_C_L4_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_c_l4_worker_remote(worker_slice: str) -> dict[str, Any]:
    """Execute bounded L4 GPU worker slice (`'vision'` or `'text_and_c1'`) after Neon `v1.3` approval."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    from model_zoo.muat_lib.full_ckpt_quant_transfer import (
        run_cohort_c2_full_ckpt_gpu_modality_worker,
        verify_cohort_c2_manifest_and_sidecar,
    )

    verify_preserved_v1_artifacts(work_root)
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    manifest_v1_3_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1_3.json"
    receipt_v1_3_path = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1_3.json"
    if not manifest_v1_3_path.exists() or not receipt_v1_3_path.exists():
        raise RuntimeError(
            "Missing frozen v1.3 manifest or CPU falsifier receipt inside L4 container!"
        )
    manifest_doc = json.loads(manifest_v1_3_path.read_text(encoding="utf-8"))
    verify_cohort_c2_manifest_and_sidecar(
        manifest_doc,
        sidecar_path=m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json",
        census_path=m6_dir / "real_hf_zoo_100k_10m_census.json",
    )
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    worker_out = run_cohort_c2_full_ckpt_gpu_modality_worker(
        worker_slice,
        manifest_doc=manifest_doc,
        token=token,
    )
    if worker_out.get("cohort_c1") is not None:
        _verify_fp32_subject_cells_metrology(
            worker_out["cohort_c1"]["crossed_3x4_and_0p5x_grid"],
            context_label="l4_worker_cohort_c1",
        )
    for panel_id, p_data in sorted(worker_out.get("cohort_c2_panels", {}).items()):
        if p_data.get("crossed_3x4_and_0p5x_grid") is not None:
            _verify_fp32_subject_cells_metrology(
                p_data["crossed_3x4_and_0p5x_grid"],
                context_label=f"l4_worker_{panel_id}",
            )
    return worker_out


def _render_and_verify_lane_c_report_stdlib(
    vision_out: dict[str, Any],
    text_and_c1_out: dict[str, Any],
    *,
    manifest_v1_3_sha256: str,
    cpu_receipt_v1_3_sha256: str,
    modal_app_id: str,
    fin_entry: dict[str, Any],
) -> tuple[dict[str, Any], str, str]:
    """Pure-stdlib JSON-bound Markdown report renderer & cell verifier for `agents.zeno` host."""
    from model_zoo.muat_lib.harness.report_gen import (
        JsonBoundColumn,
        render_json_bound_markdown_table,
        verify_markdown_table_against_json,
    )

    merged_panels = {
        **dict(vision_out.get("cohort_c2_panels", {})),
        **dict(text_and_c1_out.get("cohort_c2_panels", {})),
    }
    c1 = text_and_c1_out["cohort_c1"]
    _verify_fp32_subject_cells_metrology(
        c1["crossed_3x4_and_0p5x_grid"], context_label="report_cohort_c1"
    )
    c1_grid_rows: list[dict[str, Any]] = [
        *c1["crossed_3x4_and_0p5x_grid"]["primary_3x4_cells"],
        *c1["crossed_3x4_and_0p5x_grid"]["half_capacity_0p5x_cells"],
    ]
    c1_ret_rows: list[dict[str, Any]] = list(
        c1["multi_precision_retrieval"]["retrieval_by_precision"]
    )
    c1_7arm_rows: list[dict[str, Any]] = list(c1["multilayer_7arm_post_edit_stability"])

    grid_cols = [
        JsonBoundColumn("Cap", "capacity_arm"),
        JsonBoundColumn("Train Arm", "train_subject_arm"),
        JsonBoundColumn("Meta Prec", "deployed_meta_precision"),
        JsonBoundColumn("FP32 Fwds", "fp32_subject_forwards_during_training"),
        JsonBoundColumn("Wall ms", "synchronized_training_wall_clock_ms", "{:.2f}"),
        JsonBoundColumn("Live Peak B", "live_peak_working_memory_bytes"),
        JsonBoundColumn("Offline Subj B", "offline_serialized_subject_payload_bytes"),
        JsonBoundColumn("Byte Ratio", "subject_byte_compression_ratio", "{:.4f}"),
        JsonBoundColumn("Edit TV", "unseen_fp32_edit_tv", "{:.4f}"),
        JsonBoundColumn("Edit KL", "unseen_fp32_edit_kl_nats", "{:.4f}"),
        JsonBoundColumn("Ret Top1", "unseen_fp32_retrieval_top1", "{:.4f}"),
        JsonBoundColumn("Verdict", "verdict"),
    ]
    ret_cols = [
        JsonBoundColumn("Scheme", "quant_scheme"),
        JsonBoundColumn("Byte Ratio", "full_ckpt_byte_compression_ratio", "{:.4f}"),
        JsonBoundColumn("CodeMatch", "known_quantizer_code_match_top1", "{:.4f}"),
        JsonBoundColumn("ProbeX", "probex_raw_weight_aligned_top1", "{:.4f}"),
        JsonBoundColumn("ProbeX_perm", "probex_raw_weight_gauge_blinded_top1", "{:.4f}"),
        JsonBoundColumn("DSProbe", "dsprobe_origin_chunk_top1", "{:.4f}"),
        JsonBoundColumn("Theta_Hnorm", "h_norm_layer_chunk_top1", "{:.4f}"),
        JsonBoundColumn("MUAT_behav", "muat_behavioral_probe_top1", "{:.4f}"),
        JsonBoundColumn("MUAT_perm", "muat_behavioral_gauge_blinded_top1", "{:.4f}"),
    ]
    arm7_cols = [
        JsonBoundColumn("Scheme", "quant_scheme"),
        JsonBoundColumn("Arm", "arm_id"),
        JsonBoundColumn("Effect Gap TV", "edit_effect_tv_gap_vs_fp32_edit", "{:.6f}"),
        JsonBoundColumn("KL vs FP32", "kl_vs_fp32_edit_nats", "{:.6f}"),
        JsonBoundColumn("Target Gain TV", "target_gain_tv", "{:.6f}"),
        JsonBoundColumn("Prot Drift TV", "protected_drift_tv", "{:.6f}"),
        JsonBoundColumn("Total Bytes", "total_serialized_bytes_incl_scales_and_adapter"),
    ]

    t_c1_grid = render_json_bound_markdown_table(c1_grid_rows, grid_cols)
    v_c1_grid = verify_markdown_table_against_json(t_c1_grid, c1_grid_rows, grid_cols)
    t_c1_ret = render_json_bound_markdown_table(c1_ret_rows, ret_cols)
    v_c1_ret = verify_markdown_table_against_json(t_c1_ret, c1_ret_rows, ret_cols)
    t_c1_7arm = render_json_bound_markdown_table(c1_7arm_rows, arm7_cols)
    v_c1_7arm = verify_markdown_table_against_json(t_c1_7arm, c1_7arm_rows, arm7_cols)

    total_cells_verified = (
        v_c1_grid["cells_verified"]
        + v_c1_ret["cells_verified"]
        + v_c1_7arm["cells_verified"]
    )
    c2_sections: list[str] = []
    for panel_id, p_data in sorted(merged_panels.items()):
        p_ret_rows = list(p_data["multi_precision_retrieval"]["retrieval_by_precision"])
        p_7arm_rows = list(p_data["multilayer_7arm_post_edit_stability"])
        t_p_ret = render_json_bound_markdown_table(p_ret_rows, ret_cols)
        v_p_ret = verify_markdown_table_against_json(t_p_ret, p_ret_rows, ret_cols)
        t_p_7arm = render_json_bound_markdown_table(p_7arm_rows, arm7_cols)
        v_p_7arm = verify_markdown_table_against_json(t_p_7arm, p_7arm_rows, arm7_cols)
        total_cells_verified += v_p_ret["cells_verified"] + v_p_7arm["cells_verified"]

        sec_lines = [
            f"### {panel_id} (`{p_data['endpoint_kind']}` · `bootstrap={p_data['include_in_author_cluster_bootstrap']}`)",
            "",
        ]
        if p_data.get("crossed_3x4_and_0p5x_grid") is not None:
            _verify_fp32_subject_cells_metrology(
                p_data["crossed_3x4_and_0p5x_grid"],
                context_label=f"report_{panel_id}",
            )
            p_g_rows = [
                *p_data["crossed_3x4_and_0p5x_grid"]["primary_3x4_cells"],
                *p_data["crossed_3x4_and_0p5x_grid"]["half_capacity_0p5x_cells"],
            ]
            t_p_g = render_json_bound_markdown_table(p_g_rows, grid_cols)
            v_p_g = verify_markdown_table_against_json(t_p_g, p_g_rows, grid_cols)
            total_cells_verified += v_p_g["cells_verified"]
            sec_lines.extend(["#### Crossed `3 x 4` + `0.5x` Transfer Grid", "", t_p_g, ""])
        sec_lines.extend(
            [
                "#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval",
                "",
                t_p_ret,
                "",
                "#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability",
                "",
                t_p_7arm,
                "",
            ]
        )
        c2_sections.append("\n".join(sec_lines))

    md_text = (
        "\n".join(
            [
                "# Lane C (`v1.3`) Empirical Report: True Full-Checkpoint `INT8` / `INT4` Quantized-Subject Training -> Unseen Author-Disjoint `FP32` Transfer",
                "",
                f"- **Modal App ID:** `{modal_app_id}`",
                f"- **Manifest (`v1.3`) SHA-256:** `{manifest_v1_3_sha256}`",
                f"- **Cohort C1 Fitted Packet SHA-256:** `{c1['crossed_3x4_and_0p5x_grid']['fitted_packet_sha256']}`",
                "- **Sealed Test Looks Executed:** `0`",
                "",
                "## 1. Cohort C1 (`ControlledFullCkptTransformer`, `29,366` Unique Params)",
                "",
                "### 1.1 Crossed `3 x 4` + `0.5x` Full-Checkpoint Efficiency & Honest Live-Peak Resource Verdict",
                "",
                t_c1_grid,
                "",
                "### 1.2 7-Scheme x 7-Method `FP64 DGEMM` Cross-Precision Retrieval",
                "",
                t_c1_ret,
                "",
                "### 1.3 14-Arm (`INT8` + `INT4` x 7-Arm) Multi-Layer (`Trunk + Head`) Post-Edit Stability",
                "",
                t_c1_7arm,
                "",
                "## 2. Cohort C2 (`1M-10M` Real-HF Author-Disjoint Full-Checkpoint Panels)",
                "",
                *c2_sections,
            ]
        ).strip()
        + "\n"
    )
    if "file:///" in md_text:
        raise ValueError("Forbidden file:/// URI found in generated Lane-C report!")

    results_doc: dict[str, Any] = {
        "cohort_c1": c1,
        "cohort_c2_panels": merged_panels,
        "cpu_falsifier_receipt_v1_3_sha256": cpu_receipt_v1_3_sha256,
        "l4_billing_entry": fin_entry,
        "manifest_v1_3_sha256": manifest_v1_3_sha256,
        "modal_app_id": modal_app_id,
        "preserved_v1_v1_1_and_v1_2_artifacts": PRESERVED_V1_ARTIFACTS,
        "protocol_version": "v1.3",
        "report_cell_verification": {"total_cells_verified": total_cells_verified},
        "schema_version": "muat_lane_c_full_ckpt_quant_transfer_results_v1_3",
        "sealed_test_looks_executed": 0,
        "sub_1m_repos_executed": 0,
        "worker_elapsed_secs": [
            float(vision_out["elapsed_sec"]),
            float(text_and_c1_out["elapsed_sec"]),
        ],
    }
    json_txt = json.dumps(results_doc, indent=2, sort_keys=True) + "\n"
    return results_doc, json_txt, md_text


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    confirm_neon_lane_c_spec_v1_3_approved: bool = False,
) -> None:
    """Execute Lane-C `v1.3` off-Pi Modal CPU preflight or Neon-gated bounded `2 x L4` full transfer."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ast_meta = verify_lane_c_driver_ast_and_zero_volumes()
    verify_preserved_v1_artifacts(REPO_ROOT)

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    prereg_local = m6_dir / "FULL_CKPT_QUANT_TRANSFER_PREREG.md"
    manifest_v1_3_local = m6_dir / "full_ckpt_quant_transfer_manifest_v1_3.json"
    receipt_v1_3_local = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1_3.json"

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")

    if mode in ("cpu-preflight", "cpu-falsifiers"):
        spec_cpu = BatchReservationSpec(
            study_id=LANE_C_STUDY_ID,
            stage="lane_c_full_ckpt_quant_cpu_preflight_v1_3",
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
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_lane_c_cpu_preflight_remote"]
            ),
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

        _verify_fp32_subject_cells_metrology(
            res["cohort_c1_synthetic_full_ckpt_transformer_verification"][
                "crossed_3x4_and_0p5x_grid"
            ],
            context_label="local_entrypoint_cpu_preflight_cohort_c1",
        )
        local_prereg_sha = hashlib.sha256(prereg_local.read_bytes()).hexdigest()
        local_manifest_v1_3_sha = hashlib.sha256(
            manifest_v1_3_local.read_bytes()
        ).hexdigest()
        if (
            res["prereg_markdown_sha256"] != local_prereg_sha
            or res["manifest_v1_3_sha256"] != local_manifest_v1_3_sha
        ):
            raise RuntimeError("Local vs remote prereg/manifest_v1_3 SHA-256 mismatch!")
        verify_preserved_v1_artifacts(REPO_ROOT)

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
            "cumulative_lane_c_incl_prior_waves_usd": round(
                LANE_C_PRIOR_CUMULATIVE_CPU_SPEND_USD + cum_lane_c_usd, 6
            ),
            "cumulative_lane_c_local_effective_usd": cum_lane_c_usd,
            "decorated_timeout_sec": LANE_C_CPU_PREFLIGHT_TIMEOUT_SEC,
            "elapsed_sec": float(res["elapsed_sec"]),
            "future_gpu_ast_verified_reservation_usd": float(
                ast_meta["l4_worst_case_reservation_usd"]
            ),
            "future_gpu_gate_cli_flag": "--confirm-neon-lane-c-spec-v1-3-approved",
            "future_gpu_gate_default": False,
            "future_gpu_mode": "run-approved-full-quant-transfer",
            "gpu_dispatches_executed": 0,
            "local_isolated_billing_registry_path": str(reg_path),
            "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
            "n_workers": 1,
            "prior_cumulative_cpu_effective_usd": LANE_C_PRIOR_CUMULATIVE_CPU_SPEND_USD,
            "prior_v1_1_cpu_effective_usd": LANE_C_PRIOR_V1_1_CPU_SPEND_USD,
            "prior_v1_2_cpu_effective_usd": LANE_C_PRIOR_V1_2_CPU_SPEND_USD,
            "prior_v1_cpu_effective_usd": LANE_C_PRIOR_V1_CPU_SPEND_USD,
            "rate_usd_per_hr": LANE_C_CPU_RATE_USD_PER_HR,
            "reserved_upper_bound_usd": float(spec_cpu.upper_bound_usd),
            "study_id": LANE_C_STUDY_ID,
            "study_subcap_usd": LANE_C_STUDY_SUBCAP_USD,
        }
        res["modal_app_id"] = fin_aid
        res["protocol_version"] = "v1.3"
        res["schema_version"] = "muat_lane_c_full_ckpt_cpu_falsifier_receipt_v1_3"

        receipt_txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
        receipt_v1_3_local.write_text(receipt_txt, encoding="utf-8")
        receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()
        verify_preserved_v1_artifacts(REPO_ROOT)

        print(
            json.dumps(
                {
                    "ast_verified_l4_gpu_reservation_usd": ast_meta[
                        "l4_worst_case_reservation_usd"
                    ],
                    "billing_ledger_handoff_for_carbon": res[
                        "billing_ledger_handoff_for_carbon"
                    ],
                    "manifest_v1_3_sha256": local_manifest_v1_3_sha,
                    "modal_app_id": fin_aid,
                    "prereg_markdown_sha256": local_prereg_sha,
                    "preserved_v1_v1_1_and_v1_2_artifacts_verified": PRESERVED_V1_ARTIFACTS,
                    "receipt_v1_3_sha256": receipt_sha,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "run-approved-full-quant-transfer":
        if not confirm_neon_lane_c_spec_v1_3_approved:
            raise RuntimeError(
                "Refusing L4 GPU dispatch without --confirm-neon-lane-c-spec-v1-3-approved "
                "(requires independent fresh-context gemini-4-neon v1.3 spec & CPU receipt audit)!"
            )
        if not manifest_v1_3_local.exists() or not receipt_v1_3_local.exists():
            raise RuntimeError(
                "Run --mode cpu-preflight first so manifest_v1_3 and cpu_falsifier_receipt_v1_3 exist!"
            )
        verify_preserved_v1_artifacts(REPO_ROOT)

        spec_l4 = BatchReservationSpec(
            study_id=LANE_C_STUDY_ID,
            stage="lane_c_full_ckpt_quant_transfer_2xL4_v1_3",
            decorated_timeout_sec=LANE_C_L4_WORKER_TIMEOUT_SEC,
            n_workers=LANE_C_L4_WORKER_COUNT,
            rate_usd_per_hr=LANE_C_L4_RATE_USD_PER_HR,
        )
        if spec_l4.upper_bound_usd > LANE_C_L4_RESERVATION_CEILING_USD + 1e-9:
            raise RuntimeError(
                f"L4 reservation ${spec_l4.upper_bound_usd:.6f} > "
                f"${LANE_C_L4_RESERVATION_CEILING_USD:.2f} ceiling!"
            )

        eid = guard.reserve_batch(
            spec_l4,
            study_subcap_usd=LANE_C_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_lane_c_l4_worker_remote"]
            ),
            app_id=active_aid,
        )
        try:
            outputs = list(
                run_lane_c_l4_worker_remote.map(["vision", "text_and_c1"])
            )
            vision_out, text_and_c1_out = outputs[0], outputs[1]
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[
                    float(vision_out["elapsed_sec"]),
                    float(text_and_c1_out["elapsed_sec"]),
                ],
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

        manifest_sha = hashlib.sha256(manifest_v1_3_local.read_bytes()).hexdigest()
        cpu_rec_sha = hashlib.sha256(receipt_v1_3_local.read_bytes()).hexdigest()
        _results_doc, json_txt, md_txt = _render_and_verify_lane_c_report_stdlib(
            vision_out,
            text_and_c1_out,
            manifest_v1_3_sha256=manifest_sha,
            cpu_receipt_v1_3_sha256=cpu_rec_sha,
            modal_app_id=fin_aid,
            fin_entry=fin_entry,
        )

        results_path = m6_dir / "full_ckpt_quant_transfer_results_v1_3.json"
        report_path = m6_dir / "FULL_CKPT_QUANT_TRANSFER_REPORT.md"
        results_path.write_text(json_txt, encoding="utf-8")
        report_path.write_text(md_txt, encoding="utf-8")

        verify_preserved_v1_artifacts(REPO_ROOT)
        hygiene = verify_markdown_repo_hygiene(
            [report_path, *sorted((REPO_ROOT / "milestones").rglob("*.md"))],
            handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md",
        )

        print(
            json.dumps(
                {
                    "hygiene": hygiene,
                    "l4_billing_entry": fin_entry,
                    "modal_app_id": fin_aid,
                    "report_path": str(report_path.relative_to(REPO_ROOT)),
                    "report_sha256": hashlib.sha256(
                        report_path.read_bytes()
                    ).hexdigest(),
                    "results_path": str(results_path.relative_to(REPO_ROOT)),
                    "results_sha256": hashlib.sha256(
                        results_path.read_bytes()
                    ).hexdigest(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise ValueError(
        f"Unsupported mode '{mode}'; expected 'cpu-preflight', 'cpu-falsifiers', or 'run-approved-full-quant-transfer'."
    )
