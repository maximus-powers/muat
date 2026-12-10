"""Modular S1-R v1.2 Fresh Margin-Aware Teacher Pilot Driver (tf_blk01 & gru_blk02).

Preserves all S1-R v1.1 files & receipts (86200773..., eaf93999..., adc43e6e...,
a6467cde..., 520549f8..., c9529f31...) 100% byte-identical alongside v1.2 while
reusing `zoo1_s1r_teacher_and_transport` and `model_zoo.muat_lib.s1r_v1_2_margin_qc`:
1. `build-v1-2-manifest-and-cpu-smoke`: Verifies Ruff, AST decorator==reservation
   timeouts, zero vault/sealed volume mounts, all 6 frozen v1.1 SHA-256 pins,
   read-only 0/30 cold freshness of `S1R_dev_val_s1_tf_34k_blk01` &
   `S1R_dev_val_s1_gru_35k_blk02` on `muat-zoo1-s-c1e-dev`, 7 public synthetic
   teacher falsifiers (exact passes; systematic 0.50/0.47 hedge/fact swap fails)
   on actual `X_qc_540` & `D_eval_dev_384`, and 6 sentinel-gate boundary tests.
2. `run-v1-2-sentinel-only`: Strictly gated behind
   `--confirm-astra-s1r-v1-2-sentinel-approved` under the current $2.50 S1-R cap.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

HARD_PRE_COSIGN_S1R_SUBCAP_USD = 2.50
POST_COSIGN_CONDITIONAL_S1R_SUBCAP_USD = 4.50
UNLOCKED_S1R_SUBCAP_WITH_CONTINGENCY_USD = 4.75
GLOBAL_TOTAL_PROJECT_CAP_USD = 50.00
HISTORICAL_CLOSED_PRE_C1E_USD = 10.705772
MIN_COHORT_V1_2_QUAL_RATE = 0.85
MAX_CONCURRENT_V1_2_DEV_CAL_SHARDS = 3

FULL_L4_CONTAINER_USD_PER_HR = 1.15
CPU_HELPER_CONTAINER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0

V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC = 240
V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC = 240
V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC = 780
V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC = 240
V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC = 780
V1_2_DEV_EVAL_L4_TIMEOUT_SEC = 600
V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC = 360

PINNED_V1_2_DEV_CAL_TRAINING_RECEIPT_SHA256 = (
    "d6fbf2767f033e431956c9e71c0e178fc93778fffcf8f4c8a7dcd94ee5635e41"
)
PINNED_V1_2_DEV_RESULTS_SHA256 = (
    "3e74494554032296f2c25d908669fcf33e840002ebd2970f527fdf67f545030f"
)
PINNED_V1_2_DEV_PARADIGM_ABLATIONS_SHA256 = (
    "05782e0b052b7788168720a0607910ab5a33a12668a4d46831bf6c8a14eabee1"
)
PINNED_V1_2_DEV_CAL_150SLOT_AGGREGATE_SHA256 = (
    "98653f90ac07e59833503aa50b68114052f1b1fccebcfd35d4ff66cf67eabc86"
)

PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256 = (
    "58e40c473c71b6ec2360bdbb6a881090301ce004d2f812fcd2964b652fb2ce27"
)
PINNED_V1_2_SCORER_SHA256 = (
    "ba9612a4e5d10310bb2917d140485759108cb6d91d81084e424b4e1679c22a74"
)
PINNED_V1_2_SENTINEL_RECEIPT_SHA256 = (
    "869ad95e9207b0c706b9faafa66c25b25da7116eac13bb59ebe5c156363f90a1"
)
PINNED_V1_2_SENTINEL_COMPANION_SHA256 = (
    "ab7c53de268d25636622b91388a819fe54adc8d7491f1c039d973e8b46d1a547"
)
PINNED_V1_2_SENTINEL_30SLOT_AGGREGATE_SHA256 = (
    "b8a775d56d1458936fd7cf0815b21d7724f21c476ba2671e73e4bda45ec00f95"
)
PINNED_V1_1_BLK00_30SLOT_AGGREGATE_SHA256 = (
    "3a5184f24a7e04b9e84f2011fba91d4579e2226d4f607ac39a4aa2d6b0c2e9dc"
)

PINNED_V1_1_MANIFEST_BODY_SHA256 = (
    "8620077339810bd3d9f349dbc4409c5aa7d63f4a3c4a595d564085e458cecc03"
)
PINNED_V1_1_RUNNER_SHA256 = (
    "520549f86340f86b0ba78579d3806227007c5b1220f255817b4ad8042c9e7688"
)
PINNED_V1_1_TEACHER_MODULE_SHA256 = (
    "c9529f3155484a9a157dd9980af8e41902d0c7021a83b1d48edf1cc4757dfe5e"
)
PINNED_STAGE_A_RECEIPT_SHA256 = (
    "eaf939992f3678877fa63f2d595d47deaf446a635318324df9483f3dc78afd30"
)
PINNED_V1_1_SENTINEL_RECEIPT_SHA256 = (
    "adc43e6eb05e440ae505c3531d3e7152b2268b1b941dd1b081a8b2425ae96373"
)
PINNED_V1_1_SAVED_QC_COMPANION_SHA256 = (
    "a6467cdeecc2cb627101712b683551631a170b0ea5a1b9bc18f0bb1bac11a28c"
)
PINNED_S1R_RESERVE_SHA256 = (
    "8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80"
)
PINNED_SELECTED_RECIPE_ID = "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"

# Canonical body SHA-256 of zoo1_s1r_v1_2_manifest.json verified on Modal CPU
PINNED_V1_2_MANIFEST_BODY_SHA256 = (
    "2df9bf364059058616dae15b4460b1b09c8119bb884a6d189aa41d8915bad67e"
)

V1_2_SENTINEL_BLOCK_IDS: tuple[str, str] = (
    "S1R_dev_val_s1_gru_35k_blk02",
    "S1R_dev_val_s1_tf_34k_blk01",
)

V1_2_SCOPED_RUFF_TARGETS = [
    "model_zoo/muat_lib",
    "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py",
    "milestones/scripts/modal_verify_lean_wave.py",
    "milestones/scripts/modal_muat_ablation_lane.py",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "matplotlib>=3.9.0",
        "cryptography>=42.0.0",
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
        ignore=[
            "**/__pycache__",
            "**/*.pyc",
            "**/runs/**",
            "**/related_works/**/*.pdf",
        ],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-s1r-v1-2-pilot-driver", image=image)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=True)


class S1RV12GuardError(RuntimeError):
    """Raised fail-closed when any S1-R v1.2 guard, digest, QC, or budget check fails."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_v1_2_manifest_sha256(
    manifest_v1_2: dict[str, Any],
    expected_sha256: str | None = None,
) -> str:
    body = {k: v for k, v in manifest_v1_2.items() if k != "v1_2_manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise S1RV12GuardError(
            f"Canonical v1.2 manifest body SHA {digest} != expected {expected_sha256}"
        )
    return digest


def _verify_frozen_v1_1_pins(repo_root: Path) -> dict[str, str]:
    m6 = repo_root / "milestones/06_empirical_and_open_llms"
    pins = {
        "milestones/scripts/modal_zoo1_s1r_runner.py": PINNED_V1_1_RUNNER_SHA256,
        "model_zoo/dataset_generation/zoo1_s1r_teacher_and_transport.py": (
            PINNED_V1_1_TEACHER_MODULE_SHA256
        ),
        "milestones/06_empirical_and_open_llms/zoo1_s1r_stage_a_teacher_dev_receipt.json": (
            PINNED_STAGE_A_RECEIPT_SHA256
        ),
        "milestones/06_empirical_and_open_llms/zoo1_s1r_sentinel_receipt.json": (
            PINNED_V1_1_SENTINEL_RECEIPT_SHA256
        ),
        "milestones/06_empirical_and_open_llms/zoo1_s1r_sentinel_saved_qc_companion.json": (
            PINNED_V1_1_SAVED_QC_COMPANION_SHA256
        ),
    }
    verified: dict[str, str] = {}
    for rel, exp in pins.items():
        p = repo_root / rel
        if not p.exists():
            raise S1RV12GuardError(f"Missing frozen v1.1 artifact: {rel}")
        act = _sha256_bytes(p.read_bytes())
        if act != exp:
            raise S1RV12GuardError(f"Frozen v1.1 artifact modified: {rel} {act} != {exp}")
        verified[rel] = act

    v1_1_man_p = m6 / "zoo1_s1r_manifest.json"
    v1_1_man = json.loads(v1_1_man_p.read_text(encoding="utf-8"))
    v1_1_body = {k: v for k, v in v1_1_man.items() if k != "manifest_sha256"}
    act_body = _sha256_bytes(
        json.dumps(v1_1_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if act_body != PINNED_V1_1_MANIFEST_BODY_SHA256:
        raise S1RV12GuardError(
            f"Frozen v1.1 manifest body SHA {act_body} != {PINNED_V1_1_MANIFEST_BODY_SHA256}"
        )
    verified["zoo1_s1r_manifest_canonical_body"] = act_body
    return verified


def _verify_v1_2_driver_ast(driver_path: Path) -> dict[str, int]:
    src = driver_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(driver_path))
    expected_fn_timeouts = {
        "build_v1_2_manifest_and_cpu_smoke_remote": "V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC",
        "export_v1_2_sidecar_and_interior_audit_remote": (
            "V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC"
        ),
        "train_s1r_v1_2_sentinel_block_l4": "V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC",
        "inspect_and_v1_2_qc_cached_dev_cal_cpu": (
            "V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC"
        ),
        "train_s1r_v1_2_dev_cal_block_l4": "V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC",
        "evaluate_s1r_v1_2_dev_val_and_render_report_l4": (
            "V1_2_DEV_EVAL_L4_TIMEOUT_SEC"
        ),
        "export_s1r_v1_2_dev_parity_sidecar_l4": (
            "V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC"
        ),
    }
    const_vals = {
        "V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC": V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC,
        "V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC": V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC,
        "V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC": V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC,
        "V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC": V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC,
        "V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC": V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC,
        "V1_2_DEV_EVAL_L4_TIMEOUT_SEC": V1_2_DEV_EVAL_L4_TIMEOUT_SEC,
        "V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC": V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC,
    }
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and ("vault" in arg.value or "s-c1e-sealed" in arg.value)
                ):
                    raise S1RV12GuardError(
                        f"Forbidden sealed/vault mount '{arg.value}' in pilot driver!"
                    )
        if isinstance(node, ast.FunctionDef) and node.name in expected_fn_timeouts:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "timeout" and isinstance(kw.value, ast.Name):
                            exp_name = expected_fn_timeouts[node.name]
                            if kw.value.id != exp_name:
                                raise S1RV12GuardError(
                                    f"{node.name} timeout {kw.value.id} != {exp_name}"
                                )
                            found[node.name] = const_vals[kw.value.id]
    if set(found.keys()) != set(expected_fn_timeouts.keys()):
        raise S1RV12GuardError(f"Missing AST timeout decorators: {found}")
    return found


def build_s1r_v1_2_manifest_dict(
    v1_1_manifest: dict[str, Any],
    qc_spec: dict[str, Any],
    scorer_sha256: str,
) -> dict[str, Any]:
    """Construct prospective S1-R v1.2 manifest preserving v1.1 schedule & reserves."""
    sent_blocks = sorted(V1_2_SENTINEL_BLOCK_IDS)
    sent_subjects = [
        s for s in v1_1_manifest["subjects"] if s["cluster_block_id"] in sent_blocks
    ]
    if len(sent_subjects) != 30:
        raise S1RV12GuardError(f"Expected 30 v1.2 sentinel slots, got {len(sent_subjects)}")

    manifest_v1_2: dict[str, Any] = {
        "schema_version": "muat_zoo1_s1r_v1_2_manifest_v1",
        "rung_id": "S1R",
        "protocol_version": "v1.2_prospective_margin_aware_fresh_26model_pilot",
        "inherits_420_or_330_cohort_schedule_from_v1_1_manifest_sha256": (
            PINNED_V1_1_MANIFEST_BODY_SHA256
        ),
        "escrow_withheld_reserve_sha256": PINNED_S1R_RESERVE_SHA256,
        "selected_stage_a_recipe_id": PINNED_SELECTED_RECIPE_ID,
        "stage_a_receipt_sha256": PINNED_STAGE_A_RECEIPT_SHA256,
        "v1_2_margin_qc_module_sha256": scorer_sha256,
        "preserved_v1_1_baseline": {
            "v1_1_manifest_sha256": PINNED_V1_1_MANIFEST_BODY_SHA256,
            "v1_1_runner_sha256": PINNED_V1_1_RUNNER_SHA256,
            "v1_1_teacher_module_sha256": PINNED_V1_1_TEACHER_MODULE_SHA256,
            "v1_1_sentinel_receipt_sha256": PINNED_V1_1_SENTINEL_RECEIPT_SHA256,
            "v1_1_saved_qc_companion_sha256": PINNED_V1_1_SAVED_QC_COMPANION_SHA256,
            "v1_1_sentinel_blocks": [
                "S1R_dev_val_s1_gru_35k_blk00",
                "S1R_dev_val_s1_tf_34k_blk00",
            ],
            "v1_1_disposition": (
                "PERMANENTLY_PRESERVED_HOLD_21_OF_30_SLOTS_19_OF_26_UNIQUE_WEIGHTS_"
                "UNDER_POOLED_PRESENT_TOP1_AT_V00_0P03_MARGIN_OBS024"
            ),
        },
        "v1_2_sentinel_block_ids": sent_blocks,
        "v1_2_sentinel_expected_slots": 30,
        "v1_2_sentinel_expected_fresh_unique_weights": 26,
        "v1_2_sentinel_expected_byte_identical_source_twin_pairs": 4,
        "v1_2_margin_aware_teacher_qc_spec": qc_spec,
        "prompt_bank_viewing_disclosure": {
            "U_train_3060_and_U_train_6658": {
                "rows": [24480, 53264],
                "prior_viewing_status": (
                    "VIEWED_FOR_TEACHER_TRAINING_IN_STAGE_A_AND_V1_1_BLK00"
                ),
                "used_for_teacher_training": True,
                "native_editor_evaluated": False,
            },
            "X_stage_a_holdout_720": {
                "rows": 2880,
                "prior_viewing_status": "VIEWED_IN_STAGE_A_RECIPE_SELECTION_EAF93999",
                "used_for_teacher_training": False,
                "native_editor_evaluated": False,
            },
            "X_qc_540": {
                "rows": 2160,
                "prior_viewing_status": (
                    "VIEWED_AT_TEACHER_QC_LEVEL_IN_ARCHIVED_S1_STAGE_A_BENCHMARK_AND_V1_1_BLK00"
                ),
                "used_for_teacher_training": False,
                "native_editor_evaluated": False,
            },
            "D_eval_dev_384": {
                "rows": 3072,
                "prior_viewing_status": (
                    "UNTOUCHED_IN_STAGE_A__VIEWED_ONCE_AT_TEACHER_ONLY_QC_LEVEL_ON_V1_1_BLK00_"
                    "ADC43E6E_ZERO_EDITOR_SCORES"
                ),
                "used_for_teacher_training": False,
                "native_editor_evaluated": False,
            },
            "escrow_withheld_candidate_s1_sealed_reserve": {
                "reserve_sha256": PINNED_S1R_RESERVE_SHA256,
                "candidate_families": 1536,
                "prior_viewing_status": "STRICTLY_UNVIEWED_ZERO_LOOKS_ZERO_VAULT_MOUNTS",
                "used_for_teacher_training": False,
                "native_editor_evaluated": False,
            },
        },
        "budget_authorization": {
            "pre_cosign_pilot_s1r_subcap_usd": HARD_PRE_COSIGN_S1R_SUBCAP_USD,
            "post_cosign_conditional_s1r_subcap_usd": (
                POST_COSIGN_CONDITIONAL_S1R_SUBCAP_USD
            ),
            "global_total_project_cap_usd": GLOBAL_TOTAL_PROJECT_CAP_USD,
            "pilot_2x_l4_780s_plus_30s_reservation_usd": 0.5175,
            "total_cohort_blocks": len(v1_1_manifest["independent_blocks"]),
            "total_cohort_slots": len(v1_1_manifest["subjects"]),
            "remaining_untrained_blocks_after_blk00_and_v1_2_pilot": (
                len(v1_1_manifest["independent_blocks"]) - 4
            ),
        },
        "v1_2_sentinel_subjects_30_slots": sent_subjects,
    }
    manifest_v1_2["v1_2_manifest_sha256"] = _canonical_v1_2_manifest_sha256(manifest_v1_2)
    return manifest_v1_2


def _recompute_v1_2_bank_qualification_stdlib(bank_rec: dict[str, Any]) -> bool:
    """Recompute 5 conjunctive v1.2 predicates directly from raw numeric metrics."""
    js = float(bank_rec["qc_js_divergence"])
    sib = float(bank_rec["sibling_style_d_sib"]["d_sib_8action_top1_accuracy"])
    ord_blk = bank_rec["ordinary_factual_d_pres_nonsib"]
    f234 = float(ord_blk["fact_3way_234_top1_accuracy"])
    n_non_nt = int(ord_blk["n_non_near_tie_rows"])
    n_nt = int(ord_blk["n_near_tie_rows"])
    p_js = js <= 0.035
    p_sib = sib >= 0.90
    p_f234 = f234 >= 0.90
    p_non_nt = True if n_non_nt == 0 else float(ord_blk["non_near_tie_8action_top1_accuracy"]) >= 0.90
    p_nt = True if n_nt == 0 else float(ord_blk["near_tie_mean_decision_regret"]) <= 0.010
    recomp = bool(p_js and p_sib and p_f234 and p_non_nt and p_nt)
    if bool(bank_rec.get("qualified_v1_2")) != recomp:
        raise S1RV12GuardError(
            f"Stored qualified_v1_2={bank_rec.get('qualified_v1_2')} != recomputed {recomp}!"
        )
    return recomp


def _validate_v1_2_sentinel_receipt_for_resume(
    receipt_p: Path,
    companion_p: Path,
    v1_2_manifest: dict[str, Any],
    expected_v1_2_manifest_sha: str,
    allowed_driver_shas: set[str],
    expected_scorer_sha: str,
) -> dict[str, Any]:
    """Fail-closed resume validator replaying hash-bound companion & all cost flags."""
    if not receipt_p.exists():
        raise S1RV12GuardError(f"Missing v1.2 sentinel receipt: {receipt_p}")
    if not companion_p.exists():
        raise S1RV12GuardError(f"Missing hash-bound v1.2 sentinel companion: {companion_p}")

    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    if rec.get("v1_2_manifest_sha256_verified") != expected_v1_2_manifest_sha:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt manifest SHA mismatch!")
    if str(rec.get("driver_sha256_verified", "")) not in allowed_driver_shas:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt driver SHA mismatch!")
    if rec.get("v1_2_margin_qc_module_sha256_verified") != expected_scorer_sha:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt scorer SHA mismatch!")
    if sorted(rec.get("sentinel_blocks", [])) != sorted(V1_2_SENTINEL_BLOCK_IDS):
        raise S1RV12GuardError("Cached v1.2 sentinel blocks mismatch!")
    if int(rec.get("cold_fresh_unique_models_trained", -1)) != 26:
        raise S1RV12GuardError("Cached v1.2 sentinel fresh model count != 26!")
    if int(rec.get("sentinel_total_slots", -1)) != 30:
        raise S1RV12GuardError("Cached v1.2 sentinel total slots != 30!")
    if int(rec.get("same_sign_byte_identical_source_pairs", -1)) != 4:
        raise S1RV12GuardError("Cached v1.2 sentinel twin source pairs != 4!")

    comp_raw = companion_p.read_bytes()
    act_comp_sha = _sha256_bytes(comp_raw)
    if not rec.get("v1_2_companion_sha256") or act_comp_sha != rec.get("v1_2_companion_sha256"):
        raise S1RV12GuardError(
            f"Companion SHA mismatch: {act_comp_sha} != {rec.get('v1_2_companion_sha256')}"
        )
    comp = json.loads(comp_raw.decode("utf-8"))
    if comp.get("v1_2_manifest_sha256_verified") != expected_v1_2_manifest_sha:
        raise S1RV12GuardError("Companion manifest SHA mismatch!")
    distinct_rows = comp.get("distinct_checkpoints", [])
    slot_rows = comp.get("all_30_scheduled_slots", [])
    twin_rows = comp.get("four_twin_source_mappings_and_digests", [])
    if (
        int(comp.get("distinct_checkpoint_count", -1)) != 26
        or len(distinct_rows) != 26
        or int(comp.get("scheduled_slot_count", -1)) != 30
        or len(slot_rows) != 30
        or len(twin_rows) != 4
    ):
        raise S1RV12GuardError("Companion distinct/slot/twin counts != 26/30/4!")

    man_slots_by_id = {
        str(s["subject_id"]): s for s in v1_2_manifest["v1_2_sentinel_subjects_30_slots"]
    }
    if len(man_slots_by_id) != 30:
        raise S1RV12GuardError("Manifest does not have 30 distinct sentinel slot IDs!")

    slot_digests: dict[str, str] = {}
    for sr in slot_rows:
        sid = str(sr["subject_id"])
        if sid not in man_slots_by_id:
            raise S1RV12GuardError(f"Unexpected slot ID in companion: {sid}")
        ms = man_slots_by_id[sid]
        for k in ("arch_id", "cluster_block_id", "role", "sib_id", "lineage_seed"):
            if sr.get(k) != ms.get(k):
                raise S1RV12GuardError(f"Slot {sid} field {k} mismatch vs manifest!")
        for fk in ("u", "v", "world_strength"):
            if abs(float(sr[fk]) - float(ms[fk])) > 1e-9:
                raise S1RV12GuardError(f"Slot {sid} float {fk} mismatch vs manifest!")
        d_hex = str(sr.get("checkpoint_pt_sha256", ""))
        if len(d_hex) != 64:
            raise S1RV12GuardError(f"Invalid digest length for slot {sid}!")
        slot_digests[sid] = d_hex
    if len(slot_digests) != 30:
        raise S1RV12GuardError("Companion does not cover all 30 scheduled slots!")

    recomp_agg_30 = _sha256_bytes(
        "\n".join(f"{k}:{slot_digests[k]}" for k in sorted(slot_digests)).encode("utf-8")
    )
    if (
        recomp_agg_30 != rec.get("sentinel_30slot_checkpoints_aggregate_sha256")
        or recomp_agg_30 != comp.get("sentinel_30slot_checkpoints_aggregate_sha256")
    ):
        raise S1RV12GuardError("Recomputed 30-slot aggregate checkpoint SHA-256 mismatch!")

    for tr in twin_rows:
        s0 = str(tr["low_or_first_slot_id"])
        s1 = str(tr["high_or_second_slot_id"])
        if (
            s0 == s1
            or tr.get("byte_identical_verified") is not True
            or slot_digests.get(s0) != tr.get("slot_0_pt_sha256")
            or slot_digests.get(s1) != tr.get("slot_1_pt_sha256")
            or tr.get("slot_0_pt_sha256") != tr.get("slot_1_pt_sha256")
        ):
            raise S1RV12GuardError(f"Invalid twin source pair in companion: {tr!r}")

    covered_union: set[str] = set()
    arch_counts: dict[str, dict[str, int]] = {
        "s1_gru_35k": {"u_tot": 0, "s_tot": 0, "x_u": 0, "x_s": 0, "d_u": 0, "d_s": 0},
        "s1_tf_34k": {"u_tot": 0, "s_tot": 0, "x_u": 0, "x_s": 0, "d_u": 0, "d_s": 0},
    }
    for dr in distinct_rows:
        aid = str(dr["arch_id"])
        if aid not in arch_counts:
            raise S1RV12GuardError(f"Unexpected arch_id in companion: {aid}")
        cov_ids = [str(x) for x in dr.get("covered_slot_subject_ids", [])]
        if len(cov_ids) not in (1, 2) or (covered_union & set(cov_ids)):
            raise S1RV12GuardError(f"Invalid or overlapping covered slots: {cov_ids}")
        for cid in cov_ids:
            if slot_digests.get(cid) != dr.get("checkpoint_pt_sha256"):
                raise S1RV12GuardError(f"Checkpoint digest mismatch on covered slot {cid}!")
        covered_union.update(cov_ids)
        q_x = _recompute_v1_2_bank_qualification_stdlib(dr["xqc_540_v1_2"])
        q_d = _recompute_v1_2_bank_qualification_stdlib(dr["d_eval_dev_384_v1_2"])
        ac = arch_counts[aid]
        ac["u_tot"] += 1
        ac["s_tot"] += len(cov_ids)
        if q_x:
            ac["x_u"] += 1
            ac["x_s"] += len(cov_ids)
        if q_d:
            ac["d_u"] += 1
            ac["d_s"] += len(cov_ids)

    if covered_union != set(man_slots_by_id.keys()):
        raise S1RV12GuardError("Distinct checkpoints do not partition the 30 manifest slots!")

    per_arch = rec.get("per_architecture_v1_2_qc", {})
    if sorted(per_arch.keys()) != ["s1_gru_35k", "s1_tf_34k"]:
        raise S1RV12GuardError("Cached v1.2 sentinel missing architecture keys!")
    for aid, a_blk in per_arch.items():
        ac = arch_counts[aid]
        if ac["u_tot"] != 13 or ac["s_tot"] != 15:
            raise S1RV12GuardError(f"Arch {aid} companion totals != 13 unique / 15 slots!")
        xs = int(a_blk.get("xqc_v1_2_qualified_slots", -1))
        xu = int(a_blk.get("xqc_v1_2_qualified_unique_weights", -1))
        ds = int(a_blk.get("d_eval_dev_v1_2_qualified_slots", -1))
        du = int(a_blk.get("d_eval_dev_v1_2_qualified_unique_weights", -1))
        if not (0 <= xs <= 15 and 0 <= xu <= 13 and 0 <= ds <= 15 and 0 <= du <= 13):
            raise S1RV12GuardError(
                f"Out-of-bounds slot/unique counts on {aid}: {(xs, xu, ds, du)}!"
            )
        if (xs, xu, ds, du) != (ac["x_s"], ac["x_u"], ac["d_s"], ac["d_u"]):
            raise S1RV12GuardError(
                f"Summary counts {(xs, xu, ds, du)} != companion {(ac['x_s'], ac['x_u'], ac['d_s'], ac['d_u'])}!"
            )
        if xs < 13 or xu < 12 or ds < 13 or du < 12 or a_blk.get("arch_passed_v1_2_gate") is not True:
            raise S1RV12GuardError(
                f"Cached v1.2 sentinel FAILED on {aid}; keeping sentinel in HOLD!"
            )

    if int(rec.get("sentinel_d_eval_dev_v1_2_qualified_slots", -1)) != (
        arch_counts["s1_gru_35k"]["d_s"] + arch_counts["s1_tf_34k"]["d_s"]
    ):
        raise S1RV12GuardError("Total D_eval_dev qualified slot sum mismatch!")
    if rec.get("all_architectures_pass_v1_2_85pct_qc") is not True:
        raise S1RV12GuardError("Cached v1.2 sentinel recorded QC HOLD!")
    if rec.get("pilot_within_current_2p50_s1r_subcap") is not True:
        raise S1RV12GuardError("Cached v1.2 sentinel failed $2.50 pilot sub-cap flag!")
    if rec.get("post_cosign_4p50_cost_projection_passed") is not True:
        raise S1RV12GuardError("Cached v1.2 sentinel recorded $4.50 cost projection HOLD!")

    bill_blk = rec.get("billing_after_v1_2_sentinel", {})
    s1r_spent = float(bill_blk.get("s1r_effective_spent_usd", 999.0))
    proj_rem = float(rec.get("projected_remaining_18block_train_plus_eval_usd", 999.0))
    all_time_after = float(rec.get("all_time_total_project_spent_after_pilot_usd", 999.0))
    if (
        s1r_spent <= 0.0
        or s1r_spent > HARD_PRE_COSIGN_S1R_SUBCAP_USD + 1e-9
        or proj_rem <= 0.0
        or (s1r_spent + proj_rem) > POST_COSIGN_CONDITIONAL_S1R_SUBCAP_USD + 1e-9
        or (all_time_after + proj_rem) > GLOBAL_TOTAL_PROJECT_CAP_USD + 1e-9
    ):
        raise S1RV12GuardError(
            f"Cached v1.2 sentinel failed numeric budget bounds: s1r={s1r_spent}, "
            f"proj_rem={proj_rem}, all_time={all_time_after}!"
        )
    return rec


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def build_v1_2_manifest_and_cpu_smoke_remote() -> dict[str, Any]:
    """Run Ruff, frozen-pin checks, public synthetic falsifiers, & cold-slot check."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import s_c1e_target_probs
    from model_zoo.muat_lib.s1r_v1_2_margin_qc import (
        S1R_V1_2_QC_SPEC,
        evaluate_sentinel_architecture_block_gate,
        run_public_synthetic_v1_2_margin_falsifiers,
    )

    t0 = time.perf_counter()
    repo_r = Path("/repo")

    ruff_proc = subprocess.run(
        ["ruff", "check", *V1_2_SCOPED_RUFF_TARGETS],
        cwd=repo_r,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise S1RV12GuardError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    driver_p = repo_r / "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py"
    scorer_p = repo_r / "model_zoo/muat_lib/s1r_v1_2_margin_qc.py"
    ast_timeouts = _verify_v1_2_driver_ast(driver_p)
    verified_v1_1 = _verify_frozen_v1_1_pins(repo_r)
    scorer_sha = _sha256_bytes(scorer_p.read_bytes())

    pools = generate_s1r_family_pools()
    if pools["escrow_withheld_candidate_sha256"] != PINNED_S1R_RESERVE_SHA256:
        raise S1RV12GuardError("Recomputed S1-R reserve digest mismatch!")
    v1_1_live = build_s1r_manifest(pools=pools)
    if v1_1_live["manifest_sha256"] != PINNED_V1_1_MANIFEST_BODY_SHA256:
        raise S1RV12GuardError("Recomputed v1.1 manifest digest mismatch!")

    v1_2_manifest = build_s1r_v1_2_manifest_dict(v1_1_live, S1R_V1_2_QC_SPEC, scorer_sha)

    # Public synthetic rows falsifier on BOTH X_qc_540 (2,160 rows) & D_eval_dev_384 (3,072 rows)
    # at exact v1.2 boundary source coordinate (u=0.75, v=0.00, lam=0.0, sib_id=2) and v=0.25!
    synth_by_bank: dict[str, Any] = {}
    for bank_name, seqs_np in (
        ("X_qc_540", pools["X_qc_seqs"]),
        ("D_eval_dev_384", pools["D_eval_dev_seqs"]),
    ):
        p_v00 = s_c1e_target_probs(seqs_np, 0.75, 0.00, 0.0, 2)
        p_v025 = s_c1e_target_probs(seqs_np, 0.75, 0.25, 0.80, 2)
        synth_by_bank[bank_name] = run_public_synthetic_v1_2_margin_falsifiers(
            seqs_np, p_v00, p_v025
        )

    # Verify per-architecture 13/15-slot AND 12/13-distinct-weight gate rejects 13/15 slots
    # when only 11/13 unique weights pass (e.g. 4/4 duplicated sources pass + 7/9 axes pass)
    tf_blk_subs = [
        s
        for s in v1_2_manifest["v1_2_sentinel_subjects_30_slots"]
        if s["cluster_block_id"] == "S1R_dev_val_s1_tf_34k_blk01"
    ]
    tf_uniq_ids = [
        s["subject_id"]
        for s in tf_blk_subs
        if not s["subject_id"].endswith(("_src_high_s0", "_src_high_s1"))
    ]
    assert len(tf_blk_subs) == 15 and len(tf_uniq_ids) == 13

    pass_entry = {
        "qualified_v1_2": True,
        "v1_1_historical_reference_only": {"v1_1_qualified": True},
    }
    fail_entry = {
        "qualified_v1_2": False,
        "v1_1_historical_reference_only": {"v1_1_qualified": False},
    }
    all_pass_map = {s["subject_id"]: pass_entry for s in tf_blk_subs}
    gate_all_pass = evaluate_sentinel_architecture_block_gate(
        block_id="S1R_dev_val_s1_tf_34k_blk01",
        arch_id="s1_tf_34k",
        block_subjects=tf_blk_subs,
        representative_unique_ids=tf_uniq_ids,
        xqc_v1_2_by_id=all_pass_map,
        dev_v1_2_by_id=all_pass_map,
    )
    assert gate_all_pass["arch_passed_v1_2_gate"]

    # 13/15 slots pass, 11/13 unique weights pass (fail ax00 and ax01) -> MUST REJECT!
    map_13s_11u = dict(all_pass_map)
    map_13s_11u["S1R_dev_val_s1_tf_34k_blk01_ax00"] = fail_entry
    map_13s_11u["S1R_dev_val_s1_tf_34k_blk01_ax01"] = fail_entry
    gate_13s_11u = evaluate_sentinel_architecture_block_gate(
        block_id="S1R_dev_val_s1_tf_34k_blk01",
        arch_id="s1_tf_34k",
        block_subjects=tf_blk_subs,
        representative_unique_ids=tf_uniq_ids,
        xqc_v1_2_by_id=all_pass_map,
        dev_v1_2_by_id=map_13s_11u,
    )
    assert gate_13s_11u["d_eval_dev_v1_2_qualified_slots"] == 13
    assert gate_13s_11u["d_eval_dev_v1_2_qualified_unique_weights"] == 11
    assert not gate_13s_11u["arch_passed_v1_2_gate"]

    # Failing one duplicated source pair + ax00 -> 12/15 slots & 11/13 unique -> FAIL
    map_12s_11u = dict(all_pass_map)
    map_12s_11u["S1R_dev_val_s1_tf_34k_blk01_src_low_s0"] = fail_entry
    map_12s_11u["S1R_dev_val_s1_tf_34k_blk01_src_high_s0"] = fail_entry
    map_12s_11u["S1R_dev_val_s1_tf_34k_blk01_ax00"] = fail_entry
    gate_12s = evaluate_sentinel_architecture_block_gate(
        block_id="S1R_dev_val_s1_tf_34k_blk01",
        arch_id="s1_tf_34k",
        block_subjects=tf_blk_subs,
        representative_unique_ids=tf_uniq_ids,
        xqc_v1_2_by_id=map_12s_11u,
        dev_v1_2_by_id=all_pass_map,
    )
    assert gate_12s["xqc_v1_2_qualified_slots"] == 12
    assert not gate_12s["arch_passed_v1_2_gate"]

    # Read-only check on muat-zoo1-s-c1e-dev: confirm 30/30 v1.1 blk00 files exist
    # and 0/30 v1.2 (tf_blk01 + gru_blk02) files exist prior to cold pilot!
    s_c1e_dev_vol.reload()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    blk00_present = sum(
        1
        for s in v1_1_live["subjects"]
        if s["cluster_block_id"]
        in ("S1R_dev_val_s1_gru_35k_blk00", "S1R_dev_val_s1_tf_34k_blk00")
        and (ckpt_dir / f"{s['subject_id']}.pt").exists()
    )
    v1_2_existing = sum(
        1
        for s in v1_2_manifest["v1_2_sentinel_subjects_30_slots"]
        if (ckpt_dir / f"{s['subject_id']}.pt").exists()
    )
    if blk00_present != 30:
        raise S1RV12GuardError(
            f"Expected 30 preserved v1.1 blk00 checkpoints on dev_vol, found {blk00_present}"
        )

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "ast_timeouts_verified": ast_timeouts,
        "driver_sha256": _sha256_bytes(driver_p.read_bytes()),
        "v1_2_margin_qc_module_sha256": scorer_sha,
        "frozen_v1_1_pins_verified": verified_v1_1,
        "v1_1_blk00_cached_slots_intact_on_dev_vol": blk00_present,
        "v1_2_pilot_pre_existing_slots_on_dev_vol": v1_2_existing,
        "v1_2_manifest": v1_2_manifest,
        "public_synthetic_v1_2_falsifiers": synth_by_bank,
        "sentinel_gate_boundary_checks": {
            "all_15_slots_13_unique_pass": gate_all_pass["arch_passed_v1_2_gate"],
            "slots_13_of_15_with_11_of_13_unique_rejected": (
                not gate_13s_11u["arch_passed_v1_2_gate"]
            ),
            "slots_12_of_15_rejected": not gate_12s["arch_passed_v1_2_gate"],
        },
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def train_s1r_v1_2_sentinel_block_l4(
    block_id: str,
    block_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    """Train 13 fresh A6 teachers (15 slots) for one v1.2 sentinel block on L4."""
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        evaluate_s1r_teacher_diagnostics,
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
        train_s1r_subject_with_recipe,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import s_c1e_target_probs
    from model_zoo.muat_lib.s1r_v1_2_margin_qc import (
        evaluate_sentinel_architecture_block_gate,
        score_s1r_v1_2_margin_aware_teacher_probs,
    )

    t0 = time.perf_counter()
    dev_t = torch.device("cuda")
    s_c1e_dev_vol.reload()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pools = generate_s1r_family_pools()
    tr_seqs = pools["U_train_6658_seqs"]

    by_bind: dict[str, list[dict[str, Any]]] = {}
    for s in block_subjects:
        bk = expected_s1r_subject_binding(
            s, pools["pool_digests"], selected_recipe, stage_a_sha
        )
        by_bind.setdefault(bk, []).append(s)
    if len(by_bind) != 13 or len(block_subjects) != 15:
        raise S1RV12GuardError(
            f"Block {block_id} expected 13 unique bindings & 15 slots, "
            f"got {len(by_bind)} & {len(block_subjects)}"
        )

    for s in block_subjects:
        if (ckpt_dir / f"{s['subject_id']}.pt").exists():
            raise S1RV12GuardError(
                f"Cold v1.2 pilot found pre-existing checkpoint {s['subject_id']}.pt!"
            )

    fresh_unique_trained = 0
    digests: dict[str, str] = {}
    xqc_v1_2_by_id: dict[str, dict[str, Any]] = {}
    dev_v1_2_by_id: dict[str, dict[str, Any]] = {}
    distinct_rows: list[dict[str, Any]] = []
    twin_rows: list[dict[str, Any]] = []
    rep_unique_ids: list[str] = []

    x_xqc_t = torch.from_numpy(pools["X_qc_seqs"]).long().to(dev_t)
    x_dev_t = torch.from_numpy(pools["D_eval_dev_seqs"]).long().to(dev_t)

    for bk, grp in sorted(by_bind.items(), key=lambda kv: kv[1][0]["subject_id"]):
        rep = grp[0]
        rep_id = str(rep["subject_id"])
        rep_unique_ids.append(rep_id)
        u_val = float(rep["u"])
        v_val = float(rep["v"])
        w_str = float(rep["world_strength"])
        eff_lam = 0.0 if (u_val * v_val == 0.0) else w_str
        sib_id = int(rep["sib_id"])

        mod, tr_meta = train_s1r_subject_with_recipe(
            arch_id=str(rep["arch_id"]),
            train_seqs_np=tr_seqs,
            u_val=u_val,
            v_val=v_val,
            world_strength=w_str,
            sib_id=sib_id,
            lineage_seed=int(rep["lineage_seed"]),
            recipe=selected_recipe,
            device=dev_t,
            payload_start=8,
            base_vocab_size=C5_VOCAB_SIZE,
        )
        assert mod is not None
        fresh_unique_trained += 1

        qc_xqc_v1_1 = evaluate_s1r_teacher_diagnostics(
            mod,
            pools["X_qc_seqs"],
            u_val,
            v_val,
            w_str,
            sib_id,
            dev_t,
            nuisance_orig_np=pools["nuisance_xqc_76_orig_seqs"],
            nuisance_shift_np=pools["nuisance_xqc_76_shift_seqs"],
            token_repr=str(selected_recipe["token_repr"]),
            base_vocab_size=C5_VOCAB_SIZE,
        )
        qc_dev_v1_1 = evaluate_s1r_teacher_diagnostics(
            mod,
            pools["D_eval_dev_seqs"],
            u_val,
            v_val,
            w_str,
            sib_id,
            dev_t,
            token_repr=str(selected_recipe["token_repr"]),
            base_vocab_size=C5_VOCAB_SIZE,
        )

        mod.eval()
        with torch.no_grad():
            q_xqc_np = F.softmax(mod(x_xqc_t).float(), dim=-1).cpu().numpy()
            q_dev_np = F.softmax(mod(x_dev_t).float(), dim=-1).cpu().numpy()

        p_xqc_np = s_c1e_target_probs(pools["X_qc_seqs"], u_val, v_val, eff_lam, sib_id)
        p_dev_np = s_c1e_target_probs(
            pools["D_eval_dev_seqs"], u_val, v_val, eff_lam, sib_id
        )
        v1_2_xqc = score_s1r_v1_2_margin_aware_teacher_probs(
            pools["X_qc_seqs"], p_xqc_np, q_xqc_np
        )
        v1_2_dev = score_s1r_v1_2_margin_aware_teacher_probs(
            pools["D_eval_dev_seqs"], p_dev_np, q_dev_np
        )

        cpu_sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        buf = io.BytesIO()
        torch.save(
            {
                "rung_id": "S1R",
                "arch_id": str(rep["arch_id"]),
                "binding_key": bk,
                "selected_recipe_id": str(selected_recipe["recipe_id"]),
                "stage_a_receipt_sha256": stage_a_sha,
                "training_execution": tr_meta,
                "qc_metrics": qc_xqc_v1_1,
                "untouched_d_eval_dev_qc": qc_dev_v1_1,
                "v1_2_margin_qc_xqc_540": v1_2_xqc,
                "v1_2_margin_qc_d_eval_dev_384": v1_2_dev,
                "state_dict": cpu_sd,
            },
            buf,
        )
        raw_bytes = buf.getvalue()
        d_hex = _sha256_bytes(raw_bytes)

        for sp in grp:
            sid = str(sp["subject_id"])
            fp = ckpt_dir / f"{sid}.pt"
            tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
            tmp_p.write_bytes(raw_bytes)
            os.replace(tmp_p, fp)
            digests[sid] = d_hex
            xqc_v1_2_by_id[sid] = v1_2_xqc
            dev_v1_2_by_id[sid] = v1_2_dev

        distinct_rows.append(
            {
                "arch_id": str(rep["arch_id"]),
                "binding_key": bk,
                "checkpoint_pt_sha256": d_hex,
                "cluster_block_id": block_id,
                "covered_slot_subject_ids": [str(sp["subject_id"]) for sp in grp],
                "is_duplicated_boundary_source_pair": len(grp) == 2,
                "lineage_seed": int(rep["lineage_seed"]),
                "representative_subject_id": rep_id,
                "role": str(rep["role"]),
                "sib_id": sib_id,
                "train_wall_sec": tr_meta["train_wall_sec"],
                "u": u_val,
                "v": v_val,
                "world_strength": w_str,
                "xqc_540_v1_2": v1_2_xqc,
                "d_eval_dev_384_v1_2": v1_2_dev,
                "xqc_540_nuisance_x6_pm8": qc_xqc_v1_1["nuisance_x6_plus_minus_8"],
            }
        )
        if len(grp) == 2:
            s0, s1 = grp[0], grp[1]
            twin_rows.append(
                {
                    "arch_id": str(rep["arch_id"]),
                    "cluster_block_id": block_id,
                    "role": str(rep["role"]),
                    "lineage_seed": int(rep["lineage_seed"]),
                    "sib_id": sib_id,
                    "u": u_val,
                    "v": v_val,
                    "low_or_first_slot_id": str(s0["subject_id"]),
                    "high_or_second_slot_id": str(s1["subject_id"]),
                    "slot_0_pt_sha256": digests[str(s0["subject_id"])],
                    "slot_1_pt_sha256": digests[str(s1["subject_id"])],
                    "byte_identical_verified": (
                        digests[str(s0["subject_id"])] == digests[str(s1["subject_id"])]
                    ),
                }
            )

    s_c1e_dev_vol.commit()
    eq_pairs = sum(1 for r in twin_rows if r["byte_identical_verified"])
    if eq_pairs != 2:
        raise S1RV12GuardError(f"Block {block_id} twin byte-match count {eq_pairs} != 2")

    arch_id = str(block_subjects[0]["arch_id"])
    gate_res = evaluate_sentinel_architecture_block_gate(
        block_id=block_id,
        arch_id=arch_id,
        block_subjects=block_subjects,
        representative_unique_ids=rep_unique_ids,
        xqc_v1_2_by_id=xqc_v1_2_by_id,
        dev_v1_2_by_id=dev_v1_2_by_id,
    )

    return {
        "block_id": block_id,
        "arch_id": arch_id,
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "fresh_unique_models_trained": fresh_unique_trained,
        "same_sign_byte_identical_source_pairs": eq_pairs,
        "representative_unique_weight_ids": rep_unique_ids,
        "arch_gate_result": gate_res,
        "digests": digests,
        "xqc_v1_2_by_id": xqc_v1_2_by_id,
        "dev_v1_2_by_id": dev_v1_2_by_id,
        "distinct_rows": distinct_rows,
        "twin_rows": twin_rows,
    }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def export_v1_2_sidecar_and_interior_audit_remote(
    real_receipt_bytes: bytes,
    real_companion_bytes: bytes,
    v1_2_manifest: dict[str, Any],
    current_driver_sha: str,
) -> dict[str, Any]:
    """Verify 7-case resume guard, reserve/control errata, & interior joint-row Ask mass."""
    import copy
    import sys
    import tempfile

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        _build_arch_for_recipe,
        build_s1r_manifest,
        canonical_c5_family_keys_from_seqs,
        generate_s1r_family_pools,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        classify_s_c1e_subdomain,
        s_c1e_target_probs,
    )
    from model_zoo.muat_lib.harness.report_gen import (
        JsonBoundColumn,
        render_json_bound_markdown_table,
        verify_markdown_repo_hygiene,
        verify_markdown_table_against_json,
    )
    from model_zoo.muat_lib.s1r_v1_2_margin_qc import (
        score_s1r_v1_2_margin_aware_teacher_probs,
    )

    t0 = time.perf_counter()
    repo_r = Path("/repo")
    ruff_proc = subprocess.run(
        ["ruff", "check", *V1_2_SCOPED_RUFF_TARGETS],
        cwd=repo_r,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise S1RV12GuardError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    allowed_drivers = {PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256, current_driver_sha}
    real_rec = json.loads(real_receipt_bytes.decode("utf-8"))
    real_comp = json.loads(real_companion_bytes.decode("utf-8"))

    # 1. Resume-cache validator positive check + 7 adversarial rejection checks
    guard_checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        rec_p = tp / "rec.json"
        comp_p = tp / "comp.json"
        rec_p.write_bytes(real_receipt_bytes)
        comp_p.write_bytes(real_companion_bytes)

        _ = _validate_v1_2_sentinel_receipt_for_resume(
            rec_p,
            comp_p,
            v1_2_manifest,
            PINNED_V1_2_MANIFEST_BODY_SHA256,
            allowed_drivers,
            PINNED_V1_2_SCORER_SHA256,
        )
        guard_checks["real_pilot_receipt_and_companion_accepted"] = True

        def _expect_reject(tag: str, mod_rec: dict[str, Any], mod_comp: dict[str, Any] | None) -> None:
            r_tmp = tp / f"rec_{tag}.json"
            c_tmp = tp / f"comp_{tag}.json"
            if mod_comp is not None:
                c_bytes = (json.dumps(mod_comp, indent=2, sort_keys=True) + "\n").encode("utf-8")
                c_tmp.write_bytes(c_bytes)
            elif c_tmp.exists():
                c_tmp.unlink()
            r_tmp.write_text(json.dumps(mod_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            try:
                _validate_v1_2_sentinel_receipt_for_resume(
                    r_tmp,
                    c_tmp,
                    v1_2_manifest,
                    PINNED_V1_2_MANIFEST_BODY_SHA256,
                    allowed_drivers,
                    PINNED_V1_2_SCORER_SHA256,
                )
            except S1RV12GuardError:
                guard_checks[tag] = True
                return
            raise S1RV12GuardError(f"Resume validator FAILED to reject adversarial case {tag}!")

        # Case A: Astra's fabricated 99/13 summary with no companion & pilot_within_2p50=False
        fab_a = copy.deepcopy(real_rec)
        fab_a["pilot_within_current_2p50_s1r_subcap"] = False
        fab_a["per_architecture_v1_2_qc"]["s1_tf_34k"][
            "d_eval_dev_v1_2_qualified_unique_weights"
        ] = 99
        _expect_reject("reject_fabricated_99_of_13_no_companion_subcap_false", fab_a, None)

        # Case B: 99/13 summary even WITH valid companion present
        fab_b = copy.deepcopy(real_rec)
        fab_b["per_architecture_v1_2_qc"]["s1_tf_34k"][
            "d_eval_dev_v1_2_qualified_unique_weights"
        ] = 99
        _expect_reject("reject_fabricated_99_of_13_with_companion", fab_b, real_comp)

        # Case C: Missing companion file on otherwise valid summary
        _expect_reject("reject_missing_companion_file", copy.deepcopy(real_rec), None)

        # Case D: Tampered companion content with un-updated SHA in receipt
        tampered_c = copy.deepcopy(real_comp)
        tampered_c["distinct_checkpoints"][0]["train_wall_sec"] = 999.0
        _expect_reject("reject_tampered_companion_sha_mismatch", copy.deepcopy(real_rec), tampered_c)

        # Case E: pilot_within_current_2p50_s1r_subcap=False
        fab_e = copy.deepcopy(real_rec)
        fab_e["pilot_within_current_2p50_s1r_subcap"] = False
        _expect_reject("reject_pilot_subcap_2p50_false", fab_e, real_comp)

        # Case F: Numeric S1-R + remaining projection > $4.50
        fab_f = copy.deepcopy(real_rec)
        fab_f["projected_remaining_18block_train_plus_eval_usd"] = 3.20
        _expect_reject("reject_numeric_4p50_projection_exceeded", fab_f, real_comp)

        # Case G: 13/15 slots pass (all 4 duplicated sources + 9 others) but only 11/13 unique pass
        comp_11u = copy.deepcopy(real_comp)
        rec_11u = copy.deepcopy(real_rec)
        tf_ax_failed = 0
        for dr in comp_11u["distinct_checkpoints"]:
            if dr["arch_id"] == "s1_tf_34k" and dr["role"] == "block_axes_cal" and tf_ax_failed < 2:
                dr["d_eval_dev_384_v1_2"]["ordinary_factual_d_pres_nonsib"][
                    "near_tie_mean_decision_regret"
                ] = 0.015
                dr["d_eval_dev_384_v1_2"]["qualified_v1_2"] = False
                tf_ax_failed += 1
        rec_11u["per_architecture_v1_2_qc"]["s1_tf_34k"]["d_eval_dev_v1_2_qualified_slots"] = 13
        rec_11u["per_architecture_v1_2_qc"]["s1_tf_34k"][
            "d_eval_dev_v1_2_qualified_unique_weights"
        ] = 11
        c11_bytes = (json.dumps(comp_11u, indent=2, sort_keys=True) + "\n").encode("utf-8")
        rec_11u["v1_2_companion_sha256"] = _sha256_bytes(c11_bytes)
        _expect_reject("reject_13_slots_with_11_of_13_unique_weights", rec_11u, comp_11u)

        # Case H: Tampered qualified_v1_2=True when raw near_tie_mean_decision_regret=0.015 > 0.010
        comp_lie = copy.deepcopy(real_comp)
        rec_lie = copy.deepcopy(real_rec)
        comp_lie["distinct_checkpoints"][0]["d_eval_dev_384_v1_2"][
            "ordinary_factual_d_pres_nonsib"
        ]["near_tie_mean_decision_regret"] = 0.015
        c_lie_bytes = (json.dumps(comp_lie, indent=2, sort_keys=True) + "\n").encode("utf-8")
        rec_lie["v1_2_companion_sha256"] = _sha256_bytes(c_lie_bytes)
        _expect_reject("reject_boolean_true_with_failing_raw_regret", rec_lie, comp_lie)

    # 2. Public reserve clarification (768 canonical families x 8 = 6,144 rows)
    pools = generate_s1r_family_pools()
    res_seqs = pools["escrow_withheld_candidate_seqs"]
    res_fams = canonical_c5_family_keys_from_seqs(res_seqs)
    assert res_seqs.shape == (6144, 12) and len(res_fams) == 768

    # 3. Normalized 1.00-mass fact-blind control (0.16 each on {2,3,4} on ordinary rows)
    norm_controls: dict[str, Any] = {}
    for bank_name, seqs_np in (
        ("X_qc_540", pools["X_qc_seqs"]),
        ("D_eval_dev_384", pools["D_eval_dev_seqs"]),
    ):
        p_v00 = s_c1e_target_probs(seqs_np, 0.75, 0.00, 0.0, 2).astype(np.float64)
        sub_dom = classify_s_c1e_subdomain(seqs_np)
        m_ord = sub_dom == 2
        q_norm = p_v00.copy()
        # Total factual {2,3,4} mass on ordinary rows is 0.47 + 0.005 + 0.005 = 0.48 -> 0.16 each
        q_norm[m_ord, 2:5] = 0.16
        max_row_sum_err = float(np.max(np.abs(np.sum(q_norm, axis=1) - 1.0)))
        assert max_row_sum_err < 1e-6
        sc_norm = score_s1r_v1_2_margin_aware_teacher_probs(seqs_np, p_v00, q_norm)
        assert sc_norm["qualified_v1_2"] is False
        norm_controls[bank_name] = {
            "max_abs_row_mass_deviation_from_1": max_row_sum_err,
            "ordinary_row_action_234_probs_each": 0.16,
            "ordinary_row_hedge_action_5_prob": 0.50,
            "ordinary_row_other_4_actions_sum": 0.02,
            "ordinary_row_total_mass": 1.0,
            "v1_2_score": sc_norm,
        }

    # 4. Synthetic scope verification: lambda=0 target law passes v1.2 on all 30 subjects
    synth_zero_lam_interiors: list[dict[str, Any]] = []
    synth_zero_lam_pass_count = 0
    for s in v1_2_manifest["v1_2_sentinel_subjects_30_slots"]:
        u_v, v_v, w_v, sb = (
            float(s["u"]),
            float(s["v"]),
            float(s["world_strength"]),
            int(s["sib_id"]),
        )
        eff_l = 0.0 if (u_v * v_v == 0.0) else w_v
        p_true = s_c1e_target_probs(pools["D_eval_dev_seqs"], u_v, v_v, eff_l, sb)
        q_zero_l = s_c1e_target_probs(pools["D_eval_dev_seqs"], u_v, v_v, 0.0, sb)
        sc_zl = score_s1r_v1_2_margin_aware_teacher_probs(
            pools["D_eval_dev_seqs"], p_true, q_zero_l
        )
        if sc_zl["qualified_v1_2"]:
            synth_zero_lam_pass_count += 1
        if s["role"] == "block_oneshot_05_05":
            synth_zero_lam_interiors.append(
                {
                    "subject_id": s["subject_id"],
                    "world_strength": w_v,
                    "d_eval_dev_all_row_js_when_lambda_zero": sc_zl["qc_js_divergence"],
                    "qualified_v1_2": sc_zl["qualified_v1_2"],
                }
            )
    assert synth_zero_lam_pass_count == 30

    # 5. Descriptive zero-retraining interior joint-row Ask-mass diagnostic on saved dev checkpoints
    # Covers ALL 4 fresh v1.2 interiors (gru_blk02 + tf_blk01) AND ALL 4 cached v1.1 blk00 interiors!
    s_c1e_dev_vol.reload()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    v1_1_man = build_s1r_manifest(pools=pools)
    target_blocks = (
        "S1R_dev_val_s1_gru_35k_blk02",
        "S1R_dev_val_s1_tf_34k_blk01",
        "S1R_dev_val_s1_gru_35k_blk00",
        "S1R_dev_val_s1_tf_34k_blk00",
    )
    interior_subs = [
        s
        for s in v1_1_man["subjects"]
        if s["cluster_block_id"] in target_blocks and s["role"] == "block_oneshot_05_05"
    ]
    assert len(interior_subs) == 8

    dev_seqs = pools["D_eval_dev_seqs"]
    xqc_seqs = pools["X_qc_seqs"]
    penc_seqs = pools["P_enc_seqs"]
    diag32_idx = np.asarray(pools["disclosed_diag32_indices"], dtype=np.int64)

    m_joint_dev = classify_s_c1e_subdomain(dev_seqs) == 0
    m_joint_xqc = classify_s_c1e_subdomain(xqc_seqs) == 0
    m_joint_penc = classify_s_c1e_subdomain(penc_seqs) == 0
    n_joint_xqc = int(np.sum(m_joint_xqc))
    assert int(np.sum(m_joint_dev)) == 768 and n_joint_xqc > 0
    assert int(np.sum(m_joint_penc)) == 48 and diag32_idx.shape[0] == 32

    x_dev_t = torch.from_numpy(dev_seqs).long()
    x_xqc_t = torch.from_numpy(xqc_seqs).long()
    x_penc_t = torch.from_numpy(penc_seqs).long()

    def _js_rows(p_arr: np.ndarray, q_arr: np.ndarray) -> float:
        p_c = np.clip(p_arr, 1e-15, 1.0)
        q_c = np.clip(q_arr, 1e-15, 1.0)
        m_c = 0.5 * (p_c + q_c)
        kl_pm = np.sum(p_c * (np.log(p_c) - np.log(m_c)), axis=1)
        kl_qm = np.sum(q_c * (np.log(q_c) - np.log(m_c)), axis=1)
        return float(np.mean(0.5 * (kl_pm + kl_qm)))

    interior_rows: list[dict[str, Any]] = []
    by_blk_interiors: dict[str, list[dict[str, Any]]] = {}
    for s in sorted(interior_subs, key=lambda r: (r["cluster_block_id"], r["subject_id"])):
        sid = str(s["subject_id"])
        pt_p = ckpt_dir / f"{sid}.pt"
        if not pt_p.exists():
            raise S1RV12GuardError(f"Expected cached interior checkpoint missing: {pt_p}")
        raw_pt = pt_p.read_bytes()
        pt_sha = _sha256_bytes(raw_pt)
        ckpt = torch.load(io.BytesIO(raw_pt), map_location="cpu", weights_only=False)
        mod = _build_arch_for_recipe(str(s["arch_id"]), C5_VOCAB_SIZE)
        mod.load_state_dict(ckpt["state_dict"])
        mod.eval()
        with torch.no_grad():
            q_dev = F.softmax(mod(x_dev_t).float(), dim=-1).numpy()
            q_xqc = F.softmax(mod(x_xqc_t).float(), dim=-1).numpy()
            q_penc = F.softmax(mod(x_penc_t).float(), dim=-1).numpy()

        u_v, v_v, lam_v, sb = (
            float(s["u"]),
            float(s["v"]),
            float(s["world_strength"]),
            int(s["sib_id"]),
        )
        p_true_dev = s_c1e_target_probs(dev_seqs, u_v, v_v, lam_v, sb)
        p_zero_dev = s_c1e_target_probs(dev_seqs, u_v, v_v, 0.0, sb)

        t_ask_true = float(0.50 + 0.25 * (u_v - v_v) + 0.25 * lam_v * u_v * v_v)
        t_ask_zero = float(0.50 + 0.25 * (u_v - v_v))

        q_ask_dev = float(np.mean(q_dev[m_joint_dev, 0] + q_dev[m_joint_dev, 1]))
        q_ask_xqc = float(np.mean(q_xqc[m_joint_xqc, 0] + q_xqc[m_joint_xqc, 1]))
        q_ask_penc48 = float(np.mean(q_penc[m_joint_penc, 0] + q_penc[m_joint_penc, 1]))
        q_ask_diag32 = float(np.mean(q_penc[diag32_idx, 0] + q_penc[diag32_idx, 1]))

        # Implied lambda_hat at (u=0.5, v=0.5): p_Ask = 0.50 + 0.0625 * lambda
        lam_hat_dev = (q_ask_dev - t_ask_zero) / (0.25 * u_v * v_v)
        row_out = {
            "cohort_pilot": (
                "v1.2_fresh_pilot"
                if s["cluster_block_id"] in V1_2_SENTINEL_BLOCK_IDS
                else "v1.1_blk00_cached"
            ),
            "subject_id": sid,
            "arch_id": str(s["arch_id"]),
            "cluster_block_id": str(s["cluster_block_id"]),
            "checkpoint_pt_sha256_12": pt_sha[:12],
            "u": u_v,
            "v": v_v,
            "true_world_lambda": round(lam_v, 6),
            "target_true_lambda_joint_p_ask": round(t_ask_true, 6),
            "counterfactual_zero_lambda_joint_p_ask": round(t_ask_zero, 6),
            "d_eval_dev_768_joint_mean_p_ask": round(q_ask_dev, 6),
            "xqc_n_joint_rows": n_joint_xqc,
            "xqc_joint_mean_p_ask": round(q_ask_xqc, 6),
            "penc_48_joint_mean_p_ask": round(q_ask_penc48, 6),
            "diag32_joint_mean_p_ask": round(q_ask_diag32, 6),
            "d_eval_dev_abs_err_vs_true_lambda": round(abs(q_ask_dev - t_ask_true), 6),
            "d_eval_dev_abs_err_vs_zero_lambda": round(abs(q_ask_dev - t_ask_zero), 6),
            "d_eval_dev_implied_lambda_hat": round(lam_hat_dev, 6),
            "d_eval_dev_joint_js_vs_true_lambda": round(
                _js_rows(p_true_dev[m_joint_dev], q_dev[m_joint_dev]), 6
            ),
            "d_eval_dev_joint_js_vs_zero_lambda": round(
                _js_rows(p_zero_dev[m_joint_dev], q_dev[m_joint_dev]), 6
            ),
        }
        interior_rows.append(row_out)
        by_blk_interiors.setdefault(str(s["cluster_block_id"]), []).append(row_out)

    within_block_pairs: list[dict[str, Any]] = []
    for blk_id, items in sorted(by_blk_interiors.items()):
        low_r = next(r for r in items if r["subject_id"].endswith("_os05_low"))
        high_r = next(r for r in items if r["subject_id"].endswith("_os05_high"))
        within_block_pairs.append(
            {
                "cluster_block_id": blk_id,
                "arch_id": low_r["arch_id"],
                "lambda_low": low_r["true_world_lambda"],
                "lambda_high": high_r["true_world_lambda"],
                "target_delta_p_ask_high_minus_low": round(
                    high_r["target_true_lambda_joint_p_ask"]
                    - low_r["target_true_lambda_joint_p_ask"],
                    6,
                ),
                "measured_d_eval_dev_delta_p_ask_high_minus_low": round(
                    high_r["d_eval_dev_768_joint_mean_p_ask"]
                    - low_r["d_eval_dev_768_joint_mean_p_ask"],
                    6,
                ),
                "measured_diag32_delta_p_ask_high_minus_low": round(
                    high_r["diag32_joint_mean_p_ask"] - low_r["diag32_joint_mean_p_ask"],
                    6,
                ),
            }
        )

    sidecar_doc = {
        "schema_version": "muat_zoo1_s1r_v1_2_sidecar_errata_and_interior_audit_v1",
        "bound_v1_2_manifest_sha256": PINNED_V1_2_MANIFEST_BODY_SHA256,
        "bound_v1_2_scorer_sha256": PINNED_V1_2_SCORER_SHA256,
        "bound_cold_pilot_driver_sha256": PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256,
        "patched_resume_validator_driver_sha256": current_driver_sha,
        "bound_v1_2_sentinel_receipt_sha256": _sha256_bytes(real_receipt_bytes),
        "bound_v1_2_sentinel_companion_sha256": _sha256_bytes(real_companion_bytes),
        "zero_retraining_executed": True,
        "zero_sealed_or_vault_touches": True,
        "s1r_public_withheld_reserve_clarification": {
            "reserve_sha256": PINNED_S1R_RESERVE_SHA256,
            "canonical_payload_families_count": len(res_fams),
            "rows_per_canonical_family": 8,
            "total_reserve_rows": int(res_seqs.shape[0]),
            "sealed_eval_draw_intact_8row_families": 384,
            "sealed_eval_draw_rows": 3072,
            "note": (
                "Each disjoint S1..S6 rung reserve in generate_s_c1e_global_family_pools "
                "contains 768 canonical families x 8 counterbalanced rows = 6,144 rows "
                "(1,536 in v1_2_manifest prompt_bank_viewing_disclosure was archived S1's "
                "legacy family count before the 6-rung disjoint split)."
            ),
        },
        "normalized_fact_blind_0p16_each_control": norm_controls,
        "resume_cache_validator_8_scenario_audit": guard_checks,
        "synthetic_zero_lambda_target_law_scope_check": {
            "scheduled_30_subjects_passing_when_lambda_replaced_by_zero": (
                synth_zero_lam_pass_count
            ),
            "four_v1_2_interiors_d_eval_js_when_lambda_zero": synth_zero_lam_interiors,
            "scope_statement": (
                "The frozen v1.2 screen certifies out-of-family ordinary/sibling policy and "
                "near-tie decision regret; because D_joint is 25% of prompts and |0.0625*lambda| "
                "<= 0.0625 at (0.5, 0.5), interaction strength learning is measured separately "
                "by the descriptive joint-row Ask-mass diagnostic below."
            ),
        },
        "descriptive_interior_joint_row_ask_mass_diagnostic": {
            "eight_dev_interiors_v1_2_and_v1_1_blk00": interior_rows,
            "within_block_high_minus_low_pairs": within_block_pairs,
        },
    }

    # Programmatically render & round-trip verify JSON-bound tables for ZOO1_S1R_V1_2_SENTINEL_REPORT.md
    arch_table_rows = [
        real_rec["per_architecture_v1_2_qc"]["s1_tf_34k"],
        real_rec["per_architecture_v1_2_qc"]["s1_gru_35k"],
    ]
    arch_cols = [
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Block ID", "block_id", "`{}`"),
        JsonBoundColumn("Slots", "scheduled_slots"),
        JsonBoundColumn("Unique", "unique_weights"),
        JsonBoundColumn("X_qc v1.2 Slots", "xqc_v1_2_qualified_slots"),
        JsonBoundColumn("X_qc v1.2 Unique", "xqc_v1_2_qualified_unique_weights"),
        JsonBoundColumn("D_eval v1.2 Slots", "d_eval_dev_v1_2_qualified_slots"),
        JsonBoundColumn("D_eval v1.2 Unique", "d_eval_dev_v1_2_qualified_unique_weights"),
        JsonBoundColumn("Gate Pass", "arch_passed_v1_2_gate"),
    ]
    arch_md = render_json_bound_markdown_table(arch_table_rows, arch_cols)
    _ = verify_markdown_table_against_json(arch_md, arch_table_rows, arch_cols)

    ckpt_rows_flat: list[dict[str, Any]] = []
    for idx_c, dr in enumerate(real_comp["distinct_checkpoints"], start=1):
        ord_d = dr["d_eval_dev_384_v1_2"]["ordinary_factual_d_pres_nonsib"]
        nt_reg = ord_d["near_tie_mean_decision_regret"]
        ckpt_rows_flat.append(
            {
                "idx": idx_c,
                "arch_id": dr["arch_id"],
                "subject_id": dr["representative_subject_id"],
                "slots": len(dr["covered_slot_subject_ids"]),
                "role": dr["role"],
                "u": dr["u"],
                "v": dr["v"],
                "lam": dr["world_strength"],
                "pt12": dr["checkpoint_pt_sha256"][:12],
                "xqc_js": dr["xqc_540_v1_2"]["qc_js_divergence"],
                "dev_js": dr["d_eval_dev_384_v1_2"]["qc_js_divergence"],
                "dev_f234": ord_d["fact_3way_234_top1_accuracy"],
                "dev_sib": dr["d_eval_dev_384_v1_2"]["sibling_style_d_sib"][
                    "d_sib_8action_top1_accuracy"
                ],
                "dev_nt_reg": -1.0 if nt_reg is None else float(nt_reg),
                "dev_qual": dr["d_eval_dev_384_v1_2"]["qualified_v1_2"],
            }
        )
    ckpt_cols = [
        JsonBoundColumn("#", "idx"),
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Representative Subject ID", "subject_id", "`{}`"),
        JsonBoundColumn("Slots", "slots"),
        JsonBoundColumn("u", "u", "{:.2f}"),
        JsonBoundColumn("v", "v", "{:.2f}"),
        JsonBoundColumn("lambda", "lam", "{:.6f}"),
        JsonBoundColumn("pt SHA-12", "pt12", "`{}`"),
        JsonBoundColumn("X_qc JS", "xqc_js", "{:.6f}"),
        JsonBoundColumn("D_eval JS", "dev_js", "{:.6f}"),
        JsonBoundColumn("D_eval fact234", "dev_f234", "{:.6f}"),
        JsonBoundColumn("D_eval D_sib", "dev_sib", "{:.6f}"),
        JsonBoundColumn("Near-Tie Regret (-1=N/A)", "dev_nt_reg", "{:.6f}"),
        JsonBoundColumn("v1.2 Qual", "dev_qual"),
    ]
    ckpt_md = render_json_bound_markdown_table(ckpt_rows_flat, ckpt_cols)
    _ = verify_markdown_table_against_json(ckpt_md, ckpt_rows_flat, ckpt_cols)

    twin_cols = [
        JsonBoundColumn("Block ID", "cluster_block_id", "`{}`"),
        JsonBoundColumn("Low Slot ID", "low_or_first_slot_id", "`{}`"),
        JsonBoundColumn("High Slot ID", "high_or_second_slot_id", "`{}`"),
        JsonBoundColumn("u", "u", "{:.2f}"),
        JsonBoundColumn("v", "v", "{:.2f}"),
        JsonBoundColumn("sib", "sib_id"),
        JsonBoundColumn("Exact Matching .pt SHA-256", "slot_0_pt_sha256", "`{}`"),
        JsonBoundColumn("Byte-Identical", "byte_identical_verified"),
    ]
    twin_md = render_json_bound_markdown_table(
        real_comp["four_twin_source_mappings_and_digests"], twin_cols
    )
    _ = verify_markdown_table_against_json(
        twin_md, real_comp["four_twin_source_mappings_and_digests"], twin_cols
    )

    int_cols = [
        JsonBoundColumn("Pilot", "cohort_pilot", "`{}`"),
        JsonBoundColumn("Subject ID", "subject_id", "`{}`"),
        JsonBoundColumn("True lambda", "true_world_lambda", "{:.6f}"),
        JsonBoundColumn("Target pAsk(lam)", "target_true_lambda_joint_p_ask", "{:.6f}"),
        JsonBoundColumn("Target pAsk(0)", "counterfactual_zero_lambda_joint_p_ask", "{:.6f}"),
        JsonBoundColumn("D_eval Joint pAsk", "d_eval_dev_768_joint_mean_p_ask", "{:.6f}"),
        JsonBoundColumn("diag32 Joint pAsk", "diag32_joint_mean_p_ask", "{:.6f}"),
        JsonBoundColumn("Abs Err vs lam", "d_eval_dev_abs_err_vs_true_lambda", "{:.6f}"),
        JsonBoundColumn("Abs Err vs 0", "d_eval_dev_abs_err_vs_zero_lambda", "{:.6f}"),
        JsonBoundColumn("Implied lam_hat", "d_eval_dev_implied_lambda_hat", "{:.6f}"),
    ]
    int_md = render_json_bound_markdown_table(interior_rows, int_cols)
    _ = verify_markdown_table_against_json(int_md, interior_rows, int_cols)

    report_md = "\n".join(
        [
            "# `M6-02B` (`S1-R v1.2`: `~34K`) Fresh 26-Model Margin-Aware Cold Teacher Pilot Report (`30/30` Slots, `26/26` Distinct Checkpoints Passed)",
            "",
            "- **Pilot Disposition:** **`FRESH COLD SENTINEL PASSED 100% (`30/30` Scheduled Slots, `26/26` Fresh Distinct Checkpoints on BOTH `X_qc_540` & `D_eval_dev_384`; `$1.669654 <= $2.50` Pilot Cap; `$1.669654 + $2.744452 = $4.414106 <= $4.50` Full-Rung Projection — Submitted to Astra for Independent Replay to Unlock `$4.50` Cohort Allowance)`**",
            "- **Preserved `v1.1` Baseline:** [zoo1_s1r_sentinel_receipt.json](zoo1_s1r_sentinel_receipt.json) (`adc43e6eb05e440ae505c3531d3e7152b2268b1b941dd1b081a8b2425ae96373`) and [zoo1_s1r_sentinel_saved_qc_companion.json](zoo1_s1r_sentinel_saved_qc_companion.json) (`a6467cdeecc2cb627101712b683551631a170b0ea5a1b9bc18f0bb1bac11a28c`) remain permanently untouched in `HOLD` (`OBS-024`, `[SCALE-REGIME-FAIL]`).",
            "- **Cryptographic Provenance & Co-Signed Bindings (`fb82bedd6177d8dfbf14c6f886453f4076edc48a`):**",
            f"  - **Cold Pilot Modal Execution App (`2` Parallel L4 Workers):** `{real_rec['modal_app_id']}` (`{real_rec['summed_gpu_elapsed_sec']}s` summed L4 GPU, `{real_rec['cold_sec_per_unique_model']}s/model`)",
            f"  - **Immutable First Pilot Receipt:** [zoo1_s1r_v1_2_sentinel_receipt.json](zoo1_s1r_v1_2_sentinel_receipt.json) — SHA-256 **`{_sha256_bytes(real_receipt_bytes)}`**",
            f"  - **Hash-Bound 26-Checkpoint / 30-Slot Companion:** [zoo1_s1r_v1_2_sentinel_companion.json](zoo1_s1r_v1_2_sentinel_companion.json) — SHA-256 **`{_sha256_bytes(real_companion_bytes)}`**",
            f"  - **`30`-Slot Checkpoint Aggregate SHA-256 (`muat-zoo1-s-c1e-dev:/s1r_checkpoints/`):** **`{real_rec['sentinel_30slot_checkpoints_aggregate_sha256']}`** (`26` cold models + `4/4` byte-identical boundary source twins)",
            f"  - **Co-Signed Manifest, Scorer, & Cold-Pilot Driver Pins:** [zoo1_s1r_v1_2_manifest.json](zoo1_s1r_v1_2_manifest.json) (`{PINNED_V1_2_MANIFEST_BODY_SHA256}`), [s1r_v1_2_margin_qc.py](../../model_zoo/muat_lib/s1r_v1_2_margin_qc.py) (`{PINNED_V1_2_SCORER_SHA256}`), cold-pilot driver `58e40c473c71b6ec2360bdbb6a881090301ce004d2f812fcd2964b652fb2ce27` (hardened resume-validator driver `{current_driver_sha}`), and [zoo1_s1r_v1_2_sidecar_errata.json](zoo1_s1r_v1_2_sidecar_errata.json)",
            "",
            "---",
            "",
            "## 1. Per-Architecture `v1.2` Qualification Summary (`>= 13/15` Slots AND `>= 12/13` Unique Weights on Both Banks)",
            "",
            arch_md,
            "",
            "---",
            "",
            "## 2. Complete `26`-Row Fresh Distinct Checkpoint Table (JSON-Bound to `zoo1_s1r_v1_2_sentinel_companion.json`)",
            "",
            ckpt_md,
            "",
            "---",
            "",
            "## 3. Four Byte-Identical Boundary Source Twin Mappings (`4 / 4` Verified at `(u=0.75, v=0.00)`)",
            "",
            twin_md,
            "",
            "---",
            "",
            "## 4. Descriptive Interior Joint-Row Ask-Mass Diagnostic (`D_joint` `p_Ask` vs. True `lambda` & `lambda = 0` Counterfactual)",
            "",
            "Separate from the frozen `v1.2` ordinary/sibling teacher gate (which synthetic `lambda = 0` target laws can pass because `D_joint` is `25%` of prompts and `|0.0625 * lambda| <= 0.0625` at `(0.50, 0.50)`), the table below reports measured `p_Ask = q_0 + q_1` on `D_joint` rows across all `4` fresh `v1.2` interiors (`gru_blk02`, `tf_blk01`) and all `4` cached `v1.1` `blk00` interiors (`0` retraining, read-only `muat-zoo1-s-c1e-dev`):",
            "",
            int_md,
            "",
            "---",
            "",
            "## 5. Sidecar Errata, Resume-Validator Hardening, & Billing Accounting",
            "",
            "1. **Public Reserve Row Count & Normalized Fact-Blind Control ([zoo1_s1r_v1_2_sidecar_errata.json](zoo1_s1r_v1_2_sidecar_errata.json)):**",
            "   - `S1-R`'s disjoint public withheld reserve (`8091dbe6...`) comprises **`768` canonical payload families `x 8 = 6,144` rows** (from which `384` intact 8-row families = `3,072` rows are drawn at evaluation; `1,536` was archived `S1`'s pre-split count).",
            "   - Equalizing ordinary-row factual `{2, 3, 4}` mass `0.48` to **`0.16` each** (`0.50` hedge + `3 x 0.16` facts + `4 x 0.005` others = **`1.000000` exact row mass**) yields the identical failing outcome (`qualified_v1_2 = false` on both `X_qc_540` and `D_eval_dev_384`).",
            "2. **Resume-Cache Validator (`8/8` Scenarios Verified):** `_validate_v1_2_sentinel_receipt_for_resume` now replays the hash-bound companion (`ab7c53de...`), recomputes all 5 numeric `v1.2` predicates per checkpoint, enforces `0 <= slots <= 15` and `0 <= unique <= 13` (`>= 13/15` and `>= 12/13`), and checks `pilot_within_current_2p50_s1r_subcap == true`, `post_cosign_4p50_cost_projection_passed == true`, and numeric `$2.50 / $4.50 / $50.00` bounds (rejecting fabricated `99/13`, missing/tampered companions, `13/15` with `11/13` unique, and boolean/metric mismatches).",
            "3. **Post-Pilot Billing Summary (`zoo1_s1r_billing_ledger.json`):**",
            f"   - Reconciled `S1-R` effective spend (including external review apps `ap-LPFKggHl7oCEa8cktFyyIO`, `ap-7lHodJH5BxR0anVEJJvuUw`, `ap-gMvB8STt9Rn1tqZYB7D71R`, `ap-bGNhLwHKvLTtaeEu96d54Z`, `ap-tnvX23nyozFcSBEZ0EgjXB`, `ap-mSA5ZM8syAaRcclNhNJ1rm`, `ap-siTihGqMVk7R8kh052lRvn` booked once per ID): **`${real_rec['billing_after_v1_2_sentinel']['s1r_effective_spent_usd']:.6f} <= $2.50`**.",
            f"   - Remaining `18` untrained blocks (`234` unique models) + evaluation projection: **`${real_rec['projected_remaining_18block_train_plus_eval_usd']:.6f}`** (projected cumulative `S1-R` **`${real_rec['billing_after_v1_2_sentinel']['s1r_effective_spent_usd'] + real_rec['projected_remaining_18block_train_plus_eval_usd']:.6f} <= $4.50`**; all-time project spend **`${real_rec['all_time_total_project_spent_after_pilot_usd']:.6f} <= $50.00`**).",
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp_md_dir:
        tmp_rep = Path(tmp_md_dir) / "ZOO1_S1R_V1_2_SENTINEL_REPORT.md"
        tmp_rep.write_text(report_md, encoding="utf-8")
        _ = verify_markdown_repo_hygiene([tmp_rep])

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "sidecar_doc": sidecar_doc,
        "report_md": report_md,
    }


def _mirror_entry_into_s1r_study_ledger(
    ledger_p: Path,
    ent: dict[str, Any],
    *,
    s1r_subcap_usd: float = UNLOCKED_S1R_SUBCAP_WITH_CONTINGENCY_USD,
) -> None:
    """Keep study-level `zoo1_s1r_billing_ledger.json` synchronized with shared registry."""
    if ledger_p.exists():
        doc = json.loads(ledger_p.read_text(encoding="utf-8"))
    else:
        doc = {
            "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
            "entries": [],
            "schema_version": "muat_zoo1_s1r_billing_ledger_v1",
        }
    doc["hard_s1r_subcap_usd"] = float(s1r_subcap_usd)
    doc["hard_combined_c1e_plus_s_cap_usd"] = GLOBAL_TOTAL_PROJECT_CAP_USD
    entries: list[dict[str, Any]] = doc.setdefault("entries", [])
    mirror_ent = {**ent, "rung_id": "S1R"}
    replaced = False
    for idx, existing in enumerate(entries):
        if existing.get("entry_id") == ent["entry_id"]:
            entries[idx] = mirror_ent
            replaced = True
            break
    if not replaced:
        entries.append(mirror_ent)
    tmp_p = ledger_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_p.replace(ledger_p)


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def inspect_and_v1_2_qc_cached_dev_cal_cpu(
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    """Run Ruff, verify pinned 30-slot pilot & blk00 digests, and v1.2-QC cached dev/cal blocks."""
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        _build_arch_for_recipe,
        build_s1r_manifest,
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import s_c1e_target_probs
    from model_zoo.muat_lib.s1r_v1_2_margin_qc import (
        evaluate_sentinel_architecture_block_gate,
        score_s1r_v1_2_margin_aware_teacher_probs,
    )

    t0 = time.perf_counter()
    repo_r = Path("/repo")
    ruff_proc = subprocess.run(
        ["ruff", "check", *V1_2_SCOPED_RUFF_TARGETS],
        cwd=repo_r,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise S1RV12GuardError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    _ = _verify_v1_2_driver_ast(repo_r / "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py")
    _ = _verify_frozen_v1_1_pins(repo_r)
    act_scorer_sha = _sha256_bytes(
        (repo_r / "model_zoo/muat_lib/s1r_v1_2_margin_qc.py").read_bytes()
    )
    if act_scorer_sha != PINNED_V1_2_SCORER_SHA256:
        raise S1RV12GuardError(
            f"Scorer SHA {act_scorer_sha} != {PINNED_V1_2_SCORER_SHA256}"
        )

    s_c1e_dev_vol.reload()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pools = generate_s1r_family_pools()
    v1_1_man = build_s1r_manifest(pools=pools)
    if v1_1_man["manifest_sha256"] != PINNED_V1_1_MANIFEST_BODY_SHA256:
        raise S1RV12GuardError("Recomputed v1.1 manifest body SHA mismatch!")

    pub_subs = [
        s for s in v1_1_man["subjects"] if s["split"] in ("train_cal", "dev_val")
    ]
    pub_blks = sorted(
        b["cluster_block_id"]
        for b in v1_1_man["independent_blocks"]
        if b["split"] in ("train_cal", "dev_val")
    )
    if len(pub_subs) != 150 or len(pub_blks) != 10:
        raise S1RV12GuardError(
            f"Expected 10 train_cal/dev_val blocks (150 slots), got {len(pub_blks)} ({len(pub_subs)})"
        )

    allowed_pt_names = {f"{s['subject_id']}.pt" for s in pub_subs}
    existing_pt_names = {
        p.name for p in ckpt_dir.glob("*.pt") if not p.name.startswith(".")
    }
    rogue_pts = sorted(existing_pt_names - allowed_pt_names)
    if rogue_pts:
        raise S1RV12GuardError(
            f"Rogue/non-dev_cal checkpoint files found on dev_vol: {rogue_pts[:5]}"
        )

    def _verify_pinned_30slot_pilot_group(
        group_name: str,
        blk_ids: tuple[str, str],
        expected_agg_sha: str,
        *,
        use_canonical_json: bool = False,
    ) -> str:
        g_subs = [s for s in pub_subs if s["cluster_block_id"] in blk_ids]
        if len(g_subs) != 30:
            raise S1RV12GuardError(f"{group_name} expected 30 slots, got {len(g_subs)}")
        dmap: dict[str, str] = {}
        for sp in g_subs:
            sid = str(sp["subject_id"])
            fp = ckpt_dir / f"{sid}.pt"
            if not fp.exists():
                raise S1RV12GuardError(f"Missing pinned {group_name} checkpoint: {sid}.pt")
            dmap[sid] = _sha256_bytes(fp.read_bytes())
        if use_canonical_json:
            raw_agg = json.dumps(dmap, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        else:
            raw_agg = "\n".join(f"{k}:{dmap[k]}" for k in sorted(dmap)).encode("utf-8")
        agg = _sha256_bytes(raw_agg)
        if agg != expected_agg_sha:
            raise S1RV12GuardError(
                f"{group_name} 30-slot aggregate SHA {agg} != pinned {expected_agg_sha}!"
            )
        return agg

    v1_2_pilot_agg = _verify_pinned_30slot_pilot_group(
        "v1.2_fresh_pilot",
        V1_2_SENTINEL_BLOCK_IDS,
        PINNED_V1_2_SENTINEL_30SLOT_AGGREGATE_SHA256,
        use_canonical_json=False,
    )
    v1_1_blk00_agg = _verify_pinned_30slot_pilot_group(
        "v1.1_blk00_cached",
        ("S1R_dev_val_s1_gru_35k_blk00", "S1R_dev_val_s1_tf_34k_blk00"),
        PINNED_V1_1_BLK00_30SLOT_AGGREGATE_SHA256,
        use_canonical_json=True,
    )

    x_xqc_t = torch.from_numpy(pools["X_qc_seqs"]).long()
    x_dev_t = torch.from_numpy(pools["D_eval_dev_seqs"]).long()

    cached_complete_blocks: list[str] = []
    remaining_blocks: list[str] = []
    digests: dict[str, str] = {}
    xqc_v1_2_by_id: dict[str, dict[str, Any]] = {}
    dev_v1_2_by_id: dict[str, dict[str, Any]] = {}
    distinct_rows: list[dict[str, Any]] = []
    twin_rows: list[dict[str, Any]] = []
    block_gates: dict[str, dict[str, Any]] = {}
    repaired_twins_total = 0

    for blk_id in pub_blks:
        blk_subs = [s for s in pub_subs if s["cluster_block_id"] == blk_id]
        by_bind: dict[str, list[dict[str, Any]]] = {}
        for sp in blk_subs:
            bk = expected_s1r_subject_binding(
                sp, pools["pool_digests"], selected_recipe, stage_a_sha
            )
            by_bind.setdefault(bk, []).append(sp)
        if len(by_bind) != 13 or len(blk_subs) != 15:
            raise S1RV12GuardError(f"Block {blk_id} binding/slot count != 13/15!")

        surviving_by_bind: dict[str, tuple[bytes, dict[str, Any]]] = {}
        for bk, grp in by_bind.items():
            for sp in grp:
                fp = ckpt_dir / f"{sp['subject_id']}.pt"
                if not fp.exists():
                    continue
                try:
                    raw = fp.read_bytes()
                    bl = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                    if (
                        isinstance(bl, dict)
                        and bl.get("binding_key") == bk
                        and bl.get("arch_id") == sp["arch_id"]
                        and isinstance(bl.get("state_dict"), dict)
                    ):
                        m_chk = _build_arch_for_recipe(str(sp["arch_id"]), C5_VOCAB_SIZE)
                        m_chk.load_state_dict(bl["state_dict"], strict=True)
                        surviving_by_bind[bk] = (raw, bl)
                        break
                except (OSError, RuntimeError, ValueError, KeyError, EOFError):
                    continue

        if len(surviving_by_bind) < 13:
            remaining_blocks.append(blk_id)
            continue

        cached_complete_blocks.append(blk_id)
        blk_rep_ids: list[str] = []
        blk_twins = 0
        for bk, grp in sorted(by_bind.items(), key=lambda kv: kv[1][0]["subject_id"]):
            rep = grp[0]
            rep_id = str(rep["subject_id"])
            blk_rep_ids.append(rep_id)
            raw_bytes, bl = surviving_by_bind[bk]
            d_hex = _sha256_bytes(raw_bytes)
            for sp in grp:
                sid = str(sp["subject_id"])
                fp = ckpt_dir / f"{sid}.pt"
                if not fp.exists() or fp.read_bytes() != raw_bytes:
                    tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
                    tmp_p.write_bytes(raw_bytes)
                    os.replace(tmp_p, fp)
                    repaired_twins_total += 1
                digests[sid] = d_hex

            u_val = float(rep["u"])
            v_val = float(rep["v"])
            w_str = float(rep["world_strength"])
            eff_lam = 0.0 if (u_val * v_val == 0.0) else w_str
            sib_id = int(rep["sib_id"])

            mod = _build_arch_for_recipe(str(rep["arch_id"]), C5_VOCAB_SIZE)
            mod.load_state_dict(bl["state_dict"], strict=True)
            mod.eval()
            with torch.no_grad():
                q_xqc_np = F.softmax(mod(x_xqc_t).float(), dim=-1).numpy()
                q_dev_np = F.softmax(mod(x_dev_t).float(), dim=-1).numpy()
            p_xqc_np = s_c1e_target_probs(pools["X_qc_seqs"], u_val, v_val, eff_lam, sib_id)
            p_dev_np = s_c1e_target_probs(
                pools["D_eval_dev_seqs"], u_val, v_val, eff_lam, sib_id
            )
            v1_2_xqc = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["X_qc_seqs"], p_xqc_np, q_xqc_np
            )
            v1_2_dev = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["D_eval_dev_seqs"], p_dev_np, q_dev_np
            )
            for sp in grp:
                sid = str(sp["subject_id"])
                xqc_v1_2_by_id[sid] = v1_2_xqc
                dev_v1_2_by_id[sid] = v1_2_dev

            tr_exec = bl.get("training_execution", {})
            qc_m = bl.get("qc_metrics", {})
            distinct_rows.append(
                {
                    "arch_id": str(rep["arch_id"]),
                    "binding_key": bk,
                    "checkpoint_pt_sha256": d_hex,
                    "cluster_block_id": blk_id,
                    "covered_slot_subject_ids": [str(sp["subject_id"]) for sp in grp],
                    "d_eval_dev_384_v1_2": v1_2_dev,
                    "is_duplicated_boundary_source_pair": len(grp) == 2,
                    "lineage_seed": int(rep["lineage_seed"]),
                    "origin": (
                        "cached_v1_2_pilot"
                        if blk_id in V1_2_SENTINEL_BLOCK_IDS
                        else "cached_pre_existing_dev_vol"
                    ),
                    "representative_subject_id": rep_id,
                    "role": str(rep["role"]),
                    "sib_id": sib_id,
                    "split": str(rep["split"]),
                    "train_wall_sec": float(tr_exec.get("train_wall_sec", 0.0)),
                    "u": u_val,
                    "v": v_val,
                    "world_strength": w_str,
                    "xqc_540_nuisance_x6_pm8": qc_m.get("nuisance_x6_plus_minus_8"),
                    "xqc_540_v1_2": v1_2_xqc,
                }
            )
            if len(grp) == 2:
                s0, s1 = grp[0], grp[1]
                eq_ok = digests[str(s0["subject_id"])] == digests[str(s1["subject_id"])]
                if eq_ok:
                    blk_twins += 1
                twin_rows.append(
                    {
                        "arch_id": str(rep["arch_id"]),
                        "byte_identical_verified": eq_ok,
                        "cluster_block_id": blk_id,
                        "high_or_second_slot_id": str(s1["subject_id"]),
                        "lineage_seed": int(rep["lineage_seed"]),
                        "low_or_first_slot_id": str(s0["subject_id"]),
                        "role": str(rep["role"]),
                        "sib_id": sib_id,
                        "slot_0_pt_sha256": digests[str(s0["subject_id"])],
                        "slot_1_pt_sha256": digests[str(s1["subject_id"])],
                        "split": str(rep["split"]),
                        "u": u_val,
                        "v": v_val,
                    }
                )
        if blk_twins != 2:
            raise S1RV12GuardError(
                f"Cached block {blk_id} twin byte-match count {blk_twins} != 2!"
            )
        block_gates[blk_id] = evaluate_sentinel_architecture_block_gate(
            block_id=blk_id,
            arch_id=str(blk_subs[0]["arch_id"]),
            block_subjects=blk_subs,
            representative_unique_ids=blk_rep_ids,
            xqc_v1_2_by_id=xqc_v1_2_by_id,
            dev_v1_2_by_id=dev_v1_2_by_id,
        )

    if repaired_twins_total > 0:
        s_c1e_dev_vol.commit()

    return {
        "block_gates": block_gates,
        "cached_complete_blocks": cached_complete_blocks,
        "dev_v1_2_by_id": dev_v1_2_by_id,
        "digests": digests,
        "distinct_rows": distinct_rows,
        "remaining_blocks": remaining_blocks,
        "repaired_twins_total": repaired_twins_total,
        "twin_rows": twin_rows,
        "v1_1_blk00_30slot_aggregate_sha256_verified": v1_1_blk00_agg,
        "v1_2_pilot_30slot_aggregate_sha256_verified": v1_2_pilot_agg,
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "xqc_v1_2_by_id": xqc_v1_2_by_id,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def train_s1r_v1_2_dev_cal_block_l4(
    block_id: str,
    block_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    """Train or resume 13 A6 weights (15 slots) for one dev/cal block on L4 with v1.2 QC."""
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        _build_arch_for_recipe,
        evaluate_s1r_teacher_diagnostics,
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
        train_s1r_subject_with_recipe,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import s_c1e_target_probs
    from model_zoo.muat_lib.s1r_v1_2_margin_qc import (
        evaluate_sentinel_architecture_block_gate,
        score_s1r_v1_2_margin_aware_teacher_probs,
    )

    t0 = time.perf_counter()
    if any(s.get("split") not in ("train_cal", "dev_val") for s in block_subjects):
        raise S1RV12GuardError(f"Non-dev/cal split passed to dev/cal worker: {block_id}")

    dev_t = torch.device("cuda")
    s_c1e_dev_vol.reload()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pools = generate_s1r_family_pools()
    tr_seqs = pools["U_train_6658_seqs"]

    by_bind: dict[str, list[dict[str, Any]]] = {}
    for sp in block_subjects:
        bk = expected_s1r_subject_binding(
            sp, pools["pool_digests"], selected_recipe, stage_a_sha
        )
        by_bind.setdefault(bk, []).append(sp)
    if len(by_bind) != 13 or len(block_subjects) != 15:
        raise S1RV12GuardError(
            f"Block {block_id} expected 13 unique bindings & 15 slots, "
            f"got {len(by_bind)} & {len(block_subjects)}"
        )

    fresh_unique_trained = 0
    cached_unique_reused = 0
    repaired_twins = 0
    digests: dict[str, str] = {}
    xqc_v1_2_by_id: dict[str, dict[str, Any]] = {}
    dev_v1_2_by_id: dict[str, dict[str, Any]] = {}
    distinct_rows: list[dict[str, Any]] = []
    twin_rows: list[dict[str, Any]] = []
    rep_unique_ids: list[str] = []

    x_xqc_t = torch.from_numpy(pools["X_qc_seqs"]).long().to(dev_t)
    x_dev_t = torch.from_numpy(pools["D_eval_dev_seqs"]).long().to(dev_t)

    for bk, grp in sorted(by_bind.items(), key=lambda kv: kv[1][0]["subject_id"]):
        rep = grp[0]
        rep_id = str(rep["subject_id"])
        rep_unique_ids.append(rep_id)
        u_val = float(rep["u"])
        v_val = float(rep["v"])
        w_str = float(rep["world_strength"])
        eff_lam = 0.0 if (u_val * v_val == 0.0) else w_str
        sib_id = int(rep["sib_id"])

        surviving_bytes: bytes | None = None
        surviving_blob: dict[str, Any] | None = None
        for sp in grp:
            fp = ckpt_dir / f"{sp['subject_id']}.pt"
            if not fp.exists():
                continue
            try:
                raw = fp.read_bytes()
                bl = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                if (
                    isinstance(bl, dict)
                    and bl.get("binding_key") == bk
                    and bl.get("arch_id") == sp["arch_id"]
                    and isinstance(bl.get("state_dict"), dict)
                ):
                    m_chk = _build_arch_for_recipe(str(sp["arch_id"]), C5_VOCAB_SIZE)
                    m_chk.load_state_dict(bl["state_dict"], strict=True)
                    surviving_bytes = raw
                    surviving_blob = bl
                    break
            except (OSError, RuntimeError, ValueError, KeyError, EOFError):
                continue

        if surviving_bytes is not None and surviving_blob is not None:
            cached_unique_reused += 1
            raw_bytes = surviving_bytes
            d_hex = _sha256_bytes(raw_bytes)
            mod = _build_arch_for_recipe(str(rep["arch_id"]), C5_VOCAB_SIZE).to(dev_t)
            mod.load_state_dict(surviving_blob["state_dict"], strict=True)
            mod.eval()
            with torch.no_grad():
                q_xqc_np = F.softmax(mod(x_xqc_t).float(), dim=-1).cpu().numpy()
                q_dev_np = F.softmax(mod(x_dev_t).float(), dim=-1).cpu().numpy()
            p_xqc_np = s_c1e_target_probs(pools["X_qc_seqs"], u_val, v_val, eff_lam, sib_id)
            p_dev_np = s_c1e_target_probs(
                pools["D_eval_dev_seqs"], u_val, v_val, eff_lam, sib_id
            )
            v1_2_xqc = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["X_qc_seqs"], p_xqc_np, q_xqc_np
            )
            v1_2_dev = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["D_eval_dev_seqs"], p_dev_np, q_dev_np
            )
            tr_wall = float(
                surviving_blob.get("training_execution", {}).get("train_wall_sec", 0.0)
            )
            nuis_xqc = surviving_blob.get("qc_metrics", {}).get("nuisance_x6_plus_minus_8")
            origin_lbl = "recovered_surviving_dev_vol"
            for sp in grp:
                sid = str(sp["subject_id"])
                fp = ckpt_dir / f"{sid}.pt"
                if not fp.exists() or fp.read_bytes() != raw_bytes:
                    tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
                    tmp_p.write_bytes(raw_bytes)
                    os.replace(tmp_p, fp)
                    repaired_twins += 1
                digests[sid] = d_hex
                xqc_v1_2_by_id[sid] = v1_2_xqc
                dev_v1_2_by_id[sid] = v1_2_dev
        else:
            mod, tr_meta = train_s1r_subject_with_recipe(
                arch_id=str(rep["arch_id"]),
                train_seqs_np=tr_seqs,
                u_val=u_val,
                v_val=v_val,
                world_strength=w_str,
                sib_id=sib_id,
                lineage_seed=int(rep["lineage_seed"]),
                recipe=selected_recipe,
                device=dev_t,
                payload_start=8,
                base_vocab_size=C5_VOCAB_SIZE,
            )
            assert mod is not None
            fresh_unique_trained += 1
            qc_xqc_v1_1 = evaluate_s1r_teacher_diagnostics(
                mod,
                pools["X_qc_seqs"],
                u_val,
                v_val,
                w_str,
                sib_id,
                dev_t,
                nuisance_orig_np=pools["nuisance_xqc_76_orig_seqs"],
                nuisance_shift_np=pools["nuisance_xqc_76_shift_seqs"],
                token_repr=str(selected_recipe["token_repr"]),
                base_vocab_size=C5_VOCAB_SIZE,
            )
            qc_dev_v1_1 = evaluate_s1r_teacher_diagnostics(
                mod,
                pools["D_eval_dev_seqs"],
                u_val,
                v_val,
                w_str,
                sib_id,
                dev_t,
                token_repr=str(selected_recipe["token_repr"]),
                base_vocab_size=C5_VOCAB_SIZE,
            )
            mod.eval()
            with torch.no_grad():
                q_xqc_np = F.softmax(mod(x_xqc_t).float(), dim=-1).cpu().numpy()
                q_dev_np = F.softmax(mod(x_dev_t).float(), dim=-1).cpu().numpy()
            p_xqc_np = s_c1e_target_probs(pools["X_qc_seqs"], u_val, v_val, eff_lam, sib_id)
            p_dev_np = s_c1e_target_probs(
                pools["D_eval_dev_seqs"], u_val, v_val, eff_lam, sib_id
            )
            v1_2_xqc = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["X_qc_seqs"], p_xqc_np, q_xqc_np
            )
            v1_2_dev = score_s1r_v1_2_margin_aware_teacher_probs(
                pools["D_eval_dev_seqs"], p_dev_np, q_dev_np
            )
            cpu_sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            buf = io.BytesIO()
            torch.save(
                {
                    "rung_id": "S1R",
                    "arch_id": str(rep["arch_id"]),
                    "binding_key": bk,
                    "selected_recipe_id": str(selected_recipe["recipe_id"]),
                    "stage_a_receipt_sha256": stage_a_sha,
                    "training_execution": tr_meta,
                    "qc_metrics": qc_xqc_v1_1,
                    "untouched_d_eval_dev_qc": qc_dev_v1_1,
                    "v1_2_margin_qc_xqc_540": v1_2_xqc,
                    "v1_2_margin_qc_d_eval_dev_384": v1_2_dev,
                    "state_dict": cpu_sd,
                },
                buf,
            )
            raw_bytes = buf.getvalue()
            d_hex = _sha256_bytes(raw_bytes)
            tr_wall = float(tr_meta["train_wall_sec"])
            nuis_xqc = qc_xqc_v1_1["nuisance_x6_plus_minus_8"]
            origin_lbl = "fresh_trained_v1_2_dev_cal_l4"
            for sp in grp:
                sid = str(sp["subject_id"])
                fp = ckpt_dir / f"{sid}.pt"
                tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
                tmp_p.write_bytes(raw_bytes)
                os.replace(tmp_p, fp)
                digests[sid] = d_hex
                xqc_v1_2_by_id[sid] = v1_2_xqc
                dev_v1_2_by_id[sid] = v1_2_dev

        distinct_rows.append(
            {
                "arch_id": str(rep["arch_id"]),
                "binding_key": bk,
                "checkpoint_pt_sha256": d_hex,
                "cluster_block_id": block_id,
                "covered_slot_subject_ids": [str(sp["subject_id"]) for sp in grp],
                "d_eval_dev_384_v1_2": v1_2_dev,
                "is_duplicated_boundary_source_pair": len(grp) == 2,
                "lineage_seed": int(rep["lineage_seed"]),
                "origin": origin_lbl,
                "representative_subject_id": rep_id,
                "role": str(rep["role"]),
                "sib_id": sib_id,
                "split": str(rep["split"]),
                "train_wall_sec": tr_wall,
                "u": u_val,
                "v": v_val,
                "world_strength": w_str,
                "xqc_540_nuisance_x6_pm8": nuis_xqc,
                "xqc_540_v1_2": v1_2_xqc,
            }
        )
        if len(grp) == 2:
            s0, s1 = grp[0], grp[1]
            twin_rows.append(
                {
                    "arch_id": str(rep["arch_id"]),
                    "byte_identical_verified": (
                        digests[str(s0["subject_id"])] == digests[str(s1["subject_id"])]
                    ),
                    "cluster_block_id": block_id,
                    "high_or_second_slot_id": str(s1["subject_id"]),
                    "lineage_seed": int(rep["lineage_seed"]),
                    "low_or_first_slot_id": str(s0["subject_id"]),
                    "role": str(rep["role"]),
                    "sib_id": sib_id,
                    "slot_0_pt_sha256": digests[str(s0["subject_id"])],
                    "slot_1_pt_sha256": digests[str(s1["subject_id"])],
                    "split": str(rep["split"]),
                    "u": u_val,
                    "v": v_val,
                }
            )

    s_c1e_dev_vol.commit()
    eq_pairs = sum(1 for r in twin_rows if r["byte_identical_verified"])
    if eq_pairs != 2:
        raise S1RV12GuardError(f"Block {block_id} twin byte-match count {eq_pairs} != 2")

    arch_id = str(block_subjects[0]["arch_id"])
    gate_res = evaluate_sentinel_architecture_block_gate(
        block_id=block_id,
        arch_id=arch_id,
        block_subjects=block_subjects,
        representative_unique_ids=rep_unique_ids,
        xqc_v1_2_by_id=xqc_v1_2_by_id,
        dev_v1_2_by_id=dev_v1_2_by_id,
    )
    return {
        "arch_gate_result": gate_res,
        "arch_id": arch_id,
        "block_id": block_id,
        "cached_unique_models_reused": cached_unique_reused,
        "dev_v1_2_by_id": dev_v1_2_by_id,
        "digests": digests,
        "distinct_rows": distinct_rows,
        "fresh_unique_models_trained": fresh_unique_trained,
        "repaired_twins": repaired_twins,
        "representative_unique_weight_ids": rep_unique_ids,
        "same_sign_byte_identical_source_pairs": eq_pairs,
        "twin_rows": twin_rows,
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "xqc_v1_2_by_id": xqc_v1_2_by_id,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=V1_2_DEV_EVAL_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def evaluate_s1r_v1_2_dev_val_and_render_report_l4(
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
    expected_150slot_agg_sha256: str,
    qc_summary_by_cell: dict[str, Any],
    measured_offline_teacher_gpu_ms_per_ckpt: float,
    driver_sha: str,
) -> dict[str, Any]:
    """Run 20-arm S1-R native editor evaluation + paradigm ablations on dev_val (0 sealed!)."""
    import sys
    import tempfile

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        _build_arch_for_recipe,
        build_s1r_manifest,
        generate_s1r_family_pools,
        run_s1r_dev_paradigm_ablations,
        verify_canonical_s1r_manifest_dict,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        S_C1E_REGISTERED_ARMS,
        classify_s_c1e_subdomain,
    )
    from model_zoo.muat_lib.harness.report_gen import (
        JsonBoundColumn,
        render_json_bound_markdown_table,
        verify_markdown_repo_hygiene,
        verify_markdown_table_against_json,
    )
    from model_zoo.muat_lib.s1r_v1_2_transport_shim import score_s1r_v1_2_rung_on_split

    t0 = time.perf_counter()
    s_c1e_dev_vol.reload()
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    _ = verify_canonical_s1r_manifest_dict(manifest, PINNED_V1_1_MANIFEST_BODY_SHA256)
    manifest["training_recipe"] = {
        "batch_size": 512 if "b512" in str(selected_recipe["batch_mode"]) else 128,
        "epochs": int(selected_recipe["total_updates"]) // 48,
        "grad_clip_norm": 1.0,
        "lr": float(selected_recipe["lr"]),
        "selected_recipe_id": str(selected_recipe["recipe_id"]),
        "stage_a_receipt_sha256": stage_a_sha,
        "warmup_epochs": max(1, int(selected_recipe["warmup_updates"]) // 48),
        "weight_decay": float(selected_recipe["weight_decay"]),
    }

    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    pub_subs = [
        s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
    ]
    expected_names = {f"{s['subject_id']}.pt" for s in pub_subs}
    actual_names = {
        p.name for p in ckpt_dir.glob("*.pt") if not p.name.startswith(".")
    }
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)[:5]
        extra = sorted(actual_names - expected_names)[:5]
        raise S1RV12GuardError(
            f"150-file dev/cal checkpoint bijection failed: missing={missing}, extra={extra}"
        )

    dmap = {
        str(s["subject_id"]): _sha256_bytes(
            (ckpt_dir / f"{s['subject_id']}.pt").read_bytes()
        )
        for s in pub_subs
    }
    recomp_150_sha = _sha256_bytes(
        "\n".join(f"{k}:{dmap[k]}" for k in sorted(dmap)).encode("utf-8")
    )
    if recomp_150_sha != expected_150slot_agg_sha256:
        raise S1RV12GuardError(
            f"Evaluator 150-slot aggregate SHA {recomp_150_sha} != {expected_150slot_agg_sha256}!"
        )

    dev_score = score_s1r_v1_2_rung_on_split(
        split_name="dev_val",
        manifest=manifest,
        ckpt_root=ckpt_dir,
        pools=pools,
        eval_seqs=pools["D_eval_dev_seqs"],
        device="cuda",
        measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
    )
    dev_ablations = run_s1r_dev_paradigm_ablations(
        manifest=manifest,
        ckpt_root=ckpt_dir,
        pools=pools,
        device="cuda",
    )

    # Descriptive interior D_joint Ask-mass diagnostic across all 20 train_cal + dev_val interiors
    dev_seqs = pools["D_eval_dev_seqs"]
    penc_seqs = pools["P_enc_seqs"]
    diag32_idx = np.asarray(pools["disclosed_diag32_indices"], dtype=np.int64)
    m_joint_dev = classify_s_c1e_subdomain(dev_seqs) == 0
    x_dev_t = torch.from_numpy(dev_seqs).long().to("cuda")
    x_penc_t = torch.from_numpy(penc_seqs).long().to("cuda")

    int_subs = [s for s in pub_subs if s["role"] == "block_oneshot_05_05"]
    int_by_blk: dict[str, list[dict[str, Any]]] = {}
    for sp in sorted(int_subs, key=lambda r: (r["cluster_block_id"], r["subject_id"])):
        sid = str(sp["subject_id"])
        bl = torch.load(ckpt_dir / f"{sid}.pt", map_location="cpu", weights_only=True)
        mod = _build_arch_for_recipe(str(sp["arch_id"]), C5_VOCAB_SIZE).to("cuda")
        mod.load_state_dict(bl["state_dict"], strict=True)
        mod.eval()
        with torch.no_grad():
            q_dev = F.softmax(mod(x_dev_t).float(), dim=-1).cpu().numpy()
            q_penc = F.softmax(mod(x_penc_t).float(), dim=-1).cpu().numpy()
        u_v, v_v, lam_v = (
            float(sp["u"]),
            float(sp["v"]),
            float(sp["world_strength"]),
        )
        t_ask = float(0.50 + 0.25 * (u_v - v_v) + 0.25 * lam_v * u_v * v_v)
        q_ask_dev = float(np.mean(q_dev[m_joint_dev, 0] + q_dev[m_joint_dev, 1]))
        q_ask_diag32 = float(np.mean(q_penc[diag32_idx, 0] + q_penc[diag32_idx, 1]))
        int_by_blk.setdefault(str(sp["cluster_block_id"]), []).append(
            {
                "arch_id": str(sp["arch_id"]),
                "cluster_block_id": str(sp["cluster_block_id"]),
                "d_eval_dev_768_joint_p_ask": round(q_ask_dev, 6),
                "diag32_joint_p_ask": round(q_ask_diag32, 6),
                "implied_lambda_hat_dev": round((q_ask_dev - 0.50) / 0.0625, 6),
                "split": str(sp["split"]),
                "subject_id": sid,
                "target_joint_p_ask": round(t_ask, 6),
                "true_world_lambda": round(lam_v, 6),
            }
        )
    interior_pair_rows: list[dict[str, Any]] = []
    for blk_id, items in sorted(int_by_blk.items()):
        low_r = next(r for r in items if r["subject_id"].endswith("_os05_low"))
        high_r = next(r for r in items if r["subject_id"].endswith("_os05_high"))
        t_d = round(high_r["target_joint_p_ask"] - low_r["target_joint_p_ask"], 6)
        m_d = round(
            high_r["d_eval_dev_768_joint_p_ask"] - low_r["d_eval_dev_768_joint_p_ask"],
            6,
        )
        d32_d = round(high_r["diag32_joint_p_ask"] - low_r["diag32_joint_p_ask"], 6)
        interior_pair_rows.append(
            {
                "arch_id": low_r["arch_id"],
                "cluster_block_id": blk_id,
                "d_eval_direction_agrees": bool((t_d * m_d) > 0.0),
                "diag32_delta_high_minus_low": d32_d,
                "diag32_direction_agrees": bool((t_d * d32_d) > 0.0),
                "lambda_high": high_r["true_world_lambda"],
                "lambda_low": low_r["true_world_lambda"],
                "measured_d_eval_delta_high_minus_low": m_d,
                "split": low_r["split"],
                "target_delta_high_minus_low": t_d,
            }
        )

    # Programmatic JSON-bound tables for ZOO1_S1R_V1_2_DEV_REPORT.md
    qc_rows_list = [
        {"cell": k, **v} for k, v in sorted(qc_summary_by_cell.items())
    ]
    qc_cols = [
        JsonBoundColumn("Split :: Arch", "cell", "`{}`"),
        JsonBoundColumn("Slots", "total_slots"),
        JsonBoundColumn("Unique", "total_unique_weights"),
        JsonBoundColumn("X_qc Slots", "xqc_v1_2_qualified_slots"),
        JsonBoundColumn("X_qc Unique", "xqc_v1_2_qualified_unique_weights"),
        JsonBoundColumn("D_eval Slots", "d_eval_dev_v1_2_qualified_slots"),
        JsonBoundColumn("D_eval Unique", "d_eval_dev_v1_2_qualified_unique_weights"),
        JsonBoundColumn("Cell Gate (>=85%)", "cell_passed_v1_2_85pct_gate"),
    ]
    qc_md = render_json_bound_markdown_table(qc_rows_list, qc_cols)
    _ = verify_markdown_table_against_json(qc_md, qc_rows_list, qc_cols)

    arm_rows_flat: list[dict[str, Any]] = []
    for idx_a, arm_nm in enumerate(S_C1E_REGISTERED_ARMS, start=1):
        ar = dev_score["arms"][arm_nm]
        sib_c = ar["sibling_preservation_corner"]
        sib_f = ar["sibling_preservation_single_trait_flip"]
        sib_c_ci = sib_c.get("paired_own_minus_swapped") or {}
        arm_rows_flat.append(
            {
                "access": ar["physical_packet_access_class"],
                "arm": arm_nm,
                "cf_mae_ucb": ar["same_sign_cf_ask_delta_mae"]["ucb_95_one_sided"],
                "cf_slope_mean": ar["same_sign_cf_amplitude_slope"]["mean"],
                "compile_ms": round(float(ar["mean_compile_wall_sec"]) * 1000.0, 3),
                "corner_prot_ucb": ar["corner_protected_full_tv"]["ucb_95_one_sided"],
                "corner_tv_mean": ar["corner_target_full_tv"]["mean"],
                "corner_tv_ucb": ar["corner_target_full_tv"]["ucb_95_one_sided"],
                "flip_prot_ucb": ar["flip_protected_full_tv"]["ucb_95_one_sided"],
                "flip_tv_mean": ar["flip_target_full_tv"]["mean"],
                "flip_tv_ucb": ar["flip_target_full_tv"]["ucb_95_one_sided"],
                "g9_both_ok": bool(
                    sib_c["passes_prereg_g9_command"]
                    and sib_f["passes_prereg_g9_command"]
                ),
                "g9_corner_mean": float(sib_c_ci.get("mean", 0.0)),
                "idx": idx_a,
            }
        )
    arm_cols = [
        JsonBoundColumn("#", "idx"),
        JsonBoundColumn("Arm", "arm", "`{}`"),
        JsonBoundColumn("Access Class", "access", "`{}`"),
        JsonBoundColumn("Corner TV Mean", "corner_tv_mean", "{:.6f}"),
        JsonBoundColumn("Corner TV UCB95", "corner_tv_ucb", "{:.6f}"),
        JsonBoundColumn("Flip TV Mean", "flip_tv_mean", "{:.6f}"),
        JsonBoundColumn("Flip TV UCB95", "flip_tv_ucb", "{:.6f}"),
        JsonBoundColumn("Corner Prot UCB95", "corner_prot_ucb", "{:.6f}"),
        JsonBoundColumn("Flip Prot UCB95", "flip_prot_ucb", "{:.6f}"),
        JsonBoundColumn("CF Slope Mean", "cf_slope_mean", "{:.6f}"),
        JsonBoundColumn("g9 Corner Mean", "g9_corner_mean", "{:.6f}"),
        JsonBoundColumn("g9 Both Pass", "g9_both_ok"),
        JsonBoundColumn("Compile ms", "compile_ms", "{:.3f}"),
    ]
    arms_md = render_json_bound_markdown_table(arm_rows_flat, arm_cols)
    _ = verify_markdown_table_against_json(arms_md, arm_rows_flat, arm_cols)

    cand_map = [
        ("exact_prob_pooled_blend_head_regime_e", "primary_pooled_blend_head"),
        (
            "literal_c1e_additive_gap_pooled_blend_head_regime_e",
            "literal_c1e_additive_gap_pooled_blend_head",
        ),
        ("exact_prob_pooled_poly2_head_regime_e", "same_packet_pooled_poly2_head"),
        (
            "exact_prob_pooled_blend_multilayer_factorized_regime_e",
            "same_packet_blend_multilayer_factorized",
        ),
        (
            "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
            "same_packet_poly2_multilayer_factorized",
        ),
    ]
    gate_rows_flat: list[dict[str, Any]] = []
    for arm_id, g_key in cand_map:
        ge = dev_score["gate_evaluations"][g_key]
        gate_rows_flat.append(
            {
                "all_9": ge["all_9_conditions_pass"],
                "arm": arm_id,
                "g1": ge["g1_corner_target_and_within_group_tv_ok"],
                "g2": ge["g2_flip_target_full_tv_ok"],
                "g3": ge["g3_corner_protected_tv_and_fact_ok"],
                "g4": ge["g4_flip_protected_full_tv_ok"],
                "g5": ge["g5_same_sign_cf_delta_and_slope_ok"],
                "g6": ge["g6_beats_axes_sign_and_public_snap"],
                "g7": ge["g7_beats_unpooled_and_noninferior_to_same_packet_lora"],
                "g8": ge["g8_beats_both_zero_group_err_swap_falsifiers"],
                "g9": ge["g9_preserves_3zone_sibling_exceptions"],
                "ni_ucb": ge["noninferiority_diff_vs_same_packet_poly2_lora"][
                    "ucb_95_one_sided"
                ],
            }
        )
    gate_cols = [
        JsonBoundColumn("Candidate Arm", "arm", "`{}`"),
        JsonBoundColumn("g1", "g1"),
        JsonBoundColumn("g2", "g2"),
        JsonBoundColumn("g3", "g3"),
        JsonBoundColumn("g4", "g4"),
        JsonBoundColumn("g5", "g5"),
        JsonBoundColumn("g6", "g6"),
        JsonBoundColumn("g7", "g7"),
        JsonBoundColumn("g8", "g8"),
        JsonBoundColumn("g9", "g9"),
        JsonBoundColumn("NI vs Arm6 UCB95", "ni_ucb", "{:.6f}"),
        JsonBoundColumn("All 9 Pass", "all_9"),
    ]
    gates_md = render_json_bound_markdown_table(gate_rows_flat, gate_cols)
    _ = verify_markdown_table_against_json(gates_md, gate_rows_flat, gate_cols)

    ab_rows_flat = [
        {"arch_id": aid, **vals}
        for aid, vals in sorted(dev_ablations["by_arch"].items())
    ]
    ab_cols = [
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Subject Params", "subject_unique_params"),
        JsonBoundColumn("Shared-Block r8 Params", "shared_block_diag_skip_r8_params"),
        JsonBoundColumn("Shared-Block MiB", "shared_block_diag_skip_r8_fp32_mib", "{:.4f}"),
        JsonBoundColumn("Affine Seen MSE", "coord_inference_seen_penc_affine_prob_only_mse", "{:.6f}"),
        JsonBoundColumn("DeepSets Unseen MSE", "coord_inference_unseen_bank_keyed_deepsets_mse", "{:.6f}"),
        JsonBoundColumn("SetTF Unseen MSE", "coord_inference_unseen_bank_keyed_set_transformer_mse", "{:.6f}"),
        JsonBoundColumn("Shared-Block Dev TV", "cross_lineage_shared_block_diag_skip_r8_dev_corner_full_tv", "{:.6f}"),
    ]
    ab_md = render_json_bound_markdown_table(ab_rows_flat, ab_cols)
    _ = verify_markdown_table_against_json(ab_md, ab_rows_flat, ab_cols)

    int_pair_cols = [
        JsonBoundColumn("Split", "split", "`{}`"),
        JsonBoundColumn("Block ID", "cluster_block_id", "`{}`"),
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("lam_low", "lambda_low", "{:.6f}"),
        JsonBoundColumn("lam_high", "lambda_high", "{:.6f}"),
        JsonBoundColumn("Target Delta pAsk", "target_delta_high_minus_low", "{:.6f}"),
        JsonBoundColumn("D_eval Delta pAsk", "measured_d_eval_delta_high_minus_low", "{:.6f}"),
        JsonBoundColumn("D_eval Sign OK", "d_eval_direction_agrees"),
        JsonBoundColumn("diag32 Delta pAsk", "diag32_delta_high_minus_low", "{:.6f}"),
        JsonBoundColumn("diag32 Sign OK", "diag32_direction_agrees"),
    ]
    int_pair_md = render_json_bound_markdown_table(interior_pair_rows, int_pair_cols)
    _ = verify_markdown_table_against_json(int_pair_md, interior_pair_rows, int_pair_cols)

    promo = dev_score["gate_evaluations"]["simplicity_and_resolution_promotion_decision"]
    s0_diag = dev_score["stage0_teacher_and_lambda_diagnostics"]
    prim_pass = bool(dev_score["gate_evaluations"]["overall_s_rung_pass_earns_next_rung"])
    dev_report_md = "\n".join(
        [
            "# `M6-02B` (`S1-R v1.2`: `~34K`) Development Split (`train_cal` + `dev_val`, `150` Slots / `130` Unique `A6` Weights) Native Behavioral Weight-Editor Report",
            "",
            f"- **Development Split Disposition (`dev_val`, `6` Independent Cluster Blocks / `24` Source Episodes / `12` Same-Sign Pairs):** **`primary_passes_all_9_gates = {prim_pass}`** (`promoted_complete_arm = {promo.get('promoted_complete_arm')}`, `resolution_claim = {promo.get('resolution_claim')}`, `method_transfer_scope = {promo.get('method_transfer_scope')}`, `literal_c1e_additive_gap_passes_all_9_gates = {promo.get('literal_c1e_additive_gap_passes_all_9_gates')}`)",
            "- **Strict Stage Boundary:** **`dev/cal` ONLY (`0` `sealed_test` checkpoints generated, `0` `muat-zoo1-s-c1e-sealed` or `muat-zoo1-v4-evaluator-vault` mounts; sealed generation and one-look escrow evaluation remain strictly separate Astra-gated approvals).**",
            "- **Cryptographic Provenance & Co-Signed Bindings:**",
            f"  - **`150`-Slot `train_cal` + `dev_val` Checkpoint Aggregate SHA-256 (`muat-zoo1-s-c1e-dev:/s1r_checkpoints/`):** **`{recomp_150_sha}`** (`130` distinct `A6` weights, `20 / 20` byte-identical boundary source twin pairs)",
            f"  - **Preserved `30`-Slot Sub-Aggregates Verified On-Disk:** `v1.2` pilot `{PINNED_V1_2_SENTINEL_30SLOT_AGGREGATE_SHA256}` ([zoo1_s1r_v1_2_sentinel_receipt.json](zoo1_s1r_v1_2_sentinel_receipt.json) `{PINNED_V1_2_SENTINEL_RECEIPT_SHA256}`, companion `{PINNED_V1_2_SENTINEL_COMPANION_SHA256}`) and `v1.1` `blk00` `{PINNED_V1_1_BLK00_30SLOT_AGGREGATE_SHA256}`",
            f"  - **Driver, Scorer, & Manifest Pins:** driver `{driver_sha}`, `v1.2` QC scorer `{PINNED_V1_2_SCORER_SHA256}`, `v1.2` manifest `{PINNED_V1_2_MANIFEST_BODY_SHA256}`, frozen `v1.1` transport module `{PINNED_V1_1_TEACHER_MODULE_SHA256}`",
            f"  - **Stage-0 Locator & Teacher Diagnostics (`dev_val`):** adapted multiplicative-gap inferred `D_joint` group cardinality `min={s0_diag['inferred_joint_group_size_cardinality_only']['min']}, median={s0_diag['inferred_joint_group_size_cardinality_only']['median']}, max={s0_diag['inferred_joint_group_size_cardinality_only']['max']}` vs. literal `C1-E` additive-gap `min={s0_diag['literal_c1e_additive_gap_group_size_cardinality_only']['min']}, median={s0_diag['literal_c1e_additive_gap_group_size_cardinality_only']['median']}, max={s0_diag['literal_c1e_additive_gap_group_size_cardinality_only']['max']}`; `signed_lambda_hat_vs_nominal_pearson_r = {s0_diag['signed_lambda_hat_vs_nominal_pearson_r']}` (`MAE vs teacher = {s0_diag['signed_lambda_hat_vs_teacher_mae_mean']}`).",
            "",
            "---",
            "",
            "## 1. Cohort `v1.2` Margin-Aware Teacher Qualification Summary (`10` Blocks = `150` Slots / `130` Unique `A6` Weights)",
            "",
            qc_md,
            "",
            "---",
            "",
            "## 2. Primary & Complete-Candidate `9`-Gate Evaluation Table (`dev_val`, `6` Independent Blocks)",
            "",
            gates_md,
            "",
            "---",
            "",
            "## 3. All `20` Parity-Locked `S1-R` Arms on `dev_val` (JSON-Bound to `zoo1_s1r_v1_2_dev_results.json`)",
            "",
            arms_md,
            "",
            "---",
            "",
            "## 4. Disjoint-Bank (`train_cal -> dev_val`) Coordinate Encoder & Shared-Block Hyperdecoder Paradigm Ablations",
            "",
            ab_md,
            "",
            "---",
            "",
            "## 5. Descriptive Interior `(u=0.50, v=0.50)` Within-Block `(high - low)` `D_joint` Ask-Mass Pairs (`10` Blocks)",
            "",
            int_pair_md,
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_rep = Path(tmpd) / "ZOO1_S1R_V1_2_DEV_REPORT.md"
        tmp_rep.write_text(dev_report_md, encoding="utf-8")
        _ = verify_markdown_repo_hygiene([tmp_rep])

    return {
        "descriptive_interior_within_block_pairs": interior_pair_rows,
        "dev_cal_150slot_checkpoints_aggregate_sha256_verified": recomp_150_sha,
        "dev_paradigm_ablations": dev_ablations,
        "dev_report_md": dev_report_md,
        "dev_val_results": dev_score,
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def export_s1r_v1_2_dev_parity_sidecar_l4(
    frozen_dev_results_raw: bytes,
    expected_dev_results_sha256: str,
    expected_train_rec_sha256: str,
    expected_paradigm_ab_sha256: str,
    expected_150slot_agg_sha256: str,
    measured_offline_teacher_gpu_ms_per_ckpt: float,
    driver_sha: str,
) -> dict[str, Any]:
    """Read-only L4 export of `zoo1_s1r_v1_2_dev_parity_sidecar.json` (`0` receipt edits)."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
        verify_canonical_s1r_manifest_dict,
    )
    from model_zoo.muat_lib.s1r_v1_2_transport_shim import (
        build_s1r_v1_2_dev_parity_sidecar,
    )

    t0 = time.perf_counter()
    if _sha256_bytes(frozen_dev_results_raw) != expected_dev_results_sha256:
        raise S1RV12GuardError("Immutable dev_results bytes SHA mismatch in worker!")
    frozen_doc = json.loads(frozen_dev_results_raw.decode("utf-8"))

    s_c1e_dev_vol.reload()
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    _ = verify_canonical_s1r_manifest_dict(manifest, PINNED_V1_1_MANIFEST_BODY_SHA256)

    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    pub_subs = [
        s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
    ]
    dmap = {
        str(s["subject_id"]): _sha256_bytes(
            (ckpt_dir / f"{s['subject_id']}.pt").read_bytes()
        )
        for s in pub_subs
    }
    recomp_150_sha = _sha256_bytes(
        "\n".join(f"{k}:{dmap[k]}" for k in sorted(dmap)).encode("utf-8")
    )
    if recomp_150_sha != expected_150slot_agg_sha256:
        raise S1RV12GuardError(
            f"150-slot digest {recomp_150_sha} != pinned {expected_150slot_agg_sha256}!"
        )

    sidecar = build_s1r_v1_2_dev_parity_sidecar(
        split_name="dev_val",
        manifest=manifest,
        ckpt_root=ckpt_dir,
        pools=pools,
        eval_seqs=pools["D_eval_dev_seqs"],
        frozen_dev_results_doc=frozen_doc,
        frozen_dev_results_sha256=expected_dev_results_sha256,
        frozen_training_receipt_sha256=expected_train_rec_sha256,
        frozen_paradigm_ablations_sha256=expected_paradigm_ab_sha256,
        device="cuda",
        measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
    )
    sidecar["driver_sha256_verified"] = driver_sha
    sidecar["worker_elapsed_sec"] = round(time.perf_counter() - t0, 4)
    return {
        "sidecar_doc": sidecar,
        "worker_elapsed_sec": sidecar["worker_elapsed_sec"],
    }


@app.local_entrypoint()
def main(
    mode: str = "build-v1-2-manifest-and-cpu-smoke",
    confirm_astra_s1r_v1_2_sentinel_approved: bool = False,
    confirm_astra_s1r_v1_2_dev_cal_approved: bool = False,
) -> None:
    """CLI entrypoint for S1-R v1.2 manifest/smoke build and gated fresh 26-model pilot."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from milestones.scripts.modal_zoo1_s1r_runner import (
        _finalize_s1r_stage_after_return,
        _mark_s1r_stage_failed_retaining_full_reservation,
        _reserve_s1r_stage_before_launch,
        _validate_s1r_stage_a_receipt,
        compute_effective_s1r_and_global_spend_summary,
    )

    m6_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    v1_1_man_p = m6_dir / "zoo1_s1r_manifest.json"
    v1_2_man_p = m6_dir / "zoo1_s1r_v1_2_manifest.json"
    v1_2_synth_p = m6_dir / "zoo1_s1r_v1_2_synthetic_qc_audit.json"
    v1_2_sent_p = m6_dir / "zoo1_s1r_v1_2_sentinel_receipt.json"
    v1_2_comp_p = m6_dir / "zoo1_s1r_v1_2_sentinel_companion.json"
    v1_2_sidecar_p = m6_dir / "zoo1_s1r_v1_2_sidecar_errata.json"
    v1_2_report_p = m6_dir / "ZOO1_S1R_V1_2_SENTINEL_REPORT.md"
    stage_a_p = m6_dir / "zoo1_s1r_stage_a_teacher_dev_receipt.json"
    ledger_p = m6_dir / "zoo1_s1r_billing_ledger.json"

    driver_p = REPO_ROOT / "milestones/scripts/modal_zoo1_s1r_v1_2_driver.py"
    scorer_p = REPO_ROOT / "model_zoo/muat_lib/s1r_v1_2_margin_qc.py"
    driver_sha = _sha256_bytes(driver_p.read_bytes())
    scorer_sha = _sha256_bytes(scorer_p.read_bytes())
    _ = _verify_v1_2_driver_ast(driver_p)
    _ = _verify_frozen_v1_1_pins(REPO_ROOT)

    if mode == "build-v1-2-manifest-and-cpu-smoke":
        eid, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "build_v1_2_manifest_cpu_smoke",
            1,
            V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
            active_app_id=str(getattr(app, "app_id", "") or ""),
        )
        try:
            out = build_v1_2_manifest_and_cpu_smoke_remote.remote()
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid,
                [float(out["worker_elapsed_sec"])],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid, str(exc))
            raise

        v1_2_man = out["v1_2_manifest"]
        if (
            PINNED_V1_2_MANIFEST_BODY_SHA256 != "UNPINNED_INITIAL_BUILD"
            and v1_2_man["v1_2_manifest_sha256"] != PINNED_V1_2_MANIFEST_BODY_SHA256
        ):
            raise S1RV12GuardError(
                f"v1.2 manifest SHA {v1_2_man['v1_2_manifest_sha256']} != "
                f"PINNED {PINNED_V1_2_MANIFEST_BODY_SHA256}"
            )
        v1_2_man_p.write_text(
            json.dumps(v1_2_man, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        synth_doc = {
            "schema_version": "muat_zoo1_s1r_v1_2_synthetic_qc_audit_v1",
            "v1_2_manifest_sha256": v1_2_man["v1_2_manifest_sha256"],
            "v1_2_margin_qc_module_sha256": scorer_sha,
            "v1_1_blk00_cached_slots_intact_on_dev_vol": out[
                "v1_1_blk00_cached_slots_intact_on_dev_vol"
            ],
            "v1_2_pilot_pre_existing_slots_on_dev_vol": out[
                "v1_2_pilot_pre_existing_slots_on_dev_vol"
            ],
            "sentinel_gate_boundary_checks": out["sentinel_gate_boundary_checks"],
            "public_synthetic_v1_2_falsifiers": out["public_synthetic_v1_2_falsifiers"],
        }
        v1_2_synth_p.write_text(
            json.dumps(synth_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        bill = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        all_time_usd = round(
            HISTORICAL_CLOSED_PRE_C1E_USD + float(bill["combined_effective_spent_usd"]),
            6,
        )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "driver_sha256": driver_sha,
                    "v1_2_margin_qc_module_sha256": scorer_sha,
                    "v1_2_manifest_sha256": v1_2_man["v1_2_manifest_sha256"],
                    "v1_2_synthetic_qc_audit_sha256": _sha256_bytes(
                        v1_2_synth_p.read_bytes()
                    ),
                    "v1_1_blk00_cached_slots_intact": out[
                        "v1_1_blk00_cached_slots_intact_on_dev_vol"
                    ],
                    "v1_2_pilot_pre_existing_slots": out[
                        "v1_2_pilot_pre_existing_slots_on_dev_vol"
                    ],
                    "cpu_smoke_elapsed_sec": out["worker_elapsed_sec"],
                    "s1r_effective_spent_usd": bill["s1r_effective_spent_usd"],
                    "all_time_total_project_spent_usd": all_time_usd,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "verify-resume-guard-and-export-sidecar":
        if not v1_2_man_p.exists() or not v1_2_sent_p.exists() or not v1_2_comp_p.exists():
            raise S1RV12GuardError("Required v1.2 manifest, receipt, or companion missing!")
        v1_2_man = json.loads(v1_2_man_p.read_text(encoding="utf-8"))
        _ = _canonical_v1_2_manifest_sha256(v1_2_man, PINNED_V1_2_MANIFEST_BODY_SHA256)
        if scorer_sha != PINNED_V1_2_SCORER_SHA256:
            raise S1RV12GuardError("Co-signed v1.2 scorer SHA changed!")
        # Run local pure-stdlib resume check first before dispatching CPU worker
        _ = _validate_v1_2_sentinel_receipt_for_resume(
            v1_2_sent_p,
            v1_2_comp_p,
            v1_2_man,
            PINNED_V1_2_MANIFEST_BODY_SHA256,
            {PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256, driver_sha},
            scorer_sha,
        )
        eid_sc, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "verify_v1_2_resume_guard_and_interior_sidecar_cpu",
            1,
            V1_2_SIDECAR_AUDIT_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
            active_app_id=str(getattr(app, "app_id", "") or ""),
        )
        try:
            out_sc = export_v1_2_sidecar_and_interior_audit_remote.remote(
                v1_2_sent_p.read_bytes(),
                v1_2_comp_p.read_bytes(),
                v1_2_man,
                driver_sha,
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_sc,
                [float(out_sc["worker_elapsed_sec"])],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid_sc, str(exc))
            raise

        v1_2_sidecar_p.write_text(
            json.dumps(out_sc["sidecar_doc"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        v1_2_report_p.write_text(str(out_sc["report_md"]), encoding="utf-8")
        bill_sc = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "patched_driver_sha256": driver_sha,
                    "preserved_v1_2_manifest_sha256": PINNED_V1_2_MANIFEST_BODY_SHA256,
                    "preserved_v1_2_scorer_sha256": scorer_sha,
                    "preserved_v1_2_sentinel_receipt_sha256": _sha256_bytes(
                        v1_2_sent_p.read_bytes()
                    ),
                    "preserved_v1_2_sentinel_companion_sha256": _sha256_bytes(
                        v1_2_comp_p.read_bytes()
                    ),
                    "v1_2_sidecar_errata_sha256": _sha256_bytes(
                        v1_2_sidecar_p.read_bytes()
                    ),
                    "v1_2_report_sha256": _sha256_bytes(v1_2_report_p.read_bytes()),
                    "resume_guard_checks": out_sc["sidecar_doc"][
                        "resume_cache_validator_8_scenario_audit"
                    ],
                    "within_block_interior_pairs": out_sc["sidecar_doc"][
                        "descriptive_interior_joint_row_ask_mass_diagnostic"
                    ]["within_block_high_minus_low_pairs"],
                    "s1r_effective_spent_usd": bill_sc["s1r_effective_spent_usd"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "run-v1-2-dev-cal-remaining-and-score":
        import math

        from model_zoo.muat_lib.harness.billing_guard import (
            BatchReservationSpec,
            ProjectBillingGuard,
            resolve_shared_billing_registry_path,
        )

        if not confirm_astra_s1r_v1_2_dev_cal_approved:
            raise S1RV12GuardError(
                "dev/cal continuation requires --confirm-astra-s1r-v1-2-dev-cal-approved!"
            )
        if not v1_2_man_p.exists() or not v1_2_sent_p.exists() or not v1_2_comp_p.exists():
            raise S1RV12GuardError("Missing pinned v1.2 manifest, receipt, or companion!")
        if scorer_sha != PINNED_V1_2_SCORER_SHA256:
            raise S1RV12GuardError("Co-signed v1.2 scorer SHA mismatch!")
        if _sha256_bytes(v1_2_sent_p.read_bytes()) != PINNED_V1_2_SENTINEL_RECEIPT_SHA256:
            raise S1RV12GuardError(
                "zoo1_s1r_v1_2_sentinel_receipt.json SHA != pinned 869ad95e...!"
            )
        if _sha256_bytes(v1_2_comp_p.read_bytes()) != PINNED_V1_2_SENTINEL_COMPANION_SHA256:
            raise S1RV12GuardError(
                "zoo1_s1r_v1_2_sentinel_companion.json SHA != pinned ab7c53de...!"
            )

        v1_2_man = json.loads(v1_2_man_p.read_text(encoding="utf-8"))
        _ = _canonical_v1_2_manifest_sha256(v1_2_man, PINNED_V1_2_MANIFEST_BODY_SHA256)
        sent_rec = _validate_v1_2_sentinel_receipt_for_resume(
            v1_2_sent_p,
            v1_2_comp_p,
            v1_2_man,
            PINNED_V1_2_MANIFEST_BODY_SHA256,
            {PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256, driver_sha},
            scorer_sha,
        )
        if (
            sent_rec.get("sentinel_30slot_checkpoints_aggregate_sha256")
            != PINNED_V1_2_SENTINEL_30SLOT_AGGREGATE_SHA256
        ):
            raise S1RV12GuardError("v1.2 pilot 30-slot aggregate digest mismatch!")

        v1_1_man = json.loads(v1_1_man_p.read_text(encoding="utf-8"))
        _, stage_a_sha, selected_recipe = _validate_s1r_stage_a_receipt(
            stage_a_p, v1_1_man, repo_root=REPO_ROOT
        )
        if (
            stage_a_sha != PINNED_STAGE_A_RECEIPT_SHA256
            or str(selected_recipe["recipe_id"]) != PINNED_SELECTED_RECIPE_ID
        ):
            raise S1RV12GuardError("Stage-A receipt or winning recipe A6 mismatch!")

        dev_cal_train_rec_p = m6_dir / "zoo1_s1r_v1_2_dev_cal_training_receipt.json"
        dev_res_p = m6_dir / "zoo1_s1r_v1_2_dev_results.json"
        dev_ab_p = m6_dir / "zoo1_s1r_v1_2_dev_paradigm_ablations.json"
        dev_rep_p = m6_dir / "ZOO1_S1R_V1_2_DEV_REPORT.md"

        rem_blks: list[str] = []
        fresh_trained_total = 0
        if dev_cal_train_rec_p.exists():
            prev_tr = json.loads(dev_cal_train_rec_p.read_text(encoding="utf-8"))
            if prev_tr.get("all_dev_cal_cells_pass_v1_2_85pct_qc") is not True:
                raise S1RV12GuardError(
                    "Cached zoo1_s1r_v1_2_dev_cal_training_receipt.json recorded QC HOLD; "
                    "refusing to overwrite or reserve new compute!"
                )
            if (
                prev_tr.get("v1_2_manifest_sha256_verified")
                != PINNED_V1_2_MANIFEST_BODY_SHA256
                or prev_tr.get("v1_2_margin_qc_module_sha256_verified") != scorer_sha
                or len(prev_tr.get("all_150_slot_digests", {})) != 150
                or len(prev_tr.get("all_130_distinct_checkpoints", [])) != 130
                or len(prev_tr.get("all_20_boundary_source_twin_pairs", [])) != 20
            ):
                raise S1RV12GuardError(
                    "Existing zoo1_s1r_v1_2_dev_cal_training_receipt.json failed schema/pin check!"
                )
            recomp_from_tr = _sha256_bytes(
                "\n".join(
                    f"{k}:{prev_tr['all_150_slot_digests'][k]}"
                    for k in sorted(prev_tr["all_150_slot_digests"])
                ).encode("utf-8")
            )
            if recomp_from_tr != prev_tr.get("dev_cal_150slot_checkpoints_aggregate_sha256"):
                raise S1RV12GuardError(
                    "Recomputed 150-slot digest != stored dev_cal_150slot_checkpoints_aggregate_sha256!"
                )
            if dev_res_p.exists() and dev_ab_p.exists() and dev_rep_p.exists():
                prev_res = json.loads(dev_res_p.read_text(encoding="utf-8"))
                print(
                    json.dumps(
                        {
                            "dev_cal_150slot_checkpoints_aggregate_sha256": recomp_from_tr,
                            "mode": mode,
                            "primary_passes_all_9_gates": prev_res["dev_val_results"][
                                "gate_evaluations"
                            ]["overall_s_rung_pass_earns_next_rung"],
                            "recovered_existing_v1_2_dev_cal_results": True,
                            "zero_new_compute_reserved": True,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
                return
            agg_150_sha = recomp_from_tr
            qc_summary_by_cell = prev_tr["qc_summary_by_split_and_arch"]
            rem_blks = ["RESUMED_FROM_VERIFIED_150SLOT_TRAINING_RECEIPT"] * int(
                prev_tr["fresh_blocks_trained_count"]
            )
            fresh_trained_total = int(prev_tr["fresh_unique_models_trained_in_continuation"])
            need_train_or_inspect = False
        else:
            agg_150_sha = ""
            qc_summary_by_cell = {}
            need_train_or_inspect = True

        guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))

        def _reserve_shared_and_local(
            stage_nm: str,
            n_w: int,
            t_sec: int,
            rate_hr: float,
        ) -> str:
            _ = guard.sync_all_sources(REPO_ROOT)
            act_aid = str(getattr(app, "app_id", "") or "")
            e_id = guard.reserve_batch(
                BatchReservationSpec(
                    study_id="s1r",
                    stage=stage_nm,
                    decorated_timeout_sec=t_sec,
                    n_workers=n_w,
                    rate_usd_per_hr=rate_hr,
                    container_overhead_sec=CONTAINER_OVERHEAD_SEC,
                ),
                study_subcap_usd=UNLOCKED_S1R_SUBCAP_WITH_CONTINGENCY_USD,
                actual_worker_timeout_sec=t_sec,
                app_id=act_aid,
            )
            reg_now = guard.load_registry()
            ent_obj = next(e for e in reg_now["entries"] if e["entry_id"] == e_id)
            _mirror_entry_into_s1r_study_ledger(ledger_p, ent_obj)
            return e_id

        def _finalize_shared_and_local(
            e_id: str,
            *,
            ok: bool,
            elapsed_list: list[float] | None = None,
            err_msg: str = "",
        ) -> None:
            ent_fin = guard.finalize_batch(
                e_id,
                succeeded=ok,
                worker_elapsed_secs=elapsed_list,
                app_id=str(getattr(app, "app_id", "") or ""),
                error_summary=err_msg,
            )
            _mirror_entry_into_s1r_study_ledger(ledger_p, ent_fin)

        if need_train_or_inspect:
            # 1. Inspect & re-verify cached pilot + blk00 checkpoints under v1.2 QC
            eid_insp = _reserve_shared_and_local(
                "v1_2_dev_cal_inspect_and_cached_qc_cpu",
                1,
                V1_2_DEV_CAL_INSPECT_CPU_TIMEOUT_SEC,
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
            try:
                insp = inspect_and_v1_2_qc_cached_dev_cal_cpu.remote(
                    selected_recipe, stage_a_sha
                )
                _finalize_shared_and_local(
                    eid_insp,
                    ok=True,
                    elapsed_list=[float(insp["worker_elapsed_sec"])],
                )
            except Exception as exc:
                _finalize_shared_and_local(eid_insp, ok=False, err_msg=str(exc))
                raise

            pub_subs = [
                s for s in v1_1_man["subjects"] if s["split"] in ("train_cal", "dev_val")
            ]
            digests_150: dict[str, str] = dict(insp["digests"])
            xqc_v1_2_map: dict[str, dict[str, Any]] = dict(insp["xqc_v1_2_by_id"])
            dev_v1_2_map: dict[str, dict[str, Any]] = dict(insp["dev_v1_2_by_id"])
            distinct_130: list[dict[str, Any]] = list(insp["distinct_rows"])
            twins_20: list[dict[str, Any]] = list(insp["twin_rows"])
            block_gates_10: dict[str, dict[str, Any]] = dict(insp["block_gates"])

            rem_blks = sorted(insp["remaining_blocks"])
            fresh_trained_total = 0
            summed_new_train_gpu_sec = 0.0
            wave_idx = 0
            cursor = 0
            while cursor < len(rem_blks):
                batch_blks = rem_blks[
                    cursor : cursor + MAX_CONCURRENT_V1_2_DEV_CAL_SHARDS
                ]
                b_args = [
                    (
                        b_id,
                        [s for s in pub_subs if s["cluster_block_id"] == b_id],
                        selected_recipe,
                        stage_a_sha,
                    )
                    for b_id in batch_blks
                ]
                eid_w = _reserve_shared_and_local(
                    f"v1_2_dev_cal_train_wave{wave_idx}_{len(b_args)}xL4",
                    len(b_args),
                    V1_2_DEV_CAL_SHARD_L4_TIMEOUT_SEC,
                    FULL_L4_CONTAINER_USD_PER_HR,
                )
                try:
                    w_outs = list(train_s1r_v1_2_dev_cal_block_l4.starmap(b_args))
                    _finalize_shared_and_local(
                        eid_w,
                        ok=True,
                        elapsed_list=[float(o["worker_elapsed_sec"]) for o in w_outs],
                    )
                except Exception as exc:
                    _finalize_shared_and_local(eid_w, ok=False, err_msg=str(exc))
                    raise

                for o in w_outs:
                    fresh_trained_total += int(o["fresh_unique_models_trained"])
                    summed_new_train_gpu_sec += float(o["worker_elapsed_sec"])
                    digests_150.update(o["digests"])
                    xqc_v1_2_map.update(o["xqc_v1_2_by_id"])
                    dev_v1_2_map.update(o["dev_v1_2_by_id"])
                    distinct_130.extend(o["distinct_rows"])
                    twins_20.extend(o["twin_rows"])
                    block_gates_10[str(o["block_id"])] = o["arch_gate_result"]
                cursor += len(batch_blks)
                wave_idx += 1

            if len(digests_150) != 150 or len(distinct_130) != 130 or len(twins_20) != 20:
                raise S1RV12GuardError(
                    f"Expected 150 slots / 130 unique / 20 twin pairs, got "
                    f"{len(digests_150)} / {len(distinct_130)} / {len(twins_20)}!"
                )
            if sum(1 for t in twins_20 if t["byte_identical_verified"]) != 20:
                raise S1RV12GuardError(
                    "Not all 20 boundary source twin pairs are byte-identical!"
                )

            agg_150_sha = _sha256_bytes(
                "\n".join(
                    f"{k}:{digests_150[k]}" for k in sorted(digests_150)
                ).encode("utf-8")
            )
            agg_150_json_sha = _sha256_bytes(
                json.dumps(
                    digests_150, sort_keys=True, separators=(",", ":")
                ).encode("ascii")
            )

            qc_summary_by_cell = {}
            all_cells_pass = True
            for sp_nm in ("train_cal", "dev_val"):
                for aid in ("s1_tf_34k", "s1_gru_35k"):
                    cell_subs = [
                        s
                        for s in pub_subs
                        if s["split"] == sp_nm and s["arch_id"] == aid
                    ]
                    cell_uniq = [
                        s
                        for s in cell_subs
                        if not str(s["subject_id"]).endswith(
                            ("_src_high_s0", "_src_high_s1")
                        )
                    ]
                    min_s = math.ceil(MIN_COHORT_V1_2_QUAL_RATE * len(cell_subs))
                    min_u = math.ceil(MIN_COHORT_V1_2_QUAL_RATE * len(cell_uniq))
                    xs = sum(
                        1
                        for s in cell_subs
                        if xqc_v1_2_map[str(s["subject_id"])]["qualified_v1_2"]
                    )
                    xu = sum(
                        1
                        for s in cell_uniq
                        if xqc_v1_2_map[str(s["subject_id"])]["qualified_v1_2"]
                    )
                    ds = sum(
                        1
                        for s in cell_subs
                        if dev_v1_2_map[str(s["subject_id"])]["qualified_v1_2"]
                    )
                    du = sum(
                        1
                        for s in cell_uniq
                        if dev_v1_2_map[str(s["subject_id"])]["qualified_v1_2"]
                    )
                    cell_ok = bool(
                        xs >= min_s and xu >= min_u and ds >= min_s and du >= min_u
                    )
                    if not cell_ok:
                        all_cells_pass = False
                    qc_summary_by_cell[f"{sp_nm}::{aid}"] = {
                        "arch_id": aid,
                        "cell_passed_v1_2_85pct_gate": cell_ok,
                        "d_eval_dev_v1_2_qualified_slots": ds,
                        "d_eval_dev_v1_2_qualified_unique_weights": du,
                        "d_eval_dev_v1_2_slot_rate": round(ds / float(len(cell_subs)), 6),
                        "d_eval_dev_v1_2_unique_rate": round(
                            du / float(len(cell_uniq)), 6
                        ),
                        "min_required_slots": min_s,
                        "min_required_unique_weights": min_u,
                        "split": sp_nm,
                        "total_slots": len(cell_subs),
                        "total_unique_weights": len(cell_uniq),
                        "xqc_v1_2_qualified_slots": xs,
                        "xqc_v1_2_qualified_unique_weights": xu,
                        "xqc_v1_2_slot_rate": round(xs / float(len(cell_subs)), 6),
                        "xqc_v1_2_unique_rate": round(xu / float(len(cell_uniq)), 6),
                    }

            bill_after_train = guard.sync_all_sources(REPO_ROOT)
            distinct_130_sorted = sorted(
                distinct_130, key=lambda r: str(r["representative_subject_id"])
            )
            twins_20_sorted = sorted(
                twins_20,
                key=lambda r: (
                    str(r["cluster_block_id"]),
                    str(r["low_or_first_slot_id"]),
                ),
            )
            train_rec_doc = {
                "all_20_boundary_source_twin_pairs": twins_20_sorted,
                "all_130_distinct_checkpoints": distinct_130_sorted,
                "all_150_slot_digests": dict(sorted(digests_150.items())),
                "all_dev_cal_cells_pass_v1_2_85pct_qc": all_cells_pass,
                "block_level_v1_2_gates": dict(sorted(block_gates_10.items())),
                "cached_blocks_verified_count": len(insp["cached_complete_blocks"]),
                "dev_cal_150slot_checkpoints_aggregate_sha256": agg_150_sha,
                "dev_cal_150slot_checkpoints_canonical_json_sha256": agg_150_json_sha,
                "driver_sha256_verified": driver_sha,
                "fresh_blocks_trained_count": len(rem_blks),
                "fresh_unique_models_trained_in_continuation": fresh_trained_total,
                "modal_app_id": str(getattr(app, "app_id", "") or ""),
                "pinned_v1_1_blk00_30slot_aggregate_sha256_verified": insp[
                    "v1_1_blk00_30slot_aggregate_sha256_verified"
                ],
                "pinned_v1_2_pilot_30slot_aggregate_sha256_verified": insp[
                    "v1_2_pilot_30slot_aggregate_sha256_verified"
                ],
                "pinned_v1_2_sentinel_companion_sha256_verified": (
                    PINNED_V1_2_SENTINEL_COMPANION_SHA256
                ),
                "pinned_v1_2_sentinel_receipt_sha256_verified": (
                    PINNED_V1_2_SENTINEL_RECEIPT_SHA256
                ),
                "protocol_version": "v1.2_dev_cal_only_150slot_cohort_and_20arm_eval",
                "qc_summary_by_split_and_arch": qc_summary_by_cell,
                "rung_id": "S1R",
                "same_sign_byte_identical_source_pairs_verified": 20,
                "schema_version": "muat_zoo1_s1r_v1_2_dev_cal_training_receipt_v1",
                "scope_enforcement": {
                    "evaluator_vault_mounted": False,
                    "sealed_test_checkpoints_generated": 0,
                    "sealed_volume_mounted": False,
                },
                "selected_recipe_id": PINNED_SELECTED_RECIPE_ID,
                "shared_billing_after_dev_cal_training": bill_after_train,
                "stage_a_receipt_sha256_verified": stage_a_sha,
                "summed_new_training_gpu_elapsed_sec": round(summed_new_train_gpu_sec, 4),
                "v1_1_manifest_sha256_verified": PINNED_V1_1_MANIFEST_BODY_SHA256,
                "v1_2_manifest_sha256_verified": PINNED_V1_2_MANIFEST_BODY_SHA256,
                "v1_2_margin_qc_module_sha256_verified": scorer_sha,
            }
            dev_cal_train_rec_p.write_text(
                json.dumps(train_rec_doc, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if not all_cells_pass:
                raise S1RV12GuardError(
                    f"S1-R v1.2 dev/cal cohort QC HOLD; preserved receipt at {dev_cal_train_rec_p}!"
                )

        # 2. Evaluate 20-arm native behavioral weight editor + paradigm ablations on dev_val
        offline_ms = round(float(sent_rec["cold_sec_per_unique_model"]) * 1000.0, 3)
        eid_eval = _reserve_shared_and_local(
            "v1_2_dev_val_20arm_native_editor_and_ablations_l4",
            1,
            V1_2_DEV_EVAL_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            ev_out = evaluate_s1r_v1_2_dev_val_and_render_report_l4.remote(
                selected_recipe,
                stage_a_sha,
                agg_150_sha,
                qc_summary_by_cell,
                offline_ms,
                driver_sha,
            )
            _finalize_shared_and_local(
                eid_eval,
                ok=True,
                elapsed_list=[float(ev_out["worker_elapsed_sec"])],
            )
        except Exception as exc:
            _finalize_shared_and_local(eid_eval, ok=False, err_msg=str(exc))
            raise

        bill_final = guard.sync_all_sources(REPO_ROOT)
        train_rec_sha = _sha256_bytes(dev_cal_train_rec_p.read_bytes())
        dev_ab_doc = {
            "bound_dev_cal_150slot_checkpoints_aggregate_sha256": agg_150_sha,
            "bound_dev_cal_training_receipt_sha256": train_rec_sha,
            "driver_sha256_verified": driver_sha,
            "schema_version": "muat_zoo1_s1r_v1_2_dev_paradigm_ablations_v1",
            **ev_out["dev_paradigm_ablations"],
        }
        dev_ab_p.write_text(
            json.dumps(dev_ab_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        dev_ab_sha = _sha256_bytes(dev_ab_p.read_bytes())

        dev_res_doc = {
            "bound_dev_cal_150slot_checkpoints_aggregate_sha256": agg_150_sha,
            "bound_dev_cal_training_receipt_sha256": train_rec_sha,
            "bound_dev_paradigm_ablations_sha256": dev_ab_sha,
            "bound_v1_2_sentinel_companion_sha256": PINNED_V1_2_SENTINEL_COMPANION_SHA256,
            "bound_v1_2_sentinel_receipt_sha256": PINNED_V1_2_SENTINEL_RECEIPT_SHA256,
            "descriptive_interior_within_block_pairs": ev_out[
                "descriptive_interior_within_block_pairs"
            ],
            "dev_eval_worker_elapsed_sec": ev_out["worker_elapsed_sec"],
            "dev_val_results": ev_out["dev_val_results"],
            "driver_sha256_verified": driver_sha,
            "modal_app_id": str(getattr(app, "app_id", "") or ""),
            "protocol_version": "v1.2_dev_cal_only_150slot_cohort_and_20arm_eval",
            "qc_summary_by_split_and_arch": qc_summary_by_cell,
            "rung_id": "S1R",
            "schema_version": "muat_zoo1_s1r_v1_2_dev_results_v1",
            "scope_enforcement": {
                "evaluator_vault_mounted": False,
                "sealed_test_checkpoints_generated": 0,
                "sealed_volume_mounted": False,
            },
            "selected_recipe_id": PINNED_SELECTED_RECIPE_ID,
            "shared_billing_after_dev_val_evaluation": bill_final,
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "v1_1_manifest_sha256_verified": PINNED_V1_1_MANIFEST_BODY_SHA256,
            "v1_2_manifest_sha256_verified": PINNED_V1_2_MANIFEST_BODY_SHA256,
            "v1_2_margin_qc_module_sha256_verified": scorer_sha,
        }
        dev_res_p.write_text(
            json.dumps(dev_res_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        dev_rep_p.write_text(str(ev_out["dev_report_md"]), encoding="utf-8")

        promo_out = ev_out["dev_val_results"]["gate_evaluations"][
            "simplicity_and_resolution_promotion_decision"
        ]
        print(
            json.dumps(
                {
                    "dev_cal_150slot_checkpoints_aggregate_sha256": agg_150_sha,
                    "dev_cal_training_receipt_sha256": train_rec_sha,
                    "dev_eval_worker_elapsed_sec": ev_out["worker_elapsed_sec"],
                    "dev_paradigm_ablations_sha256": dev_ab_sha,
                    "dev_report_sha256": _sha256_bytes(dev_rep_p.read_bytes()),
                    "dev_results_sha256": _sha256_bytes(dev_res_p.read_bytes()),
                    "driver_sha256": driver_sha,
                    "fresh_blocks_trained_count": len(rem_blks),
                    "fresh_unique_models_trained": fresh_trained_total,
                    "modal_app_id": str(getattr(app, "app_id", "") or ""),
                    "mode": mode,
                    "primary_gate_flags": ev_out["dev_val_results"]["gate_evaluations"][
                        "primary_pooled_blend_head"
                    ],
                    "promotion_decision": promo_out,
                    "qc_summary_by_split_and_arch": qc_summary_by_cell,
                    "shared_billing_after_dev_val": bill_final,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "export-v1-2-dev-parity-sidecar":
        from model_zoo.muat_lib.harness.billing_guard import (
            BatchReservationSpec,
            ProjectBillingGuard,
            resolve_shared_billing_registry_path,
        )

        dev_cal_train_rec_p = m6_dir / "zoo1_s1r_v1_2_dev_cal_training_receipt.json"
        dev_res_p = m6_dir / "zoo1_s1r_v1_2_dev_results.json"
        dev_ab_p = m6_dir / "zoo1_s1r_v1_2_dev_paradigm_ablations.json"
        dev_parity_sidecar_p = m6_dir / "zoo1_s1r_v1_2_dev_parity_sidecar.json"

        for p_chk, exp_sha in (
            (v1_2_sent_p, PINNED_V1_2_SENTINEL_RECEIPT_SHA256),
            (v1_2_comp_p, PINNED_V1_2_SENTINEL_COMPANION_SHA256),
            (dev_cal_train_rec_p, PINNED_V1_2_DEV_CAL_TRAINING_RECEIPT_SHA256),
            (dev_res_p, PINNED_V1_2_DEV_RESULTS_SHA256),
            (dev_ab_p, PINNED_V1_2_DEV_PARADIGM_ABLATIONS_SHA256),
        ):
            if not p_chk.exists():
                raise S1RV12GuardError(f"Missing pinned immutable artifact: {p_chk}")
            act_sha = _sha256_bytes(p_chk.read_bytes())
            if act_sha != exp_sha:
                raise S1RV12GuardError(
                    f"Immutable artifact modified: {p_chk.name} {act_sha} != {exp_sha}"
                )

        sent_rec = json.loads(v1_2_sent_p.read_text(encoding="utf-8"))
        offline_ms = round(float(sent_rec["cold_sec_per_unique_model"]) * 1000.0, 3)

        guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
        _ = guard.sync_all_sources(REPO_ROOT)
        eid_ps = guard.reserve_batch(
            BatchReservationSpec(
                study_id="s1r",
                stage="export_v1_2_dev_parity_sidecar_readonly_l4",
                decorated_timeout_sec=V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC,
                n_workers=1,
                rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
                container_overhead_sec=CONTAINER_OVERHEAD_SEC,
            ),
            study_subcap_usd=UNLOCKED_S1R_SUBCAP_WITH_CONTINGENCY_USD,
            actual_worker_timeout_sec=V1_2_DEV_PARITY_SIDECAR_L4_TIMEOUT_SEC,
            app_id=str(getattr(app, "app_id", "") or ""),
        )
        reg_now = guard.load_registry()
        ent_obj = next(e for e in reg_now["entries"] if e["entry_id"] == eid_ps)
        _mirror_entry_into_s1r_study_ledger(ledger_p, ent_obj)
        try:
            out_ps = export_s1r_v1_2_dev_parity_sidecar_l4.remote(
                dev_res_p.read_bytes(),
                PINNED_V1_2_DEV_RESULTS_SHA256,
                PINNED_V1_2_DEV_CAL_TRAINING_RECEIPT_SHA256,
                PINNED_V1_2_DEV_PARADIGM_ABLATIONS_SHA256,
                PINNED_V1_2_DEV_CAL_150SLOT_AGGREGATE_SHA256,
                offline_ms,
                driver_sha,
            )
            ent_fin = guard.finalize_batch(
                eid_ps,
                succeeded=True,
                worker_elapsed_secs=[float(out_ps["worker_elapsed_sec"])],
                app_id=str(getattr(app, "app_id", "") or ""),
            )
            _mirror_entry_into_s1r_study_ledger(ledger_p, ent_fin)
        except Exception as exc:
            ent_fail = guard.finalize_batch(
                eid_ps,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or ""),
                error_summary=str(exc),
            )
            _mirror_entry_into_s1r_study_ledger(ledger_p, ent_fail)
            raise

        bill_ps = guard.sync_all_sources(REPO_ROOT)
        sidecar_doc = out_ps["sidecar_doc"]
        sidecar_doc["modal_app_id"] = str(getattr(app, "app_id", "") or "")
        sidecar_doc["shared_billing_after_parity_sidecar"] = bill_ps
        dev_parity_sidecar_p.write_text(
            json.dumps(sidecar_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Re-verify all 5 immutable receipts remain 100% byte-identical after writing sidecar
        for p_chk, exp_sha in (
            (v1_2_sent_p, PINNED_V1_2_SENTINEL_RECEIPT_SHA256),
            (v1_2_comp_p, PINNED_V1_2_SENTINEL_COMPANION_SHA256),
            (dev_cal_train_rec_p, PINNED_V1_2_DEV_CAL_TRAINING_RECEIPT_SHA256),
            (dev_res_p, PINNED_V1_2_DEV_RESULTS_SHA256),
            (dev_ab_p, PINNED_V1_2_DEV_PARADIGM_ABLATIONS_SHA256),
        ):
            if _sha256_bytes(p_chk.read_bytes()) != exp_sha:
                raise S1RV12GuardError(f"Immutable receipt {p_chk.name} altered!")

        canon = sidecar_doc["canonical_scaling_law_measurement_contract_v1_2"]
        print(
            json.dumps(
                {
                    "canonical_gate_scorer_parity_checks": canon[
                        "canonical_gate_scorer_parity_checks"
                    ],
                    "dev_parity_sidecar_sha256": _sha256_bytes(
                        dev_parity_sidecar_p.read_bytes()
                    ),
                    "driver_sha256": driver_sha,
                    "historical_v1_1_addon_observations_and_corrections": sidecar_doc[
                        "historical_v1_1_addon_observations_and_corrections"
                    ],
                    "modal_app_id": sidecar_doc["modal_app_id"],
                    "mode": mode,
                    "per_architecture_canonical_summary": canon[
                        "per_architecture_canonical_summary"
                    ],
                    "shared_billing_after_parity_sidecar": bill_ps,
                    "stage1_vs_stage2_penc_corner_decomposition": canon[
                        "stage1_vs_stage2_penc_corner_decomposition"
                    ]["summary_by_arch_and_pooled"],
                    "worker_elapsed_sec": out_ps["worker_elapsed_sec"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode != "run-v1-2-sentinel-only":
        raise S1RV12GuardError(f"Unsupported mode: {mode}")

    if not confirm_astra_s1r_v1_2_sentinel_approved:
        raise S1RV12GuardError(
            "v1.2 pilot requires --confirm-astra-s1r-v1-2-sentinel-approved!"
        )
    if (
        PINNED_V1_2_MANIFEST_BODY_SHA256 == "UNPINNED_INITIAL_BUILD"
        or len(PINNED_V1_2_MANIFEST_BODY_SHA256) != 64
    ):
        raise S1RV12GuardError("PINNED_V1_2_MANIFEST_BODY_SHA256 must be 64-hex pinned!")
    if not v1_2_man_p.exists():
        raise S1RV12GuardError(f"Missing {v1_2_man_p}!")

    v1_2_man = json.loads(v1_2_man_p.read_text(encoding="utf-8"))
    _ = _canonical_v1_2_manifest_sha256(v1_2_man, PINNED_V1_2_MANIFEST_BODY_SHA256)
    if v1_2_man.get("v1_2_margin_qc_module_sha256") != scorer_sha:
        raise S1RV12GuardError("Scorer SHA mismatch vs pinned v1.2 manifest!")

    v1_1_man = json.loads(v1_1_man_p.read_text(encoding="utf-8"))
    _, stage_a_sha, selected_recipe = _validate_s1r_stage_a_receipt(
        stage_a_p, v1_1_man, repo_root=REPO_ROOT
    )
    if (
        stage_a_sha != PINNED_STAGE_A_RECEIPT_SHA256
        or str(selected_recipe["recipe_id"]) != PINNED_SELECTED_RECIPE_ID
    ):
        raise S1RV12GuardError("Stage-A receipt or winning recipe A6 mismatch!")

    if v1_2_sent_p.exists():
        existing = _validate_v1_2_sentinel_receipt_for_resume(
            v1_2_sent_p,
            v1_2_comp_p,
            v1_2_man,
            PINNED_V1_2_MANIFEST_BODY_SHA256,
            {PINNED_APPROVED_COLD_PILOT_DRIVER_SHA256, driver_sha},
            scorer_sha,
        )
        print(
            json.dumps(
                {
                    **existing,
                    "recovered_existing_v1_2_sentinel_receipt": True,
                    "zero_new_compute_reserved": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    bill_pre = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
    pilot_ub = round(
        2.0
        * ((float(V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC) + CONTAINER_OVERHEAD_SEC) / 3600.0)
        * FULL_L4_CONTAINER_USD_PER_HR,
        6,
    )
    all_time_pre = HISTORICAL_CLOSED_PRE_C1E_USD + float(
        bill_pre["combined_effective_spent_usd"]
    )
    if all_time_pre + pilot_ub > GLOBAL_TOTAL_PROJECT_CAP_USD + 1e-9:
        raise S1RV12GuardError(
            f"All-time project worst-case ${all_time_pre + pilot_ub:.6f} > $50.00!"
        )

    sent_blks = sorted(V1_2_SENTINEL_BLOCK_IDS)
    args_sent = [
        (
            blk_id,
            [
                s
                for s in v1_2_man["v1_2_sentinel_subjects_30_slots"]
                if s["cluster_block_id"] == blk_id
            ],
            selected_recipe,
            stage_a_sha,
        )
        for blk_id in sent_blks
    ]
    eid_s, _ = _reserve_s1r_stage_before_launch(
        REPO_ROOT,
        ledger_p,
        "cold_sentinel_v1_2_tf_blk01_gru_blk02_l4",
        len(args_sent),
        V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC,
        FULL_L4_CONTAINER_USD_PER_HR,
        active_app_id=str(getattr(app, "app_id", "") or ""),
    )
    try:
        outs = list(train_s1r_v1_2_sentinel_block_l4.starmap(args_sent))
        _finalize_s1r_stage_after_return(
            ledger_p,
            eid_s,
            [float(o["worker_elapsed_sec"]) for o in outs],
            FULL_L4_CONTAINER_USD_PER_HR,
        )
    except Exception as exc:
        _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid_s, str(exc))
        raise

    total_fresh = sum(int(o["fresh_unique_models_trained"]) for o in outs)
    sum_sec = sum(float(o["worker_elapsed_sec"]) for o in outs)
    eq_pairs = sum(int(o["same_sign_byte_identical_source_pairs"]) for o in outs)

    per_arch_qc: dict[str, Any] = {}
    all_digests: dict[str, str] = {}
    all_distinct_rows: list[dict[str, Any]] = []
    all_twin_rows: list[dict[str, Any]] = []
    all_slot_rows: list[dict[str, Any]] = []
    all_arch_ok = True
    total_q_slots_dev = 0

    for o in outs:
        aid = str(o["arch_id"])
        blk_id = str(o["block_id"])
        blk_subs = [
            s
            for s in v1_2_man["v1_2_sentinel_subjects_30_slots"]
            if s["cluster_block_id"] == blk_id
        ]
        gate_res = o["arch_gate_result"]
        per_arch_qc[aid] = gate_res
        if not gate_res["arch_passed_v1_2_gate"]:
            all_arch_ok = False
        total_q_slots_dev += int(gate_res["d_eval_dev_v1_2_qualified_slots"])
        all_digests.update(o["digests"])
        all_distinct_rows.extend(o["distinct_rows"])
        all_twin_rows.extend(o["twin_rows"])
        for sp in blk_subs:
            sid = str(sp["subject_id"])
            all_slot_rows.append(
                {
                    "subject_id": sid,
                    "arch_id": aid,
                    "cluster_block_id": blk_id,
                    "role": sp["role"],
                    "u": sp["u"],
                    "v": sp["v"],
                    "world_strength": sp["world_strength"],
                    "sib_id": sp["sib_id"],
                    "lineage_seed": sp["lineage_seed"],
                    "checkpoint_pt_sha256": o["digests"][sid],
                    "xqc_540_qualified_v1_2": o["xqc_v1_2_by_id"][sid]["qualified_v1_2"],
                    "d_eval_dev_384_qualified_v1_2": o["dev_v1_2_by_id"][sid][
                        "qualified_v1_2"
                    ],
                }
            )

    agg_30_sha = _sha256_bytes(
        "\n".join(f"{k}:{all_digests[k]}" for k in sorted(all_digests)).encode("utf-8")
    )
    cold_sec_per_model = sum_sec / max(1, total_fresh)
    # Remaining untrained work after caching blk00 (2 blocks) + v1.2 pilot (2 blocks):
    # 18 remaining blocks (6 dev/cal + 12 sealed = 234 unique models) + 3 evals
    rem_l4_sec = (
        234.0 * cold_sec_per_model
        + 18.0 * CONTAINER_OVERHEAD_SEC
        + 3.0 * (180.0 + CONTAINER_OVERHEAD_SEC)
    )
    proj_rem_usd = round(
        (rem_l4_sec / 3600.0) * FULL_L4_CONTAINER_USD_PER_HR + 0.04, 6
    )
    bill_after = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
    s1r_now = float(bill_after["s1r_effective_spent_usd"])
    all_time_after = round(
        HISTORICAL_CLOSED_PRE_C1E_USD + float(bill_after["combined_effective_spent_usd"]),
        6,
    )
    pilot_within_2p50 = bool(s1r_now <= HARD_PRE_COSIGN_S1R_SUBCAP_USD)
    post_cosign_4p50_ok = bool(
        total_fresh == 26
        and (s1r_now + proj_rem_usd) <= POST_COSIGN_CONDITIONAL_S1R_SUBCAP_USD
        and (all_time_after + proj_rem_usd) <= GLOBAL_TOTAL_PROJECT_CAP_USD
    )

    comp_doc = {
        "schema_version": "muat_zoo1_s1r_v1_2_sentinel_companion_v1",
        "v1_2_manifest_sha256_verified": PINNED_V1_2_MANIFEST_BODY_SHA256,
        "sentinel_30slot_checkpoints_aggregate_sha256": agg_30_sha,
        "distinct_checkpoint_count": len(all_distinct_rows),
        "scheduled_slot_count": len(all_slot_rows),
        "four_twin_source_mappings_and_digests": all_twin_rows,
        "distinct_checkpoints": all_distinct_rows,
        "all_30_scheduled_slots": all_slot_rows,
    }
    v1_2_comp_p.write_text(
        json.dumps(comp_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    comp_sha = _sha256_bytes(v1_2_comp_p.read_bytes())

    sent_rec = {
        "schema_version": "muat_zoo1_s1r_v1_2_sentinel_receipt_v1",
        "rung_id": "S1R",
        "protocol_version": "v1.2_prospective_margin_aware_fresh_26model_pilot",
        "driver_sha256_verified": driver_sha,
        "v1_2_margin_qc_module_sha256_verified": scorer_sha,
        "v1_2_manifest_sha256_verified": PINNED_V1_2_MANIFEST_BODY_SHA256,
        "preserved_v1_1_sentinel_receipt_sha256": PINNED_V1_1_SENTINEL_RECEIPT_SHA256,
        "stage_a_receipt_sha256_verified": stage_a_sha,
        "selected_recipe_id": PINNED_SELECTED_RECIPE_ID,
        "modal_app_id": str(getattr(app, "app_id", "")),
        "sentinel_blocks": sent_blks,
        "cold_fresh_unique_models_trained": total_fresh,
        "sentinel_total_slots": 30,
        "sentinel_d_eval_dev_v1_2_qualified_slots": total_q_slots_dev,
        "sentinel_d_eval_dev_v1_2_qualification_rate": round(
            total_q_slots_dev / 30.0, 6
        ),
        "same_sign_byte_identical_source_pairs": eq_pairs,
        "sentinel_30slot_checkpoints_aggregate_sha256": agg_30_sha,
        "v1_2_companion_sha256": comp_sha,
        "per_architecture_v1_2_qc": per_arch_qc,
        "all_architectures_pass_v1_2_85pct_qc": all_arch_ok,
        "summed_gpu_elapsed_sec": round(sum_sec, 4),
        "cold_sec_per_unique_model": round(cold_sec_per_model, 6),
        "remaining_untrained_blocks_count": 18,
        "remaining_untrained_unique_models_count": 234,
        "projected_remaining_18block_train_plus_eval_usd": proj_rem_usd,
        "pilot_within_current_2p50_s1r_subcap": pilot_within_2p50,
        "post_cosign_4p50_cost_projection_passed": post_cosign_4p50_ok,
        "all_time_total_project_spent_after_pilot_usd": all_time_after,
        "billing_after_v1_2_sentinel": bill_after,
    }
    v1_2_sent_p.write_text(
        json.dumps(sent_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if (
        total_fresh != 26
        or not all_arch_ok
        or not pilot_within_2p50
        or not post_cosign_4p50_ok
    ):
        raise S1RV12GuardError(
            f"S1-R v1.2 SENTINEL HOLD: fresh={total_fresh}/26, qc_ok={all_arch_ok}, "
            f"pilot_le_2p50={pilot_within_2p50}, proj_le_4p50={post_cosign_4p50_ok}, "
            f"proj_rem=${proj_rem_usd}"
        )
    print(json.dumps(sent_rec, indent=2, sort_keys=True))
