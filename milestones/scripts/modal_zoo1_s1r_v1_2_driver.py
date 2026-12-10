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
GLOBAL_TOTAL_PROJECT_CAP_USD = 50.00
HISTORICAL_CLOSED_PRE_C1E_USD = 10.705772

FULL_L4_CONTAINER_USD_PER_HR = 1.15
CPU_HELPER_CONTAINER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0

V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC = 240
V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC = 780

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
        ignore=["**/__pycache__", "**/*.pyc", "**/runs/**"],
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
        "train_s1r_v1_2_sentinel_block_l4": "V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC",
    }
    const_vals = {
        "V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC": V1_2_BUILD_SMOKE_CPU_TIMEOUT_SEC,
        "V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC": V1_2_SENTINEL_SHARD_L4_TIMEOUT_SEC,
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


def _validate_v1_2_sentinel_receipt_for_resume(
    receipt_p: Path,
    expected_v1_2_manifest_sha: str,
    expected_driver_sha: str,
    expected_scorer_sha: str,
) -> dict[str, Any]:
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    if rec.get("v1_2_manifest_sha256_verified") != expected_v1_2_manifest_sha:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt manifest SHA mismatch!")
    if rec.get("driver_sha256_verified") != expected_driver_sha:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt driver SHA mismatch!")
    if rec.get("v1_2_margin_qc_module_sha256_verified") != expected_scorer_sha:
        raise S1RV12GuardError("Cached v1.2 sentinel receipt scorer SHA mismatch!")
    if sorted(rec.get("sentinel_blocks", [])) != sorted(V1_2_SENTINEL_BLOCK_IDS):
        raise S1RV12GuardError("Cached v1.2 sentinel blocks mismatch!")
    if int(rec.get("cold_fresh_unique_models_trained", 0)) != 26:
        raise S1RV12GuardError("Cached v1.2 sentinel fresh model count != 26!")
    if int(rec.get("same_sign_byte_identical_source_pairs", 0)) != 4:
        raise S1RV12GuardError("Cached v1.2 sentinel twin source pairs != 4!")

    per_arch = rec.get("per_architecture_v1_2_qc", {})
    if sorted(per_arch.keys()) != ["s1_gru_35k", "s1_tf_34k"]:
        raise S1RV12GuardError("Cached v1.2 sentinel missing architecture keys!")
    for aid, a_blk in per_arch.items():
        if (
            int(a_blk.get("xqc_v1_2_qualified_slots", 0)) < 13
            or int(a_blk.get("xqc_v1_2_qualified_unique_weights", 0)) < 12
            or int(a_blk.get("d_eval_dev_v1_2_qualified_slots", 0)) < 13
            or int(a_blk.get("d_eval_dev_v1_2_qualified_unique_weights", 0)) < 12
        ):
            raise S1RV12GuardError(
                f"Cached v1.2 sentinel FAILED on {aid}; keeping sentinel in HOLD!"
            )
    if not bool(rec.get("all_architectures_pass_v1_2_85pct_qc", False)):
        raise S1RV12GuardError("Cached v1.2 sentinel recorded QC HOLD!")
    if not bool(rec.get("post_cosign_4p50_cost_projection_passed", False)):
        raise S1RV12GuardError("Cached v1.2 sentinel recorded cost projection HOLD!")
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


@app.local_entrypoint()
def main(
    mode: str = "build-v1-2-manifest-and-cpu-smoke",
    confirm_astra_s1r_v1_2_sentinel_approved: bool = False,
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
            PINNED_V1_2_MANIFEST_BODY_SHA256,
            driver_sha,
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
