"""Unit tests for Real-HF A3 Stage 2 Pre-Score v1.2.1 invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model_zoo.muat_lib.real_hf_prescore import (
    B10_HADAMARD12_SIGN_STRINGS,
    PRESERVED_CPU_RECEIPT_V1_2_3_SHA256,
    PRESERVED_PRESCORE_V1_2_1_SHA256,
    PRESERVED_PRESCORE_V1_2_2_SHA256,
    PRESERVED_PRESCORE_V1_2_3_SHA256,
    build_prescore_v1_2_1_artifact,
    build_prescore_v1_2_2_artifact,
    build_prescore_v1_2_3_artifact,
    build_prescore_v1_2_4_artifact,
    compute_convex_target_distribution,
    compute_ytrue_routed_convex_target_distribution,
    permute_food101_class_within_group,
    verify_prescore_v1_2_1_invariants,
    verify_prescore_v1_2_2_invariants,
    verify_prescore_v1_2_3_invariants,
    verify_prescore_v1_2_4_invariants,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESCORE_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_pilot_prescore_v1_2_1.json"
)
PRESCORE_V122_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_pilot_prescore_v1_2_2.json"
)
PRESCORE_V123_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_pilot_prescore_v1_2_3.json"
)
CPU_RECEIPT_V123_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_pilot_v1_2_3_cpu_acceptance_receipt.json"
)


def test_prescore_v1_2_1_artifact_and_hadamard12_dot_bound() -> None:
    art = build_prescore_v1_2_1_artifact()
    summary = verify_prescore_v1_2_1_invariants(art)
    assert summary["prescore_invariants_passed"] is True
    assert summary["p2_unique_target_functions"] == 50
    assert abs(summary["b10_max_abs_normalized_dot"] - 0.2) < 1e-9
    assert summary["fixed_promotion_denominator"] == 9
    assert summary["min_wins_required"] == 8

    assert PRESCORE_PATH.exists()
    on_disk = json.loads(PRESCORE_PATH.read_text(encoding="utf-8"))
    assert on_disk == art
    expected_txt = json.dumps(art, indent=2, sort_keys=True) + "\n"
    assert hashlib.sha256(PRESCORE_PATH.read_bytes()).hexdigest() == hashlib.sha256(
        expected_txt.encode("utf-8")
    ).hexdigest()
    assert tuple(on_disk["p2_b10_hadamard12_audit"]["sign_strings"]) == B10_HADAMARD12_SIGN_STRINGS


def test_prescore_v1_2_1_convex_target_and_permutations() -> None:
    for g in range(10):
        seen_pos = {permute_food101_class_within_group(6 * g + c, g, 1) for c in range(6)}
        seen_neg = {permute_food101_class_within_group(6 * g + c, g, -1) for c in range(6)}
        expected = {6 * g + c for c in range(6)}
        assert seen_pos == expected
        assert seen_neg == expected
        for c in range(6):
            cls = 6 * g + c
            assert permute_food101_class_within_group(cls, g, 1) != cls
            assert permute_food101_class_within_group(cls, g, -1) != cls

    # Worst-case near-tie on-slice input: y0=12 (group 2), target under -1 is 14 with 0.49999 base mass
    p0 = [0.0] * 101
    p0[12] = 0.50001
    p0[14] = 0.49999
    p_star, on_slice, y0, yt = compute_convex_target_distribution(p0, {2: -1})
    assert on_slice is True
    assert y0 == 12
    assert yt == 14
    assert max(range(101), key=lambda i: p_star[i]) == 14
    assert p_star[14] - p0[14] >= 0.375 - 1e-6


def test_prescore_v1_2_2_option1_quarantine_and_electra_size_correction() -> None:
    assert (
        hashlib.sha256(PRESCORE_PATH.read_bytes()).hexdigest()
        == PRESERVED_PRESCORE_V1_2_1_SHA256
    )
    dummy_bert_parity = {
        "child_or_daudit_queries_in_preflight": 0,
        "parents_verified": [
            {
                "full_seq_max_abs_diff_vs_prediction_logits": 0.0,
                "parent_repo_id": "google/bert_uncased_L-2_H-128_A-2",
                "pos0_max_abs_diff_vs_prediction_logits": 0.0,
                "public_probe_validation_examples_queried": 2,
            }
        ],
    }
    art_v122 = build_prescore_v1_2_2_artifact(
        REPO_ROOT, bert_hook_parity_preflight=dummy_bert_parity
    )
    res_v122 = verify_prescore_v1_2_2_invariants(art_v122, repo_root=REPO_ROOT)
    assert res_v122["prescore_v1_2_2_invariants_passed"] is True
    assert res_v122["eligible_primary_grid_branches"] == 7
    assert res_v122["infeasible_na_branches"] == 2
    assert res_v122["max_observable_wins_over_fixed_9"] == 7
    assert res_v122["prospective_stage3_disposition"] == "STAGE_3_NOT_EARNED"

    size_aud = art_v122["astra_replacement_release_disposition"][
        "corrected_electra_parent_storage_aliasing_size_audit"
    ]
    assert size_aud["distinct_referenced_float_storage_elements"] == 6_341_690
    assert size_aud["below_10m_unique_parameter_ceiling"] is True
    assert (
        art_v122["astra_replacement_release_disposition"]["quarantine_status"]
        == "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED"
    )


def test_prescore_v1_2_3_ytrue_routing_collisions_and_invariants() -> None:
    assert PRESCORE_V122_PATH.exists()
    assert (
        hashlib.sha256(PRESCORE_V122_PATH.read_bytes()).hexdigest()
        == PRESERVED_PRESCORE_V1_2_2_SHA256
    )

    # 1. Changed case (`y_true=0`, `+1` swap -> `t=1 != y0=80`)
    p_chg = [0.002] * 101
    p_chg[80] = 0.80
    s_chg = sum(p_chg)
    p_chg = [v / s_chg for v in p_chg]
    r_chg = compute_ytrue_routed_convex_target_distribution(
        p_chg, y_true=0, active_group_to_sign={0: 1}
    )
    assert r_chg["in_active_slice"] is True
    assert r_chg["is_changed_case"] is True
    assert r_chg["is_collision"] is False
    assert r_chg["target_class"] == 1
    assert max(range(101), key=lambda i: r_chg["p_star"][i]) == 1
    assert r_chg["p_star"][1] - p_chg[1] >= 0.375 - 1e-6

    # 2. Collision case (`y_true=0`, `+1` swap -> `t=1 == y0=1`, no substitute class!)
    p_col = [0.0] * 101
    p_col[1] = 0.75
    p_col[0] = 0.25
    r_col = compute_ytrue_routed_convex_target_distribution(
        p_col, y_true=0, active_group_to_sign={0: 1}
    )
    assert r_col["in_active_slice"] is True
    assert r_col["is_changed_case"] is False
    assert r_col["is_collision"] is True
    assert r_col["target_class"] == 1

    # 3. External 41-class protected (`y_true=75 >= 60`)
    r_ext = compute_ytrue_routed_convex_target_distribution(
        p_chg, y_true=75, active_group_to_sign={0: 1}
    )
    assert r_ext["in_active_slice"] is False
    assert r_ext["is_external_protected"] is True
    assert r_ext["p_star"] == p_chg

    # 4. Full v1.2.3 prescore invariant check
    art_v123 = build_prescore_v1_2_3_artifact(
        REPO_ROOT,
        bert_hook_parity_preflight={
            "child_or_daudit_queries_in_preflight": 0,
            "parents_verified": [
                {
                    "full_seq_max_abs_diff_vs_prediction_logits": 0.0,
                    "parent_repo_id": "google/bert_uncased_L-2_H-128_A-2",
                    "pos0_max_abs_diff_vs_prediction_logits": 0.0,
                    "public_probe_validation_examples_queried": 2,
                }
            ],
        },
        expected_p1_bank_digests={"ethz/food101": {"D_audit_sha256": "0" * 64}},
        expected_p2_stratified_banks={
            "ethz/food101": {
                "D_eval_total": 384,
                "D_prot_fit_total": 64,
                "D_qual_external_protected_count": 42,
                "D_qual_per_group_counts": [15] * 10,
                "D_qual_total": 192,
                "all_6_banks_pairwise_disjoint": True,
            }
        },
        massive_60intent_bijection_audit={
            "strict_1to1_bijection_verified": True,
            "unique_intent_ids": 60,
            "unique_intent_texts": 60,
        },
        cpu_acceptance_proofs={
            "admission_failure_zero_audit_calls_verified": True,
            "evalstate_negative_control_zero_audit_forwards_verified": True,
            "evaluation_features_cannot_alter_fitted_edits_verified": True,
            "xuancoblab2023_declared_polarity_and_descriptive_flag_verified": True,
        },
    )
    res_v123 = verify_prescore_v1_2_3_invariants(art_v123, repo_root=REPO_ROOT)
    assert res_v123["prescore_v1_2_3_invariants_passed"] is True
    assert res_v123["cosigned_pilot_subcap_usd"] == 4.25
    assert res_v123["food101_p2_d_qual"] == 192
    assert res_v123["food101_p2_d_eval"] == 384
    assert res_v123["qualifying_above_chance_dev_branches"] == 6
    assert res_v123["prospective_stage3_disposition"] == "STAGE_3_NOT_EARNED"

    assert PRESCORE_V123_PATH.exists()
    assert (
        hashlib.sha256(PRESCORE_V123_PATH.read_bytes()).hexdigest()
        == PRESERVED_PRESCORE_V1_2_3_SHA256
    )
    assert CPU_RECEIPT_V123_PATH.exists()
    assert (
        hashlib.sha256(CPU_RECEIPT_V123_PATH.read_bytes()).hexdigest()
        == PRESERVED_CPU_RECEIPT_V1_2_3_SHA256
    )
    art_v124 = build_prescore_v1_2_4_artifact(
        REPO_ROOT,
        bert_hook_parity_preflight=art_v123[
            "bert_mlm_hook_prediction_logits_preflight_parity"
        ],
        expected_p1_bank_digests=art_v123["expected_p1_bank_digests_by_dataset"],
        expected_p2_stratified_banks=art_v123["expected_p2_stratified_banks"],
        massive_60intent_bijection_audit=art_v123["massive_60intent_bijection_audit"],
        cpu_acceptance_proofs=art_v123["cpu_acceptance_proofs"],
    )
    res_v124 = verify_prescore_v1_2_4_invariants(art_v124, repo_root=REPO_ROOT)
    assert res_v124["prescore_v1_2_4_invariants_passed"] is True
    assert res_v124["pilot_study_subcap_usd"] == 5.55
    assert res_v124["preserved_failed_l4_dispatches_count"] == 3

