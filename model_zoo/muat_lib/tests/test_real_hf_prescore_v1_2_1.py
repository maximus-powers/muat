"""Unit tests for Real-HF A3 Stage 2 Pre-Score v1.2.1 invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model_zoo.muat_lib.real_hf_prescore import (
    B10_HADAMARD12_SIGN_STRINGS,
    PRESERVED_PRESCORE_V1_2_1_SHA256,
    build_prescore_v1_2_1_artifact,
    build_prescore_v1_2_2_artifact,
    compute_convex_target_distribution,
    permute_food101_class_within_group,
    verify_prescore_v1_2_1_invariants,
    verify_prescore_v1_2_2_invariants,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESCORE_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_pilot_prescore_v1_2_1.json"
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
