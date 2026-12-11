"""Deterministic contract tests for Real-HF v1.1 sidecar & v1.2 Option A3 pilot manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
EMP_DIR = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"

PINNED_CENSUS_V1_SHA256 = (
    "ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30"
)
PINNED_SIDECAR_V1_1_SHA256 = (
    "f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f"
)
PINNED_PILOT_MANIFEST_V1_1_SHA256 = (
    "313197b900e6dce53af7329b4f4d58d1436e49d5a0c66d5564782f86a1463df5"
)
PINNED_PILOT_MANIFEST_V1_2_SHA256 = (
    "c7bb824e2e4e4e14e6c15505c51cac7230c9000c657f6c0e7cdf07ed174427a2"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_hf_immutable_hashes_and_option_a3_v1_2() -> None:
    census_p = EMP_DIR / "real_hf_zoo_100k_10m_census.json"
    sidecar_p = EMP_DIR / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    manifest_v11_p = EMP_DIR / "real_hf_zoo_pilot_manifest_v1_1.json"
    manifest_v12_p = EMP_DIR / "real_hf_zoo_pilot_manifest_v1_2.json"

    assert _sha256(census_p) == PINNED_CENSUS_V1_SHA256
    assert _sha256(sidecar_p) == PINNED_SIDECAR_V1_1_SHA256
    assert _sha256(manifest_v11_p) == PINNED_PILOT_MANIFEST_V1_1_SHA256
    assert _sha256(manifest_v12_p) == PINNED_PILOT_MANIFEST_V1_2_SHA256

    m12 = json.loads(manifest_v12_p.read_text(encoding="utf-8"))
    assert (
        m12["selected_max_option"]
        == "Option_A3_skip_sub1m_focus_four_dense_hf_cells_1m_to_10m"
    )
    assert m12["sub_1m_bucket_gpu_runs_skipped"] is True
    assert m12["stories260k_in_primary_ladder"] is False
    assert m12["external_non_hf_cifar_models_in_primary_ladder"] is False
    assert m12["hard_unique_param_ceiling"] == 10_000_000


def test_real_hf_v1_2_astra_five_portable_fixes() -> None:
    sidecar = json.loads(
        (EMP_DIR / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json").read_text(
            encoding="utf-8"
        )
    )
    m12 = json.loads(
        (EMP_DIR / "real_hf_zoo_pilot_manifest_v1_2.json").read_text(encoding="utf-8")
    )

    # 1. Dual binning & port/PEFT verification
    ub = sidecar["unit_and_binning_summary"]
    assert ub["raw_candidate_links_total"] == 116
    assert ub["literal_named_scrub_candidates_total"] == 111
    assert ub["clean_candidate_links_total"] == 110
    assert ub["links_crossing_size_bucket_from_root_to_child"] == 19
    assert (
        sidecar["prajjwal1_bert_tiny_vs_google_L2_H128_port_audit"][
            "max_abs_fp32_weight_diff"
        ]
        == 0.0
    )

    # 2. Author-disjoint train_cal vs dev_val statistical cohort (0 author overlap)
    cohort = m12["author_disjoint_statistical_cohort_for_p3_and_stage3_promotion"]
    train_authors = {
        row["author_namespace"] for row in cohort["train_cal_author_lineages"]
    }
    dev_authors = {
        row["author_namespace"] for row in cohort["dev_val_unseen_author_lineages"]
    }
    assert len(train_authors) == 7
    assert len(dev_authors) == 9
    assert train_authors.isdisjoint(dev_authors)
    assert "gokuls" not in train_authors | dev_authors
    assert "matthieulel" not in train_authors | dev_authors

    # 3. Harmonized $3.00 Stage-2->Stage-3 threshold & Galaxy10-safe bank sizes
    rules = m12["earned_next_stage_and_one_look_escrow_rules"]
    assert rules["conservative_stage2_cumulative_spend_threshold_usd"] == 3.0
    assert "<= $3.00" in rules["stage2_dev_earns_stage3_5m_10m_expansion_if"]

    banks = m12["frozen_split_and_provenance_contract"]["concrete_split_safe_bank_sizes"]
    max_dfit = max(banks["D_fit_budget_grid_P"])
    assert max_dfit == 512
    total_non_p2 = (
        banks["P_probe_reference_examples"]
        + max_dfit
        + banks["D_prot_examples"]
        + banks["D_audit_examples"]
    )
    assert total_non_p2 == 1152
    assert total_non_p2 <= 1774

    # 4. P1 Food-101 binned strictly by actual child N & P2 strictly <= 5,000,000
    f101 = m12["sub_experiment_p1_matched_real_hf_trees"][
        "food101_cross_design_binned_strictly_by_actual_child_N"
    ]
    assert all(1_000_000 <= r["child_unique_params"] <= 5_000_000 for r in f101["1M_to_5M"])
    assert all(5_000_000 < r["child_unique_params"] <= 10_000_000 for r in f101["5M_to_10M"])

    p2 = m12["sub_experiment_p2_1m_to_5m_sparse_to_dense_superposition"]
    assert all(
        1_000_000 <= r["child_unique_params_N"] <= 5_000_000
        for r in p2["eligible_1m_to_5m_hf_roots_strict_child_N_lte_5m"]
    )
    b10 = p2["combination_subset_function_and_seed_table"]["B_10_dev_val_full_active"]
    assert b10["distinct_active_subsets"] == 1
    assert b10["distinct_target_functions"] == 6
    qual = p2["argmax_changing_behavior_intervention_contract"][
        "pre_codec_qualification_on_separate_D_qual_192"
    ]
    assert qual["unedited_identity_root_changed_case_baseline"] == 0.0
    assert qual["min_active_per_behavior_changed_case_agreement"] == 0.80

    # 5. P3 zero-FP32-target arms & storage-vs-compute efficiency rule
    p3 = m12["sub_experiment_p3_quantized_subject_training_and_precision_stability"]
    arm_map = {a["arm_id"]: a for a in p3["training_subject_precision_arms"]}
    assert arm_map["train_INT8_subjects_only"]["fp32_subject_forwards_during_training"] == 0
    assert arm_map["train_INT4_subjects_only"]["fp32_subject_forwards_during_training"] == 0
    assert (
        "STORAGE_COMPRESSION_PASS_ONLY"
        in p3["efficiency_claim_decision_rule"]["storage_only_vs_compute_efficiency_verdict"]
    )
