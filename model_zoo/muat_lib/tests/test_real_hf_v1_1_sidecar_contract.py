"""Deterministic contract tests for Real-HF v1.1 eligibility sidecar & pilot manifest."""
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_hf_v1_1_immutable_hashes_and_option_a1() -> None:
    census_p = EMP_DIR / "real_hf_zoo_100k_10m_census.json"
    sidecar_p = EMP_DIR / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    manifest_p = EMP_DIR / "real_hf_zoo_pilot_manifest_v1_1.json"

    assert _sha256(census_p) == PINNED_CENSUS_V1_SHA256
    assert _sha256(sidecar_p) == PINNED_SIDECAR_V1_1_SHA256
    assert _sha256(manifest_p) == PINNED_PILOT_MANIFEST_V1_1_SHA256

    sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    assert sidecar["base_census_sha256"] == PINNED_CENSUS_V1_SHA256
    assert manifest["selected_max_option"] == "Option_A1_primary_cohort"
    assert manifest["stories260k_in_primary_ladder"] is False
    assert (
        manifest["sub_1m_large_vocab_text_cell_status"]
        == "ABSENT_IN_BOUNDED_SEARCH_EMPTY_CELL"
    )
    assert manifest["hard_unique_param_ceiling"] == 10_000_000


def test_real_hf_v1_1_binning_port_peft_and_budget_contracts() -> None:
    sidecar = json.loads(
        (EMP_DIR / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        (EMP_DIR / "real_hf_zoo_pilot_manifest_v1_1.json").read_text(encoding="utf-8")
    )

    ub = sidecar["unit_and_binning_summary"]
    assert ub["raw_candidate_links_total"] == 116
    assert ub["literal_named_scrub_candidates_total"] == 111
    assert ub["literal_111_missing_declared_datasets_count"] == 57
    assert ub["clean_candidate_links_total"] == 110
    assert ub["clean_110_missing_declared_datasets_count"] == 56
    assert ub["links_crossing_size_bucket_from_root_to_child"] == 19

    by_child = ub["clean_110_counts_by_actual_child_N"]
    assert by_child["100K_to_1M"] == {"vision": 5, "text": 0}
    assert by_child["1M_to_5M"] == {"vision": 41, "text": 23}
    assert by_child["5M_to_10M"] == {"vision": 24, "text": 17}
    assert sum(v for cell in by_child.values() for v in cell.values()) == 110

    by_root = ub["clean_110_counts_by_root_N"]
    assert by_root["100K_to_1M"] == {"vision": 0, "text": 0}
    assert by_root["1M_to_5M"] == {"vision": 32, "text": 23}
    assert by_root["5M_to_10M"] == {"vision": 38, "text": 17}
    assert sum(v for cell in by_root.values() for v in cell.values()) == 110

    port = sidecar["prajjwal1_bert_tiny_vs_google_L2_H128_port_audit"]
    assert port["is_exact_weight_port"] is True
    assert port["shared_parameter_tensors"] == 46
    assert port["max_abs_fp32_weight_diff"] == 0.0

    strict_mods = sidecar["strict_cpu_module_and_tied_storage_audits"]
    assert strict_mods["google/t5-efficient-tiny"]["embedding_unique_params_strict"] == 8_224_768
    assert strict_mods["google/t5-efficient-tiny"]["unique_params_by_data_ptr"] == 15_570_688
    assert strict_mods["roneneldan/TinyStories-1M"]["head_unique_params_strict"] == 0
    assert strict_mods["roneneldan/TinyStories-1M"]["trunk_unique_params_strict"] == 398_464
    assert strict_mods["roneneldan/TinyStories-1M"]["unique_params_by_data_ptr"] == 3_745_984

    pefts = {
        row["adapter_repo_id"]: row
        for row in sidecar["peft_deep_merge_and_nonzero_ba_audits"]
    }
    food_lora = pefts["Saeid/mobilevit-x-small-finetuned-lora-food101"]
    assert food_lora["eligible_for_pilot"] is True
    assert food_lora["min_scaled_ba_frob_norm"] > 1.0
    assert food_lora["merge_and_unload_max_logit_diff"] <= 1e-4
    assert food_lora["post_merge_unique_params"] == 1_971_733

    cost = manifest["bounded_first_dispatch_cost_matrix"]
    assert cost["sealed_test_looks_in_pilot"] == 0
    assert cost["worst_case_pre_dispatch_reservation_usd"] <= manifest["pilot_study_subcap_usd"]
    assert manifest["approved_real_hf_total_carveout_usd"] == 12.0
    assert manifest["global_project_cap_usd"] == 50.0

    p2 = manifest["sub_experiment_p2_small_bucket_sparse_to_dense_superposition"]
    assert p2["behavior_density_grid_B"] == [1, 2, 4, 6, 8, 10]
    widths = [row["edited_stage3_trunk_width_d"] for row in p2["matched_two_width_backbone_pair"]]
    assert widths == [192, 464]

    p3 = manifest["sub_experiment_p3_quantized_subject_training_and_precision_stability"]
    arm_map = {a["arm_id"]: a for a in p3["training_subject_precision_arms"]}
    assert arm_map["train_INT8_subjects_only"]["fp32_subject_forwards_during_training"] == 0
    assert arm_map["train_INT4_subjects_only"]["fp32_subject_forwards_during_training"] == 0
