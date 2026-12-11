"""Fast unit tests for Real-HF Option A3 Stage 2 Pilot (`v1.2`) components."""
from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
import torch

from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
from model_zoo.muat_lib.real_hf_pilot import (
    aggregate_and_render_stage2_pilot,
    assert_repo_allowed_in_stage2,
    audit_head_hook_parity_on_2_public_examples,
    build_label_remapper,
    build_quarantined_branch_na_record,
    compute_p1_author_cluster_promotion_verdict,
    count_unique_params_by_data_ptr,
    evaluate_p3_post_edit_7arm_stability,
    load_stage2_branch_specs_from_sidecar,
    load_strict_hf_module,
    quantize_tensor_with_metadata,
    run_p3_quantized_training_and_galleries,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SIDECAR_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
)


def test_stage2_escrow_and_sidecar_branch_resolution() -> None:
    for forbidden in (
        "gokuls/bert_uncased_L-12_H-128_A-2_emotion",
        "matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2",
        "apple/mobilevit-xx-small",
        "roneneldan/TinyStories-8M",
    ):
        with pytest.raises(RuntimeError, match="Escrow/Option-A3 violation"):
            assert_repo_allowed_in_stage2(forbidden)

    specs = load_stage2_branch_specs_from_sidecar(SIDECAR_PATH)
    dev_specs = [s for s in specs if s.role == "dev_val"]
    train_specs = [s for s in specs if s.role == "train_cal"]
    assert len(dev_specs) == 9
    assert len(train_specs) == 7
    dev_authors = {s.author_namespace for s in dev_specs}
    train_authors = {s.author_namespace for s in train_specs}
    assert len(dev_authors) == 9
    assert len(train_authors) == 7
    assert dev_authors.isdisjoint(train_authors)


def test_tied_data_ptr_count_and_label_remapper() -> None:
    class TiedDummy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)
            self.head = torch.nn.Linear(16, 32, bias=False)
            self.head.weight = self.emb.weight

    mod = TiedDummy()
    aud = count_unique_params_by_data_ptr(mod)
    assert aud["unique_params_by_data_ptr"] == 32 * 16
    assert len(aud["tied_groups"]) == 1

    # Lexicographic ImageFolder id2label remap (e.g. GTSRB "0", "1", "10", "2")
    lex_folders = sorted(str(i) for i in range(12))
    id2lbl = {str(idx): folder for idx, folder in enumerate(lex_folders)}
    remap = build_label_remapper(None, id2lbl, 12)
    for ds_cls in range(12):
        assert id2lbl[str(remap[ds_cls])] == str(ds_cls)


def test_p1_fixed_9branch_promotion_denominator_with_beans_na() -> None:
    fake_dev9 = []
    for idx in range(1, 10):
        is_beans = idx == 3
        fake_dev9.append(
            {
                "scheduled_dev_index": idx,
                "primary_grid_feasible": not is_beans,
                "strict_validator": {
                    "parent_strict_true": True,
                    "child_strict_true": True,
                    "within_10m_ceiling": True,
                },
                "p256_summary": {
                    "branch_win_vs_parent_and_head_only": not is_beans,
                    "parent_cal_kl_nats": 0.45 if not is_beans else None,
                    "head_only_kl_nats": 0.30 if not is_beans else None,
                    "muat_local_frame_kl_nats": 0.12 if not is_beans else None,
                    "muat_balanced_lora_kl_nats": 0.14 if not is_beans else None,
                },
            }
        )
    verdict = compute_p1_author_cluster_promotion_verdict(
        fake_dev9, cumulative_real_hf_spend_usd=1.95
    )
    assert verdict["fixed_promotion_denominator"] == 9
    assert verdict["wins_over_fixed_9"] == 8
    assert verdict["infeasible_na_branches_counted_as_non_win"] == 1
    assert verdict["stage3_5m_10m_expansion_earned"] is True


def test_p3_quantizers_zero_fp32_forwards_and_7arm_stability() -> None:
    gen = torch.Generator().manual_seed(20261211)
    w = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.2
    for scheme in (
        "FP32",
        "BF16",
        "INT8_per_channel_sym",
        "INT8_group64_sym",
        "INT4_group64_sym",
        "NF4_group64",
        "INT2_group64",
    ):
        deq, _, n_bytes, code_b = quantize_tensor_with_metadata(w, scheme)
        assert deq.shape == w.shape
        assert n_bytes > 0
        assert len(code_b) > 0

    # Mini 7-arm stability check
    d_act, k_cls = 16, 6
    saved = {
        "w_cal": torch.randn((k_cls, d_act), generator=gen, dtype=torch.float64) * 0.2,
        "b_cal": torch.zeros((k_cls,), dtype=torch.float64),
        "best_dm": torch.randn((d_act, d_act), generator=gen, dtype=torch.float64) * 0.05,
        "best_dw": torch.randn((k_cls, d_act), generator=gen, dtype=torch.float64) * 0.05,
        "best_db": torch.zeros((k_cls,), dtype=torch.float64),
        "h_p_audit": torch.randn((24, d_act), generator=gen, dtype=torch.float64),
        "h_p_prot": torch.randn((16, d_act), generator=gen, dtype=torch.float64),
        "p_child_audit": torch.softmax(
            torch.randn((24, k_cls), generator=gen, dtype=torch.float64), dim=-1
        ),
        "p_parent_prot_native": torch.softmax(
            torch.randn((16, 10), generator=gen, dtype=torch.float64), dim=-1
        ),
        "w_p_native": torch.randn((10, d_act), generator=gen, dtype=torch.float64) * 0.2,
        "b_p_native": torch.zeros((10,), dtype=torch.float64),
        "y_audit": torch.randint(0, k_cls, (24,), generator=gen),
    }
    stab_rows = evaluate_p3_post_edit_7arm_stability(
        "dummy_branch", "1M_to_5M", "vision", saved
    )
    assert len(stab_rows) == 14
    assert all(r["zero_delta_idempotence_diff"] == 0.0 for r in stab_rows)

    # Mini P3 quantized-subject training check (verifies 0 FP32 forwards in INT8/INT4 arms!)
    train_subjs = [
        {
            "dw": torch.randn((k_cls, d_act), generator=gen) * 0.3,
            "db": torch.randn((k_cls,), generator=gen) * 0.1,
        }
        for _ in range(6)
    ]
    unseen_subjs = [
        {
            "dw": torch.randn((k_cls, d_act), generator=gen) * 0.3,
            "db": torch.randn((k_cls,), generator=gen) * 0.1,
        }
        for _ in range(5)
    ]
    p3_out = run_p3_quantized_training_and_galleries(
        gallery_id="G_mini",
        modality="vision",
        train_subjects=train_subjs,
        unseen_fp32_eval_subjects=unseen_subjs,
        h_probe=torch.randn((32, d_act), generator=gen),
        z0_probe=torch.randn((32, k_cls), generator=gen),
        h_eval=torch.randn((32, d_act), generator=gen),
        z0_eval=torch.randn((32, k_cls), generator=gen),
        device=torch.device("cpu"),
    )
    assert len(p3_out["primary_3x4_efficiency_cells"]) == 12
    for cell in p3_out["primary_3x4_efficiency_cells"]:
        if cell["train_subject_arm"] != "train_FP32_subjects":
            assert cell["fp32_subject_forwards_during_training"] == 0


def test_option1_quarantine_bert_hook_parity_and_report_hygiene(tmp_path: Path) -> None:
    # 1. Quarantined Branch 9 fail-closed loader rejection & 0-forward N/A record
    for q_repo in ("bsu-slim/electra-tiny", "anhleHGF/tiny-electra-sst2-distilled"):
        with pytest.raises(RuntimeError, match="Option-1 quarantine"):
            load_strict_hf_module(
                q_repo,
                "ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086",
                modality="text",
                is_causal_lm=False,
                is_parent=True,
            )

    specs = load_stage2_branch_specs_from_sidecar(SIDECAR_PATH)
    br9 = next(s for s in specs if s.scheduled_dev_index == 9)
    na9 = build_quarantined_branch_na_record(br9)
    assert na9["forwards_executed_on_parent_or_child"] == 0
    assert na9["parent_distinct_referenced_float_elements"] == 6_341_690
    assert (
        na9["primary_grid_status"]
        == "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED"
    )

    # 2. Fixed-9 promotion gate with Beans (idx=3) + quarantined ELECTRA (idx=9):
    #    Even 7/7 eligible wins gives 7/9 = 77.78% < 80% -> STAGE_3_NOT_EARNED!
    dev9 = []
    for idx in range(1, 10):
        if idx == 9:
            dev9.append(na9)
            continue
        is_beans = idx == 3
        dev9.append(
            {
                "child_repo_id": f"author{idx}/model{idx}",
                "child_unique_params": 2_000_000,
                "p256_summary": {
                    "branch_win_vs_parent_and_head_only": not is_beans,
                    "direct_lora_kl_nats": 0.25 if not is_beans else None,
                    "disagreement_top1_acc": 0.80 if not is_beans else None,
                    "head_only_kl_nats": 0.30 if not is_beans else None,
                    "muat_balanced_lora_kl_nats": 0.14 if not is_beans else None,
                    "muat_local_frame_kl_nats": 0.12 if not is_beans else None,
                    "parent_cal_kl_nats": 0.45 if not is_beans else None,
                    "protected_drift_kl_nats": 0.01 if not is_beans else None,
                },
                "primary_grid_feasible": not is_beans,
                "primary_grid_status": (
                    "N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384_COUNTS_AS_NON_WIN_IN_9_DENOMINATOR"
                    if is_beans
                    else "ELIGIBLE_PRIMARY_GRID"
                ),
                "role": "dev_val",
                "scheduled_dev_index": idx,
                "size_bucket": "1M_to_5M",
                "strict_validator": {
                    "child_strict_true": True,
                    "parent_strict_true": True,
                    "within_10m_ceiling": True,
                },
            }
        )
    verdict = compute_p1_author_cluster_promotion_verdict(
        dev9, cumulative_real_hf_spend_usd=2.45
    )
    assert verdict["wins_over_fixed_9"] == 7
    assert verdict["eligible_primary_grid_branches"] == 7
    assert verdict["eligible_only_descriptive_wins"] == 7
    assert verdict["stage3_5m_10m_expansion_earned"] is False
    assert verdict["stage3_promotion_disposition"] == "STAGE_3_NOT_EARNED"

    # 3. Synthetic BertForPreTrainingOutput hook parity check (`cls.predictions.decoder` vs `prediction_logits`)
    BertPreTrainOut = namedtuple(
        "BertPreTrainOut", ["prediction_logits", "seq_relationship_logits"]
    )

    class _Predictions(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = torch.nn.Linear(16, 40)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(x)

    class _Cls(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictions = _Predictions()
            self.seq_relationship = torch.nn.Linear(16, 2)

    class _DummyBertPreTraining(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(40, 16)
            self.cls = _Cls()

        def forward(self, input_ids: torch.Tensor) -> Any:
            h = self.emb(input_ids)
            return BertPreTrainOut(
                prediction_logits=self.cls.predictions(h),
                seq_relationship_logits=self.cls.seq_relationship(h[:, 0, :]),
            )

    dummy_bert = _DummyBertPreTraining().eval()
    h_name, _, _, _, d_b, p_aud = audit_head_hook_parity_on_2_public_examples(
        dummy_bert, {"input_ids": torch.randint(0, 40, (4, 8))}
    )
    assert h_name == "cls.predictions.decoder"
    assert d_b == 16
    assert p_aud["output_field_compared"] == "prediction_logits"
    assert p_aud["pos0_max_abs_diff_vs_model_output"] == 0.0
    assert p_aud["full_seq_max_abs_diff_vs_model_output"] == 0.0
    assert p_aud["public_probe_validation_examples_queried"] == 2

    # 4. End-to-end aggregator + Markdown report cell & hygiene verification
    train_rec = {
        "child_repo_id": "train_author/train_child",
        "child_unique_params": 2_100_000,
        "p256_summary": {
            "muat_local_frame_kl_nats": 0.11,
            "parent_cal_kl_nats": 0.42,
        },
        "regime_w_codecs": {
            "W_parent_plus_svd_delta_matched_bytes": {"child_forward_kl_nats": 0.08},
            "W_parent_plus_uniform_quant_delta_matched_bytes": {
                "child_forward_kl_nats": 0.09
            },
            "W_theta_hnorm_chunk_ae": {
                "child_forward_kl_nats": 0.04,
                "serialized_payload_bytes": 4096,
            },
        },
        "role": "train_cal",
        "scheduled_dev_index": None,
        "size_bucket": "1M_to_5M",
    }
    p2_dummy = {
        "by_B_rows": [
            {
                "B": 1,
                "d_qual_pass_count": 20,
                "distinct_active_subsets": 10,
                "distinct_target_functions": 20,
                "dz_4_crowded160_tv": 0.05,
                "dz_16_crowded160_tv": 0.02,
                "dz_16_scaled32xB_tv": 0.02,
                "fixed_root_dsub_8_tv": 0.06,
                "fixed_root_dsub_16_tv": 0.03,
                "fixed_root_dsub_32_tv": 0.01,
                "root_d_act": 384,
                "root_id": "Saeid/mobilevit-x-small-finetuned-lora-food101",
            }
        ],
        "d_qual_passed_count": 50,
        "patch_conflict_50_50": {
            "compiled_zero_shot_tv_vs_realized_dense": 0.07,
            "logit_sum_nonadditive_residual_tv_vs_realized_dense": 0.15,
        },
        "principle7_parent_centered_principal_angles_deg": {
            "distinct_group_ci95_deg": [81.0, 86.0],
            "distinct_group_mean_deg": 83.5,
            "isotropic_null_mean_deg": 78.2,
        },
        "root_id": "Saeid/mobilevit-x-small-finetuned-lora-food101",
        "root_unique_params_N": 1_971_733,
        "unedited_identity_changed_case_agreement": 0.0,
        "verified_forward_input_activation_dim_d": 384,
    }
    p3_dummy = {
        "gallery_id": "G2_dummy",
        "primary_3x4_efficiency_cells": [
            {
                "deployed_meta_precision": "meta_FP32",
                "fp32_subject_forwards_during_training": 20,
                "gallery_id": "G2_dummy",
                "kl_diff_ucb95_nats": 0.0,
                "retrieval_diff_lcb95": 0.0,
                "subject_byte_compression_ratio": 1.0,
                "synchronized_training_wall_clock_ms": 12.4,
                "train_subject_arm": "train_FP32_subjects",
                "tv_diff_ucb95": 0.0,
                "unseen_fp32_edit_tv": 0.03,
                "unseen_fp32_retrieval_top1": 0.96,
                "verdict": "FP32_REFERENCE_CONTROL",
            }
        ],
        "retrieval_across_precisions": [
            {
                "alias_removed_k3_neighbor_overlap": 0.92,
                "functional_tv_vs_fp32_sibling": 0.01,
                "known_quantizer_code_match_top1": 1.0,
                "metadata_shape_chance": 0.02,
                "muat_behavioral_probe_top1": 0.97,
                "probex_weight_cosine_top1": 0.97,
                "quant_scheme": "INT4_group64_sym",
            }
        ],
    }
    vision_out = {
        "elapsed_sec": 120.5,
        "extra_gallery_audit": {},
        "p1_branch_records": [*dev9[:5], train_rec],
        "p2_superposition_summaries": [p2_dummy],
        "p3_efficiency_blocks": [p3_dummy],
        "p3_post_edit_7arm_rows": [],
    }
    text_out = {
        "elapsed_sec": 110.2,
        "extra_gallery_audit": {},
        "p1_branch_records": dev9[5:],
        "p2_superposition_summaries": [],
        "p3_efficiency_blocks": [],
        "p3_post_edit_7arm_rows": [],
    }
    rec_doc, _, md_txt = aggregate_and_render_stage2_pilot(
        vision_out,
        text_out,
        prescore_v1_2_2_sha256="a" * 64,
        cumulative_real_hf_spend_usd=2.45,
        modal_app_id="ap-dummy",
    )
    assert (
        rec_doc["p1_stage3_promotion_gate"]["stage3_promotion_disposition"]
        == "STAGE_3_NOT_EARNED"
    )
    md_tmp = tmp_path / "REAL_HF_PILOT_V1_2_REPORT.md"
    md_tmp.write_text(md_txt, encoding="utf-8")
    hyg = verify_markdown_repo_hygiene([md_tmp])
    assert hyg["markdown_files_checked"] == 1
