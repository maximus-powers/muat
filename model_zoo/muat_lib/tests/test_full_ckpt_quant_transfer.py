"""Unit & <1s Falsifier Tests for Lane C True Full-Checkpoint Quantized Transfer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_zoo.muat_lib.full_ckpt_quant_transfer import (
    COHORT_C1_MAX_UNIQUE_PARAMS,
    SUPPORTED_QUANT_SCHEMES,
    ControlledFullCkptTransformer,
    FourRoleProbeBanks,
    ZeroFp32SubjectForwardGuard,
    apply_exact_hidden_permutation_gauge,
    assert_lane_c_repo_eligible,
    build_cohort_c1_independent_lineages,
    build_cohort_c1_probe_banks,
    evaluate_full_ckpt_multi_precision_retrieval,
    evaluate_multilayer_full_ckpt_7arm_stability,
    quantize_full_module_with_audit,
    run_crossed_3x4_full_ckpt_efficiency_grid,
    run_subsecond_multilayer_quantization_falsifiers,
    tag_fp32_reference_subject,
    verify_cohort_c2_manifest_and_sidecar,
    verify_four_role_probe_isolation,
)
from model_zoo.muat_lib.real_hf_pilot import (
    all_candidate_code_match_credit,
    count_unique_params_by_data_ptr,
)


class _TiedHybridSubject(nn.Module):
    """Test fixture containing Embedding, Conv2d, Linear, BatchNorm2d, LayerNorm, & tied head."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(19, 16)
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.proj = nn.Linear(8, 16)
        self.ln = nn.LayerNorm(16)
        self.tied_head = nn.Linear(16, 19, bias=True)
        # Tie tied_head.weight to tok_emb.weight (`data_ptr()` shared!)
        self.tied_head.weight = self.tok_emb.weight

    def forward(self, tok_ids: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        w_dt = self.tok_emb.weight.dtype
        e = self.tok_emb(tok_ids).to(w_dt).mean(dim=1)
        c = torch.relu(self.bn(self.conv(img.to(w_dt)))).mean(dim=(2, 3))
        h = self.ln(e + self.proj(c))
        return self.tied_head(h)


def test_full_module_quantization_covers_linear_conv2d_embedding_and_preserves_tied_storage() -> None:
    torch.manual_seed(202612)
    base = _TiedHybridSubject()
    base.eval()
    pre_ptr = count_unique_params_by_data_ptr(base)
    assert len(pre_ptr["tied_groups"]) == 1

    tok = torch.randint(0, 19, (3, 7))
    img = torch.randn((3, 3, 8, 8))

    for scheme in SUPPORTED_QUANT_SCHEMES:
        q_mod, aud = quantize_full_module_with_audit(base, scheme, forward_dtype="auto")
        assert aud["unique_params_by_data_ptr"] == pre_ptr["unique_params_by_data_ptr"]
        assert aud["tied_groups_preserved_count"] == 1
        assert q_mod.tied_head.weight is q_mod.tok_emb.weight
        assert (
            aud["converted_float_elements"]
            + aud["unquantized_norm_and_bias_float_elements"]
            == aud["unique_params_by_data_ptr"]
        )
        # 3 unique eligible storage tensors (tok_emb/tied_head shared, conv, proj) across 4 module sites
        assert aud["converted_tensor_count"] == 3
        assert aud["converted_module_site_count"] == 4
        out = q_mod(tok, img)
        assert out.shape == (3, 19)
        assert torch.isfinite(out.float()).all()
        if scheme in ("FP32", "BF16"):
            assert aud["scale_dtype"] == "NONE"
        else:
            assert aud["scale_dtype"] == "FP16"
        if "group64" in scheme:
            assert aud["group_size"] == 64

    # Verify fail-closed parameter ceiling enforcement
    with pytest.raises(RuntimeError, match="ceiling"):
        _ = quantize_full_module_with_audit(
            base, "INT8_per_channel_sym", hard_unique_param_ceiling=100
        )


def test_subsecond_multilayer_deadzone_erasure_vs_wave8_jacobian_cross_term_falsifiers() -> None:
    res = run_subsecond_multilayer_quantization_falsifiers()
    assert res["subsecond_budget_passed"] is True
    assert res["elapsed_sec"] < 1.0
    assert (
        res["depth4_amplification_vs_deadzone_erasure"]["merged_requant_erased_fraction"]
        == 1.0
    )
    assert (
        res["full_transformer_13_linear_subhalf_step_erasure"][
            "merged_fixed_scale_requant_max_logit_shift"
        ]
        == 0.0
    )
    assert (
        res["full_transformer_13_linear_subhalf_step_erasure"][
            "unmerged_frozen_qw_plus_delta16_max_logit_shift"
        ]
        > 0.05
    )
    assert res["bilinear_2layer_exact_identity_max_residual"] < 1e-13
    assert abs(res["bilinear_rational_1x1_witness_cross_term"] - (-0.1)) < 1e-15
    assert (
        res["smooth_gelu_3layer_normalized_cross_term_ratio_band"][
            "ratio_spread_max_over_min"
        ]
        <= 1.25
    )
    assert res["relu_zero_margin_kink_blowup_ratios_1_over_eps"]["0.001"] >= 999.0


def test_zero_fp32_subject_forward_guard_blocks_root_and_submodule_leaks() -> None:
    fp32_tf = tag_fp32_reference_subject(ControlledFullCkptTransformer())
    untagged_tf = ControlledFullCkptTransformer()
    q8_tf, _ = quantize_full_module_with_audit(fp32_tf, "INT8_per_channel_sym")
    x = torch.randint(0, 48, (2, 16))

    with ZeroFp32SubjectForwardGuard(
        [fp32_tf, untagged_tf, q8_tf], forbid_fp32_subject_forwards=True
    ) as guard:
        _ = q8_tf(x)
        assert guard.fp32_subject_forwards_during_training == 0
        assert guard.quantized_subject_forwards_during_training == 1

        with pytest.raises(RuntimeError, match="Zero-FP32-subject-forward violation"):
            _ = fp32_tf(x)

        with pytest.raises(RuntimeError, match="Zero-FP32-subject-forward violation"):
            _ = untagged_tf(x)

        with pytest.raises(RuntimeError, match="Zero-FP32-subject-forward violation"):
            _ = fp32_tf.head(torch.randn(2, 40))


def test_four_role_probe_isolation_and_1_over_k_collision_tie_scoring() -> None:
    banks = build_cohort_c1_probe_banks()
    iso = verify_four_role_probe_isolation(banks)
    assert iso["p_enc_gallery_vs_p_enc_query_shared_tensors"] == 0
    assert iso["p_enc_gallery_vs_p_enc_query_shared_rows"] == 0
    assert iso["sealed_test_looks_executed"] == 0

    # Shared storage view between gallery & query must fail closed
    shared_base = torch.randint(0, 48, (16, 16))
    bad_view_banks = FourRoleProbeBanks(
        p_enc_gallery=shared_base[:8],
        p_enc_query=shared_base[8:],
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=banks.d_eval_dev,
    )
    with pytest.raises(RuntimeError, match="Storage pointer overlap"):
        _ = verify_four_role_probe_isolation(bad_view_banks)

    # Duplicated row content across independent allocations must also fail closed
    dup_qry = banks.p_enc_query.clone()
    dup_qry[0] = banks.p_enc_gallery[0].clone()
    bad_row_banks = FourRoleProbeBanks(
        p_enc_gallery=banks.p_enc_gallery,
        p_enc_query=dup_qry,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=banks.d_eval_dev,
    )
    with pytest.raises(RuntimeError, match="Row leak"):
        _ = verify_four_role_probe_isolation(bad_row_banks)

    # Verify 1 / k code-match collision credit
    gallery_codes = [b"code_A", b"code_TIE", b"code_TIE", b"code_TRIPLE", b"code_TRIPLE", b"code_TRIPLE"]
    assert all_candidate_code_match_credit(gallery_codes, b"code_A", 0) == (1.0, 1)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 1) == (0.5, 2)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 2) == (0.5, 2)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 0) == (0.0, 2)
    cred_3, mult_3 = all_candidate_code_match_credit(gallery_codes, b"code_TRIPLE", 4)
    assert abs(cred_3 - (1.0 / 3.0)) < 1e-15 and mult_3 == 3


def test_crossed_3x4_grid_half_capacity_retrieval_and_7arm_multilayer_stability() -> None:
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=16,
        n_enc_query=16,
        n_opt=24,
        n_val=16,
        n_eval_dev=32,
    )
    cohort = build_cohort_c1_independent_lineages(
        n_train_cal=6, n_dev_val=4, train_steps=45
    )
    assert cohort["unique_params_per_subject"] <= COHORT_C1_MAX_UNIQUE_PARAMS
    assert cohort["zero_author_overlap_verified"] is True

    # Verify exact hidden-unit permutation gauge preserves function while scrambling raw weights
    m0 = cohort["dev_val_subjects"][0]["model_fp32"]
    m0_perm = apply_exact_hidden_permutation_gauge(m0, seed=999)
    assert not torch.allclose(m0.blocks[0].ffn_in.weight, m0_perm.blocks[0].ffn_in.weight)
    assert torch.allclose(m0(banks.d_eval_dev), m0_perm(banks.d_eval_dev), atol=1e-5)

    grid_out = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="cohort_c1_unit_test",
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
        primary_meta_hidden=32,
        meta_epochs=40,
    )
    assert len(grid_out["primary_3x4_cells"]) == 12
    assert len(grid_out["half_capacity_0p5x_cells"]) == 9
    for cell in [*grid_out["primary_3x4_cells"], *grid_out["half_capacity_0p5x_cells"]]:
        if cell["train_subject_arm"] in (
            "train_INT8_full_subjects_only",
            "train_INT4_full_subjects_only",
        ):
            assert cell["fp32_subject_forwards_during_training"] == 0
            assert cell["quantized_subject_forwards_during_training"] > 0
        else:
            assert cell["fp32_subject_forwards_during_training"] > 0
        assert cell["total_end_to_end_training_wall_clock_ms"] > 0.0
        assert cell["optimizer_state_bytes"] > 0
        assert cell["serialized_subject_checkpoint_plus_scale_bytes"] > 0

    ret_out = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
    )
    assert len(ret_out["retrieval_by_precision"]) == 6
    fp32_ret = ret_out["retrieval_by_precision"][0]
    assert fp32_ret["quant_scheme"] == "FP32"
    assert (
        fp32_ret["muat_behavioral_gauge_blinded_top1"]
        == fp32_ret["muat_behavioral_probe_top1"]
    )

    seven_arm = evaluate_multilayer_full_ckpt_7arm_stability(
        source_subject=cohort["dev_val_subjects"][0],
        target_subject=cohort["dev_val_subjects"][1],
        banks=banks,
    )
    assert len(seven_arm) == 14
    for row in seven_arm:
        assert row["zero_delta_idempotence_max_diff"] == 0.0
        assert row["edited_layers"] == ["blocks.1.ffn_out", "head"]


def test_cohort_c2_manifest_sidecar_contract_and_escrow_exclusions() -> None:
    for forbidden in (
        "google/bert_uncased_L-12_H-128_A-2",
        "gokuls/bert_uncased_L-12_H-128_A-2_emotion",
        "apple/mobilevit-xx-small",
        "bsu-slim/electra-tiny",
        "anhleHGF/tiny-electra-sst2-distilled",
        "evalstate/food101-mobilenet-demo",
    ):
        with pytest.raises(RuntimeError):
            assert_lane_c_repo_eligible(forbidden)

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1.json"
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = verify_cohort_c2_manifest_and_sidecar(
        manifest_doc,
        sidecar_path=m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json",
        census_path=m6_dir / "real_hf_zoo_100k_10m_census.json",
    )
    assert summary["zero_train_dev_author_overlap"] is True
    assert summary["evalstate_constant_negative_control_excluded"] is True
    assert summary["quarantined_electra_tiny_excluded"] is True
    assert summary["sealed_and_sub1m_repos_excluded"] is True
    assert summary["descriptive_authors_isolated"] == ["gokuls"]
