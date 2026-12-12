# ruff: noqa: RUF100, E501, PLC0415, PLR0911, PLR0912, PLR0913, PLR0915, PLR0917, PLR2004
"""Unit & <1s Falsifier Tests for Lane C (`v1.3`) True Full-Checkpoint Quantized Transfer."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from model_zoo.muat_lib.full_ckpt_quant_transfer import (
    COHORT_C1_MAX_UNIQUE_PARAMS,
    FP16_MIN_SAFE_SCALE,
    NF4_CODEBOOK_VALUES,
    PRESERVED_CPU_RECEIPT_V1_1_SHA256,
    PRESERVED_CPU_RECEIPT_V1_2_SHA256,
    PRESERVED_CPU_RECEIPT_V1_SHA256,
    PRESERVED_MANIFEST_V1_1_SHA256,
    PRESERVED_MANIFEST_V1_2_SHA256,
    PRESERVED_MANIFEST_V1_SHA256,
    PROTOCOL_VERSION,
    SUPPORTED_QUANT_SCHEMES,
    ControlledFullCkptTransformer,
    FourRoleProbeBanks,
    InPlaceQuantConfig,
    StreamedQuantConfig,
    UnmergedQuantizedAdapterConv2d,
    UnmergedQuantizedAdapterLinear,
    ZeroFp32SubjectForwardGuard,
    _apply_generic_multilayer_deltas,
    _compile_real_hf_head_and_trunk_edit_on_opt_val,
    _flatten_full_ckpt_params,
    _perturb_eval_bank_adversarially,
    aggregate_and_render_lane_c_full_quant_report,
    apply_exact_hidden_permutation_gauge,
    apply_quantized_scheme_in_place_and_restore,
    assert_lane_c_repo_eligible,
    build_cohort_c1_independent_lineages,
    build_cohort_c1_probe_banks,
    classify_lane_c_resource_efficiency_verdict,
    compile_crossed_3x4_pre_eval_packet,
    compute_set_invariant_behavioral_signature,
    count_unique_params_by_data_ptr_with_ceiling,
    evaluate_crossed_3x4_phase_b_packet,
    evaluate_full_ckpt_multi_precision_retrieval,
    evaluate_multilayer_7arm_phase_b_packet,
    evaluate_multilayer_full_ckpt_7arm_stability,
    fit_crossed_3x4_phase_a_packet,
    fit_multilayer_7arm_phase_a_packet,
    quantize_full_module_with_audit,
    quantize_weight_tensor_streamed,
    quantize_weight_tensor_with_exact_audit,
    run_cohort_c2_panel_full_ckpt_evaluation,
    run_crossed_3x4_full_ckpt_efficiency_grid,
    run_subsecond_multilayer_quantization_falsifiers,
    snapshot_subject_storage_and_reference,
    tag_fp32_reference_subject,
    verify_cohort_c2_manifest_and_sidecar,
    verify_four_role_probe_isolation,
)
from model_zoo.muat_lib.hyper_tangent_flagship1 import (
    TinyQwen3,
    compute_arm_materialized_digest_sha256,
    extract_dsprobe_neuron_moment_features,
    extract_probex_spectral_features,
)
from model_zoo.muat_lib.real_hf_pilot import (
    all_candidate_code_match_credit,
    count_unique_params_by_data_ptr,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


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
        self.tied_head.weight = self.tok_emb.weight

    def forward(self, tok_ids: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        w_dt = self.tok_emb.weight.dtype
        e = self.tok_emb(tok_ids).to(w_dt).mean(dim=1)
        c = torch.relu(self.bn(self.conv(img.to(w_dt)))).mean(dim=(2, 3))
        h = self.ln(e + self.proj(c))
        return self.tied_head(h)


class _TinyVisionBranch(nn.Module):
    """Compact Conv2d (incl. 1x1 trunk) + Linear readout fixture exercising C2 panel code paths."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.pw_trunk = nn.Conv2d(8, 12, kernel_size=1)
        self.head = nn.Linear(12, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = self.stem.weight.dtype
        h = torch.relu(self.bn(self.stem(x.to(w_dt))))
        h = F.gelu(self.pw_trunk(h)).mean(dim=(2, 3))
        return self.head(h)


@pytest.fixture(scope="module")
def shared_c1_cohort_8x6() -> dict[str, Any]:
    """Train Cohort C1 (8 train_cal + 6 dev_val, 85 steps) once per test module."""
    return build_cohort_c1_independent_lineages(
        n_train_cal=8, n_dev_val=6, train_steps=85
    )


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

    with pytest.raises(RuntimeError, match="ceiling"):
        _ = quantize_full_module_with_audit(
            base, "INT8_per_channel_sym", hard_unique_param_ceiling=100
        )


def test_defect1_five_clone_9item_29366d_fp64_dgemm_exact_0p2_tie_credit(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    """5 bit-identical clones in a 9-item 29,366-D gallery must receive exact 1/5 = 0.200000 credit."""
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=64,
        n_enc_query=64,
        n_opt=24,
        n_val=16,
        n_eval_dev=32,
    )
    all_tr = shared_c1_cohort_8x6["train_cal_subjects"]
    train_4 = [all_tr[0], all_tr[1], all_tr[5], all_tr[6]]
    proto_clone = shared_c1_cohort_8x6["dev_val_subjects"][0]

    flat_check = _flatten_full_ckpt_params(proto_clone["model_fp32"])
    assert flat_check.dtype == torch.float64
    assert int(flat_check.numel()) == 29366

    five_clones = [
        {
            **proto_clone,
            "author_lineage": f"c1_clone_author_{k}",
            "model_fp32": tag_fp32_reference_subject(
                copy.deepcopy(proto_clone["model_fp32"])
            ),
            "subject_id": f"c1_identical_clone_{k}",
        }
        for k in range(5)
    ]

    ret_out = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=train_4,
        unseen_fp32_dev_subjects=five_clones,
        banks=banks,
    )
    assert ret_out["schemes_evaluated_count"] == 7
    by_scheme = {r["quant_scheme"]: r for r in ret_out["retrieval_by_precision"]}
    assert len(by_scheme) == 7

    for target_scheme in ("FP32", "INT8_per_channel_sym", "INT4_group64_sym"):
        row = by_scheme[target_scheme]
        assert row["gallery_candidates"] == 9
        assert row["unseen_queries"] == 5
        for metric_key in (
            "known_quantizer_code_match_top1",
            "probex_raw_weight_aligned_top1",
            "probex_raw_weight_gauge_blinded_top1",
            "dsprobe_origin_chunk_top1",
            "h_norm_layer_chunk_top1",
            "muat_behavioral_probe_top1",
            "muat_behavioral_gauge_blinded_top1",
        ):
            assert abs(float(row[metric_key]) - 0.2) == 0.0, (
                f"{target_scheme} {metric_key} = {row[metric_key]} != 0.2"
            )
        for q_detail in row["per_query_tie_credits"]:
            for m_short in (
                "code_match",
                "probex",
                "probex_perm",
                "dsprobe",
                "h_norm",
                "muat_behavioral",
                "muat_perm",
            ):
                cred, mult = q_detail[m_short]
                assert mult == 5, f"{target_scheme} {m_short} tie mult {mult} != 5"
                assert abs(float(cred) - 0.2) == 0.0

    # Also verify meta_latent in run_crossed_3x4_full_ckpt_efficiency_grid gets exact 0.200000 tie credit
    grid_clones = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="cohort_c1_5clone_9gallery_tie_test",
        train_subjects=train_4,
        unseen_fp32_dev_subjects=five_clones,
        banks=banks,
        primary_meta_hidden=48,
        meta_epochs=70,
    )
    for cell in grid_clones["primary_3x4_cells"]:
        if cell["train_subject_arm"] in (
            "train_FP32_full_subjects",
            "train_INT8_full_subjects_only",
            "train_INT4_full_subjects_only",
        ):
            assert abs(float(cell["unseen_fp32_retrieval_top1"]) - 0.2) == 0.0


def test_defect2_live_peak_memory_vs_offline_payload_and_three_verdict_branches(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    """All 3 verdict branches must trigger honestly under separated live peak vs offline bytes."""
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=True,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=100.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=1_000_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=1.0,
        )
        == "FP32_FULL_CKPT_REFERENCE"
    )
    # Branch 1: TRAINING_EFFICIENCY_CONFIRMED (faster wall-clock OR lower live peak memory)
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=85.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=1_200_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=3.7,
        )
        == "TRAINING_EFFICIENCY_CONFIRMED"
    )
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=170.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=750_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=6.9,
        )
        == "TRAINING_EFFICIENCY_CONFIRMED"
    )
    # Branch 2: STORAGE_COMPRESSION_PASS_ONLY (NI passes, >=3x byte compression, NO live wall/mem win)
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=170.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=1_450_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=6.9015,
        )
        == "STORAGE_COMPRESSION_PASS_ONLY"
    )
    # Branch 3: NON_INFERIORITY_FAIL (NI fails even when faster AND lower memory AND >=3x compressed)
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=False,
            synchronized_training_wall_clock_ms=60.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=500_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=6.9015,
        )
        == "NON_INFERIORITY_FAIL"
    )

    # Also verify end-to-end reachability of STORAGE_COMPRESSION_PASS_ONLY & TRAINING_EFFICIENCY_CONFIRMED
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=64, n_enc_query=64, n_opt=24, n_val=16, n_eval_dev=32
    )
    train_6 = shared_c1_cohort_8x6["train_cal_subjects"][:6]
    dev_4 = shared_c1_cohort_8x6["dev_val_subjects"][:4]

    grid_in_ram = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="c1_in_ram_storage_only_test",
        train_subjects=train_6,
        unseen_fp32_dev_subjects=dev_4,
        banks=banks,
        primary_meta_hidden=32,
        meta_epochs=60,
        release_fp32_sources_after_quant=False,
    )
    verdicts_in_ram = {c["verdict"] for c in grid_in_ram["primary_3x4_cells"]}
    assert "STORAGE_COMPRESSION_PASS_ONLY" in verdicts_in_ram
    fp32_arm_peaks = [
        int(c["live_peak_working_memory_bytes"])
        for c in grid_in_ram["primary_3x4_cells"]
        if c["train_subject_arm"] == "train_FP32_full_subjects"
    ]
    assert min(fp32_arm_peaks) >= fp32_arm_peaks[0]
    for cell in grid_in_ram["primary_3x4_cells"]:
        assert (
            cell["live_peak_working_memory_bytes"]
            > cell["offline_serialized_subject_payload_bytes"]
        )

    grid_streamed = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="c1_streamed_live_mem_win_test",
        train_subjects=train_6,
        unseen_fp32_dev_subjects=dev_4,
        banks=banks,
        primary_meta_hidden=32,
        meta_epochs=60,
        release_fp32_sources_after_quant=True,
    )
    verdicts_streamed = {c["verdict"] for c in grid_streamed["primary_3x4_cells"]}
    assert "TRAINING_EFFICIENCY_CONFIRMED" in verdicts_streamed


def test_defect3_fp16_zero_and_subnormal_scale_underflow_protection() -> None:
    """(8, 64) tensor with all-zero & 1e-7 rows across all 5 quantized schemes must have 0 zero scales & 0 NaN."""
    gen = torch.Generator(device="cpu").manual_seed(202603)
    w_edge = torch.zeros((8, 64), dtype=torch.float32)
    w_edge[0, :] = 0.0
    w_edge[1, :] = -0.0
    w_edge[2, :] = 1e-7
    w_edge[3, :] = -1e-7
    w_edge[4, :] = 1e-9
    w_edge[5, :] = 5.96e-8  # FP16 smallest subnormal boundary
    w_edge[6, :] = torch.randn(64, generator=gen) * 0.4
    w_edge[7, :] = torch.randn(64, generator=gen) * 1.2

    delta_16 = (torch.full((8, 64), 3.5e-4, dtype=torch.float32)).to(torch.float16)
    min_fp16_floor = float(
        torch.tensor(FP16_MIN_SAFE_SCALE, dtype=torch.float16).to(torch.float32).item()
    )

    quant_schemes_5 = (
        "INT8_per_channel_sym",
        "INT8_group64_sym",
        "INT4_group64_sym",
        "NF4_group64",
        "INT2_group64",
    )
    for scheme in quant_schemes_5:
        rec = quantize_weight_tensor_with_exact_audit(w_edge, scheme)
        assert rec.scales_fp16 is not None
        assert rec.scales_fp16.dtype == torch.float16
        assert int((rec.scales_fp16 == 0).sum().item()) == 0
        assert bool(torch.isfinite(rec.scales_fp16).all())
        assert bool((rec.scales_fp16.to(torch.float32) >= min_fp16_floor).all())
        assert bool(torch.isfinite(rec.dequantized_fp32).all())
        assert float(rec.dequantized_fp32[:4].abs().max().item()) == 0.0

        # Verify Q_fixed(W + 0) exact idempotence
        rec_zero = quantize_weight_tensor_with_exact_audit(
            w_edge, scheme, fixed_scales=rec.scales_fp16
        )
        assert torch.equal(rec.dequantized_fp32, rec_zero.dequantized_fp32)
        assert rec.packed_code_blob == rec_zero.packed_code_blob

        # Verify clean Q_fixed(W + Delta) fixed-scale reuse even on all-zero and 1e-7 rows!
        rec_edit = quantize_weight_tensor_with_exact_audit(
            w_edge + delta_16.to(torch.float32),
            scheme,
            fixed_scales=rec.scales_fp16,
        )
        assert rec_edit.scales_fp16 is not None
        assert int((rec_edit.scales_fp16 == 0).sum().item()) == 0
        assert bool(torch.isfinite(rec_edit.dequantized_fp32).all())
        assert float(rec_edit.dequantized_fp32[:4].abs().max().item()) > 0.0


def test_defect4_set_invariant_behavioral_signature_disjoint_retrieval_and_invariance(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    """Disjoint P_enc_gallery vs P_enc_query (n=64) must achieve >= 0.80 FP32 identification & 0.0 row-shuffle error."""
    banks = build_cohort_c1_probe_banks()
    assert int(banks.p_enc_gallery.shape[0]) == 64
    assert int(banks.p_enc_query.shape[0]) == 64
    iso = verify_four_role_probe_isolation(banks)
    assert iso["p_enc_gallery_vs_p_enc_query_shared_rows"] == 0
    assert iso["p_enc_gallery_vs_p_enc_query_shared_tensors"] == 0

    cohort = shared_c1_cohort_8x6
    m0 = cohort["dev_val_subjects"][0]["model_fp32"]

    # 1. Exact bit-for-bit 0.0 error under probe-row shuffling across FP32, INT8, INT4
    perm_rows = torch.randperm(
        int(banks.p_enc_query.shape[0]),
        generator=torch.Generator().manual_seed(98765),
    )
    shuffled_query = banks.p_enc_query.index_select(0, perm_rows).clone()
    for scheme in ("FP32", "INT8_per_channel_sym", "INT4_group64_sym"):
        q_m, _ = quantize_full_module_with_audit(m0, scheme)
        sig_orig = compute_set_invariant_behavioral_signature(q_m, banks.p_enc_query)
        sig_shuf = compute_set_invariant_behavioral_signature(q_m, shuffled_query)
        assert sig_orig.dtype == torch.float64
        assert float((sig_orig - sig_shuf).abs().max().item()) == 0.0

    # 2. Hidden-neuron & attention-head permutation gauge invariance
    m0_perm = apply_exact_hidden_permutation_gauge(m0, seed=4242)
    sig_fp32 = compute_set_invariant_behavioral_signature(m0, banks.p_enc_query)
    sig_perm = compute_set_invariant_behavioral_signature(m0_perm, banks.p_enc_query)
    assert float((sig_fp32 - sig_perm).abs().max().item()) < 1e-5

    # 3. Forbid ground-truth label keys in dict probe banks
    with pytest.raises(ValueError, match="ground-truth labels"):
        _ = compute_set_invariant_behavioral_signature(
            m0, {"input_ids": banks.p_enc_query, "label": torch.zeros(64)}
        )

    # 4. Strong FP32 behavioral & train_FP32_full_subjects retrieval (>= 0.80) across disjoint probe banks
    ret_out = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
    )
    fp32_ret = next(
        r for r in ret_out["retrieval_by_precision"] if r["quant_scheme"] == "FP32"
    )
    assert fp32_ret["muat_behavioral_probe_top1"] >= 0.80
    assert fp32_ret["muat_behavioral_gauge_blinded_top1"] >= 0.80
    assert (
        fp32_ret["muat_behavioral_gauge_blinded_top1"]
        == fp32_ret["muat_behavioral_probe_top1"]
    )

    grid_out = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="cohort_c1_defect4_check",
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
        primary_meta_hidden=64,
        meta_epochs=90,
    )
    fp32_ref_cell = next(
        c
        for c in grid_out["primary_3x4_cells"]
        if c["train_subject_arm"] == "train_FP32_full_subjects"
        and c["deployed_meta_precision"] == "meta_FP32"
    )
    assert fp32_ref_cell["unseen_fp32_retrieval_top1"] >= 0.80


def test_defect5_phase_a_phase_b_fitted_packet_sha256_tamper_and_report_gen(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    """In-place mutation of fitted weights, latents, or deltas before Phase-B eval must raise ValueError."""
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=16, n_enc_query=16, n_opt=24, n_val=16, n_eval_dev=32
    )
    cohort = {
        "dev_val_subjects": shared_c1_cohort_8x6["dev_val_subjects"][:4],
        "train_cal_subjects": shared_c1_cohort_8x6["train_cal_subjects"][:6],
    }
    all_gal = [*cohort["train_cal_subjects"], *cohort["dev_val_subjects"]]

    phase_a = fit_crossed_3x4_phase_a_packet(
        cohort_id="c1_tamper_test",
        train_subjects=cohort["train_cal_subjects"],
        gallery_fp32_subjects=all_gal,
        p_enc_gallery=banks.p_enc_gallery,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        primary_meta_hidden=32,
        meta_epochs=45,
    )
    assert phase_a["phase_a_d_eval_dev_queries"] == 0
    assert phase_a["phase_a_p_enc_query_queries"] == 0

    compiled = compile_crossed_3x4_pre_eval_packet(
        phase_a,
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
    )

    clean_b = evaluate_crossed_3x4_phase_b_packet(
        phase_a,
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=banks.d_eval_dev,
        precompiled_dev_deltas_packet=compiled,
    )
    assert (
        clean_b["pre_eval_fitted_packet_sha256"]
        == clean_b["post_eval_fitted_packet_sha256"]
    )

    adv_b = evaluate_crossed_3x4_phase_b_packet(
        phase_a,
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=_perturb_eval_bank_adversarially(banks.d_eval_dev),
        precompiled_dev_deltas_packet=compiled,
    )
    assert (
        adv_b["post_eval_fitted_packet_sha256"]
        == clean_b["pre_eval_fitted_packet_sha256"]
    )

    # Tamper 1: Mutate fitted meta-model weight in-place -> must raise ValueError!
    tampered_phase_a = copy.deepcopy(phase_a)
    with torch.no_grad():
        tampered_phase_a["fitted_state"]["primary_3x4_fitted"][0][
            "deployed_meta_module"
        ].enc_fc1.weight.add_(1e-4)
    with pytest.raises(ValueError, match="Tamper detected"):
        _ = evaluate_crossed_3x4_phase_b_packet(
            tampered_phase_a,
            unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
            p_enc_query=banks.p_enc_query,
            p_opt=banks.p_opt,
            p_val=banks.p_val,
            d_eval_dev=banks.d_eval_dev,
        )

    # Tamper 2: Mutate compiled multi-layer delta in-place -> must raise ValueError!
    tampered_compiled = copy.deepcopy(compiled)
    with torch.no_grad():
        tampered_compiled["fitted_state"]["primary_3x4_compiled"][0][
            "compiled_dev_deltas"
        ][0]["deltas"]["blocks.1.ffn_out.weight"].add_(1e-4)
    with pytest.raises(ValueError, match="Tamper detected"):
        _ = evaluate_crossed_3x4_phase_b_packet(
            phase_a,
            unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
            p_enc_query=banks.p_enc_query,
            p_opt=banks.p_opt,
            p_val=banks.p_val,
            d_eval_dev=banks.d_eval_dev,
            precompiled_dev_deltas_packet=tampered_compiled,
        )

    # Tamper 3: Mutate 7-arm multi-layer delta in-place -> must raise ValueError!
    pkt_7arm = fit_multilayer_7arm_phase_a_packet(
        source_subject=cohort["dev_val_subjects"][0],
        target_subject=cohort["dev_val_subjects"][1],
        p_opt=banks.p_opt,
        p_val=banks.p_val,
    )
    tampered_7arm = copy.deepcopy(pkt_7arm)
    with torch.no_grad():
        tampered_7arm["fitted_state"]["deltas_16"]["head.weight"].add_(
            torch.tensor(1e-2, dtype=torch.float16)
        )
    with pytest.raises(ValueError, match="Tamper detected"):
        _ = evaluate_multilayer_7arm_phase_b_packet(
            tampered_7arm,
            target_subject=cohort["dev_val_subjects"][1],
            d_eval_dev=banks.d_eval_dev,
        )

    # Exercise Cohort C2 panel evaluator & programmatic JSON-bound Markdown report verifier
    gen_v = torch.Generator().manual_seed(202677)
    v_banks = {
        "d_eval_dev": torch.randn((16, 3, 16, 16), generator=gen_v),
        "p_enc_gallery": torch.randn((12, 3, 16, 16), generator=gen_v),
        "p_enc_query": torch.randn((12, 3, 16, 16), generator=gen_v),
        "p_opt": torch.randn((16, 3, 16, 16), generator=gen_v),
        "p_val": torch.randn((12, 3, 16, 16), generator=gen_v),
    }
    torch.manual_seed(3101)
    tr_v = tag_fp32_reference_subject(_TinyVisionBranch(num_classes=5))
    torch.manual_seed(3102)
    par_v = tag_fp32_reference_subject(_TinyVisionBranch(num_classes=5))
    torch.manual_seed(3103)
    dev_v = tag_fp32_reference_subject(_TinyVisionBranch(num_classes=5))
    c2_panel_res = run_cohort_c2_panel_full_ckpt_evaluation(
        panel_id="panel_c2_unit_vision_fixture",
        endpoint_kind="SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER",
        loaded_branches=[
            {
                "include_in_author_cluster_bootstrap": True,
                "label_remapper": [0, 1, 2, 3, 4],
                "model_fp32": tr_v,
                "parent_model_fp32": par_v,
                "parent_repo_id": "unit/parent_v",
                "partition_role": "train_cal",
                "subject_id": "unit/train_v",
            },
            {
                "include_in_author_cluster_bootstrap": True,
                "label_remapper": [0, 1, 2, 3, 4],
                "model_fp32": dev_v,
                "parent_model_fp32": par_v,
                "parent_repo_id": "unit/parent_v",
                "partition_role": "dev_val",
                "subject_id": "unit/dev_v",
            },
        ],
        shared_role_banks=v_banks,
    )
    c1_ret = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
    )
    c1_7arm = evaluate_multilayer_full_ckpt_7arm_stability(
        source_subject=cohort["dev_val_subjects"][0],
        target_subject=cohort["dev_val_subjects"][1],
        banks=banks,
    )
    results_doc, _json_txt, md_txt = aggregate_and_render_lane_c_full_quant_report(
        {"cohort_c2_panels": {"panel_c2_unit_vision_fixture": c2_panel_res}, "elapsed_sec": 1.2},
        {
            "cohort_c1": {
                "crossed_3x4_and_0p5x_grid": clean_b,
                "multi_precision_retrieval": c1_ret,
                "multilayer_7arm_post_edit_stability": c1_7arm,
            },
            "cohort_c2_panels": {},
            "elapsed_sec": 1.5,
        },
        manifest_v1_1_sha256="a" * 64,
        cpu_receipt_v1_1_sha256="b" * 64,
        modal_app_id="ap-UnitTestLaneC",
    )
    assert results_doc["report_cell_verification"]["total_cells_verified"] > 200
    assert "file:///" not in md_txt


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

    gallery_codes = [
        b"code_A",
        b"code_TIE",
        b"code_TIE",
        b"code_TRIPLE",
        b"code_TRIPLE",
        b"code_TRIPLE",
    ]
    assert all_candidate_code_match_credit(gallery_codes, b"code_A", 0) == (1.0, 1)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 1) == (0.5, 2)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 2) == (0.5, 2)
    assert all_candidate_code_match_credit(gallery_codes, b"code_TIE", 0) == (0.0, 2)
    cred_3, mult_3 = all_candidate_code_match_credit(gallery_codes, b"code_TRIPLE", 4)
    assert abs(cred_3 - (1.0 / 3.0)) < 1e-15 and mult_3 == 3


def test_crossed_3x4_grid_half_capacity_retrieval_and_7arm_multilayer_stability(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=16,
        n_enc_query=16,
        n_opt=24,
        n_val=16,
        n_eval_dev=32,
    )
    cohort = {
        "dev_val_subjects": shared_c1_cohort_8x6["dev_val_subjects"][:4],
        "train_cal_subjects": shared_c1_cohort_8x6["train_cal_subjects"][:6],
        "unique_params_per_subject": shared_c1_cohort_8x6["unique_params_per_subject"],
        "zero_author_overlap_verified": shared_c1_cohort_8x6["zero_author_overlap_verified"],
    }
    assert cohort["unique_params_per_subject"] <= COHORT_C1_MAX_UNIQUE_PARAMS
    assert cohort["zero_author_overlap_verified"] is True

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
    assert grid_out["fitted_packet_sha256_invariant_across_eval"] is True
    assert grid_out["adversarial_d_eval_dev_perturbation_sha256_invariant"] is True
    for cell in [*grid_out["primary_3x4_cells"], *grid_out["half_capacity_0p5x_cells"]]:
        if cell["train_subject_arm"] in (
            "train_INT8_full_subjects_only",
            "train_INT4_full_subjects_only",
        ):
            assert cell["fp32_subject_forwards_during_training"] == 0
            assert cell["quantized_subject_forwards_during_training"] > 0
        else:
            assert cell["fp32_subject_forwards_during_training"] > 0
        assert cell["synchronized_training_wall_clock_ms"] > 0.0
        assert cell["optimizer_state_bytes"] > 0
        assert cell["offline_serialized_subject_payload_bytes"] > 0
        assert cell["live_peak_working_memory_bytes"] > 0

    ret_out = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=cohort["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort["dev_val_subjects"],
        banks=banks,
    )
    assert len(ret_out["retrieval_by_precision"]) == 7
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
        assert row["pre_eval_fitted_packet_sha256"] == row["post_eval_fitted_packet_sha256"]


def test_cohort_c2_manifest_v1_preserved_and_v1_1_sidecar_contract() -> None:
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

    assert PROTOCOL_VERSION == "v1.3"
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    v1_manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1.json"
    v1_receipt_path = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1.json"
    v1_1_manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1_1.json"
    v1_1_receipt_path = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1_1.json"
    v1_2_manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1_2.json"
    v1_2_receipt_path = m6_dir / "full_ckpt_quant_cpu_falsifier_receipt_v1_2.json"
    v1_3_manifest_path = m6_dir / "full_ckpt_quant_transfer_manifest_v1_3.json"

    assert (
        hashlib.sha256(v1_manifest_path.read_bytes()).hexdigest()
        == PRESERVED_MANIFEST_V1_SHA256
    )
    assert (
        hashlib.sha256(v1_receipt_path.read_bytes()).hexdigest()
        == PRESERVED_CPU_RECEIPT_V1_SHA256
    )
    assert (
        hashlib.sha256(v1_1_manifest_path.read_bytes()).hexdigest()
        == PRESERVED_MANIFEST_V1_1_SHA256
    )
    assert (
        hashlib.sha256(v1_1_receipt_path.read_bytes()).hexdigest()
        == PRESERVED_CPU_RECEIPT_V1_1_SHA256
    )
    assert (
        hashlib.sha256(v1_2_manifest_path.read_bytes()).hexdigest()
        == PRESERVED_MANIFEST_V1_2_SHA256
    )
    assert (
        hashlib.sha256(v1_2_receipt_path.read_bytes()).hexdigest()
        == PRESERVED_CPU_RECEIPT_V1_2_SHA256
    )

    for mp in (
        v1_manifest_path,
        v1_1_manifest_path,
        v1_2_manifest_path,
        v1_3_manifest_path,
    ):
        manifest_doc = json.loads(mp.read_text(encoding="utf-8"))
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


def test_modal_lane_c_driver_ast_zero_volumes_and_bounded_l4_budget() -> None:
    import importlib.util

    driver_path = (
        REPO_ROOT / "milestones" / "scripts" / "modal_lane_c_full_ckpt_quant_transfer.py"
    )
    spec = importlib.util.spec_from_file_location(
        "modal_lane_c_full_ckpt_quant_transfer", driver_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw_main = getattr(getattr(mod.main, "info", None), "raw_f", mod.main)
    main_params = inspect.signature(raw_main).parameters
    assert "confirm_neon_lane_c_spec_v1_3_approved" in main_params
    assert main_params["confirm_neon_lane_c_spec_v1_3_approved"].default is False

    ast_meta = mod.verify_lane_c_driver_ast_and_zero_volumes(driver_path)
    assert ast_meta["l4_gate_kwarg"] == "confirm_neon_lane_c_spec_v1_3_approved"
    assert ast_meta["l4_gate_default"] is False
    assert ast_meta["modal_volume_mounts_detected"] == 0
    assert ast_meta["cpu_preflight_timeout_sec"] == 600
    assert ast_meta["cpu_preflight_worst_case_reservation_usd"] == 0.07
    assert ast_meta["prior_cumulative_cpu_spend_usd"] == 0.518946
    assert ast_meta["l4_worker_count"] == 2
    assert ast_meta["l4_worker_timeout_sec"] == 1500
    assert ast_meta["l4_worst_case_reservation_usd"] == 0.9775
    assert ast_meta["l4_worst_case_reservation_usd"] <= 1.15
    assert (
        ast_meta["worst_case_study_total_after_prior_cpu_plus_v1_3_cpu_plus_l4_usd"]
        <= 2.50
    )


class _MobileNetV3InplaceHardswishFixture(nn.Module):
    """Fixture reproducing timm MobileNetV3 `conv_head` (1x1 Conv2d) -> `Hardswish(inplace=True)`."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.act1 = nn.Hardswish(inplace=True)
        self.conv_head = nn.Conv2d(8, 16, kernel_size=1, bias=False)
        self.act2 = nn.Hardswish(inplace=True)
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = self.stem.weight.dtype
        h = self.act1(self.bn1(self.stem(x.to(w_dt))))
        h = h.mean(dim=(2, 3), keepdim=True)
        h = self.act2(self.conv_head(h)).flatten(1)
        return self.classifier(h)


class _MobileNetV2ConvProxyFixture(nn.Module):
    """Fixture reproducing `MobileNetV2ConvLayer` accessing `self.convolution.stride` etc. in forward."""

    def __init__(self, num_classes: int = 8) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.convolution = nn.Conv2d(8, 12, kernel_size=1, stride=1, padding=0, bias=False)
        self.classifier = nn.Linear(12, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Access Conv2d & Linear attributes identically to HF MobileNetV2 apply_tf_padding
        _ = (
            self.convolution.stride,
            self.convolution.padding,
            self.convolution.dilation,
            self.convolution.kernel_size,
            self.convolution.groups,
            self.convolution.in_channels,
            self.convolution.out_channels,
            self.convolution.padding_mode,
            self.convolution.transposed,
            self.convolution.output_padding,
            self.classifier.in_features,
            self.classifier.out_features,
        )
        w_dt = self.stem.weight.dtype
        h = F.relu6(self.stem(x.to(w_dt)))
        h = F.relu6(self.convolution(h)).mean(dim=(2, 3))
        return self.classifier(h)


class _BertPreTrainingOut:
    def __init__(self, prediction_logits: torch.Tensor) -> None:
        self.prediction_logits = prediction_logits


class _BertPredictionsFixture(nn.Module):
    def __init__(self, hidden: int = 16, vocab_size: int = 96) -> None:
        super().__init__()
        self.transform_dense = nn.Linear(hidden, hidden)
        self.transform_ln = nn.LayerNorm(hidden)
        self.decoder = nn.Linear(hidden, vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.decoder.bias = self.bias

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.transform_ln(F.gelu(self.transform_dense(h)))
        return self.decoder(z)


class _BertClsWrapper(nn.Module):
    def __init__(self, hidden: int = 16, vocab_size: int = 96) -> None:
        super().__init__()
        self.predictions = _BertPredictionsFixture(hidden=hidden, vocab_size=vocab_size)


class _BertPreTrainingParentFixture(nn.Module):
    """Fixture reproducing HF `BertForPreTraining` tied `cls.predictions.decoder` + `cls.predictions.bias`."""

    def __init__(self, hidden: int = 16, vocab_size: int = 96) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden)
        self.enc_proj = nn.Linear(hidden, hidden)
        self.cls = _BertClsWrapper(hidden=hidden, vocab_size=vocab_size)
        self.cls.predictions.decoder.weight = self.word_embeddings.weight

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> _BertPreTrainingOut:
        _ = attention_mask
        w_dt = self.word_embeddings.weight.dtype
        h = F.gelu(self.enc_proj(self.word_embeddings(input_ids).to(w_dt)))
        return _BertPreTrainingOut(self.cls.predictions(h))


def test_v1_2_fix1_hook_free_trunk_grad_svd_inplace_hardswish_conv_head() -> None:
    torch.manual_seed(202691)
    parent = tag_fp32_reference_subject(_MobileNetV3InplaceHardswishFixture(num_classes=10))
    parent.conv_head.weight.requires_grad_(False)
    parent.classifier.weight.requires_grad_(True)

    gen = torch.Generator().manual_seed(202692)
    p_opt = torch.randn((4, 3, 16, 16), generator=gen)
    p_val = torch.randn((4, 3, 16, 16), generator=gen)
    tgt_probs = torch.softmax(torch.randn((4, 3), generator=gen, dtype=torch.float64), dim=-1)

    edited, deltas, ed_layers = _compile_real_hf_head_and_trunk_edit_on_opt_val(
        parent, tgt_probs, p_opt, p_val, work_device="cpu"
    )
    assert ed_layers == ["conv_head", "classifier"]
    assert set(deltas.keys()) == {
        "conv_head.weight",
        "classifier.weight",
        "classifier.bias",
    }
    assert float(torch.linalg.norm(deltas["conv_head.weight"]).item()) > 0.0
    for dv in deltas.values():
        assert dv.device.type == "cpu"
        assert bool(torch.isfinite(dv).all())
    for p in edited.parameters():
        assert p.grad is None


def test_v1_2_fix2_unmerged_adapter_conv2d_and_linear_attribute_proxies() -> None:
    conv = nn.Conv2d(8, 12, kernel_size=(3, 3), stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
    wrapped_conv = UnmergedQuantizedAdapterConv2d(conv, torch.zeros_like(conv.weight, dtype=torch.float16))
    for attr_name in (
        "stride",
        "padding",
        "dilation",
        "kernel_size",
        "groups",
        "in_channels",
        "out_channels",
        "padding_mode",
        "transposed",
        "output_padding",
    ):
        assert getattr(wrapped_conv, attr_name) == getattr(conv, attr_name)

    lin = nn.Linear(12, 7)
    wrapped_lin = UnmergedQuantizedAdapterLinear(lin, torch.zeros_like(lin.weight, dtype=torch.float16))
    assert wrapped_lin.in_features == 12
    assert wrapped_lin.out_features == 7

    torch.manual_seed(202693)
    src = tag_fp32_reference_subject(_MobileNetV2ConvProxyFixture(num_classes=8))
    torch.manual_seed(202694)
    tgt = tag_fp32_reference_subject(_MobileNetV2ConvProxyFixture(num_classes=5))
    gen = torch.Generator().manual_seed(202695)
    p_opt = torch.randn((4, 3, 16, 16), generator=gen)
    p_val = torch.randn((4, 3, 16, 16), generator=gen)
    d_evl = torch.randn((4, 3, 16, 16), generator=gen)

    pkt_a = fit_multilayer_7arm_phase_a_packet(
        source_subject={"model_fp32": src, "subject_id": "mbv2_parent"},
        target_subject={"model_fp32": tgt, "subject_id": "mbv2_child"},
        p_opt=p_opt,
        p_val=p_val,
        work_device="cpu",
    )
    rows_7arm = evaluate_multilayer_7arm_phase_b_packet(
        pkt_a,
        target_subject={"model_fp32": tgt, "subject_id": "mbv2_child"},
        d_eval_dev=d_evl,
        work_device="cpu",
    )
    assert len(rows_7arm) == 14
    assert sum(
        1
        for r in rows_7arm
        if r["arm_id"] == "frozen_Q_W_plus_Delta16_qlora_unmerged_adapter"
    ) == 2


def test_v1_2_fix3_and_fix5a_work_device_threading_and_bert_zero_dangling_bias() -> None:
    for fn in (
        _compile_real_hf_head_and_trunk_edit_on_opt_val,
        _apply_generic_multilayer_deltas,
        compile_crossed_3x4_pre_eval_packet,
        evaluate_crossed_3x4_phase_b_packet,
        evaluate_full_ckpt_multi_precision_retrieval,
        fit_multilayer_7arm_phase_a_packet,
        evaluate_multilayer_7arm_phase_b_packet,
    ):
        assert "work_device" in inspect.signature(fn).parameters

    torch.manual_seed(202696)
    bert_parent = tag_fp32_reference_subject(_BertPreTrainingParentFixture(hidden=16, vocab_size=96))
    gen = torch.Generator().manual_seed(202697)
    p_opt = {
        "attention_mask": torch.ones((4, 10), dtype=torch.long),
        "input_ids": torch.randint(1, 90, (4, 10), generator=gen),
    }
    p_val = {
        "attention_mask": torch.ones((4, 10), dtype=torch.long),
        "input_ids": torch.randint(1, 90, (4, 10), generator=gen),
    }
    tgt_probs = torch.softmax(torch.randn((4, 3), generator=gen, dtype=torch.float64), dim=-1)

    ed_bert, deltas_b, layers_b = _compile_real_hf_head_and_trunk_edit_on_opt_val(
        bert_parent, tgt_probs, p_opt, p_val, work_device=torch.device("cpu")
    )
    assert layers_b[-1] == "cls.predictions.decoder"
    applied_bert = _apply_generic_multilayer_deltas(
        bert_parent,
        deltas_b,
        target_num_classes=3,
        head_name=layers_b[-1],
        work_device=torch.device("cpu"),
    )
    for mod_chk in (ed_bert, applied_bert):
        dangling = [
            pname
            for pname, p in mod_chk.named_parameters(remove_duplicate=False)
            if "predictions" in pname and int(p.numel()) == 96
        ]
        assert dangling == []
        assert mod_chk.cls.predictions.bias is mod_chk.cls.predictions.decoder.bias  # type: ignore[attr-defined]
        assert int(mod_chk.cls.predictions.bias.numel()) == 3  # type: ignore[attr-defined]


def test_v1_2_fix4_seed_20269991_full_gram_n64_retrieval_and_5clone_dev3_tie() -> None:
    banks_alt = build_cohort_c1_probe_banks(seed=20269991)
    assert int(banks_alt.p_enc_gallery.shape[0]) == 64
    assert int(banks_alt.p_enc_query.shape[0]) == 64

    cohort_alt = build_cohort_c1_independent_lineages(
        n_train_cal=8, n_dev_val=6, train_steps=85, seed=20269991
    )
    ret_alt = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=cohort_alt["train_cal_subjects"],
        unseen_fp32_dev_subjects=cohort_alt["dev_val_subjects"],
        banks=banks_alt,
    )
    fp32_alt = next(
        r for r in ret_alt["retrieval_by_precision"] if r["quant_scheme"] == "FP32"
    )
    assert float(fp32_alt["muat_behavioral_probe_top1"]) >= 0.80
    assert float(fp32_alt["muat_behavioral_gauge_blinded_top1"]) >= 0.80

    tr_all = cohort_alt["train_cal_subjects"]
    train_4 = [tr_all[0], tr_all[1], tr_all[5], tr_all[6]]
    proto_3 = cohort_alt["dev_val_subjects"][3]
    five_clones = [
        {
            **proto_3,
            "author_lineage": f"seed20269991_clone_author_{k}",
            "model_fp32": tag_fp32_reference_subject(copy.deepcopy(proto_3["model_fp32"])),
            "subject_id": f"seed20269991_clone_{k}",
        }
        for k in range(5)
    ]
    tie_ret = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=train_4,
        unseen_fp32_dev_subjects=five_clones,
        banks=banks_alt,
    )
    by_scheme = {r["quant_scheme"]: r for r in tie_ret["retrieval_by_precision"]}
    for target_scheme in ("FP32", "INT8_per_channel_sym", "INT4_group64_sym"):
        row = by_scheme[target_scheme]
        for metric_key in (
            "known_quantizer_code_match_top1",
            "probex_raw_weight_aligned_top1",
            "probex_raw_weight_gauge_blinded_top1",
            "dsprobe_origin_chunk_top1",
            "h_norm_layer_chunk_top1",
            "muat_behavioral_probe_top1",
            "muat_behavioral_gauge_blinded_top1",
        ):
            assert abs(float(row[metric_key]) - 0.2) == 0.0, (
                f"seed=20269991 {target_scheme} {metric_key} = {row[metric_key]} != 0.2"
            )


def test_v1_3_train_fp32_full_subjects_wall_clock_live_peak_and_verdict_metrology(
    shared_c1_cohort_8x6: dict[str, Any],
) -> None:
    """v1.3: unquantized train_FP32_full_subjects must never claim TRAINING_EFFICIENCY_CONFIRMED or undercut meta_FP32."""
    # 1. Direct verdict classifier guard when is_quantized_subject_training=False
    for subj_ratio in (1.0, 6.9):
        v_unquant = classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=10.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=100_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=subj_ratio,
            is_quantized_subject_training=False,
        )
        assert v_unquant != "TRAINING_EFFICIENCY_CONFIRMED"
        assert v_unquant == "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN"

    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=False,
            quality_non_inferiority_passed=False,
            synchronized_training_wall_clock_ms=10.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=100_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=1.0,
            is_quantized_subject_training=False,
        )
        == "NON_INFERIORITY_FAIL"
    )
    assert (
        classify_lane_c_resource_efficiency_verdict(
            is_fp32_reference=True,
            quality_non_inferiority_passed=True,
            synchronized_training_wall_clock_ms=100.0,
            fp32_ref_wall_ms=100.0,
            live_peak_working_memory_bytes=1_000_000,
            fp32_ref_live_peak_memory_bytes=1_000_000,
            subject_byte_compression_ratio=1.0,
            is_quantized_subject_training=False,
        )
        == "FP32_FULL_CKPT_REFERENCE"
    )

    # 2. End-to-end crossed 3x4 + 0.5x grid metrology check across all train_FP32_full_subjects cells
    banks = build_cohort_c1_probe_banks(
        n_enc_gallery=16,
        n_enc_query=16,
        n_opt=16,
        n_val=12,
        n_eval_dev=24,
    )
    grid_out = run_crossed_3x4_full_ckpt_efficiency_grid(
        cohort_id="cohort_c1_v1_3_fp32_metrology_test",
        train_subjects=shared_c1_cohort_8x6["train_cal_subjects"][:4],
        unseen_fp32_dev_subjects=shared_c1_cohort_8x6["dev_val_subjects"][:3],
        banks=banks,
        primary_meta_hidden=24,
        meta_epochs=25,
    )
    all_cells = [
        *grid_out["primary_3x4_cells"],
        *grid_out["half_capacity_0p5x_cells"],
    ]
    assert len(all_cells) == 21

    fp32_subj_cells = [
        c for c in all_cells if c["train_subject_arm"] == "train_FP32_full_subjects"
    ]
    assert len(fp32_subj_cells) == 7

    for c in all_cells:
        assert int(c["deployed_meta_live_resident_bytes"]) > 0
        if c["deployed_meta_precision"] == "meta_FP32":
            assert float(c["packing_and_dequantization_wall_clock_ms"]) == 0.0

    for c in fp32_subj_cells:
        assert c["verdict"] != "TRAINING_EFFICIENCY_CONFIRMED"
        assert int(c["live_peak_working_memory_bytes"]) == int(
            c["fp32_ref_live_peak_working_memory_bytes"]
        )
        if c["deployed_meta_precision"] == "meta_FP32":
            assert c["verdict"] == "FP32_FULL_CKPT_REFERENCE"
            assert float(c["packing_and_dequantization_wall_clock_ms"]) == 0.0
            assert float(c["synchronized_training_wall_clock_ms"]) == float(
                c["fp32_ref_synchronized_training_wall_clock_ms"]
            )
        else:
            assert c["verdict"] in (
                "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN",
                "NON_INFERIORITY_FAIL",
            )
            assert float(c["synchronized_training_wall_clock_ms"]) >= float(
                c["fp32_ref_synchronized_training_wall_clock_ms"]
            )


def _unchunked_v1_7_reference_quantize(
    tensor: torch.Tensor,
    scheme: str,
) -> tuple[torch.Tensor, torch.Tensor | None, bytes, int, int]:
    """Exact unchunked 2d420a4 reference for 100% bit-exact parity verification."""
    t32 = tensor.detach().to(dtype=torch.float32).contiguous()
    n_elem = int(t32.numel())
    if scheme == "FP32":
        raw_b = t32.numpy().tobytes()
        return t32.clone(), None, raw_b, n_elem * 4, 0
    if scheme == "BF16":
        bf = t32.to(torch.bfloat16)
        raw_b = bf.view(torch.int16).numpy().tobytes()
        return bf.to(torch.float32), None, raw_b, n_elem * 2, 0
    if scheme == "INT8_per_channel_sym":
        flat = t32.reshape(int(t32.shape[0]), -1)
        sc16 = (
            (flat.abs().amax(dim=1, keepdim=True) / 127.0)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(flat / sc32), -127.0, 127.0).to(torch.int8)
        deq = (q.to(torch.float32) * sc32).reshape(t32.shape)
        blob = q.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, blob, int(q.numel()), int(sc16.numel()) * 2

    pad_n = (64 - (n_elem % 64)) % 64
    flat_1d = F.pad(t32.reshape(-1), (0, pad_n)) if pad_n > 0 else t32.reshape(-1)
    groups = flat_1d.reshape(-1, 64)
    n_groups = int(groups.shape[0])
    s_bytes = n_groups * 2

    if scheme == "INT8_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 127.0)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -127.0, 127.0).to(torch.int8)
        q_trim = q.reshape(-1)[:n_elem].contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        blob = q_trim.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, blob, n_elem, s_bytes

    if scheme == "INT4_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 7.0)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -7.0, 7.0).to(torch.int8)
        q_even = q.reshape(-1)[: n_elem + (n_elem % 2)]
        u4 = (q_even + 8).to(torch.uint8).reshape(-1, 2)
        p8 = ((u4[:, 0] << 4) | (u4[:, 1] & 0x0F)).contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        blob = p8.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, blob, int(p8.numel()), s_bytes

    if scheme == "NF4_group64":
        cb = torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32)
        sc16 = (
            groups.abs()
            .amax(dim=1, keepdim=True)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
        sc32 = sc16.to(torch.float32)
        normed = torch.clamp(groups / sc32, -1.0, 1.0)
        idx = torch.argmin(
            (normed.unsqueeze(-1) - cb.reshape(1, 1, 16)).abs(), dim=-1
        ).to(torch.uint8)
        idx_even = idx.reshape(-1)[: n_elem + (n_elem % 2)]
        u2 = idx_even.reshape(-1, 2)
        p8 = ((u2[:, 0] << 4) | (u2[:, 1] & 0x0F)).contiguous()
        deq = (cb[idx.to(torch.long)] * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        blob = p8.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, blob, int(p8.numel()), s_bytes

    sc16 = (
        groups.abs()
        .amax(dim=1, keepdim=True)
        .clamp_min(FP16_MIN_SAFE_SCALE)
        .to(torch.float16)
        .contiguous()
    )
    sc32 = sc16.to(torch.float32)
    q2 = torch.clamp(torch.round(groups / sc32), -1.0, 1.0).to(torch.int8)
    pad4 = (4 - (n_elem % 4)) % 4
    q2_quad = q2.reshape(-1)[: n_elem + pad4]
    u2_q = (q2_quad + 1).to(torch.uint8).reshape(-1, 4)
    p2 = (
        (u2_q[:, 0] << 6)
        | ((u2_q[:, 1] & 0x03) << 4)
        | ((u2_q[:, 2] & 0x03) << 2)
        | (u2_q[:, 3] & 0x03)
    ).contiguous()
    deq = (q2.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
    blob = p2.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
    return deq, sc16, blob, int(p2.numel()), s_bytes


def test_v1_8_streamed_quantization_100pct_bit_exact_parity_midpoints_and_odd_tails() -> None:
    cb = torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32)
    midpoints = 0.5 * (cb[:-1] + cb[1:])
    special_vals = torch.cat(
        [
            midpoints,
            torch.tensor([0.0, -0.0, -1.0, 1.0, -0.5, 0.5], dtype=torch.float32),
            cb,
        ]
    )
    gen = torch.Generator(device="cpu").manual_seed(20261801)
    shapes_to_test = [(1, 1), (1, 63), (1, 65), (1, 193), (1, 4103), (3, 65), (7, 63)]

    for shape in shapes_to_test:
        n_el = shape[0] * shape[1]
        base_rand = torch.randn(n_el, generator=gen, dtype=torch.float32)
        for idx_s in range(min(n_el, int(special_vals.numel()))):
            base_rand[idx_s] = special_vals[idx_s]
        if n_el >= 64:
            base_rand[0] = 1.0
        w_test = base_rand.reshape(shape).contiguous()

        for scheme in SUPPORTED_QUANT_SCHEMES:
            ref_deq, ref_sc, ref_blob, ref_wb, ref_sb = (
                _unchunked_v1_7_reference_quantize(w_test, scheme)
            )
            ref_sha = hashlib.sha256(ref_blob).hexdigest()

            for c_groups in (1, 2, 16384):
                rec = quantize_weight_tensor_with_exact_audit(
                    w_test, scheme, chunk_groups=c_groups
                )
                assert torch.equal(rec.dequantized_fp32, ref_deq)
                assert torch.equal(
                    rec.dequantized_fp32.view(torch.uint8),
                    ref_deq.view(torch.uint8),
                )
                if ref_sc is None:
                    assert rec.scales_fp16 is None
                else:
                    assert rec.scales_fp16 is not None
                    assert torch.equal(rec.scales_fp16, ref_sc)
                assert rec.packed_code_blob == ref_blob
                assert rec.packed_code_sha256 == ref_sha
                assert rec.weight_code_bytes == ref_wb
                assert rec.scale_bytes == ref_sb
                assert rec.total_payload_bytes == ref_wb + ref_sb

            ext_h = hashlib.sha256()
            rec_noblob = quantize_weight_tensor_with_exact_audit(
                w_test,
                scheme,
                chunk_groups=2,
                retain_packed_code_blob=False,
                external_hasher=ext_h,
            )
            assert rec_noblob.packed_code_blob == b""
            assert rec_noblob.packed_code_sha256 == ref_sha
            assert ext_h.hexdigest() == ref_sha


def test_v1_8_streamed_nf4_bounded_peak_memory_no_cartesian_n_by_16_spike() -> None:
    n_rows, n_cols = 2048, 2048
    n_total = n_rows * n_cols  # 4,194,304 elements -> eager N x 16 FP32 = 256 MiB!
    gen = torch.Generator(device="cpu").manual_seed(20261802)
    big_w = torch.randn((n_rows, n_cols), generator=gen, dtype=torch.float32)

    class _MaxIntermediateAllocTracker(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.max_intermediate_bytes = 0
            self.max_last_dim_16_numel = 0

        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            out = func(*args, **(kwargs or {}))
            tensors = (
                [out]
                if isinstance(out, torch.Tensor)
                else (
                    [x for x in out if isinstance(x, torch.Tensor)]
                    if isinstance(out, (tuple, list))
                    else []
                )
            )
            for t in tensors:
                if t.data_ptr() != big_w.data_ptr():
                    n_b = int(t.numel()) * int(t.element_size())
                    if tuple(t.shape) != (n_rows, n_cols) and tuple(t.shape) != (
                        n_total,
                    ):
                        self.max_intermediate_bytes = max(
                            self.max_intermediate_bytes, n_b
                        )
                    if t.ndim >= 2 and int(t.shape[-1]) == 16:
                        self.max_last_dim_16_numel = max(
                            self.max_last_dim_16_numel, int(t.numel())
                        )
            return out

    with _MaxIntermediateAllocTracker() as tracker:
        res = quantize_weight_tensor_streamed(
            big_w,
            "NF4_group64",
            StreamedQuantConfig(
                chunk_groups=4096,
                retain_packed_code_blob=False,
            ),
        )

    assert res.dequantized.shape == (n_rows, n_cols)
    assert res.weight_code_bytes == n_total // 2
    assert res.scale_bytes == (n_total // 64) * 2
    assert len(res.packed_code_sha256) == 64
    # Eager N x 16 would have been 4,194,304 * 16 = 67,108,864 elements (256 MiB);
    # bounded MAX_NF4_CARTESIAN_SUB_GROUPS=2048 caps [sub_g, 64, 16] at 2,097,152 (8 MiB < 32 MiB)!
    assert tracker.max_last_dim_16_numel <= 2048 * 64 * 16
    assert tracker.max_intermediate_bytes < 32 * 1024 * 1024


def _raw_param_and_buffer_state(
    m: nn.Module,
) -> tuple[
    dict[str, tuple[bytes, torch.dtype, tuple[int, ...]]],
    dict[str, tuple[bytes, torch.dtype, tuple[int, ...]]],
]:
    p_bytes = {
        n: (
            p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(),
            p.dtype,
            tuple(int(d) for d in p.shape),
        )
        for n, p in m.named_parameters(remove_duplicate=False)
    }
    b_bytes = {
        n: (
            b.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(),
            b.dtype,
            tuple(int(d) for d in b.shape),
        )
        for n, b in m.named_buffers(remove_duplicate=False)
        if b is not None
    }
    return p_bytes, b_bytes


def test_v1_8_in_place_quantize_restore_tied_untied_fault_safety_order_and_self_ref() -> None:
    inp_ids = torch.tensor([[1, 5, 9, 13], [2, 6, 10, 14]], dtype=torch.long)
    schemes_fwd = ("INT8_per_channel_sym", "NF4_group64", "INT2_group64")
    schemes_rev = tuple(reversed(schemes_fwd))

    for tied_flag in (True, False):
        for base_dt, fwd_dt_str in (
            (torch.bfloat16, "BF16"),
            (torch.float32, "FP32_dequant"),
        ):
            torch.manual_seed(20261803 + int(tied_flag))
            subj = TinyQwen3(
                vocab_size=64,
                d_model=32,
                d_ff=64,
                n_layers=2,
                tie_word_embeddings=tied_flag,
            ).to(base_dt)
            subj.eval()
            unmodified_copy = copy.deepcopy(subj)
            orig_p_bytes, orig_b_bytes = _raw_param_and_buffer_state(subj)
            orig_ptr_info = count_unique_params_by_data_ptr_with_ceiling(subj)
            assert (subj.lm_head.weight is subj.embed_tokens.weight) is tied_flag

            snap = snapshot_subject_storage_and_reference(subj)
            results_fwd: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]] = {}

            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=RuntimeWarning)
                for sch in schemes_fwd:
                    with apply_quantized_scheme_in_place_and_restore(
                        subj,
                        sch,
                        snapshot=snap,
                        forward_dtype=fwd_dt_str,
                        config=InPlaceQuantConfig(chunk_groups=2),
                    ) as q_ctx:
                        assert (
                            q_ctx.model.lm_head.weight is q_ctx.model.embed_tokens.weight
                        ) is tied_flag
                        same_ptr = (
                            q_ctx.model.lm_head.weight.untyped_storage().data_ptr()
                            == q_ctx.model.embed_tokens.weight.untyped_storage().data_ptr()
                        )
                        assert same_ptr is tied_flag
                        mid_ptr = count_unique_params_by_data_ptr_with_ceiling(q_ctx.model)
                        assert (
                            mid_ptr["unique_params_by_data_ptr"]
                            == orig_ptr_info["unique_params_by_data_ptr"]
                        )

                        # Numerical parity against quantize_full_module_with_audit & tensor audit
                        q_ref, aud_ref = quantize_full_module_with_audit(
                            unmodified_copy,
                            sch,
                            forward_dtype=fwd_dt_str,
                            chunk_groups=2,
                        )
                        assert (
                            q_ctx.audit["packed_checkpoint_code_sha256"]
                            == aud_ref["packed_checkpoint_code_sha256"]
                        )
                        for (na, pa), (nb, pb) in zip(
                            q_ctx.model.named_parameters(remove_duplicate=False),
                            q_ref.named_parameters(remove_duplicate=False),
                            strict=True,
                        ):
                            assert na == nb
                            assert pa.dtype == pb.dtype
                            assert torch.equal(pa, pb)

                        logits = q_ctx.model(inp_ids).detach().to(torch.float32).clone()
                        px = extract_probex_spectral_features(
                            q_ctx.model, reference_model=q_ctx.unmodified_base_reference
                        )
                        ds = extract_dsprobe_neuron_moment_features(
                            q_ctx.model, reference_model=q_ctx.unmodified_base_reference
                        )

                        # Zero accidental self-reference proof
                        px_sep = extract_probex_spectral_features(
                            q_ctx.model, reference_model=unmodified_copy
                        )
                        ds_sep = extract_dsprobe_neuron_moment_features(
                            q_ctx.model, reference_model=unmodified_copy
                        )
                        px_self = extract_probex_spectral_features(
                            q_ctx.model, reference_model=q_ctx.model
                        )
                        ds_self = extract_dsprobe_neuron_moment_features(
                            q_ctx.model, reference_model=q_ctx.model
                        )
                        assert float((px - px_sep).abs().max().item()) < 1e-12
                        assert float((ds - ds_sep).abs().max().item()) < 1e-12
                        assert float((px - px_self).abs().max().item()) > 1e-3
                        assert float((ds - ds_self).abs().max().item()) > 1e-3

                        results_fwd[sch] = (
                            logits,
                            px,
                            ds,
                            str(q_ctx.audit["packed_checkpoint_code_sha256"]),
                        )

                    assert _raw_param_and_buffer_state(subj) == (
                        orig_p_bytes,
                        orig_b_bytes,
                    )
                    assert (
                        subj.lm_head.weight is subj.embed_tokens.weight
                    ) is tied_flag

                # Zero scheme-order dependence proof ([INT2, NF4, INT8] vs [INT8, NF4, INT2])
                for sch in schemes_rev:
                    with apply_quantized_scheme_in_place_and_restore(
                        subj,
                        sch,
                        snapshot=snap,
                        forward_dtype=fwd_dt_str,
                        config=InPlaceQuantConfig(chunk_groups=2),
                    ) as q_ctx_rev:
                        logits_r = (
                            q_ctx_rev.model(inp_ids).detach().to(torch.float32).clone()
                        )
                        px_r = extract_probex_spectral_features(
                            q_ctx_rev.model,
                            reference_model=q_ctx_rev.unmodified_base_reference,
                        )
                        ds_r = extract_dsprobe_neuron_moment_features(
                            q_ctx_rev.model,
                            reference_model=q_ctx_rev.unmodified_base_reference,
                        )
                        exp_l, exp_px, exp_ds, exp_sha = results_fwd[sch]
                        assert torch.equal(logits_r, exp_l)
                        assert torch.equal(px_r, exp_px)
                        assert torch.equal(ds_r, exp_ds)
                        assert (
                            q_ctx_rev.audit["packed_checkpoint_code_sha256"] == exp_sha
                        )

                # Fault-safe exception injection across P_enc, ProbeX, and DSProbe
                for injected_phase in ("P_enc", "ProbeX", "DSProbe"):
                    with (
                        pytest.raises(RuntimeError, match=f"injected_{injected_phase}"),
                        apply_quantized_scheme_in_place_and_restore(
                            subj,
                            "NF4_group64",
                            snapshot=snap,
                            forward_dtype=fwd_dt_str,
                        ) as q_err_ctx,
                    ):
                        if injected_phase == "P_enc":
                            raise RuntimeError("injected_P_enc")
                        _ = q_err_ctx.model(inp_ids)
                        if injected_phase == "ProbeX":
                            raise RuntimeError("injected_ProbeX")
                        _ = extract_probex_spectral_features(
                            q_err_ctx.model,
                            reference_model=q_err_ctx.unmodified_base_reference,
                        )
                        raise RuntimeError("injected_DSProbe")

                    assert _raw_param_and_buffer_state(subj) == (
                        orig_p_bytes,
                        orig_b_bytes,
                    )
                    assert (
                        subj.lm_head.weight is subj.embed_tokens.weight
                    ) is tied_flag

    # Hybrid subject with BatchNorm2d 0-D num_batches_tracked, offset storage slice,
    # storage-base independence, snapshot byte immutability, & digest shape/dtype/key binding
    hyb = _TiedHybridSubject()
    offset_backing = torch.arange(10, dtype=torch.float32)
    hyb.register_buffer("offset_slice_buf", offset_backing[3:7])
    assert int(hyb.offset_slice_buf.storage_offset()) == 3
    assert int(hyb.offset_slice_buf.data_ptr()) != int(
        hyb.offset_slice_buf.untyped_storage().data_ptr()
    )
    hyb.train()
    _ = hyb(torch.randint(0, 19, (2, 5)), torch.randn((2, 3, 8, 8)))
    hyb.eval()
    assert hyb.bn.num_batches_tracked.shape == ()
    assert hyb.bn.num_batches_tracked.dtype == torch.int64
    assert int(hyb.bn.num_batches_tracked.item()) == 1
    hyb_p0, hyb_b0 = _raw_param_and_buffer_state(hyb)
    hyb_digest_pre = compute_arm_materialized_digest_sha256(hyb)
    hyb_snap = snapshot_subject_storage_and_reference(hyb)
    def _snap_clones() -> list[torch.Tensor]:
        return [
            *(pg.orig_cpu_clone for pg in hyb_snap.param_groups),
            *(bg.orig_cpu_clone for bg in hyb_snap.buffer_groups),
        ]

    snap_clone_bases = {
        (t.device, int(t.untyped_storage().data_ptr()))
        for t in _snap_clones()
        if t.untyped_storage().nbytes() > 0
    }
    snap_clone_bytes0 = [
        t.reshape(-1).view(torch.uint8).numpy().tobytes()
        for t in _snap_clones()
    ]

    for normal_scheme in ("FP32", "INT2_group64"):
        with apply_quantized_scheme_in_place_and_restore(
            hyb, normal_scheme, snapshot=hyb_snap, forward_dtype="BF16"
        ):
            assert hyb.tied_head.weight is hyb.tok_emb.weight
            assert (
                hyb.tied_head.weight.device,
                int(hyb.tied_head.weight.untyped_storage().data_ptr()),
            ) == (
                hyb.tok_emb.weight.device,
                int(hyb.tok_emb.weight.untyped_storage().data_ptr()),
            )
            for _n, act_t in [
                *hyb.named_parameters(remove_duplicate=False),
                *hyb.named_buffers(remove_duplicate=False),
            ]:
                if act_t.untyped_storage().nbytes() > 0:
                    assert (
                        act_t.device,
                        int(act_t.untyped_storage().data_ptr()),
                    ) not in snap_clone_bases
            hyb.tok_emb.weight.data.add_(3.0)
            hyb.offset_slice_buf.add_(9.0)
            hyb.bn.num_batches_tracked.add_(5)
            assert int(hyb.bn.num_batches_tracked.item()) == 6
            assert [
                t.reshape(-1).view(torch.uint8).numpy().tobytes()
                for t in _snap_clones()
            ] == snap_clone_bytes0
        assert _raw_param_and_buffer_state(hyb) == (hyb_p0, hyb_b0)
        assert int(hyb.bn.num_batches_tracked.item()) == 1
        assert hyb.tied_head.weight is hyb.tok_emb.weight
        for _n, rest_t in [
            *hyb.named_parameters(remove_duplicate=False),
            *hyb.named_buffers(remove_duplicate=False),
        ]:
            if rest_t.untyped_storage().nbytes() > 0:
                assert (
                    rest_t.device,
                    int(rest_t.untyped_storage().data_ptr()),
                ) not in snap_clone_bases

    with (
        pytest.raises(RuntimeError, match="hybrid_mid_fault"),
        apply_quantized_scheme_in_place_and_restore(
            hyb, "INT2_group64", snapshot=hyb_snap, forward_dtype="BF16"
        ),
    ):
        hyb.tok_emb.weight.data.add_(3.0)
        hyb.offset_slice_buf.add_(9.0)
        hyb.bn.num_batches_tracked.add_(5)
        assert int(hyb.bn.num_batches_tracked.item()) == 6
        assert [
            t.reshape(-1).view(torch.uint8).numpy().tobytes()
            for t in _snap_clones()
        ] == snap_clone_bytes0
        raise RuntimeError("hybrid_mid_fault")
    assert _raw_param_and_buffer_state(hyb) == (hyb_p0, hyb_b0)
    assert hyb.bn.num_batches_tracked.shape == ()
    assert hyb.bn.num_batches_tracked.dtype == torch.int64
    assert int(hyb.bn.num_batches_tracked.item()) == 1
    assert compute_arm_materialized_digest_sha256(hyb) == hyb_digest_pre
    assert hyb.tied_head.weight is hyb.tok_emb.weight

    scalar_i64 = torch.tensor(7, dtype=torch.int64)
    vec1_i64 = torch.tensor([7], dtype=torch.int64)
    raw_u8_same_bytes = scalar_i64.reshape(-1).view(torch.uint8).clone()
    assert (
        scalar_i64.reshape(-1).view(torch.uint8).numpy().tobytes()
        == vec1_i64.reshape(-1).view(torch.uint8).numpy().tobytes()
    )
    assert compute_arm_materialized_digest_sha256(
        scalar_i64
    ) != compute_arm_materialized_digest_sha256(vec1_i64)
    assert compute_arm_materialized_digest_sha256(
        {"k": scalar_i64}
    ) != compute_arm_materialized_digest_sha256({"k": vec1_i64})
    assert compute_arm_materialized_digest_sha256(
        {"k": vec1_i64}
    ) != compute_arm_materialized_digest_sha256({"k": raw_u8_same_bytes})
    assert compute_arm_materialized_digest_sha256(
        {"k_a": scalar_i64}
    ) != compute_arm_materialized_digest_sha256({"k_b": scalar_i64})


