# ruff: noqa: RUF100, E501, PLC0415, PLR0911, PLR0912, PLR0913, PLR0915, PLR0917, PLR2004
"""Unit tests & `<1s` falsifier checks for Flagship 1 (`MUAT-Atlas` & `Hyper-TANGENT`)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from model_zoo.muat_lib.flagship1_v1_8_remediation import (
    DEPENDENCY_SKIPPED_DISPOSITION,
    SafeBinLoadConfig,
    Shard0NodePhaseTracker,
    build_v1_8_forensics_and_199_node_timing_model,
    canonicalize_legacy_hf_state_dict,
    load_pinned_hf_checkpoint_safe_weights_only,
    load_pinned_stage1_tokenizer_for_subject,
    verify_safe_weights_only_ast,
)
from model_zoo.muat_lib.full_ckpt_quant_transfer import (
    quantize_full_module_with_audit,
)
from model_zoo.muat_lib.hyper_tangent_flagship1 import (
    AA_MIRROR_SUBBENCHMARKS_BY_PILLAR,
    ATLAS_CANONICAL_FILENAME,
    ATLAS_SCHEMA_VERSION,
    BEHAVIORAL_Z_DIM,
    CIFAR_C_15_CORRUPTIONS,
    INT8_EXECUTION_MODE,
    PINNED_STAGE1B_DATASET_REVISIONS,
    REGIME_A_WITHIN_BACKBONE_LABEL,
    REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
    STAGE1_HARD_UNIQUE_PARAM_CEILING,
    STAGE1B_LLM_EVAL_SAMPLE_SPEC,
    STREAMING_SHA256_CHUNK_BYTES,
    SUPPORTED_IFEVAL_INSTRUCTION_IDS,
    AAEfficiencyMetrology,
    BalancedSVDMSEHyperDecoder,
    ConvertedTrunkScratchScope,
    EvalSplitAccessGuard,
    HyperTangentUnifiedDecoder,
    PinnedHeadSequenceClassifierWrapper,
    PinnedHeadVisionClassifierWrapper,
    RawFactorMSEHyperDecoder,
    SingleModalityHyperDecoderBank,
    TextContaminationFirewall,
    TinyBERT,
    TinyQwen3,
    UniversalLayerDescriptor,
    UnmergedQuantizedAdapterConv2d,
    UnmergedQuantizedAdapterLinear,
    VisionContaminationFirewall,
    _forward_logits_to_probs,
    _sha256_file_chunked,
    _validate_unique_trunk_descriptors,
    analyze_continuous_spectrum_and_qr_probe_leverage,
    analyze_post_training_capability_geometry,
    apply_and_audit_peft_lora_on_subject,
    apply_deterministic_cifar_c_corruption,
    assert_eval_split_access_allowed,
    audit_stage1b_memory_and_time_estimates,
    audit_stage1b_memory_and_time_estimates_v1_7,
    audit_stage1b_memory_and_time_estimates_v1_8,
    audit_zero_label_forensics_and_quant_collapse,
    build_disjoint_keyed_text_probe_suite,
    build_disjoint_keyed_vision_probe_suite,
    build_five_heterogeneous_toy_subjects,
    build_frozen_stage1_lineage_component_map,
    build_subject_base_tangent_frames,
    build_subject_zero_shot_behavioral_jacobian_frames,
    build_synthetic_orthonormal_tangent_frame,
    build_trained_backbone_skill_tangent_frames,
    build_vision_arm_item_records,
    build_vision_eval_item_identities,
    canonical_balanced_lora_factors_on_device,
    canonicalize_aa_mirror_subbenchmark_name,
    canonicalize_hf_trunk_module_path,
    classify_module_matrix_role,
    collect_shard_runtime_telemetry,
    compute_aa_mirror_intelligence_index,
    compute_arm_materialized_digest_sha256,
    compute_continuous_spectral_effective_rank_metrics,
    compute_deterministic_eval_bank_content_sha256,
    compute_hierarchical_aa_mirror_bootstrap,
    compute_masked_behavioral_forward_kl,
    compute_masked_causal_jacobian_loss,
    compute_streamed_merging_baseline_factors,
    converted_trunk_scratch_safetensors_scope,
    count_subject_unique_storage_params,
    deploy_subject_precision_variants,
    derive_canonical_wave3_arm_roster_spec,
    discover_adapted_subject_modules,
    encode_full_subject_behavioral_signature,
    encode_hf_subject_keyed_behavioral_packet,
    enumerate_scheduled_stage1_atlas_node_ids,
    evaluate_cross_arch_merge_applicability,
    evaluate_held_out_family_linear_geometry,
    evaluate_ifeval_constraints,
    evaluate_vision_three_domains,
    execute_python_code_sandboxed,
    export_muat_behavioral_atlas_json,
    export_standalone_merged_full_weight_model,
    export_standalone_merged_hf_pretrained,
    extract_base_origin_tangent_frame,
    extract_boxed_or_final_answer,
    extract_dsprobe_neuron_moment_features,
    extract_full_weight_specialist_balanced_targets,
    extract_peft_lora_balanced_targets,
    extract_probex_dsprobe_weight_summary,
    extract_probex_spectral_features,
    extract_single_multiple_choice_answer,
    extract_trained_backbone_skill_tangent_frame,
    finalize_svd_telemetry,
    fingerprint_distillation_ancestry,
    fit_firewalled_vision_readout_head,
    forward_subject_with_decoded_factors,
    grade_bbh_response,
    grade_coding_candidate_sandboxed,
    grade_multiple_choice_response,
    grade_science_math_response,
    init_svd_telemetry_accumulator,
    is_ifeval_item_fully_supported,
    iter_subject_precision_variants_streaming,
    load_deterministic_masked_encoder_subject,
    load_hash_verified_split_cache,
    load_subject_int8_quantized,
    make_converted_scratch_safetensors_matrix_loader,
    materialize_merged_full_weight_subject,
    merge_dare_ties,
    merge_naive_lora_factors,
    merge_task_arithmetic,
    merge_ties,
    partition_and_analyze_capability_shift_geometries,
    predict_with_frozen_vision_readout_head,
    reconcile_scheduled_vs_sensed_atlas_nodes,
    reload_standalone_merged_full_weight_model,
    render_and_verify_flagship1_stage1_report,
    resolve_matching_state_dict_weight_key,
    resolve_matching_subject_submodule,
    run_flagship1_unified_subsecond_falsifiers,
    run_isolated_cpu_code_judge_batch,
    run_stage1b_miniature_cpu_dry_run_pipeline,
    save_hash_verified_split_cache,
    search_cross_architecture_functional_neighbors,
    select_generalist_z_on_d_kl_val,
    train_unified_hyper_tangent_and_ablations,
    try_load_verified_eval_arm_receipt,
    try_load_verified_eval_candidates_receipt,
    validate_all_stage1b_referenced_repos_against_manifest,
    validate_coding_benchmark_item_harness,
    validate_eval_arm_bundles_bijection_and_order,
    validate_peft_lora_adapter_eligibility,
    validate_pinned_dataset_revisions,
    validate_wave3_cross_shard_pairing_and_roster,
    verify_isolated_code_judge_environment,
    verify_length_sorted_microbatch_parity_witness,
    verify_pre_eval_freeze_manifest,
    verify_quarantine_digest_index_is_one_way_only,
    verify_stage1_manifest_ceiling_and_peft_hygiene,
    verify_zero_cross_fold_lineage_edges,
    write_converted_trunk_scratch_safetensors,
    write_idempotent_eval_arm_receipt,
    write_idempotent_eval_candidates_receipt,
    write_pre_eval_freeze_manifest,
)


def test_unified_subsecond_falsifiers_under_1s() -> None:
    receipt = run_flagship1_unified_subsecond_falsifiers()
    assert receipt["all_falsifiers_passed"] is True
    assert receipt["elapsed_sec"] < 1.0
    assert receipt["f1_m2_lora_gauge_invariance"]["m2_gauge_drift"] <= 1e-11
    assert receipt["f3_five_topology_single_pass_decode"]["max_zero_origin_norm"] == 0.0
    assert receipt["f4_cross_modal_interference_control"]["routed_cross_modal_leakage_norm"] == 0.0
    assert receipt["f7_stage2_native_8b_shape_decode"]["max_8b_balanced_gauge_err"] <= 1e-11
    assert receipt["f8_muat_atlas_interpretability_and_int2_collapse"]["int2_collapse_flagged"] is True
    assert receipt["f9_standalone_merged_safetensors_export"]["peft_dependency_required"] is False
    f10 = receipt["f10_continuous_spectrum_qr_leverage_and_two_regime_frames"]
    assert f10["p16_qr_logdet_gain_over_random"] > 1.0
    assert f10["regime_a_shift_energy_captured"] > 0.999
    assert f10["regime_b_jacobian_orthonormality_err"] <= 1e-12


def test_full_weight_specialist_extraction_and_tied_param_count() -> None:
    base_llm = TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2, tie_word_embeddings=True)
    untied_llm = TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2, tie_word_embeddings=False)
    n_tied = count_subject_unique_storage_params(base_llm)
    n_untied = count_subject_unique_storage_params(untied_llm)
    assert n_untied - n_tied == 64 * 24

    spec_llm = TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2, tie_word_embeddings=True).to(torch.float64)
    base_llm64 = base_llm.to(torch.float64)
    descs = discover_adapted_subject_modules(
        base_llm64, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    targets = extract_full_weight_specialist_balanced_targets(
        spec_llm, base_llm64, descs, rank=4
    )
    assert len(targets) == len(descs)
    for t in targets.values():
        b_bal = t["b_bal"].to(torch.float64)
        a_bal = t["a_bal"].to(torch.float64)
        assert float(torch.linalg.norm(b_bal.T @ b_bal - a_bal @ a_bal.T).item()) <= 1e-11


def test_ablation_matrix_and_merging_baselines() -> None:
    subjects = build_five_heterogeneous_toy_subjects(seed=42)
    mvit, mod_str, fam_str = subjects["tiny_mobilevit"]
    descs = discover_adapted_subject_modules(mvit, modality=mod_str, arch_family=fam_str)
    frames = build_subject_base_tangent_frames(mvit, descs, basis_k=8)

    z_zero = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float32)
    z_vis = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.0], dtype=torch.float32
    )

    ab1 = RawFactorMSEHyperDecoder(basis_k=8, lora_rank=3, hidden_dim=32)
    ab2 = BalancedSVDMSEHyperDecoder(basis_k=8, lora_rank=3, hidden_dim=32)
    ab3 = SingleModalityHyperDecoderBank(basis_k=8, lora_rank=3, hidden_dim=32)

    b0, a0 = ab1.decode_layer(z_zero, descs[0], frames[descs[0].module_name])
    assert float(torch.linalg.norm(b0).item()) == 0.0
    assert float(torch.linalg.norm(a0).item()) == 0.0

    dec_ab2 = ab2.decode_subject(z_vis, descs, frames)
    dec_ab3 = ab3.decode_subject(z_vis, descs, frames)
    assert set(dec_ab2.keys()) == set(dec_ab3.keys())

    # Precision deployment variants (BF16, INT8 Unmerged QLoRA, INT8 Fixed-Scale Merged)
    x_img = torch.rand((2, 3, 16, 16))
    variants = deploy_subject_precision_variants(mvit, dec_ab2, descs)
    for v_mod in variants.values():
        out = v_mod(x_img)
        assert out.shape == (2, 6) and torch.isfinite(out).all()

    q_int8, q_aud = load_subject_int8_quantized(mvit)
    assert q_aud["byte_compression_ratio"] > 2.0
    assert torch.isfinite(q_int8(x_img)).all()

    # Model-merging baselines + structural cross-arch N/A check
    t1 = torch.randn((16, 16), dtype=torch.float64)
    t2 = torch.randn((16, 16), dtype=torch.float64)
    assert merge_task_arithmetic([t1, t2]).shape == (16, 16)
    assert merge_ties([t1, t2], density=0.5).shape == (16, 16)
    assert merge_dare_ties([t1, t2], drop_rate=0.3, density=0.5).shape == (16, 16)
    p1 = extract_peft_lora_balanced_targets(t1[:, :3], t1[:3, :])
    p2 = extract_peft_lora_balanced_targets(t2[:, :3], t2[:3, :])
    assert merge_naive_lora_factors([(p1["b_bal"], p1["a_bal"]), (p2["b_bal"], p2["a_bal"])]).shape == (16, 16)
    assert (
        evaluate_cross_arch_merge_applicability(["qwen2_causal"], "qwen3_qknorm_causal", 0)
        == "STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS"
    )


def test_muat_atlas_encoder_forensics_and_export(tmp_path: Path) -> None:
    base_bert = TinyBERT(vocab_size=48, d_model=20, num_classes=4)
    tuned_bert = TinyBERT(vocab_size=48, d_model=20, num_classes=4)
    probes = {
        "coding": torch.randint(0, 48, (6, 8)),
        "general_knowledge": torch.randint(0, 48, (6, 8)),
        "knowledge_work_if": torch.randint(0, 48, (6, 8)),
        "science_math": torch.randint(0, 48, (6, 8)),
    }
    sig_origin = encode_full_subject_behavioral_signature(
        base_bert,
        modality="masked_text_encoder",
        probe_packets_by_axis=probes,
        base_origin_model=base_bert,
    )
    assert float(torch.linalg.norm(sig_origin["z_centered"]).item()) == 0.0

    sig_child = encode_full_subject_behavioral_signature(
        tuned_bert,
        modality="masked_text_encoder",
        probe_packets_by_axis=probes,
        base_origin_model=base_bert,
    )
    assert float(torch.linalg.norm(sig_child["z_centered"]).item()) > 0.0

    # Ancestry fingerprinting & cross-architecture search
    anc = fingerprint_distillation_ancestry(
        torch.tensor([0.2, 0.9, 0.1, 0.1]),
        {
            "qwen2.5_base": torch.tensor([0.05, 0.05, 0.05, 0.05]),
            "qwen2.5_math": torch.tensor([0.18, 0.92, 0.12, 0.09]),
            "qwen2.5_coder": torch.tensor([0.92, 0.15, 0.10, 0.10]),
        },
    )
    assert anc["nearest_behavioral_ancestor"] == "qwen2.5_math"

    src_anc = torch.eye(4, dtype=torch.float64)
    tgt_anc = src_anc @ torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    x_search = search_cross_architecture_functional_neighbors(
        src_anc,
        tgt_anc,
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        {
            "llama_target_match": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
            "llama_distractor": torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64),
        },
    )
    assert x_search["nearest_cross_arch_model"] == "llama_target_match"

    out_file = tmp_path / ATLAS_CANONICAL_FILENAME
    doc = export_muat_behavioral_atlas_json(
        [
            {
                "family": "qwen3",
                "modality": "causal_llm",
                "node_id": "qwen3_0p6b",
                "repo_id": "Qwen/Qwen3-0.6B",
                "sha": "a" * 40,
                "specialty": "instruct",
                "unique_params": 596_049_920,
                "z": sig_child["z_universal"],
            },
            {
                "family": "smollm2",
                "modality": "causal_llm",
                "node_id": "smollm2_360m",
                "repo_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
                "sha": "b" * 40,
                "specialty": "instruct",
                "unique_params": 361_821_120,
                "z": sig_child["z_universal"] * 0.9,
            },
        ],
        lineage_edges=[{"child_node_id": "qwen3_0p6b", "parent_node_id": "qwen3_0p6b_base"}],
        output_path=out_file,
    )
    assert out_file.exists()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == ATLAS_SCHEMA_VERSION
    assert doc["nodes"][0]["cross_family_nearest_neighbors"][0]["family"] == "smollm2"

    # Capability geometry & held-out family validation direct smoke check
    cap = analyze_post_training_capability_geometry(
        torch.zeros(4),
        {"coder": torch.tensor([1.0, 0.0, 0.0, 0.0]), "math": torch.tensor([0.0, 1.0, 0.0, 0.0])},
    )
    assert abs(cap["pairwise_principal_angles_deg"]["coder"]["math"] - 90.0) < 1e-3

    rec_a = [
        {
            "dsprobe_features": [0.1, 0.2],
            "family": "f1" if i < 2 else "f2",
            "pillar_scores": {
                "coding": 0.2 * i,
                "general_knowledge": 0.2 * i,
                "knowledge_work_if": 0.2 * i,
                "science_math": 0.2 * i,
            },
            "probex_features": [0.1, -0.1],
            "unique_params": 100_000_000 * (i + 1),
            "z": [0.2 * i] * BEHAVIORAL_Z_DIM,
        }
        for i in range(1, 5)
    ]
    h_out = evaluate_held_out_family_linear_geometry(rec_a)
    assert "muat_atlas_z" in h_out["held_out_family_metrics_by_method"]


def test_aa_mirror_and_vision_evaluators_plus_firewalls(tmp_path: Path) -> None:
    # Coding sandbox stdin/stdout mode
    res_io = execute_python_code_sandboxed(
        "import sys\nn = int(sys.stdin.read().strip())\nprint(n * n)",
        stdin_text="7\n",
        expected_stdout="49\n",
        timeout_sec=2.0,
    )
    assert res_io["passed"] is True

    # Math/Science grader
    assert grade_science_math_response("Step 1... \\boxed{\\frac{3}{4}}", "0.75") is True
    assert grade_science_math_response("Total is 1,250.\n#### 1,250", "1250") is True
    assert grade_science_math_response("Wrong \\boxed{5}", "6") is False

    # MMLU-Pro 10-choice & ARC 4-choice grader
    assert grade_multiple_choice_response("Analysis shows option (H) is exact.", "H", num_choices=10)
    assert not grade_multiple_choice_response("Option (B).", "D", num_choices=4)

    # IFEval & BBH checkers
    if_res = evaluate_ifeval_constraints(
        '{"status": "ready"}',
        ["detectable_format:json_format", "punctuation:no_comma"],
        [{}, {}],
    )
    assert if_res["prompt_level_strict_passed"] is True
    assert grade_bbh_response("Therefore the argument is valid", "valid") is True

    # Composite AA-Mirror index + companion efficiency metrology
    aa = compute_aa_mirror_intelligence_index(
        coding_score=0.50,
        science_math_score=0.60,
        general_knowledge_score=0.40,
        knowledge_work_if_score=0.70,
        efficiency=AAEfficiencyMetrology(
            mean_output_tokens_per_problem=312.5,
            tokens_per_sec=148.2,
            latency_ms=2108.6,
            live_peak_vram_bytes=3_420_000_000,
        ),
    )
    assert abs(aa["aa_mirror_composite_index"] - 0.55) < 1e-9
    assert aa["efficiency_metrology"]["tokens_per_sec"] == 148.2

    # 3-domain Vision evaluator + all 15 CIFAR-100-C corruptions
    mvit, _, _ = build_five_heterogeneous_toy_subjects(seed=7)["tiny_mobilevit"]
    x_v = torch.rand((4, 3, 16, 16))
    y_v = torch.randint(0, 6, (4,))
    for c_name in CIFAR_C_15_CORRUPTIONS:
        xc = apply_deterministic_cifar_c_corruption(x_v, c_name, severity=3)
        assert xc.shape == x_v.shape and float(xc.min().item()) >= 0.0 and float(xc.max().item()) <= 1.0
    vis_scores = evaluate_vision_three_domains(
        mvit,
        fine_grained_batch=(x_v, y_v),
        aerial_batch=(x_v, y_v),
        robust_clean_batch=(x_v, y_v),
    )
    assert len(vis_scores["corruption_accuracies_15c"]) == 15

    # Standalone safetensors export + reload + 8B descriptor check
    desc_8b = UniversalLayerDescriptor(
        module_name="layers.35.mlp.down_proj",
        modality_id=2,
        arch_family_id=6,
        depth_frac=1.0,
        matrix_role_id=6,
        d_out=4096,
        d_in=14336,
        total_unique_params=8_190_000_000,
    )
    frame_8b = build_synthetic_orthonormal_tangent_frame("layers.35.mlp.down_proj", 4096, 14336, basis_k=8)
    dec = HyperTangentUnifiedDecoder(basis_k=8, lora_rank=4, hidden_dim=32).to(torch.float64)
    b8, a8, _ = dec.decode_layer(
        torch.tensor([0.5, 0.5, 0.2, 0.3, 0, 0, 0, 0.1, 0, 0], dtype=torch.float64),
        desc_8b,
        frame_8b,
    )
    assert b8.shape == (4096, 4) and a8.shape == (4, 14336)

    q_mod = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1)
    q_descs = discover_adapted_subject_modules(
        q_mod, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    q_frames = build_subject_base_tangent_frames(q_mod, q_descs, basis_k=6)
    dec32 = HyperTangentUnifiedDecoder(basis_k=6, lora_rank=2, hidden_dim=24)
    q_fac = dec32.decode_subject(
        torch.tensor([0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0.1, 0, 0], dtype=torch.float32),
        q_descs,
        q_frames,
    )
    export_standalone_merged_full_weight_model(q_mod, q_fac, q_descs, tmp_path / "merged_qwen")
    reloaded = reload_standalone_merged_full_weight_model(
        TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1),
        tmp_path / "merged_qwen",
        target_dtype=torch.float32,
    )
    ids = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        ref_out = forward_subject_with_decoded_factors(q_mod, q_fac, q_descs, ids)
        rel_out = reloaded(ids)
    rel_diff = float((ref_out - rel_out).abs().max().item()) / max(
        float(ref_out.abs().max().item()), 1.0
    )
    assert rel_diff < 2e-2

    # Firewalls smoke check
    tfw = TextContaminationFirewall(["def unique_benchmark_solver(x): return x + 1"])
    assert tfw.check_candidate("def unique_benchmark_solver(a): pass")["contaminated"] is True
    vfw = VisionContaminationFirewall([np.zeros((16, 16, 3), dtype=np.uint8)])
    assert vfw.check_candidate(np.zeros((16, 16, 3), dtype=np.uint8))["contaminated"] is True
    q_audit = audit_zero_label_forensics_and_quant_collapse(q_mod, ids, schemes=("BF16", "INT2_group64"))
    assert len(q_audit["trajectory"]) == 2


def test_meta_vs_cpu_unique_storage_params_tied_and_untied() -> None:
    from transformers import AutoModelForCausalLM, Qwen2Config

    # 1. Multi-layer TinyQwen3 (4 layers) on CPU vs meta device (tied & untied)
    cpu_tied = TinyQwen3(
        vocab_size=96, d_model=32, d_ff=64, n_layers=4, tie_word_embeddings=True
    )
    cpu_untied = TinyQwen3(
        vocab_size=96, d_model=32, d_ff=64, n_layers=4, tie_word_embeddings=False
    )
    with torch.device("meta"):
        meta_tied = TinyQwen3(
            vocab_size=96, d_model=32, d_ff=64, n_layers=4, tie_word_embeddings=True
        )
        meta_untied = TinyQwen3(
            vocab_size=96, d_model=32, d_ff=64, n_layers=4, tie_word_embeddings=False
        )

    n_cpu_tied = count_subject_unique_storage_params(cpu_tied)
    n_meta_tied = count_subject_unique_storage_params(meta_tied)
    n_cpu_untied = count_subject_unique_storage_params(cpu_untied)
    n_meta_untied = count_subject_unique_storage_params(meta_untied)

    assert n_cpu_tied == n_meta_tied
    assert n_cpu_untied == n_meta_untied
    assert n_meta_untied - n_meta_tied == 96 * 32

    # 2. Multi-layer HuggingFace CausalLM (4 layers) on CPU vs meta device (tied & untied)
    for tie_flag in (True, False):
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=tie_flag,
        )
        hf_cpu = AutoModelForCausalLM.from_config(cfg)
        hf_cpu.tie_weights()
        with torch.device("meta"):
            hf_meta = AutoModelForCausalLM.from_config(cfg)
            hf_meta.tie_weights()
        assert count_subject_unique_storage_params(
            hf_cpu
        ) == count_subject_unique_storage_params(hf_meta)


def test_sandbox_kills_detached_background_child_on_exit_zero(tmp_path: Path) -> None:
    pid_file = tmp_path / "detached_bg_sleep.pid"
    candidate_code = (
        "import subprocess\n"
        "import sys\n"
        "bg = subprocess.Popen(\n"
        "    ['sleep', '30'],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        "    close_fds=True,\n"
        ")\n"
        f"with open({str(pid_file)!r}, 'w', encoding='utf-8') as fh:\n"
        "    fh.write(str(bg.pid))\n"
        "sys.exit(0)\n"
    )
    res = execute_python_code_sandboxed(candidate_code, timeout_sec=3.0)
    assert res["passed"] is True
    assert res["returncode"] == 0
    assert res["timed_out"] is False
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert child_pid > 1
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_stage1_manifest_v1_1_ceiling_and_peft_lora_hygiene() -> None:
    # 1. Negative eligibility checks for all Neon D1 defect classes
    ok_ada, _ = validate_peft_lora_adapter_eligibility(
        adapter_repo_id="Yeji-Seong/distilbert-base-uncased-textclassification_adalora",
        adapter_config={
            "peft_type": "ADALORA",
            "r": 32,
            "target_modules": ["q_lin", "v_lin"],
        },
        safetensors_header={"a.lora_A.weight": {}, "a.lora_B.weight": {}},
        base_modality="masked_text_encoder",
    )
    assert ok_ada is False

    ok_empty, _ = validate_peft_lora_adapter_eligibility(
        adapter_repo_id="hendra01/Qwen2.5-7B-Instruct-medical_summary",
        adapter_config={
            "peft_type": "LORA",
            "r": 8,
            "target_modules": ["q_proj", "v_proj"],
        },
        safetensors_header={},
        base_modality="causal_llm",
    )
    assert ok_empty is False

    ok_vlm, _ = validate_peft_lora_adapter_eligibility(
        adapter_repo_id="HuggingFaceTB/SmolVLM-Instruct-DPO",
        adapter_config={
            "peft_type": "LORA",
            "r": 16,
            "target_modules": ["fc1", "fc2", "out_proj", "proj", "q_proj", "v_proj"],
        },
        safetensors_header={
            "base_model.model.model.vision_model.encoder.layers.0.mlp.fc1.lora_A.weight": {},
            "base_model.model.model.vision_model.encoder.layers.0.mlp.fc1.lora_B.weight": {},
        },
        base_modality="causal_llm",
    )
    assert ok_vlm is False

    ok_valid, _ = validate_peft_lora_adapter_eligibility(
        adapter_repo_id="Miladsaeedi70/smollm2-135m-scientific-sft-lora",
        adapter_config={
            "peft_type": "LORA",
            "r": 16,
            "target_modules": ["q_proj", "v_proj", "down_proj"],
        },
        safetensors_header={
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {},
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": {},
        },
        base_modality="causal_llm",
        base_weight_module_names={
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.mlp.down_proj",
        },
    )
    assert ok_valid is True

    # 2. Live frozen v1.1 manifest verification: 100% Stage-1 nodes <= 2.0B, LORA-only, >0 tensors
    repo_root = Path(__file__).resolve().parents[3]
    manifest_v1_1_path = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_manifest_v1_1.json"
    )
    assert manifest_v1_1_path.exists(), f"Missing {manifest_v1_1_path}"
    manifest_doc = json.loads(manifest_v1_1_path.read_text(encoding="utf-8"))
    audit = verify_stage1_manifest_ceiling_and_peft_hygiene(
        manifest_doc, STAGE1_HARD_UNIQUE_PARAM_CEILING
    )
    assert audit["stage1_over_2b_count"] == 0
    assert audit["stage1_max_unique_params"] <= STAGE1_HARD_UNIQUE_PARAM_CEILING

    s1_by_repo = {m["repo_id"]: m for m in manifest_doc["stage1_active_models"]}
    for m in manifest_doc["stage1_active_models"]:
        assert int(m["exact_unique_storage_params"]) <= STAGE1_HARD_UNIQUE_PARAM_CEILING
        assert m["stage2_evidence_gated_only"] is False
    for p_node in manifest_doc["stage1_precision_trajectory_nodes"]:
        assert (
            int(p_node["exact_unique_storage_params"])
            <= STAGE1_HARD_UNIQUE_PARAM_CEILING
        )
        assert p_node["base_repo_id"] in s1_by_repo
    for lora in manifest_doc["stage1_verified_peft_lora_nodes"]:
        base_m = s1_by_repo[lora["base_repo_id"]]
        assert (
            int(base_m["exact_unique_storage_params"])
            <= STAGE1_HARD_UNIQUE_PARAM_CEILING
        )
        assert (
            int(lora["exact_unique_storage_params"])
            <= STAGE1_HARD_UNIQUE_PARAM_CEILING
        )
        assert lora["peft_type"] == "LORA"
        assert int(lora["adapter_tensor_count"]) > 0
        assert lora["stage2_evidence_gated_only"] is False

    # Confirm tamper rejection on >2.0B Stage-1 LoRA base
    bad_doc = copy.deepcopy(manifest_doc)
    bad_doc["stage1_verified_peft_lora_nodes"][0]["exact_unique_storage_params"] = (
        STAGE1_HARD_UNIQUE_PARAM_CEILING + 1
    )
    with pytest.raises(ValueError, match="parameter accounting breach"):
        verify_stage1_manifest_ceiling_and_peft_hygiene(
            bad_doc, STAGE1_HARD_UNIQUE_PARAM_CEILING
        )


def test_keyed_256_probe_sensing_and_probex_dsprobe_lofo_no_leakage() -> None:
    txt_suite = build_disjoint_keyed_text_probe_suite()
    vis_suite = build_disjoint_keyed_vision_probe_suite(image_size=16)
    assert len(txt_suite) == 256
    assert len(vis_suite) == 256

    ax0, pr0, ref0, foil0 = txt_suite[0]
    assert ax0 == "coding" and pr0 and ref0 != foil0
    counts_txt = {}
    for p in txt_suite:
        counts_txt[p.axis] = counts_txt.get(p.axis, 0) + 1
    assert counts_txt == {
        "coding": 64,
        "general_knowledge": 64,
        "knowledge_work_if": 64,
        "science_math": 64,
    }
    counts_vis = {}
    for vp in vis_suite:
        counts_vis[vp.axis] = counts_vis.get(vp.axis, 0) + 1
    assert counts_vis == {
        "vis_aerial_texture": 85,
        "vis_fine_grained": 86,
        "vis_robustness_15c": 85,
    }

    # Tokenizer- & vocabulary-size-invariant sensing across heterogeneous vocab sizes (48 vs 192)
    llm_v48 = TinyQwen3(vocab_size=48, d_model=20, d_ff=40, n_layers=1)
    llm_v192 = TinyQwen3(vocab_size=192, d_model=24, d_ff=48, n_layers=1)
    bert_m = TinyBERT(vocab_size=56, d_model=20, num_classes=3)
    mvit_m, _, _ = build_five_heterogeneous_toy_subjects(seed=11)["tiny_mobilevit"]

    p_llm48 = encode_hf_subject_keyed_behavioral_packet(
        llm_v48, modality="causal_llm", text_probes=txt_suite, batch_size=64
    )
    p_llm48_self = encode_hf_subject_keyed_behavioral_packet(
        llm_v48,
        modality="causal_llm",
        text_probes=txt_suite,
        base_response_256=p_llm48["probe_response_256"],
        batch_size=64,
    )
    p_llm192 = encode_hf_subject_keyed_behavioral_packet(
        llm_v192, modality="causal_llm", text_probes=txt_suite, batch_size=64
    )
    p_bert = encode_hf_subject_keyed_behavioral_packet(
        bert_m, modality="masked_text_encoder", text_probes=txt_suite[:32], batch_size=16
    )
    p_vis = encode_hf_subject_keyed_behavioral_packet(
        mvit_m, modality="vision", vision_probes=vis_suite[:32], batch_size=16
    )

    assert p_llm48["probe_response_256"].shape == (256,)
    assert p_llm192["probe_response_256"].shape == (256,)
    assert float(torch.linalg.norm(p_llm48_self["z_centered"]).item()) == 0.0
    assert p_bert["z_universal"].shape == (BEHAVIORAL_Z_DIM,)
    assert p_vis["z_universal"].shape == (BEHAVIORAL_Z_DIM,)

    px_summary = extract_probex_dsprobe_weight_summary(llm_v192)
    assert px_summary.shape == (16,) and torch.isfinite(px_summary).all()


def test_continuous_spectrum_qr_leverage_and_two_regime_frames() -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260412)
    u_m, _ = torch.linalg.qr(torch.randn((18, 4), generator=gen, dtype=torch.float64))
    s_m = torch.tensor([5.0, 2.5, 1.2, 0.7], dtype=torch.float64)
    v_hi, _ = torch.linalg.qr(torch.randn((20, 4), generator=gen, dtype=torch.float64))
    v_lo = 0.03 * torch.randn((236, 4), generator=gen, dtype=torch.float64)
    mat = (u_m * s_m.unsqueeze(0)) @ torch.cat([v_hi * 2.2, v_lo], dim=0).T

    spec = compute_continuous_spectral_effective_rank_metrics(mat)
    assert spec["d_z_95_integer"] - 1.0 < spec["b_eff_95_continuous"] <= float(spec["d_z_95_integer"])
    assert spec["b_eff_participation_ratio"] > 1.0
    assert spec["b_eff_shannon_singular_entropy"] > 1.0
    assert spec["b_eff_energy_entropy"] > 1.0

    qr_diag = analyze_continuous_spectrum_and_qr_probe_leverage(
        mat, subset_budgets=(16, 32, 64, 128), n_random_trials=5
    )
    assert set(qr_diag["budget_comparisons_qr_vs_random"].keys()) == {"16", "32", "64", "128"}
    assert qr_diag["budget_comparisons_qr_vs_random"]["16"]["d_optimality_logdet_gain_over_random"] > 0.5

    cap = analyze_post_training_capability_geometry(
        torch.zeros(4, dtype=torch.float64),
        {
            "coder": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            "opposing": torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        },
    )
    assert abs(cap["pairwise_principal_angles_deg"]["coder"]["opposing"] - 0.0) < 1e-3
    assert abs(cap["pairwise_signed_directional_angles_deg"]["coder"]["opposing"] - 180.0) < 1e-3

    # Regime A & Regime B frame builders
    q3 = TinyQwen3(vocab_size=48, d_model=24, d_ff=48, n_layers=1)
    descs = discover_adapted_subject_modules(
        q3, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    w0 = q3.layers[0].gate_proj.weight.detach()
    dw = torch.randn((48, 3), generator=gen) @ torch.randn((3, 24), generator=gen)
    fr_a = extract_trained_backbone_skill_tangent_frame(
        "layers.0.gate_proj", w0, [dw], basis_k=12, r_each=3
    )
    assert fr_a.u0.shape == (48, 12) and fr_a.v0.shape == (24, 12)

    toks = torch.randint(1, 40, (3, 6), generator=gen)
    fr_b_map = build_subject_zero_shot_behavioral_jacobian_frames(
        q3,
        descs,
        [lambda m, _i=i: m(toks)[:, -1, _i * 6 : (_i + 1) * 6].sum() for i in range(3)],
        basis_k=10,
        r_per_axis=3,
    )
    assert set(fr_b_map.keys()) == {d.module_name for d in descs}


def test_stage1b_end_to_end_miniature_pipeline_and_report_verifier(tmp_path: Path) -> None:
    from transformers import AutoModelForCausalLM, Qwen2Config

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        verify_flagship1_driver_ast_and_phase1b_gate,
    )

    # Pre-warm lazy transformers Qwen2 + safetensors save/reload imports before timed block
    prewarm_dir = tmp_path / "_cold_lazy_import_prewarm"
    prewarm_mod = AutoModelForCausalLM.from_config(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    prewarm_mod.save_pretrained(prewarm_dir)
    _ = AutoModelForCausalLM.from_pretrained(str(prewarm_dir), trust_remote_code=False)
    del prewarm_mod

    t0 = time.perf_counter()
    out = run_stage1b_miniature_cpu_dry_run_pipeline(tmp_path / "stage1b_mini_dry_run")
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Stage-1B miniature dry-run exceeded 5.0s: {elapsed:.3f}s"

    atlas_doc = out["atlas_doc"]
    assert Path(out["atlas_path"]).exists()
    assert "continuous_spectrum_and_qr_diagnostics" in atlas_doc
    assert "capability_geometry" in atlas_doc
    assert atlas_doc["num_stage2_metadata_slots"] == 1
    assert atlas_doc["num_nodes"] == atlas_doc["num_stage1_measured_nodes"] + 1

    rep_text = Path(out["report_path"]).read_text(encoding="utf-8")
    assert Path(out["results_path"]).name == "flagship1_stage1_results_v1_7.json"
    assert Path(out["results_path"]).exists()
    assert out["results_doc"]["schema_version"] == "muat_flagship1_stage1_results_v1_7"
    assert (
        out["results_doc"]["handoff_dag_audit"][
            "pre_judge_cross_shard_pairing_verified"
        ]
        is True
    )
    assert len(out["results_doc"]["per_shard_runtime_telemetry_rows"]) == 9
    assert STAGE1B_LLM_EVAL_SAMPLE_SPEC in rep_text
    assert REGIME_A_WITHIN_BACKBONE_LABEL in rep_text
    assert REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL in rep_text
    assert "STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS" in rep_text
    assert "## 7. Per-Shard & Isolated-Judge Empirical Runtime Telemetry" in rep_text
    assert "file:///" not in rep_text
    assert out["report_audit"]["total_cells_verified"] > 100

    # Verify AST gate on modal_flagship1_hyper_decoder.py (v1.6 7-shard 3600s/2400s/600s schedule)
    ast_audit = verify_flagship1_driver_ast_and_phase1b_gate()
    assert ast_audit["phase1b_gate_cli_flag"] == "--confirm-astra-flagship1-stage1b-approved"
    assert ast_audit["authoritative_reservation_cli_flag"] == "--authoritative-reservation-entry-id"
    assert ast_audit["phase1b_gate_default"] is False
    assert ast_audit["flagship1_study_subcap_usd"] == 16.5
    assert ast_audit["phase1b_gpu_worker_count"] == 7
    assert ast_audit["wave12_fit_gpu_worker_count"] == 4
    assert ast_audit["wave12_fit_gpu_worker_timeout_sec"] == 3600
    assert ast_audit["wave12_fit_gpu_worker_function"] == "run_stage1b_fit_gpu_worker"
    assert ast_audit["wave3_eval_gpu_worker_count"] == 3
    assert ast_audit["wave3_eval_gpu_worker_timeout_sec"] == 2400
    assert ast_audit["wave3_eval_gpu_worker_function"] == "run_stage1b_eval_gpu_worker"
    assert ast_audit["gpu_worker_memory_mb"] == 32768
    assert ast_audit["isolated_cpu_judge_ast_verified"] is True
    assert ast_audit["isolated_cpu_judge_memory_mb"] == 4096
    assert ast_audit["isolated_cpu_judge_timeout_sec"] == 600
    assert ast_audit["gpu_worker_code_exec_calls_found"] == 0
    assert ast_audit["raw_safetensors_fallback_calls_found"] == 0
    assert ast_audit["pinned_runtime_env_ast_verified"] is True
    assert ast_audit["pinned_container_package_count"] == 20
    assert abs(ast_audit["wave12_fit_l4_reservation_usd"] - 4.9020672) < 1e-7
    assert abs(ast_audit["wave3_eval_l4_reservation_usd"] - 2.4905664) < 1e-7
    assert abs(ast_audit["phase1b_l4_worst_case_reservation_usd"] - 7.3926336) < 1e-7
    assert abs(ast_audit["isolated_cpu_judge_worst_case_reservation_usd"] - 0.16) < 1e-7
    assert (
        abs(ast_audit["phase1b_exact_published_resource_upper_bound_usd"] - 7.5526336)
        < 1e-7
    )
    assert abs(ast_audit["phase1b_total_worst_case_reservation_usd"] - 7.60) < 1e-7
    assert ast_audit["hf_hub_upload_calls_found"] == 0


def test_item1_repo_prevalidation_atlas_reconciliation_and_peft_effect_audit() -> None:
    import hashlib

    from transformers import AutoModelForCausalLM, Qwen2Config

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        STAGE1B_TRAINING_AND_REGIME_B_REPOS,
        TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
        TIER2_VISION_ANCHOR_REPOS,
        build_flagship1_phase1a_manifest_v1_3,
        collect_mandatory_stage1b_repo_ids_stdlib,
        validate_all_stage1b_referenced_repos_against_manifest_stdlib,
    )

    repo_root = Path(__file__).resolve().parents[3]
    census_p = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_census.json"
    )
    census_bytes = census_p.read_bytes()
    census_sha = hashlib.sha256(census_bytes).hexdigest()
    census_doc = json.loads(census_bytes.decode("utf-8"))
    manifest_v1_3 = build_flagship1_phase1a_manifest_v1_3(census_doc, census_sha)

    # 1. Pre-validate every referenced repo (1-arg & explicit-arg signatures + stdlib host validator)
    assert "nateraw/vit-base-beans" not in json.dumps(STAGE1B_TRAINING_AND_REGIME_B_REPOS)
    res_lib = validate_all_stage1b_referenced_repos_against_manifest(manifest_v1_3)
    res_std = validate_all_stage1b_referenced_repos_against_manifest_stdlib(manifest_v1_3)
    assert res_lib["all_referenced_repos_verified"] is True
    assert res_std["all_referenced_repos_verified"] is True

    # Injecting rejected `nateraw/vit-base-beans` MUST fail closed immediately
    poisoned_repos = copy.deepcopy(STAGE1B_TRAINING_AND_REGIME_B_REPOS)
    poisoned_repos["vision_regime_a"]["specialists"]["bad_beans"] = (
        "nateraw/vit-base-beans"
    )
    with pytest.raises(RuntimeError, match="nateraw/vit-base-beans"):
        validate_all_stage1b_referenced_repos_against_manifest(
            manifest_v1_3,
            vision_anchor_repos=TIER2_VISION_ANCHOR_REPOS,
            llm_anchor_repos=TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
            training_and_regime_b_repos=poisoned_repos,
        )

    # 2. Scheduled-vs-sensed 199-node Atlas reconciliation
    sched_ids = enumerate_scheduled_stage1_atlas_node_ids(manifest_v1_3)
    assert len(sched_ids) == 199
    mandatory_ids = sorted(collect_mandatory_stage1b_repo_ids_stdlib(manifest_v1_3))

    def _mk_rec(nid: str) -> dict[str, object]:
        rec: dict[str, object] = {"node_id": nid, "z": [0.1] * BEHAVIORAL_Z_DIM}
        if nid.startswith("lora:"):
            rec["lora_binding_audit"] = {
                "applied_pair_count": 4,
                "total_weight_delta_fro_norm": 0.25,
            }
        return rec

    full_sensed = [_mk_rec(nid) for nid in sched_ids]
    rec_ok = reconcile_scheduled_vs_sensed_atlas_nodes(
        manifest_v1_3, full_sensed, mandatory_node_ids=mandatory_ids
    )
    assert rec_ok["scheduled_total_count"] == 199
    assert rec_ok["measured_end_to_end_count"] == 199
    assert rec_ok["coverage_fraction"] == 1.0

    # Missing mandatory anchor/training node -> fail closed
    drop_mand = mandatory_ids[0]
    with pytest.raises(RuntimeError, match="Mandatory Stage-1B"):
        reconcile_scheduled_vs_sensed_atlas_nodes(
            manifest_v1_3,
            [r for r in full_sensed if r["node_id"] != drop_mand],
            [{"disposition": "EXPLICIT_UNLOADED_DISPOSITION", "error_reason": "timeout", "node_id": drop_mand}],
            mandatory_node_ids=mandatory_ids,
        )

    # Coverage < 95% (189 / 199 = 0.9497) -> fail closed
    non_mand = [nid for nid in sched_ids if nid not in set(mandatory_ids)]
    assert len(non_mand) >= 10
    dropped_10 = set(non_mand[:10])
    with pytest.raises(RuntimeError, match=r"below required 0\.9500"):
        reconcile_scheduled_vs_sensed_atlas_nodes(
            manifest_v1_3,
            [r for r in full_sensed if r["node_id"] not in dropped_10],
            [
                {
                    "disposition": "EXPLICIT_UNLOADED_DISPOSITION",
                    "error_reason": "unloaded",
                    "node_id": nid,
                }
                for nid in sorted(dropped_10)
            ],
            mandatory_node_ids=mandatory_ids,
        )

    # Unaccounted scheduled node -> fail closed
    with pytest.raises(RuntimeError, match="unaccounted"):
        reconcile_scheduled_vs_sensed_atlas_nodes(
            manifest_v1_3,
            [r for r in full_sensed if r["node_id"] != non_mand[0]],
            [],
            mandatory_node_ids=mandatory_ids,
        )

    # 3. Strict PEFT LoRA binding, 2D shape check, & non-zero effect audit
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    subj = AutoModelForCausalLM.from_config(cfg).eval()
    orig_q = subj.model.layers[0].self_attn.q_proj.weight.detach().clone()
    probe_ids = torch.tensor([[1, 5, 9, 12], [2, 6, 10, 14]], dtype=torch.long)

    def _behav_fn(m: torch.nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(m(probe_ids).logits[:, -1, :].to(torch.float64), dim=-1)

    gen = torch.Generator(device="cpu").manual_seed(202613)
    valid_lora = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": (
            torch.randn((4, 24), generator=gen) * 0.4
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight": (
            torch.randn((24, 4), generator=gen) * 0.4
        ),
    }
    audit_l, restore_fn = apply_and_audit_peft_lora_on_subject(
        subj,
        valid_lora,
        {"lora_alpha": 8, "r": 4},
        behavioral_eval_fn=_behav_fn,
    )
    assert audit_l["applied_pair_count"] == 1
    assert audit_l["total_weight_delta_fro_norm"] > 0.0
    assert audit_l["behavioral_max_prob_shift_vs_base"] > 0.0
    restore_fn()
    assert float((subj.model.layers[0].self_attn.q_proj.weight - orig_q).abs().max().item()) == 0.0

    # Mismatched / zero-pair LoRA -> rejected!
    bad_path_lora = {
        "base_model.model.nonexistent.block.lora_A.weight": torch.ones((4, 24)),
        "base_model.model.nonexistent.block.lora_B.weight": torch.ones((24, 4)),
    }
    with pytest.raises(RuntimeError, match="REJECTED_ZERO_APPLIED_PAIRS"):
        apply_and_audit_peft_lora_on_subject(subj, bad_path_lora, {"r": 4})

    # Zero-norm no-op LoRA -> rejected!
    zero_lora = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((4, 24)),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((24, 4)),
    }
    with pytest.raises(RuntimeError, match="REJECTED_ZERO_APPLIED_PAIRS"):
        apply_and_audit_peft_lora_on_subject(subj, zero_lora, {"r": 4})

    # Incompatible 2D shape LoRA -> rejected & base weights untouched!
    bad_shape_lora = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((4, 99)),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((24, 4)),
    }
    with pytest.raises(RuntimeError, match="REJECTED_SHAPE_MISMATCH_LORA"):
        apply_and_audit_peft_lora_on_subject(subj, bad_shape_lora, {"r": 4})
    assert float((subj.model.layers[0].self_attn.q_proj.weight - orig_q).abs().max().item()) == 0.0


def test_item2_four_role_isolation_eval_blocker_and_poisoned_cache(tmp_path: Path) -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import _stream_hf_dataset_rows

    # 1. Immutable 40-char dataset revision SHAs & zero split fallback
    rev_map = validate_pinned_dataset_revisions(PINNED_STAGE1B_DATASET_REVISIONS)
    assert len(rev_map) >= 18
    with pytest.raises(ValueError, match="40-char hex"):
        validate_pinned_dataset_revisions({"openai/gsm8k": "main"})
    with pytest.raises(RuntimeError, match="Forbidden test/eval split"):
        _stream_hf_dataset_rows(
            "openai/gsm8k", "main", "test", 4, None, dataset_role="fit_only"
        )

    # 2. One-way cryptographic quarantine digest index (ZERO raw prompts/labels!)
    held_out_secret_prompt = "def secret_held_out_eval_problem_xyz(arr): return sorted(set(arr))"
    fw_orig = TextContaminationFirewall([held_out_secret_prompt])
    v_fw_orig = VisionContaminationFirewall([np.full((16, 16, 3), 128, dtype=np.uint8)])
    digest_bundle = {
        "text": fw_orig.to_digest_index(),
        "vision": v_fw_orig.to_digest_index(),
    }
    serialized_digests = json.dumps(digest_bundle)
    assert "secret_held_out_eval_problem_xyz" not in serialized_digests
    verify_quarantine_digest_index_is_one_way_only(digest_bundle)

    with pytest.raises(ValueError, match="Forbidden raw evaluation text"):
        verify_quarantine_digest_index_is_one_way_only(
            {"leaked_prompt": held_out_secret_prompt}
        )

    fw_from_digest = TextContaminationFirewall.from_digest_index(digest_bundle["text"])
    assert fw_from_digest.check_candidate(held_out_secret_prompt)["contaminated"] is True
    assert fw_from_digest.check_candidate("def clean_train_helper(x): return x * 2")["contaminated"] is False

    # 3. Full fit + train + z* selection + Vision D_kl_train readout + pre_eval_freeze_manifest
    #    with active eval_opener blocker raising RuntimeError("EVAL_ACCESSED_BEFORE_FREEZE")!
    def _eval_blocker(ctx: str) -> None:
        raise RuntimeError(f"EVAL_ACCESSED_BEFORE_FREEZE:{ctx}")

    q_base = TinyQwen3(vocab_size=48, d_model=16, d_ff=32, n_layers=1)
    q_spec = copy.deepcopy(q_base)
    with torch.no_grad():
        q_spec.layers[0].q_proj.weight.add_(0.2 * torch.ones_like(q_spec.layers[0].q_proj.weight))
    descs = discover_adapted_subject_modules(
        q_base, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    tgts = extract_full_weight_specialist_balanced_targets(q_spec, q_base, descs, rank=2)
    frames = build_subject_base_tangent_frames(q_base, descs, basis_k=6)
    q_int8, _ = load_subject_int8_quantized(q_base)

    fit_pt = tmp_path / "fit_only" / "fit_splits.pt"
    fit_meta = tmp_path / "fit_only" / "fit_splits_meta.json"
    cal_toks = torch.randint(1, 40, (3, 6))
    cal_attn = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])

    with EvalSplitAccessGuard(forbid_eval_access=True, on_violation=_eval_blocker):
        # Attempting ANY eval access inside Wave 1 / Wave 2 MUST raise EVAL_ACCESSED_BEFORE_FREEZE
        with pytest.raises(RuntimeError, match="EVAL_ACCESSED_BEFORE_FREEZE"):
            assert_eval_split_access_allowed("attempted_wave1_eval_peek")
        with pytest.raises(RuntimeError, match="EVAL_ACCESSED_BEFORE_FREEZE"):
            _stream_hf_dataset_rows(
                "openai/gsm8k", "main", "test", 4, None, dataset_role="eval_only"
            )

        save_hash_verified_split_cache(
            {"cal_toks": cal_toks},
            fit_pt,
            fit_meta,
            split_role="fit_only",
            dataset_revisions={"openai/gsm8k": PINNED_STAGE1B_DATASET_REVISIONS["openai/gsm8k"]},
            ordered_item_ids=["fit_0", "fit_1", "fit_2"],
        )
        t_probs = _forward_logits_to_probs(
            q_spec(cal_toks, attention_mask=cal_attn), attention_mask=cal_attn
        )
        trained = train_unified_hyper_tangent_and_ablations(
            [
                {
                    "balanced_targets": tgts,
                    "descriptors": descs,
                    "frames": frames,
                    "int8_kl_bundle": {
                        "attention_mask": cal_attn,
                        "int8_base_model": q_int8,
                        "kl_inputs": cal_toks,
                        "teacher_probs": t_probs,
                    },
                    "modality": "causal_llm",
                    "task_id": "mini_iso_task",
                    "z_target": torch.tensor([0.4, 0.2, 0.1, 0.1, 0, 0, 0, 0.2, 0.1, 0.1]),
                }
            ],
            basis_k=6,
            lora_rank=2,
            hidden_dim=24,
            steps=4,
            eval_violation_hook=_eval_blocker,
        )
        z_sel = select_generalist_z_on_d_kl_val(
            trained["primary_hyper_tangent"],
            q_int8,
            descs,
            frames,
            {"sp": torch.tensor([0.4, 0.2, 0.1, 0.1, 0, 0, 0, 0.2, 0.1, 0.1])},
            [{"attention_mask": cal_attn, "inputs": cal_toks, "teacher_probs": t_probs}],
            eval_violation_hook=_eval_blocker,
        )

        # Vision readout derived 100% from D_kl_train labels (never seeing held-out label 99!)
        tr_feats = torch.randn((12, 8), dtype=torch.float64)
        tr_labels = torch.tensor([2, 5, 2, 7, 5, 7, 2, 5, 7, 2, 5, 7], dtype=torch.long)
        v_head = fit_firewalled_vision_readout_head(tr_feats, tr_labels)
        assert v_head["num_classes"] == 3
        assert set(v_head["train_label_to_idx"].keys()) == {2, 5, 7}

        ckpt_file = tmp_path / "unified.pt"
        sh0_pt = tmp_path / "shard0_atlas.pt"
        sh1_pt = tmp_path / "shard1_sub1b_vis.pt"
        sh2_pt = tmp_path / "shard2_1b_1_7b.pt"
        torch.save({"z_star": z_sel["selected_z_star"]}, ckpt_file)
        torch.save({"atlas": 1}, sh0_pt)
        torch.save({"sub1b": 1}, sh1_pt)
        torch.save({"q15": 1}, sh2_pt)
        w1_bundles = {
            "shard0_atlas": sh0_pt,
            "shard1_sub1b_vis": sh1_pt,
            "shard2_1b_1_7b": sh2_pt,
        }
        freeze_path = tmp_path / "pre_eval_freeze_manifest.json"
        eval_res_dir = tmp_path / "eval_results"
        freeze_doc = write_pre_eval_freeze_manifest(
            freeze_path,
            wave1_shard_bundle_paths=w1_bundles,
            checkpoint_paths_by_id={"unified": ckpt_file},
            selected_z_stars_by_backbone={"mini_qwen": z_sel["selected_z_star"]},
            frozen_vision_head_sha256_by_domain={"v1_fine": v_head["head_sha256"]},
            eval_results_dir=eval_res_dir,
        )

    # Wave 3 post-freeze: verify freeze manifest, unseen test label handling, & idempotent receipts
    ver_freeze = verify_pre_eval_freeze_manifest(freeze_path)
    assert ver_freeze["pre_eval_freeze_sha256"] == freeze_doc["pre_eval_freeze_sha256"]
    te_preds = predict_with_frozen_vision_readout_head(
        torch.randn((4, 8), dtype=torch.float64), v_head
    )
    assert set(te_preds.tolist()).issubset({2, 5, 7})

    write_idempotent_eval_arm_receipt(
        eval_res_dir,
        arm_id="arm_test_01",
        pre_eval_freeze_sha256=freeze_doc["pre_eval_freeze_sha256"],
        eval_item_manifest_sha256="a" * 64,
        per_item_results=[("item_0", 1.0), ("item_1", 0.0)],
    )
    reloaded_rec = try_load_verified_eval_arm_receipt(
        eval_res_dir,
        arm_id="arm_test_01",
        expected_pre_eval_freeze_sha256=freeze_doc["pre_eval_freeze_sha256"],
        expected_eval_item_manifest_sha256="a" * 64,
    )
    assert reloaded_rec is not None and reloaded_rec["per_item_results"] == [["item_0", 1.0], ["item_1", 0.0]]
    assert (
        try_load_verified_eval_arm_receipt(
            eval_res_dir,
            arm_id="arm_test_01",
            expected_pre_eval_freeze_sha256="b" * 64,
            expected_eval_item_manifest_sha256="a" * 64,
        )
        is None
    )

    # Attempting to re-freeze AFTER eval_results_dir is non-empty MUST fail closed!
    with pytest.raises(RuntimeError, match="held-out eval artifacts already exist"):
        write_pre_eval_freeze_manifest(
            freeze_path,
            wave1_shard_bundle_paths=w1_bundles,
            checkpoint_paths_by_id={"unified": ckpt_file},
            selected_z_stars_by_backbone={"mini_qwen": z_sel["selected_z_star"]},
            eval_results_dir=eval_res_dir,
        )

    # 4. Perturbing 1 byte of cached split file MUST trigger immediate RuntimeError!
    raw_bytes = bytearray(fit_pt.read_bytes())
    raw_bytes[-1] ^= 0xFF
    fit_pt.write_bytes(bytes(raw_bytes))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_hash_verified_split_cache(fit_pt, fit_meta, expected_split_role="fit_only")


def test_item3_bert_zero_reload_drift_and_causal_mask_exactness(tmp_path: Path) -> None:
    from transformers import (
        AutoModelForCausalLM,
        BertConfig,
        BertForMaskedLM,
        BertForSequenceClassification,
        BertModel,
        Qwen2Config,
    )

    probes_16 = build_disjoint_keyed_text_probe_suite()[:16]
    inp_bert = torch.tensor([[2, 7, 11, 15, 0, 0], [3, 8, 12, 16, 19, 21]], dtype=torch.long)
    attn_bert = (inp_bert != 0).to(torch.long)

    # 1A. 3-class BertForSequenceClassification saved & reloaded twice -> 0.0 drift!
    b_cfg_cls = BertConfig(
        vocab_size=64,
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        num_labels=3,
    )
    cls_dir = tmp_path / "bert_seq_cls_3"
    BertForSequenceClassification(b_cfg_cls).eval().save_pretrained(str(cls_dir))
    m_cls_1, info_cls_1 = load_deterministic_masked_encoder_subject(
        cls_dir, local_files_only=True
    )
    m_cls_2, _ = load_deterministic_masked_encoder_subject(cls_dir, local_files_only=True)
    assert info_cls_1["readout_mode"] == "native_sequence_classification"
    assert info_cls_1["random_head_keys_initialized"] == 0
    with torch.no_grad():
        lg1 = m_cls_1(inp_bert, attention_mask=attn_bert).logits
        lg2 = m_cls_2(inp_bert, attention_mask=attn_bert).logits
    assert lg1.shape == (2, 3)
    assert float((lg1 - lg2).abs().max().item()) == 0.0
    p_cls_1 = encode_hf_subject_keyed_behavioral_packet(
        m_cls_1, modality="masked_text_encoder", text_probes=probes_16
    )
    p_cls_2 = encode_hf_subject_keyed_behavioral_packet(
        m_cls_2, modality="masked_text_encoder", text_probes=probes_16
    )
    assert float((p_cls_1["probe_response_256"] - p_cls_2["probe_response_256"]).abs().max().item()) == 0.0

    # 1B. Headless BertModel (no MLM head, no pooler) reloaded twice -> 0.0 drift!
    b_cfg_headless = BertConfig(
        vocab_size=64,
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
    )
    headless_dir = tmp_path / "bert_headless"
    BertModel(b_cfg_headless, add_pooling_layer=False).eval().save_pretrained(
        str(headless_dir)
    )
    m_hl_1, info_hl = load_deterministic_masked_encoder_subject(
        headless_dir, local_files_only=True
    )
    m_hl_2, _ = load_deterministic_masked_encoder_subject(
        headless_dir, local_files_only=True
    )
    assert info_hl["readout_mode"] == "deterministic_backbone_cosine"
    assert info_hl["random_head_keys_initialized"] == 0
    p_hl_1 = encode_hf_subject_keyed_behavioral_packet(
        m_hl_1, modality="masked_text_encoder", text_probes=probes_16
    )
    p_hl_2 = encode_hf_subject_keyed_behavioral_packet(
        m_hl_2, modality="masked_text_encoder", text_probes=probes_16
    )
    assert float((p_hl_1["probe_response_256"] - p_hl_2["probe_response_256"]).abs().max().item()) == 0.0

    # Pinned native 3-class MNLI head attached onto adapted encoder trunk matches native [B, 3]!
    pinned_cls = PinnedHeadSequenceClassifierWrapper(m_cls_1, m_cls_2).eval()
    with torch.no_grad():
        lg_pinned = pinned_cls(inp_bert, attention_mask=attn_bert)
    assert float((lg_pinned - lg1).abs().max().item()) < 1e-6

    # 1C. BertForMaskedLM reloaded twice -> 0.0 drift!
    mlm_dir = tmp_path / "bert_mlm"
    BertForMaskedLM(b_cfg_headless).eval().save_pretrained(str(mlm_dir))
    m_mlm_1, info_mlm = load_deterministic_masked_encoder_subject(
        mlm_dir, local_files_only=True
    )
    m_mlm_2, _ = load_deterministic_masked_encoder_subject(
        mlm_dir, local_files_only=True
    )
    assert info_mlm["readout_mode"] == "native_masked_lm"
    with torch.no_grad():
        assert (
            float(
                (
                    m_mlm_1(inp_bert, attention_mask=attn_bert).logits
                    - m_mlm_2(inp_bert, attention_mask=attn_bert).logits
                )
                .abs()
                .max()
                .item()
            )
            == 0.0
        )

    # 2. Exact attention_mask propagation on Causal LM (unpadded vs right-padded & left-padded)
    q_cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    causal_lm = AutoModelForCausalLM.from_config(q_cfg).to(torch.float64).eval()
    q_descs = discover_adapted_subject_modules(
        causal_lm, modality="causal_llm", arch_family="qwen2_causal"
    )
    q_frames = build_subject_base_tangent_frames(causal_lm, q_descs, basis_k=6)
    dec64 = HyperTangentUnifiedDecoder(basis_k=6, lora_rank=2, hidden_dim=24).to(
        torch.float64
    ).eval()
    z_vec = torch.tensor(
        [0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.2, 0.1, 0.05], dtype=torch.float64
    )
    facs = dec64.decode_subject(z_vec, q_descs, q_frames)

    seq_unpadded = torch.tensor([[4, 9, 14, 19, 23]], dtype=torch.long)
    mask_unpadded = torch.ones_like(seq_unpadded)

    seq_right_pad = torch.tensor(
        [[4, 9, 14, 19, 23, 0, 0, 0], [5, 8, 11, 13, 17, 21, 25, 29]],
        dtype=torch.long,
    )
    mask_right_pad = torch.tensor(
        [[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
        dtype=torch.long,
    )

    seq_left_pad = torch.tensor(
        [[0, 0, 0, 4, 9, 14, 19, 23], [5, 8, 11, 13, 17, 21, 25, 29]],
        dtype=torch.long,
    )
    mask_left_pad = torch.tensor(
        [[0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
        dtype=torch.long,
    )

    with torch.no_grad():
        p_unpad = _forward_logits_to_probs(
            causal_lm(seq_unpadded, attention_mask=mask_unpadded),
            attention_mask=mask_unpadded,
        )[0]
        p_rpad = _forward_logits_to_probs(
            causal_lm(seq_right_pad, attention_mask=mask_right_pad),
            attention_mask=mask_right_pad,
        )[0]
        p_lpad = _forward_logits_to_probs(
            causal_lm(seq_left_pad, attention_mask=mask_left_pad),
            attention_mask=mask_left_pad,
        )[0]
        assert float((p_unpad - p_rpad).abs().max().item()) < 1e-12
        assert float((p_unpad - p_lpad).abs().max().item()) < 1e-12

        s_unpad = forward_subject_with_decoded_factors(
            causal_lm, facs, q_descs, seq_unpadded, attention_mask=mask_unpadded
        )
        s_rpad = forward_subject_with_decoded_factors(
            causal_lm,
            facs,
            q_descs,
            seq_right_pad[:1],
            attention_mask=mask_right_pad[:1],
        )
        kl_unpad = compute_masked_behavioral_forward_kl(
            p_unpad.unsqueeze(0), s_unpad, attention_mask=mask_unpadded
        )
        kl_rpad = compute_masked_behavioral_forward_kl(
            p_rpad.unsqueeze(0), s_rpad, attention_mask=mask_right_pad[:1]
        )
        assert abs(float(kl_unpad.item() - kl_rpad.item())) < 1e-12

    # Jacobian gradient exactness on unpadded vs right-padded sequence (`labels[mask == 0] = -100`)
    causal_lm.zero_grad(set_to_none=True)
    loss_u = compute_masked_causal_jacobian_loss(
        causal_lm, seq_unpadded, attention_mask=mask_unpadded
    )
    loss_u.backward()
    g_unpad = causal_lm.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()

    causal_lm.zero_grad(set_to_none=True)
    loss_p = compute_masked_causal_jacobian_loss(
        causal_lm, seq_right_pad[:1], attention_mask=mask_right_pad[:1]
    )
    loss_p.backward()
    g_rpad = causal_lm.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()

    assert abs(float(loss_u.item() - loss_p.item())) < 1e-12
    assert float((g_unpad - g_rpad).abs().max().item()) < 1e-12


def test_item4_hierarchical_bootstrap_and_fail_closed_graders() -> None:
    # 1. Exact Hierarchical 4-Pillar (0.25 x 4) Stratified Paired Bootstrap:
    #    Coding = 192/192 (1.0) across 3 sub-benchmarks; other 3 pillars (7 sub-benchmarks = 448) = 0.0
    #    Point estimate MUST be 0.250000 and 95% CI MUST be [0.250000, 0.250000] (NOT 0.300000!)
    sub_scores: dict[str, list[float]] = {}
    ref_zero: dict[str, list[float]] = {}
    for pillar, subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items():
        for sb in subs:
            sub_scores[sb] = [1.0] * 64 if pillar == "coding" else [0.0] * 64
            ref_zero[sb] = [0.0] * 64

    boot = compute_hierarchical_aa_mirror_bootstrap(
        sub_scores,
        reference_subbenchmark_scores=ref_zero,
        n_bootstrap=500,
    )
    assert boot["aa_mirror_composite_index"] == 0.25
    assert boot["aa_mirror_composite_95ci"] == [0.25, 0.25]
    assert boot["pillar_scores"] == {
        "coding": 1.0,
        "general_knowledge": 0.0,
        "knowledge_work_if": 0.0,
        "science_math": 0.0,
    }
    assert boot["paired_delta_vs_reference"]["composite_delta_mean"] == 0.25
    assert boot["paired_delta_vs_reference"]["composite_delta_95ci"] == [0.25, 0.25]

    # 2. Fail-closed IFEval: ISO-639-1 language detection + unsupported rule rejection
    assert len(SUPPORTED_IFEVAL_INSTRUCTION_IDS) == 25
    en_on_fr = evaluate_ifeval_constraints(
        "This response is written entirely in English and must fail the French check.",
        ["language:response_language"],
        [{"language": "fr"}],
    )
    assert en_on_fr["prompt_level_strict_passed"] is False

    fr_on_fr = evaluate_ifeval_constraints(
        "Bonjour, voici une réponse complète rédigée entièrement en français pour votre question.",
        ["language:response_language"],
        [{"language": "fr"}],
    )
    assert fr_on_fr["prompt_level_strict_passed"] is True

    assert is_ifeval_item_fully_supported(["language:response_language"]) is True
    assert is_ifeval_item_fully_supported(["unknown_group:unimplemented_rule"]) is False
    with pytest.raises(ValueError, match="Unsupported IFEval instruction_id"):
        evaluate_ifeval_constraints(
            "Any text",
            ["unknown_group:unimplemented_rule"],
            [{}],
        )

    # 3. Fail-closed BBH token/number boundaries ("Answer: 12" != "2"!)
    assert grade_bbh_response("Answer: 12", "2") is False
    assert grade_bbh_response("Answer: -2", "2") is False
    assert grade_bbh_response("Answer: 22", "2") is False
    assert grade_bbh_response("Answer: 2.5", "2") is False
    assert grade_bbh_response("Answer: 2", "2") is True
    assert grade_bbh_response("The final answer is (B).", "(B)") is True
    assert grade_bbh_response("The final answer is (C).", "(B)") is False

    # 4. Fail-closed Coding harnesses & honest sub-benchmark proxy naming
    assert AA_MIRROR_SUBBENCHMARKS_BY_PILLAR["coding"] == (
        "LiveCodeBench-PublicIO-64",
        "HumanEval-OfficialCheck-64",
        "MBPP-TestList-64",
    )
    with pytest.raises(ValueError, match="Empty coding test harness"):
        validate_coding_benchmark_item_harness(
            {"sub_benchmark": "HumanEval-OfficialCheck-64", "test_code": "x = 1\n"}
        )
    with pytest.raises(ValueError, match="Empty coding test harness"):
        validate_coding_benchmark_item_harness(
            {"io_cases": [], "sub_benchmark": "LiveCodeBench-PublicIO-64"}
        )

    lcb_harness = {
        "io_cases": [
            {"input": "3\n", "output": "9\n"},
            {"input": "5\n", "output": "25\n"},
        ],
        "sub_benchmark": "LiveCodeBench-PublicIO-64",
    }
    he_harness = {
        "sub_benchmark": "HumanEval-OfficialCheck-64",
        "test_code": "def check(fn):\n    assert fn(4) == 16\ncheck(sq)\n",
    }
    mbpp_harness = {
        "sub_benchmark": "MBPP-TestList-64",
        "test_code": "assert cube(2) == 8\nassert cube(3) == 27\n",
    }
    for h_doc, noop_src in (
        (lcb_harness, "pass\n"),
        (he_harness, "def sq(x):\n    pass\n"),
        (mbpp_harness, "def cube(x):\n    pass\n"),
    ):
        g_noop = grade_coding_candidate_sandboxed(noop_src, h_doc, timeout_sec=2.0)
        assert g_noop["passed"] is False and g_noop["score"] == 0.0

    # Partial LiveCodeBench pass (passes case 1, fails case 2) MUST score 0.0!
    g_partial = grade_coding_candidate_sandboxed("print(9)\n", lcb_harness, timeout_sec=2.0)
    assert g_partial["passed"] is False and g_partial["score"] == 0.0
    g_full = grade_coding_candidate_sandboxed(
        "import sys\nn = int(sys.stdin.read().strip())\nprint(n * n)\n",
        lcb_harness,
        timeout_sec=2.0,
    )
    assert g_full["passed"] is True and g_full["score"] == 1.0


def test_item5_isolated_code_judge_boundary_and_rlimits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Fail-closed credential & volume boundary verification
    monkeypatch.setenv("HF_TOKEN", "hf_leaked_secret_token")
    with pytest.raises(RuntimeError, match="secret env vars"):
        verify_isolated_code_judge_environment(forbidden_volume_path=tmp_path / "no_vol")

    for secret_var in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
    ):
        monkeypatch.delenv(secret_var, raising=False)

    fake_mounted_vol = tmp_path / "fake_flagship1_vol"
    fake_mounted_vol.mkdir()
    with pytest.raises(RuntimeError, match="forbidden volume mount"):
        verify_isolated_code_judge_environment(forbidden_volume_path=fake_mounted_vol)

    # 2. Clean isolated judge batch execution with scrubbed child env & RLIMIT enforcement
    monkeypatch.setenv("UNRELATED_HOST_VAR", "must_not_enter_sandbox")
    harness_env_check = {
        "sub_benchmark": "MBPP-TestList-64",
        "test_code": (
            "import os\n"
            "assert 'UNRELATED_HOST_VAR' not in os.environ\n"
            "assert 'HF_TOKEN' not in os.environ\n"
            "assert os.environ.get('PYTHONNOUSERSITE') == '1'\n"
            "assert solve_val() == 42\n"
        ),
    }
    batch_out = run_isolated_cpu_code_judge_batch(
        {
            "jobs": [
                {
                    "arm_id": "arm_a",
                    "candidate_code": "def solve_val():\n    return 42\n",
                    "harness": harness_env_check,
                    "item_id": "item_env_ok",
                    "sub_benchmark": "MBPP-TestList-64",
                },
                {
                    "arm_id": "arm_a",
                    "candidate_code": "def solve_val():\n    buf = bytearray(900 * 1024 * 1024)\n    return len(buf)\n",
                    "harness": harness_env_check,
                    "item_id": "item_rlimit_as_blocked",
                    "sub_benchmark": "MBPP-TestList-64",
                },
            ],
            "max_address_space_mb": 256,
            "timeout_sec": 2.0,
        },
        forbidden_volume_path=tmp_path / "absent_vol_mount",
    )
    assert batch_out["boundary_audit"]["isolated_boundary_verified"] is True
    assert batch_out["noop_self_check_passed_zero"] is True
    by_id = {r["item_id"]: r["score"] for r in batch_out["results"]}
    assert by_id["item_env_ok"] == 1.0
    assert by_id["item_rlimit_as_blocked"] == 0.0


def test_item6_distinct_probex_dsprobe_qr_real_transfer_same_size_and_ablation3_parity() -> None:
    # 1. Distinct 16-D ProbeX spectral SVD vs 16-D DSProbe neuron moments (32-D non-duplicated!)
    px_rows = []
    ds_rows = []
    for idx in range(6):
        torch.manual_seed(202650 + idx)
        m = TinyQwen3(vocab_size=48, d_model=16 + 4 * (idx % 3), d_ff=32 + 8 * (idx % 2), n_layers=2)
        if idx % 2 == 1:
            with torch.no_grad():
                m.layers[0].q_proj.weight.pow_(3)
        px = extract_probex_spectral_features(m)
        ds = extract_dsprobe_neuron_moment_features(m)
        assert px.shape == (16,) and ds.shape == (16,)
        assert not torch.allclose(px, ds)
        px_rows.append(px)
        ds_rows.append(ds)

    # Verify DSProbe permutation invariance under output-neuron row permutation
    m_perm = copy.deepcopy(m)
    perm_idx = torch.randperm(m_perm.layers[0].gate_proj.weight.shape[0])
    with torch.no_grad():
        m_perm.layers[0].gate_proj.weight.copy_(m_perm.layers[0].gate_proj.weight[perm_idx])
    # Moments & row norms on gate_proj remain invariant (stride sampling within exact small matrix)
    px_mat = torch.stack(px_rows, dim=0)
    ds_mat = torch.stack(ds_rows, dim=0)
    comb_32 = torch.cat([px_mat, ds_mat], dim=1)
    assert comb_32.shape == (6, 32)
    assert float(torch.linalg.norm(px_mat - ds_mat).item()) > 1.0

    # 2. Synthetic simplex R^2 vs Measured real-model sub-packet transfer R^2
    gen = torch.Generator(device="cpu").manual_seed(202660)
    resp = torch.randn((14, 64), generator=gen, dtype=torch.float64)
    z_m = resp[:, :10] * 0.5 + 0.05 * torch.randn((14, 10), generator=gen, dtype=torch.float64)
    qr_d = analyze_continuous_spectrum_and_qr_probe_leverage(
        resp, z_matrix=z_m, subset_budgets=(8, 16), n_random_trials=3
    )
    b8 = qr_d["budget_comparisons_qr_vs_random"]["8"]["qr_pivoted"]
    assert "synthetic_simplex_inverse_problem_r2" in b8
    assert "measured_real_model_subpacket_transfer_r2" in b8
    assert "held_out_simplex_blend_recovery_r2" not in b8

    # 3. Separate same-size post-training shifts from cross-scale size+training contrasts
    part = partition_and_analyze_capability_shift_geometries(
        [
            {
                "arch_family": "qwen2_5",
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 28,
                "origin_label": "Qwen/Qwen2.5-1.5B",
                "parent_repo_id": "Qwen/Qwen2.5-1.5B",
                "parent_unique_params": 1_543_714_304,
                "parent_z": torch.zeros(10, dtype=torch.float64),
                "specialists": [
                    {
                        "arch_family": "qwen2_5",
                        "hidden_size": 1536,
                        "intermediate_size": 8960,
                        "label": "Coder-1.5B",
                        "num_hidden_layers": 28,
                        "repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        "unique_params": 1_543_714_304,
                        "z": torch.tensor([1.0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64),
                    },
                    {
                        "arch_family": "deepseek_r1_qwen",
                        "hidden_size": 1536,
                        "intermediate_size": 8960,
                        "label": "R1-Distill-1.5B",
                        "num_hidden_layers": 28,
                        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                        "unique_params": 1_777_088_000,
                        "z": torch.tensor([0.2, 1.0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64),
                    },
                ],
                "tree_id": "qwen2p5_1p5b_same_size",
            },
            {
                "arch_family": "qwen3",
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "origin_label": "Qwen/Qwen3-0.6B-Base",
                "parent_repo_id": "Qwen/Qwen3-0.6B-Base",
                "parent_unique_params": 596_049_920,
                "parent_z": torch.zeros(10, dtype=torch.float64),
                "specialists": [
                    {
                        "arch_family": "qwen3",
                        "hidden_size": 2048,
                        "intermediate_size": 6144,
                        "label": "Qwen3-1.7B",
                        "num_hidden_layers": 28,
                        "repo_id": "Qwen/Qwen3-1.7B",
                        "unique_params": 1_720_574_976,
                        "z": torch.tensor([0.5, 0.5, 0.3, 0.3, 0, 0, 0, 0, 0, 0], dtype=torch.float64),
                    }
                ],
                "tree_id": "qwen3_cross_scale",
            },
        ]
    )
    assert "qwen2p5_1p5b_same_size" in part["same_size_post_training_geometries"]
    assert "qwen3_cross_scale" not in part["same_size_post_training_geometries"]
    assert len(part["cross_scale_size_and_training_contrasts"]) == 1
    assert part["cross_scale_size_and_training_contrasts"][0]["to_repo_id"] == "Qwen/Qwen3-1.7B"

    # 4. Width & objective parity on Ablation 3 + 3-modality (Vision, BERT, Causal LLM) forward-KL
    vis_m, _, _ = build_five_heterogeneous_toy_subjects(seed=3)["tiny_mobilevit"]
    vis_sp = copy.deepcopy(vis_m)
    bert_m = TinyBERT(vocab_size=32, d_model=16, num_classes=3)
    bert_sp = copy.deepcopy(bert_m)
    llm_m = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1)
    llm_sp = copy.deepcopy(llm_m)
    with torch.no_grad():
        vis_sp.fc1.weight.add_(0.1)
        bert_sp.fc1.weight.add_(0.1)
        llm_sp.layers[0].q_proj.weight.add_(0.1)

    v_d = discover_adapted_subject_modules(vis_m, modality="vision", arch_family="mobilevit")
    b_d = discover_adapted_subject_modules(
        bert_m, modality="masked_text_encoder", arch_family="bert_encoder"
    )
    l_d = discover_adapted_subject_modules(
        llm_m, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    v_int8 = PinnedHeadVisionClassifierWrapper(load_subject_int8_quantized(vis_m)[0], vis_sp)
    b_int8 = PinnedHeadSequenceClassifierWrapper(load_subject_int8_quantized(bert_m)[0], bert_sp)
    l_int8 = load_subject_int8_quantized(llm_m)[0]

    x_v = torch.rand((2, 3, 16, 16))
    x_b = torch.randint(1, 28, (2, 5))
    m_b = torch.ones_like(x_b)
    x_l = torch.randint(1, 28, (2, 5))
    m_l = torch.ones_like(x_l)

    tr_res = train_unified_hyper_tangent_and_ablations(
        [
            {
                "balanced_targets": extract_full_weight_specialist_balanced_targets(vis_sp, vis_m, v_d, rank=2),
                "descriptors": v_d,
                "frames": build_subject_base_tangent_frames(vis_m, v_d, basis_k=4),
                "int8_kl_bundle": {
                    "int8_base_model": v_int8,
                    "kl_inputs": x_v,
                    "teacher_probs": _forward_logits_to_probs(vis_sp(x_v)),
                },
                "modality": "vision",
                "task_id": "v_task",
                "z_target": torch.tensor([0, 0, 0, 0, 0.5, 0.3, 0.2, 0.1, 0, 0], dtype=torch.float32),
            },
            {
                "balanced_targets": extract_full_weight_specialist_balanced_targets(bert_sp, bert_m, b_d, rank=2),
                "descriptors": b_d,
                "frames": build_subject_base_tangent_frames(bert_m, b_d, basis_k=4),
                "int8_kl_bundle": {
                    "attention_mask": m_b,
                    "int8_base_model": b_int8,
                    "kl_inputs": x_b,
                    "teacher_probs": _forward_logits_to_probs(bert_sp(x_b, attention_mask=m_b)),
                },
                "modality": "masked_text_encoder",
                "task_id": "b_task",
                "z_target": torch.tensor([0.1, 0.1, 0.5, 0.3, 0, 0, 0, 0.1, 0, 0], dtype=torch.float32),
            },
            {
                "balanced_targets": extract_full_weight_specialist_balanced_targets(llm_sp, llm_m, l_d, rank=2),
                "descriptors": l_d,
                "frames": build_subject_base_tangent_frames(llm_m, l_d, basis_k=4),
                "int8_kl_bundle": {
                    "attention_mask": m_l,
                    "int8_base_model": l_int8,
                    "kl_inputs": x_l,
                    "teacher_probs": _forward_logits_to_probs(
                        llm_sp(x_l, attention_mask=m_l), attention_mask=m_l
                    ),
                },
                "modality": "causal_llm",
                "task_id": "l_task",
                "z_target": torch.tensor([0.6, 0.4, 0.1, 0.1, 0, 0, 0, 0.1, 0, 0], dtype=torch.float32),
            },
        ],
        basis_k=4,
        lora_rank=2,
        hidden_dim=32,
        ablation3_hidden_dim=32,
        steps=6,
        kl_weight=0.30,
    )
    pa = tr_res["parameter_and_objective_parity_audit"]
    assert pa["primary_hidden_dim"] == 32 and pa["ablation3_hidden_dim"] == 32
    assert pa["active_forward_param_ratio_ab3_over_primary"] == 1.0
    assert pa["stored_bank_param_ratio_ab3_over_primary"] == 3.0
    assert pa["primary_kl_weight"] == 0.30 and pa["ablation3_kl_weight"] == 0.30
    assert pa["modalities_with_kl_supervision"] == [
        "causal_llm",
        "masked_text_encoder",
        "vision",
    ]


def test_item7_streaming_precision_variants_factored_adapters_and_memory_audit() -> None:
    subjects = build_five_heterogeneous_toy_subjects(seed=77)
    mvit, _, _ = subjects["tiny_mobilevit"]
    descs = discover_adapted_subject_modules(mvit, modality="vision", arch_family="mobilevit")
    frames = build_subject_base_tangent_frames(mvit, descs, basis_k=6)
    dec = HyperTangentUnifiedDecoder(basis_k=6, lora_rank=2, hidden_dim=24)
    facs = dec.decode_subject(
        torch.tensor([0, 0, 0, 0, 0.6, 0.4, 0.2, 0.2, 0.1, 0], dtype=torch.float32),
        descs,
        frames,
    )

    x_img = torch.rand((2, 3, 16, 16))
    seen_names: list[str] = []
    for v_name, v_mod, v_aud in iter_subject_precision_variants_streaming(
        mvit, facs, descs, int8_compute_dtype=torch.bfloat16
    ):
        seen_names.append(v_name)
        out = v_mod(x_img)
        assert out.shape == (2, 6) and torch.isfinite(out).all()
        if v_name == "int8_unmerged_qlora":
            assert v_aud["factored_low_rank_adapters"] is True
            assert v_aud["int8_execution_mode"] == INT8_EXECUTION_MODE
            factored_mods = [
                sub
                for sub in v_mod.modules()
                if isinstance(
                    sub, (UnmergedQuantizedAdapterLinear, UnmergedQuantizedAdapterConv2d)
                )
            ]
            assert len(factored_mods) == len(descs)
            for fm in factored_mods:
                assert not hasattr(fm, "delta_16")
                assert fm.b_fp16.shape[1] == 2 and fm.a_fp16.shape[0] == 2
        del v_mod

    assert seen_names == [
        "bf16_merged",
        "int8_unmerged_qlora",
        "int8_fixed_scale_merged",
    ]

    mem_audit = audit_stage1b_memory_and_time_estimates()
    assert mem_audit["int8_execution_mode"] == "dequantized_bf16_simulation_exact_int8_grid"
    assert mem_audit["peak_within_8gib_budget"] is True
    assert mem_audit["scaled_to_1p78b_r1_distill_peak_coresident_gib"] <= 8.0
    assert mem_audit["all_shards_within_3600s_timeout"] is True
    assert mem_audit["gpu_worker_host_memory_mib"] == 32768


def test_item8_authoritative_prebound_reservation_handshake(tmp_path: Path) -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        FLAGSHIP1_STUDY_ID,
        bind_and_verify_authoritative_stage1b_reservation,
        compute_stage1b_combined_l4_equivalent_elapsed_secs,
        compute_stage1b_total_worst_case_reservation_usd,
    )
    from model_zoo.muat_lib.harness.billing_guard import (
        BillingCapExceededError,
        ProjectBillingGuard,
    )

    res_spec = compute_stage1b_total_worst_case_reservation_usd()
    assert res_spec["wave12_fit_l4_workers_reservation_usd"] == 4.9020672
    assert res_spec["wave3_eval_l4_workers_reservation_usd"] == 2.4905664
    assert res_spec["l4_gpu_workers_reservation_usd"] == 7.3926336
    assert res_spec["isolated_cpu_judge_reservation_usd"] == 0.16
    assert res_spec["exact_published_resource_upper_bound_usd"] == 7.5526336
    assert res_spec["total_stage1b_reservation_usd"] == 7.60

    under_reg_file = tmp_path / "temp_under_billing_registry.json"
    seed_under = {
        "entries": [
            {
                "app_id": "",
                "container_overhead_sec": 30.0,
                "entry_id": "flagship1_stage1b_under_reserved:001",
                "metered_upper_usd": None,
                "n_workers": 6,
                "rate_usd_per_hr": 1.185984,
                "reserved_upper_bound_usd": 7.0975,
                "stage": "flagship1_stage1b",
                "status": "RESERVED",
                "study_id": FLAGSHIP1_STUDY_ID,
                "timeout_sec": 3600,
            }
        ],
        "global_project_cap_usd": 50.0,
        "provider_settled_apps": {},
        "schema_version": "muat_shared_billing_registry_v2",
        "study_subcaps_usd": {FLAGSHIP1_STUDY_ID: 12.0},
    }
    under_reg_file.write_text(json.dumps(seed_under, indent=2), encoding="utf-8")
    under_guard = ProjectBillingGuard(under_reg_file)

    # Under-reserved ($7.0975 < $7.350000) MUST fail closed!
    with pytest.raises(BillingCapExceededError, match="Under-reserved"):
        bind_and_verify_authoritative_stage1b_reservation(
            under_guard,
            entry_id="flagship1_stage1b_under_reserved:001",
            app_id="ap-TestStage1B001",
        )

    reg_file = tmp_path / "temp_shared_billing_registry.json"
    seed_registry = {
        "entries": [
            {
                "app_id": "ap-KjUiFW9psHE6ylYcg3grub",
                "container_overhead_sec": 30.0,
                "entry_id": "flagship1_stage1b_v15_aborted_retained:001",
                "metered_upper_usd": 7.35,
                "n_workers": 6,
                "rate_usd_per_hr": 1.185984,
                "reserved_upper_bound_usd": 7.35,
                "stage": "flagship1_phase1b_stage1_6xl4_plus_2xjudge_v1_5",
                "status": "FAILED_RETAINED_FULL_RESERVATION",
                "study_id": FLAGSHIP1_STUDY_ID,
                "timeout_sec": 3600,
            },
            {
                "app_id": "",
                "container_overhead_sec": 30.0,
                "entry_id": "flagship1_stage1b_valid:002",
                "metered_upper_usd": None,
                "n_workers": 7,
                "rate_usd_per_hr": 1.185984,
                "reserved_upper_bound_usd": 7.60,
                "stage": "flagship1_stage1b_7xl4_plus_2xjudge_v1_10",
                "status": "RESERVED",
                "study_id": FLAGSHIP1_STUDY_ID,
                "timeout_sec": 3600,
            },
        ],
        "global_project_cap_usd": 50.0,
        "provider_settled_apps": {},
        "schema_version": "muat_shared_billing_registry_v2",
        "study_subcaps_usd": {FLAGSHIP1_STUDY_ID: 16.5},
    }
    reg_file.write_text(json.dumps(seed_registry, indent=2), encoding="utf-8")
    guard = ProjectBillingGuard(reg_file)

    # Valid pre-created $7.350000 RESERVED entry binds live app_id atomically inside $16.50 sub-cap!
    bound = bind_and_verify_authoritative_stage1b_reservation(
        guard,
        entry_id="flagship1_stage1b_valid:002",
        app_id="ap-TestStage1B002",
    )
    assert bound["app_id"] == "ap-TestStage1B002"
    assert bound["status"] == "RESERVED"

    # Reject conflicting second app_id binding on same entry
    with pytest.raises(RuntimeError, match="already bound"):
        bind_and_verify_authoritative_stage1b_reservation(
            guard,
            entry_id="flagship1_stage1b_valid:002",
            app_id="ap-ConflictingApp999",
        )

    # Finalize with combined 7xL4 + 2xCPU Judge elapsed seconds and verify exact metered math!
    gpu_secs = [840.0, 520.0, 640.0, 620.0, 780.0, 860.0, 820.0]
    judge_secs = [90.0, 110.0]
    equiv_secs = compute_stage1b_combined_l4_equivalent_elapsed_secs(
        gpu_secs, judge_secs
    )
    fin = guard.finalize_batch(
        "flagship1_stage1b_valid:002",
        succeeded=True,
        worker_elapsed_secs=equiv_secs,
        app_id="ap-TestStage1B002",
    )
    expected_metered = round(
        sum((s + 30.0) * 1.185984 / 3600.0 for s in gpu_secs)
        + sum((cs + 30.0) * 0.40 / 3600.0 for cs in judge_secs),
        6,
    )
    assert fin["status"] == "COMPLETED_LOCAL"
    assert abs(float(fin["metered_upper_usd"]) - expected_metered) <= 2e-6


# ==============================================================================
# v1.4 Release-Closure Direct Production-Path Pytest Proofs (Items 1..7)
# ==============================================================================


def test_v14_item1_bert_bare_vs_seqcls_24_of_24_extract_edit_and_native_kl() -> None:
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertModel,
        ViTConfig,
        ViTForImageClassification,
        ViTModel,
    )

    torch.manual_seed(20261401)
    # 1. Exact BERT L=4 H=128 A=2 I=512 bare BertModel vs MNLI (3-way) & MASSIVE (60-way) SeqCls
    bare_cfg = BertConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=512,
    )
    mnli_cfg = BertConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=512,
        num_labels=3,
    )
    massive_cfg = BertConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=512,
        num_labels=60,
    )
    bert0 = BertModel(bare_cfg).eval()
    bert_mnli = BertForSequenceClassification(mnli_cfg).eval()
    bert_massive = BertForSequenceClassification(massive_cfg).eval()

    # Verify bare vs wrapped key layouts indeed differ by "bert." prefix
    assert "encoder.layer.0.attention.self.query.weight" in bert0.state_dict()
    assert "bert.encoder.layer.0.attention.self.query.weight" in bert_mnli.state_dict()
    assert (
        canonicalize_hf_trunk_module_path("bert.encoder.layer.0.attention.self.query")
        == "encoder.layer.0.attention.self.query"
    )
    assert (
        resolve_matching_state_dict_weight_key(
            bert_mnli.state_dict(),
            "encoder.layer.0.attention.self.query",
            expected_shape=(128, 128),
        )
        == "bert.encoder.layer.0.attention.self.query.weight"
    )
    # Fail closed on shape mismatch (ValueError), missing key (KeyError), and ambiguity (ValueError)
    with pytest.raises(ValueError, match="Shape mismatch"):
        resolve_matching_state_dict_weight_key(
            bert_mnli.state_dict(),
            "encoder.layer.0.attention.self.query",
            expected_shape=(256, 128),
        )
    with pytest.raises(KeyError):
        resolve_matching_state_dict_weight_key(
            bert_mnli.state_dict(),
            "encoder.layer.99.attention.self.query",
            expected_shape=(128, 128),
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_matching_state_dict_weight_key(
            {
                "encoder.layer.0.attention.self.query.weight": torch.zeros((128, 128)),
                "bert.encoder.layer.0.attention.self.query.weight": torch.zeros(
                    (128, 128)
                ),
            },
            "encoder.layer.0.attention.self.query",
            expected_shape=(128, 128),
        )

    # (a) discover_adapted_subject_modules == 24/24
    descs_24 = discover_adapted_subject_modules(
        bert0, modality="masked_text_encoder", arch_family="bert_encoder"
    )
    assert len(descs_24) == 24
    assert all(d.module_name.startswith("encoder.layer.") for d in descs_24)

    # (b) extract_full_weight_specialist_balanced_targets == 24/24 matched shapes, 0 errors
    tgts_mnli = extract_full_weight_specialist_balanced_targets(
        bert_mnli, bert0, descs_24, rank=8, retain_dense_delta=True
    )
    tgts_massive = extract_full_weight_specialist_balanced_targets(
        bert_massive, bert0, descs_24, rank=8, retain_dense_delta=True
    )
    assert len(tgts_mnli) == 24 and len(tgts_massive) == 24
    for d in descs_24:
        assert tuple(tgts_mnli[d.module_name]["delta_2d"].shape) == (d.d_out, d.d_in)
        assert tuple(tgts_massive[d.module_name]["delta_2d"].shape) == (d.d_out, d.d_in)

    # Full-state-dict task-vector merging across bare vs "bert."-wrapped dicts also aligns 24/24
    bare_tv = {
        f"{d.module_name}.weight": tgts_mnli[d.module_name]["delta_2d"]
        for d in descs_24
    }
    wrapped_tv = {
        f"bert.{d.module_name}.weight": tgts_massive[d.module_name]["delta_2d"]
        for d in descs_24
    }
    assert len(merge_task_arithmetic([bare_tv, wrapped_tv])) == 24
    assert len(merge_ties([bare_tv, wrapped_tv])) == 24
    assert len(merge_dare_ties([bare_tv, wrapped_tv])) == 24

    # (c) build_trained_backbone_skill_tangent_frames + HyperTangentUnifiedDecoder decoding
    frames_24 = build_trained_backbone_skill_tangent_frames(
        bert0, descs_24, [tgts_mnli, tgts_massive], basis_k=16, r_each=4
    )
    assert len(frames_24) == 24
    dec = HyperTangentUnifiedDecoder(basis_k=16, lora_rank=8, hidden_dim=32)
    z_t = torch.tensor(
        [0.15, 0.25, 0.55, 0.45, 0.0, 0.0, 0.0, 0.2, 0.1, 0.05], dtype=torch.float32
    )
    facs_24 = dec.decode_subject(z_t, descs_24, frames_24)
    assert len(facs_24) == 24

    # Verify PinnedHeadSequenceClassifierWrapper exact parity when bare trunk matches specialist
    inp = torch.tensor([[2, 14, 29, 41, 0, 0], [3, 18, 33, 47, 52, 61]], dtype=torch.long)
    attn = (inp != 0).to(torch.long)
    bert0_clone = copy.deepcopy(bert0)
    bert0_clone.load_state_dict(bert_mnli.bert.state_dict())
    exact_wrap = PinnedHeadSequenceClassifierWrapper(bert0_clone, bert_mnli).eval()
    with torch.no_grad():
        assert (
            float(
                (
                    exact_wrap(inp, attention_mask=attn)
                    - bert_mnli(inp, attention_mask=attn).logits
                )
                .abs()
                .max()
                .item()
            )
            < 1e-6
        )

    # (d) forward_subject_with_decoded_factors + compute_masked_behavioral_forward_kl ([B,3] & [B,60])
    wrap_mnli = PinnedHeadSequenceClassifierWrapper(bert0, bert_mnli)
    wrap_massive = PinnedHeadSequenceClassifierWrapper(bert0, bert_massive)
    with torch.no_grad():
        tp_3 = _forward_logits_to_probs(bert_mnli(inp, attention_mask=attn))
        tp_60 = _forward_logits_to_probs(bert_massive(inp, attention_mask=attn))
    dec.zero_grad(set_to_none=True)
    facs_live = dec.decode_subject(z_t, descs_24, frames_24)
    out_3 = forward_subject_with_decoded_factors(
        wrap_mnli, facs_live, descs_24, inp, attention_mask=attn
    )
    out_60 = forward_subject_with_decoded_factors(
        wrap_massive, facs_live, descs_24, inp, attention_mask=attn
    )
    assert tuple(out_3.shape) == (2, 3) and tuple(out_60.shape) == (2, 60)
    kl_loss = compute_masked_behavioral_forward_kl(tp_3, out_3) + (
        compute_masked_behavioral_forward_kl(tp_60, out_60)
    )
    kl_loss.backward()
    grad_norm = sum(
        float(p.grad.detach().norm().item())
        for p in dec.parameters()
        if p.grad is not None
    )
    assert grad_norm > 0.0

    # (e) materialize_merged_full_weight_subject on both bare bert0 and wrapped classifier
    merged_bare = materialize_merged_full_weight_subject(bert0, facs_24, descs_24)
    merged_wrap_3 = materialize_merged_full_weight_subject(wrap_mnli, facs_24, descs_24)
    with torch.no_grad():
        hook_3 = forward_subject_with_decoded_factors(
            wrap_mnli, facs_24, descs_24, inp, attention_mask=attn
        )
        mat_3 = merged_wrap_3(inp, attention_mask=attn)
        assert float((hook_3 - mat_3).abs().max().item()) < 1e-5
        assert tuple(merged_bare(inp, attention_mask=attn).last_hidden_state.shape) == (
            2,
            6,
            128,
        )

    # 2. ViTModel vs ViTForImageClassification: H=768, L=12 meta parity (72/72) + materialized KL/merge
    with torch.device("meta"):
        vit_meta_0 = ViTModel(
            ViTConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
            )
        )
        vit_meta_sp = ViTForImageClassification(
            ViTConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                num_labels=37,
            )
        )
    v_meta_descs = discover_adapted_subject_modules(
        vit_meta_0, modality="vision", arch_family="vit_deit"
    )
    assert len(v_meta_descs) == 72
    for vd in v_meta_descs:
        resolved_vk = resolve_matching_state_dict_weight_key(
            dict(vit_meta_sp.named_parameters()),
            vd.module_name,
            expected_shape=(vd.d_out, vd.d_in),
        )
        assert resolved_vk == f"vit.{vd.module_name}.weight"

    v_small_0 = ViTModel(
        ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=48,
            num_hidden_layers=2,
            num_attention_heads=3,
            intermediate_size=96,
        )
    ).eval()
    v_small_sp = ViTForImageClassification(
        ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=48,
            num_hidden_layers=2,
            num_attention_heads=3,
            intermediate_size=96,
            num_labels=37,
        )
    ).eval()
    vs_descs = discover_adapted_subject_modules(
        v_small_0, modality="vision", arch_family="vit_deit"
    )
    assert len(vs_descs) == 12
    vs_tgts = extract_full_weight_specialist_balanced_targets(
        v_small_sp, v_small_0, vs_descs, rank=4
    )
    assert len(vs_tgts) == 12
    vs_frames = build_trained_backbone_skill_tangent_frames(
        v_small_0, vs_descs, [vs_tgts], basis_k=12, r_each=4
    )
    z_vis = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.55, 0.35, 0.25, 0.15, 0.05, 0.05], dtype=torch.float32
    )
    dec.zero_grad(set_to_none=True)
    vs_facs = dec.decode_subject(z_vis, vs_descs, vs_frames)
    wrap_vit = PinnedHeadVisionClassifierWrapper(v_small_0, v_small_sp)
    pix = torch.randn((2, 3, 32, 32))
    with torch.no_grad():
        tp_vit = _forward_logits_to_probs(v_small_sp(pix))
    out_vit = forward_subject_with_decoded_factors(wrap_vit, vs_facs, vs_descs, pix)
    assert tuple(out_vit.shape) == (2, 37)
    kl_vit = compute_masked_behavioral_forward_kl(tp_vit, out_vit)
    kl_vit.backward()
    vit_grad_norm = sum(
        float(p.grad.detach().norm().item())
        for p in dec.parameters()
        if p.grad is not None
    )
    assert vit_grad_norm > 0.0
    merged_vit = materialize_merged_full_weight_subject(wrap_vit, vs_facs, vs_descs)
    with torch.no_grad():
        assert float((out_vit - merged_vit(pix)).abs().max().item()) < 1e-5


def test_v14_item2_eval_cache_freeze_binding_overlap_reaudit_vision_items_and_candidates(
    tmp_path: Path,
) -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        _prepare_stage1b_eval_only_splits,
    )

    stage_dir = tmp_path / "stage1b"
    fit_dir = stage_dir / "fit_only"
    eval_dir = stage_dir / "eval_only"
    cand_dir = stage_dir / "eval_candidates"
    res_dir = stage_dir / "eval_results"
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-Wave-3 Vision linear readout freeze (anchor + primary, 0 Wave-3 readout fitting!)
    torch.manual_seed(20261402)
    d_kl_tr_feats = torch.randn((16, 10), dtype=torch.float64)
    d_kl_tr_lbls = torch.tensor([1, 4, 7, 1, 4, 7, 1, 4, 7, 1, 4, 7, 1, 4, 7, 1])
    frozen_primary_head = fit_firewalled_vision_readout_head(d_kl_tr_feats, d_kl_tr_lbls)
    frozen_anchor_head = fit_firewalled_vision_readout_head(
        d_kl_tr_feats * 0.8 + 0.1, d_kl_tr_lbls
    )
    heads_pt = ckpt_dir / "frozen_vision_heads.pt"
    anchor_heads_pt = ckpt_dir / "frozen_vision_anchor_heads.pt"
    unified_pt = ckpt_dir / "unified.pt"
    torch.save({"v1_fine": frozen_primary_head}, heads_pt)
    torch.save({"google/vit-base-patch16-224": {"v1_fine": frozen_anchor_head}}, anchor_heads_pt)
    torch.save({"z_star": [0.3] * 10}, unified_pt)

    fit_revs = {
        k: PINNED_STAGE1B_DATASET_REVISIONS[k]
        for k in (
            "sahil2801/CodeAlpaca-20k",
            "openai/gsm8k",
            "allenai/ai2_arc",
            "HuggingFaceH4/ultrachat_200k",
            "nelorth/oxford-flowers",
            "blanchon/EuroSAT_RGB",
            "uoft-cs/cifar100",
        )
    }
    eval_ds_ids = (
        "livecodebench/code_generation_lite",
        "evalplus/humanevalplus",
        "evalplus/mbppplus",
        "TIGER-Lab/TheoremQA",
        "HuggingFaceH4/MATH-500",
        "openai/gsm8k",
        "TIGER-Lab/MMLU-Pro",
        "allenai/ai2_arc",
        "google/IFEval",
        "SaylorTwift/bbh",
        "nelorth/oxford-flowers",
        "blanchon/EuroSAT_RGB",
        "uoft-cs/cifar100",
    )
    eval_revs = {k: PINNED_STAGE1B_DATASET_REVISIONS[k] for k in eval_ds_ids}

    clean_fit_img = np.fromfunction(
        lambda y, x, c: ((y * 13 + x * 7 + c * 29) % 256).astype(np.uint8),
        (16, 16, 3),
        dtype=int,
    )
    eval_img_0 = np.fromfunction(
        lambda y, x, c: ((y * y * 5 + x * 19 + c * 43) % 256).astype(np.uint8),
        (16, 16, 3),
        dtype=int,
    )
    eval_img_1 = np.fromfunction(
        lambda y, x, c: ((x * x * 7 + y * 23 + c * 61) % 256).astype(np.uint8),
        (16, 16, 3),
        dtype=int,
    )

    clean_fit_payload = {
        "d_kl_train_texts": {
            "coding": [
                "Write a small helper that formats ISO timestamps cleanly without external deps."
            ]
        },
        "d_kl_val_texts": {
            "science_math": [
                "Compute the area of a right triangle with legs 9 and 12 units."
            ]
        },
        "d_kl_vision_u8_for_post_freeze_audit": {"v1_fine": [clean_fit_img]},
    }
    fit_meta_a = save_hash_verified_split_cache(
        clean_fit_payload,
        fit_dir / "fit_splits.pt",
        fit_dir / "fit_splits_meta.json",
        split_role="fit_only",
        dataset_revisions=fit_revs,
        ordered_item_ids=["fit_0", "fit_1", "fit_vis_0"],
    )
    fit_sha_a = str(fit_meta_a["content_sha256"])

    # (a) Seal Freeze A BEFORE any eval artifacts exist
    sh0_pt = stage_dir / "shard0_atlas.pt"
    sh1_pt = stage_dir / "shard1_sub1b_vis.pt"
    sh2_pt = stage_dir / "shard2_1b_1_7b.pt"
    torch.save({"sh0": 1}, sh0_pt)
    torch.save({"sh1": 1}, sh1_pt)
    torch.save({"sh2": 1}, sh2_pt)
    w1_bundles = {
        "shard0_atlas": sh0_pt,
        "shard1_sub1b_vis": sh1_pt,
        "shard2_1b_1_7b": sh2_pt,
    }
    freeze_path = stage_dir / "pre_eval_freeze_manifest.json"
    freeze_a = write_pre_eval_freeze_manifest(
        freeze_path,
        wave1_shard_bundle_paths=w1_bundles,
        checkpoint_paths_by_id={
            "anchor_heads": anchor_heads_pt,
            "heads": heads_pt,
            "unified": unified_pt,
        },
        selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.30] * 10},
        frozen_vision_head_sha256_by_domain={
            "v1_fine": str(frozen_primary_head["head_sha256"])
        },
        frozen_vision_anchor_head_sha256_by_repo={
            "google/vit-base-patch16-224": {
                "v1_fine": str(frozen_anchor_head["head_sha256"])
            }
        },
        fit_bank_sha256=fit_sha_a,
        eval_results_dir=res_dir,
        eval_candidates_dir=cand_dir,
    )
    pre_sha_a = str(freeze_a["pre_eval_freeze_sha256"])
    sel_sha_a = str(freeze_a["selected_weights_and_readouts_sha256"])

    held_out_eval_prompt = (
        "def unique_quarantined_humaneval_benchmark_fn(xs): return [v * v - 3 for v in xs]"
    )
    vis_idents = build_vision_eval_item_identities("v1_fine", [eval_img_0, eval_img_1])
    eval_payload = {
        "coding_harness_audit": {},
        "d_eval_item_manifest_sha256": "e" * 64,
        "d_eval_llm_640": [
            {
                "item_id": "HumanEval-OfficialCheck-64:0",
                "pillar": "coding",
                "prompt": held_out_eval_prompt,
                "raw_quarantine_text": held_out_eval_prompt,
                "sub_benchmark": "HumanEval-OfficialCheck-64",
            }
        ],
        "d_eval_vision": {
            "v1_fine": (
                torch.stack(
                    [
                        torch.from_numpy(eval_img_0).permute(2, 0, 1).float() / 255.0,
                        torch.from_numpy(eval_img_1).permute(2, 0, 1).float() / 255.0,
                    ]
                ),
                torch.tensor([4, 99], dtype=torch.long),
            )
        },
        "d_eval_vision_item_identities": {"v1_fine": vis_idents},
        "d_eval_vision_u8": {"v1_fine": [eval_img_0, eval_img_1]},
        "firewall_audit": {"pre_eval_freeze_sha256": pre_sha_a},
        "quarantined_texts": [held_out_eval_prompt],
    }
    eval_meta_a = save_hash_verified_split_cache(
        eval_payload,
        eval_dir / "eval_splits.pt",
        eval_dir / "eval_splits_meta.json",
        split_role="eval_only",
        dataset_revisions=eval_revs,
        ordered_item_ids=["HumanEval-OfficialCheck-64:0"],
        extra_meta={"pre_eval_freeze_sha256": pre_sha_a},
    )
    eval_sha_a = str(eval_meta_a["content_sha256"])

    # Cold/first load under Freeze A + write 4-tuple bound eval_candidates & Vision eval_results
    loaded_a1 = _prepare_stage1b_eval_only_splits(None, stage_dir)
    assert loaded_a1["firewall_audit"]["d_kl_overlaps"] == 0
    assert loaded_a1["firewall_audit"]["fit_bank_sha256"] == fit_sha_a
    assert loaded_a1["firewall_audit"]["eval_bank_sha256"] == eval_sha_a
    assert (
        loaded_a1["firewall_audit"]["selected_weights_and_readouts_sha256"] == sel_sha_a
    )
    assert loaded_a1["firewall_audit"]["pre_eval_freeze_sha256"] == pre_sha_a

    # Vision per-item records using frozen anchor head (0 Wave-3 readout fitting!)
    vis_preds = predict_with_frozen_vision_readout_head(
        torch.randn((2, 10), dtype=torch.float64), frozen_anchor_head
    )
    vis_records = build_vision_arm_item_records(
        domain_name="v1_fine",
        item_identities=vis_idents,
        raw_gold_labels=torch.tensor([4, 99], dtype=torch.long),
        pred_labels=vis_preds,
        frozen_head_doc=frozen_anchor_head,
        per_image_corruption_mean_scores=[0.8, 0.4],
    )
    assert len(vis_records) == 2
    assert set(vis_records[0].keys()) >= {
        "clean_correct",
        "corruption_mean_score",
        "dhash64",
        "domain",
        "gold_train_mapped_label",
        "image_sha256",
        "item_id",
        "pred_label",
    }
    assert vis_records[0]["gold_train_mapped_label"] == 1  # label 4 -> train idx 1
    assert vis_records[1]["gold_train_mapped_label"] == -1  # unseen test label 99 -> -1

    write_idempotent_eval_arm_receipt(
        res_dir,
        arm_id="vision_anchor:google/vit-base-patch16-224",
        pre_eval_freeze_sha256=pre_sha_a,
        eval_item_manifest_sha256="e" * 64,
        fit_bank_sha256=fit_sha_a,
        eval_bank_sha256=eval_sha_a,
        selected_weights_and_readouts_sha256=sel_sha_a,
        per_item_results=[(r["item_id"], r["clean_correct"]) for r in vis_records],
        vision_item_records=vis_records,
        summary_metrics={"v1_fine": 0.5},
    )
    write_idempotent_eval_candidates_receipt(
        cand_dir,
        arm_id="rega_1p5b:hyper_tangent_bf16",
        candidate_bundle={
            "coding_judge_jobs": [],
            "nonexec_item_results": [
                {"item_id": "TheoremQA-64:theoremqa_000", "score": 1.0}
            ],
            "ordered_item_ids": ["TheoremQA-64:theoremqa_000"],
        },
        pre_eval_freeze_sha256=pre_sha_a,
        eval_item_manifest_sha256="e" * 64,
        fit_bank_sha256=fit_sha_a,
        eval_bank_sha256=eval_sha_a,
        selected_weights_and_readouts_sha256=sel_sha_a,
    )

    # (b) Same-freeze retry (Freeze A) -> verified hits across eval_splits, eval_candidates, eval_results
    loaded_a2 = _prepare_stage1b_eval_only_splits(None, stage_dir)
    assert loaded_a2["firewall_audit"]["pre_eval_freeze_sha256"] == pre_sha_a
    hit_cand = try_load_verified_eval_candidates_receipt(
        cand_dir,
        arm_id="rega_1p5b:hyper_tangent_bf16",
        expected_pre_eval_freeze_sha256=pre_sha_a,
        expected_eval_item_manifest_sha256="e" * 64,
        expected_fit_bank_sha256=fit_sha_a,
        expected_eval_bank_sha256=eval_sha_a,
        expected_selected_weights_and_readouts_sha256=sel_sha_a,
    )
    hit_arm = try_load_verified_eval_arm_receipt(
        res_dir,
        arm_id="vision_anchor:google/vit-base-patch16-224",
        expected_pre_eval_freeze_sha256=pre_sha_a,
        expected_eval_item_manifest_sha256="e" * 64,
        expected_fit_bank_sha256=fit_sha_a,
        expected_eval_bank_sha256=eval_sha_a,
        expected_selected_weights_and_readouts_sha256=sel_sha_a,
        reject_stale_freeze=True,
    )
    assert hit_cand is not None
    assert hit_arm is not None and len(hit_arm["vision_item_records"]) == 2

    # (c) Change z* -> new Freeze B + inject exact fit/eval overlap while Freeze A's eval_splits.pt
    #     and receipts remain on disk: ALL THREE caches MUST fail closed with RuntimeError!
    contaminated_fit_payload = {
        "d_kl_train_texts": {"coding": [held_out_eval_prompt]},
        "d_kl_val_texts": clean_fit_payload["d_kl_val_texts"],
        "d_kl_vision_u8_for_post_freeze_audit": {"v1_fine": [eval_img_0]},
    }
    fit_meta_b = save_hash_verified_split_cache(
        contaminated_fit_payload,
        fit_dir / "fit_splits.pt",
        fit_dir / "fit_splits_meta.json",
        split_role="fit_only",
        dataset_revisions=fit_revs,
        ordered_item_ids=["fit_0", "fit_1", "fit_vis_0"],
    )
    fit_sha_b = str(fit_meta_b["content_sha256"])
    assert fit_sha_b != fit_sha_a

    # Sealing Freeze B without clearing stale eval_results / eval_candidates is itself blocked!
    with pytest.raises(RuntimeError, match="Temporal freeze violation"):
        write_pre_eval_freeze_manifest(
            freeze_path,
            wave1_shard_bundle_paths=w1_bundles,
            checkpoint_paths_by_id={
                "anchor_heads": anchor_heads_pt,
                "heads": heads_pt,
                "unified": unified_pt,
            },
            selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.75] * 10},
            frozen_vision_head_sha256_by_domain={
                "v1_fine": str(frozen_primary_head["head_sha256"])
            },
            frozen_vision_anchor_head_sha256_by_repo={
                "google/vit-base-patch16-224": {
                    "v1_fine": str(frozen_anchor_head["head_sha256"])
                }
            },
            fit_bank_sha256=fit_sha_b,
            eval_results_dir=res_dir,
            eval_candidates_dir=cand_dir,
        )

    # Even if Freeze B is written directly (simulating a stale volume directory across freezes),
    # _prepare_stage1b_eval_only_splits, eval_candidates, & eval_results ALL fail closed!
    freeze_b = write_pre_eval_freeze_manifest(
        freeze_path,
        wave1_shard_bundle_paths=w1_bundles,
        checkpoint_paths_by_id={
            "anchor_heads": anchor_heads_pt,
            "heads": heads_pt,
            "unified": unified_pt,
        },
        selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.75] * 10},
        frozen_vision_head_sha256_by_domain={
            "v1_fine": str(frozen_primary_head["head_sha256"])
        },
        frozen_vision_anchor_head_sha256_by_repo={
            "google/vit-base-patch16-224": {
                "v1_fine": str(frozen_anchor_head["head_sha256"])
            }
        },
        fit_bank_sha256=fit_sha_b,
    )
    pre_sha_b = str(freeze_b["pre_eval_freeze_sha256"])
    sel_sha_b = str(freeze_b["selected_weights_and_readouts_sha256"])
    assert pre_sha_b != pre_sha_a and sel_sha_b != sel_sha_a

    # 1) _prepare_stage1b_eval_only_splits re-audits fit_splits.pt vs cached eval_splits.pt -> catches overlap!
    with pytest.raises(RuntimeError, match="FIT_EVAL_CONTAMINATION_DETECTED"):
        _prepare_stage1b_eval_only_splits(None, stage_dir)

    # 2) Even if fit_splits.pt is clean under changed z* (Freeze B_clean), stale Freeze-A eval_splits.pt is rejected!
    save_hash_verified_split_cache(
        clean_fit_payload,
        fit_dir / "fit_splits.pt",
        fit_dir / "fit_splits_meta.json",
        split_role="fit_only",
        dataset_revisions=fit_revs,
        ordered_item_ids=["fit_0", "fit_1", "fit_vis_0"],
    )
    freeze_b_clean = write_pre_eval_freeze_manifest(
        freeze_path,
        wave1_shard_bundle_paths=w1_bundles,
        checkpoint_paths_by_id={
            "anchor_heads": anchor_heads_pt,
            "heads": heads_pt,
            "unified": unified_pt,
        },
        selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.75] * 10},
        frozen_vision_head_sha256_by_domain={
            "v1_fine": str(frozen_primary_head["head_sha256"])
        },
        frozen_vision_anchor_head_sha256_by_repo={
            "google/vit-base-patch16-224": {
                "v1_fine": str(frozen_anchor_head["head_sha256"])
            }
        },
        fit_bank_sha256=fit_sha_a,
    )
    with pytest.raises(RuntimeError, match="STALE_FREEZE_EVAL_SPLITS_CACHE_REJECTED"):
        _prepare_stage1b_eval_only_splits(None, stage_dir)

    # 3) eval_candidates & eval_results BOTH reject stale Freeze-A receipts under Freeze B!
    with pytest.raises(RuntimeError, match="EVAL_CACHE_FREEZE_BINDING_MISMATCH"):
        try_load_verified_eval_candidates_receipt(
            cand_dir,
            arm_id="rega_1p5b:hyper_tangent_bf16",
            expected_pre_eval_freeze_sha256=str(freeze_b_clean["pre_eval_freeze_sha256"]),
            expected_eval_item_manifest_sha256="e" * 64,
            expected_fit_bank_sha256=fit_sha_a,
            expected_eval_bank_sha256=eval_sha_a,
            expected_selected_weights_and_readouts_sha256=str(
                freeze_b_clean["selected_weights_and_readouts_sha256"]
            ),
        )
    with pytest.raises(RuntimeError, match="EVAL_CACHE_FREEZE_BINDING_MISMATCH"):
        try_load_verified_eval_arm_receipt(
            res_dir,
            arm_id="vision_anchor:google/vit-base-patch16-224",
            expected_pre_eval_freeze_sha256=str(freeze_b_clean["pre_eval_freeze_sha256"]),
            expected_eval_item_manifest_sha256="e" * 64,
            expected_fit_bank_sha256=fit_sha_a,
            expected_eval_bank_sha256=eval_sha_a,
            expected_selected_weights_and_readouts_sha256=str(
                freeze_b_clean["selected_weights_and_readouts_sha256"]
            ),
            reject_stale_freeze=True,
        )


def test_v14_item3_gold_independent_single_mc_answer_and_theoremqa_identity(
    tmp_path: Path,
) -> None:
    import hashlib
    import inspect

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        build_flagship1_phase1a_manifest_v1_4,
    )

    # 1. Gold-independent single-answer extraction: NO `gold` parameter in signature!
    sig_params = list(inspect.signature(extract_single_multiple_choice_answer).parameters)
    assert "gold" not in sig_params and "gold_letter" not in sig_params

    astra_probe = "I considered (A). Final answer: B"
    assert extract_single_multiple_choice_answer(astra_probe) == "B"
    assert grade_multiple_choice_response(astra_probe, "A") is False
    assert grade_multiple_choice_response(astra_probe, "B") is True

    adversarial_responses = [
        astra_probe,
        "Let us eliminate (A), (B), and (C). Therefore \\boxed{D}.",
        "Option (A) looks plausible, option (B) is close, but the answer is: C.",
        "Reasoning over A, B, C, D:\n(E)",
        "I am torn between (A) and (B).",
        "",
        "None of the equations converge.",
    ]
    for resp_s in adversarial_responses:
        matched_choices = [
            c
            for c in "ABCDEFGHIJ"
            if grade_multiple_choice_response(resp_s, c, num_choices=10)
        ]
        assert len(matched_choices) <= 1, (
            f"Multiple golds matched {resp_s!r}: {matched_choices}"
        )

    # 2. Honest TheoremQA-64 identity everywhere (ZERO gpqa_diamond / GPQA-Diamond-64!)
    assert AA_MIRROR_SUBBENCHMARKS_BY_PILLAR["science_math"] == (
        "TheoremQA-64",
        "MATH-500-64",
        "GSM8K-64",
    )
    assert canonicalize_aa_mirror_subbenchmark_name("theoremqa") == "TheoremQA-64"
    assert canonicalize_aa_mirror_subbenchmark_name("TheoremQA-64") == "TheoremQA-64"
    with pytest.raises(KeyError):
        canonicalize_aa_mirror_subbenchmark_name("gpqa_diamond")
    with pytest.raises(KeyError):
        canonicalize_aa_mirror_subbenchmark_name("GPQA-Diamond-64")

    all_sub_str = json.dumps(AA_MIRROR_SUBBENCHMARKS_BY_PILLAR).lower()
    assert "gpqa_diamond" not in all_sub_str and "gpqa-diamond-64" not in all_sub_str

    repo_root = Path(__file__).resolve().parents[3]
    census_p = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_census.json"
    )
    c_bytes = census_p.read_bytes()
    man_v1_4 = build_flagship1_phase1a_manifest_v1_4(
        json.loads(c_bytes.decode("utf-8")), hashlib.sha256(c_bytes).hexdigest()
    )
    man_str = json.dumps(man_v1_4, sort_keys=True).lower()
    assert "theoremqa-64" in man_str
    assert "gpqa_diamond" not in man_str and "gpqa-diamond-64" not in man_str

    dry_out = run_stage1b_miniature_cpu_dry_run_pipeline(tmp_path / "item3_dry_run")
    rep_txt = Path(dry_out["report_path"]).read_text(encoding="utf-8")
    assert "TheoremQA-64" in rep_txt
    assert "gpqa_diamond" not in rep_txt.lower()
    assert "gpqa-diamond-64" not in rep_txt.lower()

    # Reject any results_doc attempting to smuggle gpqa_diamond into Stage-1 report
    bad_results = copy.deepcopy(dry_out["results_doc"])
    bad_results["legacy_leak"] = "GPQA-Diamond-64"
    with pytest.raises(ValueError, match="GPQA-Diamond-64"):
        render_and_verify_flagship1_stage1_report(bad_results, dry_out["atlas_doc"])


def test_v14_item4_bf16_post_cast_underflow_lora_noop_exclusion() -> None:
    import hashlib
    import math

    from transformers import AutoModelForCausalLM, Qwen2Config

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        build_flagship1_phase1a_manifest_v1_4,
        collect_mandatory_stage1b_repo_ids_stdlib,
    )

    # Astra's exact BF16 all-one base fixture: ulp(1.0) = 2^-7 = 0.0078125 in BF16.
    # A valid 1-pair LoRA with intended FP32 Frobenius norm 0.003 has per-entry delta
    # 0.003 / 16 = 0.0001875 < 0.5 * ulp(1.0), rounding to exact 0.0 in BF16!
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    bf16_subj = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in bf16_subj.parameters():
            p.fill_(1.0)

    probe_toks = torch.tensor([[1, 4, 7, 9], [2, 5, 8, 11]], dtype=torch.long)

    def _behav_fn(m: torch.nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(m(probe_toks).logits[:, -1, :].to(torch.float64), dim=-1)

    # ||B @ A||_F = sqrt(16 * 16 * (val^2)^2) = 16 * val^2 = 0.003 -> val = sqrt(0.003 / 16)
    val = math.sqrt(0.003 / 16.0)
    underflow_lora = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": (
            torch.full((1, 16), val, dtype=torch.float32)
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight": (
            torch.full((16, 1), val, dtype=torch.float32)
        ),
    }
    audit_noop, restore_noop = apply_and_audit_peft_lora_on_subject(
        bf16_subj,
        underflow_lora,
        {"lora_alpha": 1, "r": 1},
        behavioral_eval_fn=_behav_fn,
    )
    assert audit_noop["applied_pair_count"] == 1
    assert abs(audit_noop["intended_fp32_weight_delta_fro_norm"] - 0.003) < 1e-6
    assert audit_noop["realized_post_cast_weight_delta_fro_norm"] == 0.0
    assert audit_noop["realized_behavioral_max_prob_shift"] == 0.0
    assert audit_noop["disposition"] == "REALIZED_POST_CAST_NOOP_EXCLUDED"
    assert audit_noop["included_in_effect_coverage"] is False
    restore_noop()

    # Verify 199-node Atlas reconciliation excludes REALIZED_POST_CAST_NOOP_EXCLUDED from
    # positive LoRA effect coverage while keeping all 199 nodes accounted for!
    repo_root = Path(__file__).resolve().parents[3]
    census_p = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_census.json"
    )
    c_bytes = census_p.read_bytes()
    man_v1_4 = build_flagship1_phase1a_manifest_v1_4(
        json.loads(c_bytes.decode("utf-8")), hashlib.sha256(c_bytes).hexdigest()
    )
    sched_ids = enumerate_scheduled_stage1_atlas_node_ids(man_v1_4)
    mandatory_ids = sorted(collect_mandatory_stage1b_repo_ids_stdlib(man_v1_4))
    lora_ids = [nid for nid in sched_ids if nid.startswith("lora:")]
    noop_lora_id = lora_ids[0]

    def _mk_sensed(nid: str, *, noop: bool = False) -> dict[str, object]:
        rec: dict[str, object] = {"node_id": nid, "z": [0.1] * BEHAVIORAL_Z_DIM}
        if nid.startswith("lora:"):
            rec["lora_binding_audit"] = (
                dict(audit_noop)
                if noop
                else {
                    "applied_pair_count": 4,
                    "disposition": "MEASURED_END_TO_END",
                    "included_in_effect_coverage": True,
                    "intended_fp32_weight_delta_fro_norm": 0.42,
                    "realized_behavioral_max_prob_shift": 0.035,
                    "realized_post_cast_weight_delta_fro_norm": 0.41,
                    "total_weight_delta_fro_norm": 0.41,
                }
            )
        return rec

    # Smuggling a post-cast noop LoRA into measured sensed_records MUST fail closed!
    with pytest.raises(RuntimeError, match="REALIZED_POST_CAST_NOOP_EXCLUDED"):
        reconcile_scheduled_vs_sensed_atlas_nodes(
            man_v1_4,
            [_mk_sensed(nid, noop=(nid == noop_lora_id)) for nid in sched_ids],
            mandatory_node_ids=mandatory_ids,
        )

    # Routing it to explicit_dispositions accounts for 199/199 and excludes it from effect coverage!
    sensed_clean = [_mk_sensed(nid) for nid in sched_ids if nid != noop_lora_id]
    rec_clean = reconcile_scheduled_vs_sensed_atlas_nodes(
        man_v1_4,
        sensed_clean,
        [
            {
                "disposition": "REALIZED_POST_CAST_NOOP_EXCLUDED",
                "error_reason": "BF16 post-cast underflow noop",
                "node_id": noop_lora_id,
            }
        ],
        mandatory_node_ids=mandatory_ids,
    )
    assert rec_clean["scheduled_total_count"] == 199
    assert rec_clean["measured_end_to_end_count"] == 198
    assert rec_clean["realized_post_cast_noop_excluded_count"] == 1
    assert rec_clean["realized_post_cast_noop_excluded_ids"] == [noop_lora_id]
    assert noop_lora_id not in rec_clean["effective_nonzero_lora_nodes"]
    assert rec_clean["effective_nonzero_lora_count"] == len(lora_ids) - 1


def test_v14_item5_lineage_grouped_fold_local_qr_pivot_invariance() -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261405)
    # 16 models across 4 lineages (each lineage groups base + finetune + quant + LoRA)
    lineage_groups = [
        "lineage:qwen2.5-1.5b",
        "lineage:qwen2.5-1.5b",
        "lineage:qwen2.5-1.5b",
        "lineage:qwen2.5-1.5b",
        "lineage:qwen3-1.7b",
        "lineage:qwen3-1.7b",
        "lineage:qwen3-1.7b",
        "lineage:qwen3-1.7b",
        "lineage:llama-3.2-1b",
        "lineage:llama-3.2-1b",
        "lineage:llama-3.2-1b",
        "lineage:llama-3.2-1b",
        "lineage:smollm2-1.7b",
        "lineage:smollm2-1.7b",
        "lineage:smollm2-1.7b",
        "lineage:smollm2-1.7b",
    ]
    r_clean = torch.randn((16, 48), generator=gen, dtype=torch.float64)
    z_clean = (
        r_clean[:, :10] * 0.4
        + 0.05 * torch.randn((16, 10), generator=gen, dtype=torch.float64)
    )

    out_clean = analyze_continuous_spectrum_and_qr_probe_leverage(
        r_clean,
        z_matrix=z_clean,
        lineage_group_ids=lineage_groups,
        subset_budgets=(4, 8),
        n_random_trials=3,
        seed=20261405,
    )
    assert (
        out_clean["transductive_full_atlas_spectrum_and_qr"]["mode"]
        == "transductive_descriptive_only"
    )
    pred_clean = out_clean["predictive_lineage_holdout_real_model_subpacket_transfer"]
    assert pred_clean["mode"] == "strictly_fold_local_out_of_lineage_predictive"
    assert pred_clean["test_fold_pivot_or_centering_leakage_count"] == 0
    assert pred_clean["num_lineage_folds"] == 4

    # Arbitrarily corrupt ALL held-out rows of target lineage `lineage:qwen2.5-1.5b`
    held_lineage = "lineage:qwen2.5-1.5b"
    r_corrupt = r_clean.clone()
    z_corrupt = z_clean.clone()
    for idx, grp in enumerate(lineage_groups):
        if grp == held_lineage:
            r_corrupt[idx] = r_corrupt[idx] * -1000.0 + 9999.0
            z_corrupt[idx] = z_corrupt[idx] * -500.0 - 7777.0

    out_corrupt = analyze_continuous_spectrum_and_qr_probe_leverage(
        r_corrupt,
        z_matrix=z_corrupt,
        lineage_group_ids=lineage_groups,
        subset_budgets=(4, 8),
        n_random_trials=3,
        seed=20261405,
    )
    pred_corrupt = out_corrupt["predictive_lineage_holdout_real_model_subpacket_transfer"]

    # Fold-local QR pivots, train_mean, train_std, and ridge W_fold MUST be 100% bit-for-bit identical!
    for b_key in ("4", "8"):
        f_clean = pred_clean["budgets"][b_key]["per_fold_models"][held_lineage]
        f_corrupt = pred_corrupt["budgets"][b_key]["per_fold_models"][held_lineage]
        assert f_clean["fold_qr_pivots"] == f_corrupt["fold_qr_pivots"]
        assert f_clean["train_mean"] == f_corrupt["train_mean"]
        assert f_clean["train_mean_full"] == f_corrupt["train_mean_full"]
        assert f_clean["train_std"] == f_corrupt["train_std"]
        assert f_clean["train_std_full"] == f_corrupt["train_std_full"]
        assert f_clean["w_fold"] == f_corrupt["w_fold"]


def test_v14_item6_microbatched_152k_vocab_streamed_logprob_and_tensor_byte_budget() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        _teacher_forced_continuation_logprobs,
    )

    class _Vocab152kTinySubject(torch.nn.Module):
        def __init__(self, vocab_size: int = 151_936, d_model: int = 8) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, d_model)
            self.head = torch.nn.Linear(d_model, vocab_size, bias=False)
            self.head.weight = self.emb.weight
            self.seen_batch_sizes: list[int] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            _ = attention_mask
            self.seen_batch_sizes.append(int(input_ids.shape[0]))
            return self.head(self.emb(input_ids))

    class _ForbidLargeFP64AllocMode(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.large_fp64_allocations = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            _ = types
            out = func(*args, **(kwargs or {}))
            tensors = out if isinstance(out, (tuple, list)) else (out,)
            for t in tensors:
                if (
                    isinstance(t, torch.Tensor)
                    and t.dtype == torch.float64
                    and t.numel() >= 151_936
                ):
                    self.large_fp64_allocations += 1
            return out

    torch.manual_seed(20261406)
    subj_152k = _Vocab152kTinySubject(vocab_size=151_936, d_model=8).to(torch.bfloat16).eval()
    probes_10 = build_disjoint_keyed_text_probe_suite()[:10]
    prompts = [p.prompt for p in probes_10]
    conts = [p.reference_continuation for p in probes_10]

    with _ForbidLargeFP64AllocMode() as alloc_guard:
        streamed_lp = _teacher_forced_continuation_logprobs(
            subj_152k,
            None,
            prompts,
            conts,
            device=torch.device("cpu"),
            micro_batch_size=8,
        )
    # 10 sequences MUST execute in microbatches of [8, 2], with ZERO >=152k-element FP64 tensors!
    assert subj_152k.seen_batch_sizes == [8, 2]
    assert alloc_guard.large_fp64_allocations == 0
    assert streamed_lp.dtype == torch.float64 and tuple(streamed_lp.shape) == (10,)

    # Even when caller passes batch_size=64 to encode_hf_subject_keyed_behavioral_packet,
    # forward passes are clamped strictly to <= 8!
    subj_152k.seen_batch_sizes.clear()
    with _ForbidLargeFP64AllocMode() as pkt_alloc_guard:
        pkt = encode_hf_subject_keyed_behavioral_packet(
            subj_152k,
            modality="causal_llm",
            text_probes=probes_10,
            batch_size=64,
            micro_batch_size=8,
        )
    assert all(bs <= 8 for bs in subj_152k.seen_batch_sizes)
    assert pkt_alloc_guard.large_fp64_allocations == 0
    assert torch.isfinite(pkt["z_universal"]).all()

    # Exact FP64 log_softmax parity check on small vocab
    subj_ref = _Vocab152kTinySubject(vocab_size=256, d_model=12).to(torch.float32).eval()
    lp_fast = _teacher_forced_continuation_logprobs(
        subj_ref,
        None,
        prompts[:5],
        conts[:5],
        device=torch.device("cpu"),
        micro_batch_size=2,
    )
    lp_single = _teacher_forced_continuation_logprobs(
        subj_ref,
        None,
        prompts[:5],
        conts[:5],
        device=torch.device("cpu"),
        micro_batch_size=8,
    )
    assert float((lp_fast - lp_single).abs().max().item()) < 1e-6

    # Verify exact analytical 151,936-vocab tensor-byte & wall-clock audit
    mem = audit_stage1b_memory_and_time_estimates()
    acct = mem["microbatch_152k_vocab_tensor_byte_accounting"]
    assert acct["vocab_size"] == 151_936
    assert acct["seq_len"] == 80
    assert acct["micro_batch_size"] == 8
    assert abs(acct["bf16_weights_cuda_gib"] - 3.310085) < 1e-3
    assert abs(acct["bf16_logits_gib"] - 0.181122) < 1e-4
    assert abs(acct["fp32_fused_cross_entropy_slice_gib"] - 0.362244) < 1e-4
    assert abs(acct["logits_plus_fp32_ce_total_gib"] - 0.543366) < 1e-4
    assert acct["fp64_full_vocab_tensor_bytes"] == 0
    assert acct["retained_previous_call_logprobs_bytes"] == 0
    assert acct["two_1p78b_models_co_resident_on_cuda"] is False
    assert acct["peak_cuda_vram_total_gib"] <= 5.2
    assert acct["peak_host_ram_total_gib"] <= 8.2
    assert mem["all_gpu_shards_within_2250s_estimate"] is True
    assert mem["all_shards_within_3600s_timeout"] is True


def test_v14_item7_published_modal_resource_rate_reservation_gate(
    tmp_path: Path,
) -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        FLAGSHIP1_STAGE1B_REQUIRED_RESERVATION_USD,
        FLAGSHIP1_STUDY_ID,
        bind_and_verify_authoritative_stage1b_reservation,
        compute_stage1b_total_worst_case_reservation_usd,
        verify_flagship1_driver_ast_and_phase1b_gate,
    )
    from model_zoo.muat_lib.harness.billing_guard import (
        BillingCapExceededError,
        ProjectBillingGuard,
    )

    assert FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR == 1.185984
    assert FLAGSHIP1_STAGE1B_REQUIRED_RESERVATION_USD == 7.60

    res = compute_stage1b_total_worst_case_reservation_usd()
    assert res["wave12_fit_l4_workers_reservation_usd"] == 4.9020672
    assert res["wave3_eval_l4_workers_reservation_usd"] == 2.4905664
    assert res["l4_gpu_workers_reservation_usd"] == 7.3926336
    assert res["isolated_cpu_judge_reservation_usd"] == 0.16
    assert res["exact_published_resource_upper_bound_usd"] == 7.5526336
    assert res["required_authoritative_reservation_usd"] == 7.60
    assert res["total_stage1b_reservation_usd"] == 7.60
    assert (
        res["required_authoritative_reservation_usd"]
        >= res["exact_published_resource_upper_bound_usd"]
    )

    # $7.097500, $7.350000, and unrounded $7.5526336 (< $7.600000 required) MUST fail closed!
    for idx, under_val in enumerate((7.0975, 7.35, 7.5526336)):
        f_under = tmp_path / f"under_{idx}.json"
        f_under.write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "app_id": "",
                            "container_overhead_sec": 30.0,
                            "entry_id": f"under_entry:{idx}",
                            "metered_upper_usd": None,
                            "n_workers": 7,
                            "rate_usd_per_hr": 1.185984,
                            "reserved_upper_bound_usd": under_val,
                            "stage": "flagship1_stage1b",
                            "status": "RESERVED",
                            "study_id": FLAGSHIP1_STUDY_ID,
                            "timeout_sec": 3600,
                        }
                    ],
                    "global_project_cap_usd": 50.0,
                    "provider_settled_apps": {},
                    "schema_version": "muat_shared_billing_registry_v2",
                    "study_subcaps_usd": {FLAGSHIP1_STUDY_ID: 16.5},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(BillingCapExceededError, match="Under-reserved"):
            bind_and_verify_authoritative_stage1b_reservation(
                ProjectBillingGuard(f_under),
                entry_id=f"under_entry:{idx}",
                app_id=f"ap-Under{idx}",
            )

    f_ok = tmp_path / "ok_760.json"
    f_ok.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "app_id": "",
                        "container_overhead_sec": 30.0,
                        "entry_id": "stage1b_v1_10_ok:001",
                        "metered_upper_usd": None,
                        "n_workers": 7,
                        "rate_usd_per_hr": 1.185984,
                        "reserved_upper_bound_usd": 7.60,
                        "stage": "flagship1_stage1b_v1_10",
                        "status": "RESERVED",
                        "study_id": FLAGSHIP1_STUDY_ID,
                        "timeout_sec": 3600,
                    }
                ],
                "global_project_cap_usd": 50.0,
                "provider_settled_apps": {},
                "schema_version": "muat_shared_billing_registry_v2",
                "study_subcaps_usd": {FLAGSHIP1_STUDY_ID: 16.5},
            }
        ),
        encoding="utf-8",
    )
    bound = bind_and_verify_authoritative_stage1b_reservation(
        ProjectBillingGuard(f_ok),
        entry_id="stage1b_v1_10_ok:001",
        app_id="ap-Valid760",
    )
    assert bound["reserved_upper_bound_usd"] == 7.60
    assert bound["app_id"] == "ap-Valid760"

    ast_meta = verify_flagship1_driver_ast_and_phase1b_gate()
    assert ast_meta["phase1b_l4_resource_rate_usd_per_hr"] == 1.185984
    assert ast_meta["phase1b_exact_published_resource_upper_bound_usd"] == 7.5526336
    assert ast_meta["phase1b_required_authoritative_reservation_usd"] == 7.60
    assert ast_meta["gpu_worker_code_exec_calls_found"] == 0
    assert ast_meta["isolated_cpu_judge_ast_verified"] is True
    assert ast_meta["hf_hub_upload_calls_found"] == 0


# ==============================================================================
# v1.5 Release-Closure Direct Production-Path Pytest Proofs (Items 1..5)
# ==============================================================================


def test_v15_item1_wave1_shard_bundles_bound_into_pre_eval_freeze_and_cache_invalidation(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261501)
    stage_dir = tmp_path / "stage1b"
    ckpt_dir = tmp_path / "checkpoints"
    cand_dir = stage_dir / "eval_candidates"
    res_dir = stage_dir / "eval_results"
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_q = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1).to(torch.float32)
    sp1 = copy.deepcopy(base_q)
    sp2 = copy.deepcopy(base_q)
    with torch.no_grad():
        sp1.layers[0].q_proj.weight.add_(0.25)
        sp2.layers[0].q_proj.weight.add_(-0.15)
    descs = discover_adapted_subject_modules(
        base_q, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    tgts_1 = extract_full_weight_specialist_balanced_targets(sp1, base_q, descs, rank=4)
    tgts_2 = extract_full_weight_specialist_balanced_targets(sp2, base_q, descs, rank=4)
    frames_a = build_trained_backbone_skill_tangent_frames(
        base_q, descs, [tgts_1, tgts_2], basis_k=8, r_each=4
    )
    merge_factors_a = compute_streamed_merging_baseline_factors(
        base_q,
        [sp1, sp2],
        descs,
        balanced_targets_by_specialist=[tgts_1, tgts_2],
        rank=16,
    )

    sh0_pt = stage_dir / "shard0_atlas.pt"
    sh1_pt = stage_dir / "shard1_sub1b_vis.pt"
    sh2_pt = stage_dir / "shard2_1b_1_7b.pt"
    unified_pt = ckpt_dir / "unified_hyper_tangent_v1.pt"
    torch.save({"atlas_records": [{"node_id": "n0", "z": [0.1] * 10}]}, sh0_pt)
    torch.save({"vision_bundle": {"frames": {}}}, sh1_pt)
    torch.save(
        {
            "q15_bundle": {
                "descriptors": descs,
                "frames_regime_a": frames_a,
                "merging_baseline_factors": merge_factors_a,
                "targets_by_specialist": {"sp1": tgts_1, "sp2": tgts_2},
            }
        },
        sh2_pt,
    )
    torch.save({"z_star_15": torch.zeros(10)}, unified_pt)

    freeze_path = stage_dir / "pre_eval_freeze_manifest.json"
    # Omitting any mandatory Wave-1 shard bundle MUST fail closed!
    with pytest.raises(RuntimeError, match="mandatory Wave-1 shard bundles"):
        write_pre_eval_freeze_manifest(
            freeze_path,
            wave1_shard_bundle_paths={"shard0_atlas": sh0_pt, "shard1_sub1b_vis": sh1_pt},
            checkpoint_paths_by_id={"unified": unified_pt},
            selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.1] * 10},
        )

    w1_paths = {
        "shard0_atlas": sh0_pt,
        "shard1_sub1b_vis": sh1_pt,
        "shard2_1b_1_7b": sh2_pt,
    }
    freeze_a = write_pre_eval_freeze_manifest(
        freeze_path,
        wave1_shard_bundle_paths=w1_paths,
        checkpoint_paths_by_id={"unified": unified_pt},
        selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.1] * 10},
        fit_bank_sha256="f" * 64,
        eval_results_dir=res_dir,
        eval_candidates_dir=cand_dir,
    )
    assert set(freeze_a["wave1_shard_bundle_sha256s"].keys()) == {
        "shard0_atlas",
        "shard1_sub1b_vis",
        "shard2_1b_1_7b",
    }
    ver_a = verify_pre_eval_freeze_manifest(freeze_path)
    assert ver_a["pre_eval_freeze_sha256"] == freeze_a["pre_eval_freeze_sha256"]

    # Materialize Task Arithmetic merged subject under Freeze A
    ta_subject_a = materialize_merged_full_weight_subject(
        base_q, merge_factors_a["task_arithmetic"], descs
    )
    arm_mat_a = compute_arm_materialized_digest_sha256(ta_subject_a)
    orig_sh2_bytes = sh2_pt.read_bytes()

    # Mutate specialist sp1 by +2.0 so Task Arithmetic merged weight shifts by +1.0!
    sp1_mut = copy.deepcopy(sp1)
    with torch.no_grad():
        sp1_mut.layers[0].q_proj.weight.add_(2.0)
    tgts_1_mut = extract_full_weight_specialist_balanced_targets(
        sp1_mut, base_q, descs, rank=4
    )
    merge_factors_b = compute_streamed_merging_baseline_factors(
        base_q,
        [sp1_mut, sp2],
        descs,
        balanced_targets_by_specialist=[tgts_1_mut, tgts_2],
        rank=16,
    )
    ta_subject_b = materialize_merged_full_weight_subject(
        base_q, merge_factors_b["task_arithmetic"], descs
    )
    weight_diff = float(
        (ta_subject_b.layers[0].q_proj.weight - ta_subject_a.layers[0].q_proj.weight)
        .abs()
        .max()
        .item()
    )
    assert abs(weight_diff - 1.0) < 1e-5
    arm_mat_b = compute_arm_materialized_digest_sha256(ta_subject_b)
    assert arm_mat_b != arm_mat_a

    # (a) Cold Load Tamper: mutate shard2_1b_1_7b.pt on disk WITHOUT re-freezing ->
    #     verify_pre_eval_freeze_manifest immediately raises RuntimeError before loading/scoring!
    torch.save(
        {
            "q15_bundle": {
                "descriptors": descs,
                "frames_regime_a": frames_a,
                "merging_baseline_factors": merge_factors_b,
                "targets_by_specialist": {"sp1": tgts_1_mut, "sp2": tgts_2},
            }
        },
        sh2_pt,
    )
    with pytest.raises(RuntimeError, match="Wave-1 shard bundle drift detected"):
        verify_pre_eval_freeze_manifest(freeze_path)

    # (b) Populated Cache Replay: restore shard2 under Freeze A, populate eval_candidates & eval_results,
    #     then mutate shard2 both without re-freezing AND with a fresh Freeze B!
    sh2_pt.write_bytes(orig_sh2_bytes)
    assert (
        verify_pre_eval_freeze_manifest(freeze_path)["pre_eval_freeze_sha256"]
        == freeze_a["pre_eval_freeze_sha256"]
    )
    pre_a = str(freeze_a["pre_eval_freeze_sha256"])
    sel_a = str(freeze_a["selected_weights_and_readouts_sha256"])
    fit_sha = "f" * 64
    eval_sha = "e" * 64
    man_sha = "d" * 64

    write_idempotent_eval_candidates_receipt(
        cand_dir,
        arm_id="rega_1p5b:task_arithmetic",
        candidate_bundle={
            "coding_judge_jobs": [],
            "nonexec_item_results": [{"item_id": "MMLU-Pro-64:0", "score": 1.0}],
            "ordered_item_ids": ["MMLU-Pro-64:0"],
        },
        pre_eval_freeze_sha256=pre_a,
        eval_item_manifest_sha256=man_sha,
        fit_bank_sha256=fit_sha,
        eval_bank_sha256=eval_sha,
        selected_weights_and_readouts_sha256=sel_a,
        arm_materialized_digest_sha256=arm_mat_a,
    )
    write_idempotent_eval_arm_receipt(
        res_dir,
        arm_id="rega_1p5b:task_arithmetic",
        pre_eval_freeze_sha256=pre_a,
        eval_item_manifest_sha256=man_sha,
        fit_bank_sha256=fit_sha,
        eval_bank_sha256=eval_sha,
        selected_weights_and_readouts_sha256=sel_a,
        arm_materialized_digest_sha256=arm_mat_a,
        per_item_results=[("MMLU-Pro-64:0", 1.0)],
    )

    # Warm hit succeeds when shard2 + freeze + arm_materialized_digest_sha256 are intact
    assert (
        try_load_verified_eval_candidates_receipt(
            cand_dir,
            arm_id="rega_1p5b:task_arithmetic",
            expected_pre_eval_freeze_sha256=pre_a,
            expected_eval_item_manifest_sha256=man_sha,
            expected_fit_bank_sha256=fit_sha,
            expected_eval_bank_sha256=eval_sha,
            expected_selected_weights_and_readouts_sha256=sel_a,
            expected_arm_materialized_digest_sha256=arm_mat_a,
        )
        is not None
    )

    # Mutate shard2 again while populated caches sit on disk:
    torch.save(
        {
            "q15_bundle": {
                "descriptors": descs,
                "frames_regime_a": frames_a,
                "merging_baseline_factors": merge_factors_b,
                "targets_by_specialist": {"sp1": tgts_1_mut, "sp2": tgts_2},
            }
        },
        sh2_pt,
    )
    # 1) Without re-freezing: top-of-Wave-3 verify_pre_eval_freeze_manifest fails closed!
    with pytest.raises(RuntimeError, match="Wave-1 shard bundle drift detected"):
        verify_pre_eval_freeze_manifest(freeze_path)

    # 2) Per-arm materialized weight digest mismatch ALSO rejects stale cache!
    with pytest.raises(RuntimeError, match="EVAL_CACHE_FREEZE_BINDING_MISMATCH"):
        try_load_verified_eval_candidates_receipt(
            cand_dir,
            arm_id="rega_1p5b:task_arithmetic",
            expected_pre_eval_freeze_sha256=pre_a,
            expected_eval_item_manifest_sha256=man_sha,
            expected_fit_bank_sha256=fit_sha,
            expected_eval_bank_sha256=eval_sha,
            expected_selected_weights_and_readouts_sha256=sel_a,
            expected_arm_materialized_digest_sha256=arm_mat_b,
        )

    # 3) With a fresh Freeze B over mutated shard2: selected_weights_and_readouts_sha256 AND
    #    pre_eval_freeze_sha256 change deterministically, rejecting Freeze A's caches!
    freeze_b = write_pre_eval_freeze_manifest(
        freeze_path,
        wave1_shard_bundle_paths=w1_paths,
        checkpoint_paths_by_id={"unified": unified_pt},
        selected_z_stars_by_backbone={"Qwen/Qwen2.5-1.5B-Instruct": [0.1] * 10},
        fit_bank_sha256=fit_sha,
    )
    pre_b = str(freeze_b["pre_eval_freeze_sha256"])
    sel_b = str(freeze_b["selected_weights_and_readouts_sha256"])
    assert sel_b != sel_a and pre_b != pre_a

    with pytest.raises(RuntimeError, match="EVAL_CACHE_FREEZE_BINDING_MISMATCH"):
        try_load_verified_eval_candidates_receipt(
            cand_dir,
            arm_id="rega_1p5b:task_arithmetic",
            expected_pre_eval_freeze_sha256=pre_b,
            expected_eval_item_manifest_sha256=man_sha,
            expected_fit_bank_sha256=fit_sha,
            expected_eval_bank_sha256=eval_sha,
            expected_selected_weights_and_readouts_sha256=sel_b,
            expected_arm_materialized_digest_sha256=arm_mat_b,
        )
    with pytest.raises(RuntimeError, match="EVAL_CACHE_FREEZE_BINDING_MISMATCH"):
        try_load_verified_eval_arm_receipt(
            res_dir,
            arm_id="rega_1p5b:task_arithmetic",
            expected_pre_eval_freeze_sha256=pre_b,
            expected_eval_item_manifest_sha256=man_sha,
            expected_fit_bank_sha256=fit_sha,
            expected_eval_bank_sha256=eval_sha,
            expected_selected_weights_and_readouts_sha256=sel_b,
            expected_arm_materialized_digest_sha256=arm_mat_b,
            reject_stale_freeze=True,
        )


def test_v15_item2_frozen_hub_parent_component_lineage_zero_cross_fold_edges() -> None:
    import hashlib

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        build_flagship1_phase1a_manifest_v1_5,
    )
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON,
        ANCESTRY_PROVENANCE_VERIFIED,
        PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES,
        PINNED_STAGE1_DECLARED_HUB_LORA_EDGES,
    )

    repo_root = Path(__file__).resolve().parents[3]
    census_p = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_census.json"
    )
    c_bytes = census_p.read_bytes()
    man_v1_5 = build_flagship1_phase1a_manifest_v1_5(
        json.loads(c_bytes.decode("utf-8")), hashlib.sha256(c_bytes).hexdigest()
    )
    lineage_map = build_frozen_stage1_lineage_component_map(man_v1_5)
    comp = lineage_map["component_id_by_node_id"]
    prov = lineage_map["ancestry_provenance_by_node_id"]
    sched_ids = set(enumerate_scheduled_stage1_atlas_node_ids(man_v1_5))

    assert len(sched_ids) == 199
    assert sched_ids.issubset(comp.keys())
    assert lineage_map["scheduled_stage1_node_count"] == 199
    assert lineage_map["verified_ancestry_node_count"] == 197
    assert len(PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES) == 54
    assert len(PINNED_STAGE1_DECLARED_HUB_LORA_EDGES) == 26
    prec_edges = [
        (str(pn["base_repo_id"]), str(pn["node_id"]))
        for pn in man_v1_5["stage1_precision_trajectory_nodes"]
    ]
    zero_cross = verify_zero_cross_fold_lineage_edges(
        comp,
        precision_variant_edges=prec_edges,
    )
    assert zero_cross["cross_fold_edge_count"] == 0

    # Explicitly verify Astra's named cross-fold pairs + all 17 former heuristic-crossing Hub edges!
    assert comp["Qwen/Qwen2.5-1.5B-Instruct"] == comp["katanemo/Arch-Router-1.5B"]
    assert (
        comp["Qwen/Qwen2.5-1.5B-Instruct"]
        == comp["deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"]
    )
    assert comp["Qwen/Qwen3-0.6B"] == comp["jinaai/jina-reranker-v3"]
    assert (
        comp["google/bert_uncased_L-2_H-128_A-2"]
        == comp["prajjwal1/bert-tiny"]
        == comp["lindeberg/tiny-bert-sst2-distilled"]
        == comp["xuancoblab2023/tiny-bert-sst2-distilled"]
        == comp["marklkelly/bert-tiny-injection-detector"]
    )
    for parent_id, child_id in PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES:
        assert comp[parent_id] == comp[child_id], f"{parent_id} != {child_id}"
    for base_id, lora_id in PINNED_STAGE1_DECLARED_HUB_LORA_EDGES:
        assert comp[base_id] == comp[lora_id], f"{base_id} != {lora_id}"

    # Tampering even 1 parent->child component assignment MUST fail closed!
    bad_comp = dict(comp)
    bad_comp["katanemo/Arch-Router-1.5B"] = "lineage_component:tampered_split"
    with pytest.raises(ValueError, match="Cross-fold parent->child"):
        verify_zero_cross_fold_lineage_edges(bad_comp)

    # Explicit unknown-ancestry singleton disclosure + verified-ancestry-only QR transfer
    assert lineage_map["undeclared_ancestry_singleton_count"] == 2
    assert set(lineage_map["undeclared_ancestry_singleton_node_ids"]) == {
        "WinKawaks/vit-small-patch16-224",
        "WinKawaks/vit-tiny-patch16-224",
    }
    assert (
        sum(1 for nid in sched_ids if prov[nid] == ANCESTRY_PROVENANCE_VERIFIED)
        == 197
    )
    assert (
        sum(
            1
            for nid in sched_ids
            if prov[nid] == ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
        )
        == 2
    )

    gen = torch.Generator(device="cpu").manual_seed(20261502)
    sample_nodes = [
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "katanemo/Arch-Router-1.5B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "Qwen/Qwen3-0.6B-Base",
        "Qwen/Qwen3-0.6B",
        "jinaai/jina-reranker-v3",
        "google/bert_uncased_L-2_H-128_A-2",
        "lindeberg/tiny-bert-sst2-distilled",
        "xuancoblab2023/tiny-bert-sst2-distilled",
        "WinKawaks/vit-tiny-patch16-224",
        "WinKawaks/vit-small-patch16-224",
    ]
    r_sub = torch.randn((len(sample_nodes), 32), generator=gen, dtype=torch.float64)
    z_sub = r_sub[:, :10] * 0.35 + 0.02 * torch.randn(
        (len(sample_nodes), 10), generator=gen, dtype=torch.float64
    )
    qr_out = analyze_continuous_spectrum_and_qr_probe_leverage(
        r_sub,
        z_matrix=z_sub,
        lineage_group_ids=[comp[n] for n in sample_nodes],
        ancestry_provenance_flags=[prov[n] for n in sample_nodes],
        subset_budgets=(4, 8),
        n_random_trials=2,
        seed=20261502,
    )
    all_pred = qr_out["predictive_lineage_holdout_real_model_subpacket_transfer"]
    ver_pred = qr_out[
        "predictive_verified_ancestry_only_lineage_holdout_subpacket_transfer"
    ]
    assert qr_out["undeclared_ancestry_singleton_count"] == 2
    assert all_pred["num_lineage_folds"] == 5  # 3 verified components + 2 undeclared singletons
    assert ver_pred["num_lineage_folds"] == 3  # strictly verified-ancestry components only!
    assert ver_pred["verified_ancestry_row_count"] == 10
    assert ver_pred["excluded_undeclared_ancestry_singleton_count"] == 2


def test_v15_item3_lora_full_panel_evaluation_vs_zero_stored_delta_vs_panel_silence() -> None:
    import hashlib
    import math

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        build_flagship1_phase1a_manifest_v1_5,
        collect_mandatory_stage1b_repo_ids_stdlib,
    )

    class _BF16PanelSubject(torch.nn.Module):
        def __init__(self, d_in: int = 16) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(d_in, d_in, bias=False).to(torch.bfloat16)
            with torch.no_grad():
                self.q_proj.weight.fill_(1.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.q_proj(x.to(self.q_proj.weight.dtype))
            # Binary response probability sigmoid(h[:, 0]) in [0, 1]
            return torch.sigmoid(h[:, 0].to(torch.float64))

    subj = _BF16PanelSubject(d_in=16).eval()

    # Build a 256-probe panel where:
    # - Probes 0..255 (except #173) have zero entries on coordinates 14 and 15;
    # - Probe #173 has +1.0 ONLY on coordinate 14 (and -1.0 on coord 0 so base logit == 0.0 -> p_base == 0.5);
    # - Coordinate 15 is identically 0.0 across ALL 256 probes (panel-silent direction!).
    panel_256 = torch.zeros((256, 16), dtype=torch.bfloat16)
    for p_i in range(256):
        if p_i != 173:
            c_idx = p_i % 14
            panel_256[p_i, c_idx] = 1.0
            panel_256[p_i, (c_idx + 1) % 14] = -1.0
    panel_256[173, 0] = -1.0
    panel_256[173, 14] = 1.0

    eval_call_sizes: list[int] = []

    def _full_256_panel_fn(m: torch.nn.Module) -> torch.Tensor:
        with torch.no_grad():
            out = m(panel_256)
            eval_call_sizes.append(int(out.numel()))
            return out

    base_vec_256 = _full_256_panel_fn(subj)
    eval_call_sizes.clear()

    # (i) Case A: 0-pair mismatched LoRA -> REJECTED_ZERO_APPLIED_PAIRS
    mismatched_lora = {
        "base_model.model.nonexistent_proj.lora_A.weight": torch.ones((1, 16)),
        "base_model.model.nonexistent_proj.lora_B.weight": torch.ones((16, 1)),
    }
    aud_zero, restore_zero = apply_and_audit_peft_lora_on_subject(
        subj,
        mismatched_lora,
        {"lora_alpha": 1, "r": 1},
        behavioral_eval_fn=_full_256_panel_fn,
        base_behavioral_vec=base_vec_256,
        raise_on_rejected_zero_pairs=False,
    )
    assert aud_zero["disposition"] == "REJECTED_ZERO_APPLIED_PAIRS"
    assert aud_zero["included_in_stored_weight_edit_count"] is False
    assert aud_zero["included_in_panel_active_effect_coverage"] is False
    restore_zero()

    # (ii) Case B: BF16 all-one base + 0.003-norm LoRA -> REALIZED_POST_CAST_NOOP_EXCLUDED (0.0 stored delta)
    val_uf = math.sqrt(0.003 / 16.0)
    underflow_lora = {
        "base_model.model.q_proj.lora_A.weight": torch.full((1, 16), val_uf),
        "base_model.model.q_proj.lora_B.weight": torch.full((16, 1), val_uf),
    }
    aud_uf, restore_uf = apply_and_audit_peft_lora_on_subject(
        subj,
        underflow_lora,
        {"lora_alpha": 1, "r": 1},
        behavioral_eval_fn=_full_256_panel_fn,
        base_behavioral_vec=base_vec_256,
    )
    assert aud_uf["realized_post_cast_weight_delta_fro_norm"] == 0.0
    assert aud_uf["disposition"] == "REALIZED_POST_CAST_NOOP_EXCLUDED"
    assert aud_uf["included_in_stored_weight_edit_count"] is False
    assert aud_uf["included_in_panel_active_effect_coverage"] is False
    restore_uf()

    # (iii) Case C1: Astra's rank-1 BF16 LoRA (realized_weight_delta == 1.0, 0.0 shift on probes 0..7,
    #       sigmoid(1.0) - sigmoid(0.0) = 0.23105858 > 0.20 shift on probe #173 of the 256-probe panel!)
    a_173 = torch.zeros((1, 16), dtype=torch.float32)
    b_173 = torch.zeros((16, 1), dtype=torch.float32)
    a_173[0, 14] = 1.0
    b_173[0, 0] = 1.0
    lora_probe173 = {
        "base_model.model.q_proj.lora_A.weight": a_173,
        "base_model.model.q_proj.lora_B.weight": b_173,
    }
    eval_call_sizes.clear()
    aud_active, restore_active = apply_and_audit_peft_lora_on_subject(
        subj,
        lora_probe173,
        {"lora_alpha": 1, "r": 1},
        behavioral_eval_fn=_full_256_panel_fn,
        base_behavioral_vec=base_vec_256,
    )
    adapted_vec_active = _full_256_panel_fn(subj)
    # Confirm probes 0..7 indeed had 0.0 shift while probe #173 shifted by ~0.231059!
    assert float((adapted_vec_active[:8] - base_vec_256[:8]).abs().max().item()) == 0.0
    assert abs(float((adapted_vec_active[173] - base_vec_256[173]).abs().item()) - 0.23105858) < 1e-5
    assert eval_call_sizes[0] == 256
    assert aud_active["full_panel_probes_evaluated"] == 256
    assert abs(aud_active["realized_post_cast_weight_delta_fro_norm"] - 1.0) < 1e-6
    assert aud_active["full_panel_max_prob_shift"] > 0.20
    assert aud_active["disposition"] == "MEASURED_END_TO_END"
    assert aud_active["included_in_stored_weight_edit_count"] is True
    assert aud_active["included_in_panel_active_effect_coverage"] is True
    restore_active()

    # (iv) Case C2: Nonzero stored BF16 LoRA (realized_weight_delta == 1.0 on coord 15) orthogonal to
    #      all 256 probes -> MEASURED_NONZERO_WEIGHT_PANEL_SILENT (distinct from post-cast noop!)
    a_orth = torch.zeros((1, 16), dtype=torch.float32)
    b_orth = torch.zeros((16, 1), dtype=torch.float32)
    a_orth[0, 15] = 1.0
    b_orth[0, 0] = 1.0
    lora_silent = {
        "base_model.model.q_proj.lora_A.weight": a_orth,
        "base_model.model.q_proj.lora_B.weight": b_orth,
    }
    aud_silent, restore_silent = apply_and_audit_peft_lora_on_subject(
        subj,
        lora_silent,
        {"lora_alpha": 1, "r": 1},
        behavioral_eval_fn=_full_256_panel_fn,
        base_behavioral_vec=base_vec_256,
    )
    assert aud_silent["full_panel_probes_evaluated"] == 256
    assert abs(aud_silent["realized_post_cast_weight_delta_fro_norm"] - 1.0) < 1e-6
    assert aud_silent["full_panel_max_prob_shift"] == 0.0
    assert aud_silent["disposition"] == "MEASURED_NONZERO_WEIGHT_PANEL_SILENT"
    assert aud_silent["included_in_stored_weight_edit_count"] is True
    assert aud_silent["included_in_panel_active_effect_coverage"] is False
    restore_silent()

    # Verify Atlas reconciliation tracks all 4 LoRA counters distinctly!
    repo_root = Path(__file__).resolve().parents[3]
    c_bytes = (
        repo_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_phase1a_census.json"
    ).read_bytes()
    man_v1_5 = build_flagship1_phase1a_manifest_v1_5(
        json.loads(c_bytes.decode("utf-8")), hashlib.sha256(c_bytes).hexdigest()
    )
    sched_ids = enumerate_scheduled_stage1_atlas_node_ids(man_v1_5)
    mandatory_ids = sorted(collect_mandatory_stage1b_repo_ids_stdlib(man_v1_5))
    lora_ids = [nid for nid in sched_ids if nid.startswith("lora:")]
    l_zero, l_uf, l_silent = lora_ids[0], lora_ids[1], lora_ids[2]
    excluded_3 = {l_zero, l_uf, l_silent}

    sensed_recs = [
        {
            "lora_binding_audit": dict(aud_active) if nid.startswith("lora:") else None,
            "node_id": nid,
            "z": [0.1] * BEHAVIORAL_Z_DIM,
        }
        for nid in sched_ids
        if nid not in excluded_3
    ]
    for r in sensed_recs:
        if r["lora_binding_audit"] is None:
            r.pop("lora_binding_audit")
    rec_4way = reconcile_scheduled_vs_sensed_atlas_nodes(
        man_v1_5,
        sensed_recs,
        [
            {
                "disposition": "REJECTED_ZERO_APPLIED_PAIRS",
                "error_reason": "0 pairs",
                "lora_binding_audit": aud_zero,
                "node_id": l_zero,
            },
            {
                "disposition": "REALIZED_POST_CAST_NOOP_EXCLUDED",
                "error_reason": "0.0 post-cast weight delta",
                "lora_binding_audit": aud_uf,
                "node_id": l_uf,
            },
            {
                "disposition": "MEASURED_NONZERO_WEIGHT_PANEL_SILENT",
                "error_reason": "nonzero weight delta, 0.0 full-256-panel shift",
                "lora_binding_audit": aud_silent,
                "node_id": l_silent,
            },
        ],
        mandatory_node_ids=mandatory_ids,
    )
    assert rec_4way["rejected_zero_applied_pairs_lora_count"] == 1
    assert rec_4way["post_cast_underflow_noop_count"] == 1
    assert rec_4way["panel_silent_nonzero_weight_lora_count"] == 1
    assert rec_4way["panel_active_nonzero_lora_count"] == len(lora_ids) - 3
    assert rec_4way["stored_weight_edit_lora_count"] == len(lora_ids) - 2


def test_v15_item4_mc_parser_rejects_abstentions_and_prose_across_all_gold_keys() -> None:
    abstentions_and_prose = [
        "I don't know.",
        "Answer: I don't know.",
        "Final answer: I cannot determine the answer from the given data.",
        "A careful approach is needed.",
        "Answer: A careful approach is needed.",
        "The answer is a mystery that cannot be resolved here.",
        "I cannot answer this question.",
        "A, B, or C cannot be determined; I abstain.",
        "In this problem, C = 299792458 is the speed of light, not an option, so more info is required.",
        "",
        "None of the above.",
    ]
    for text in abstentions_and_prose:
        assert extract_single_multiple_choice_answer(text, num_choices=10) is None, (
            f"Unexpectedly extracted option from abstention/prose {text!r}"
        )
        for gold in "ABCDEFGHIJ":
            assert grade_multiple_choice_response(text, gold, num_choices=10) is False, (
                f"False-positive MC credit on {text!r} for gold={gold}"
            )

    # Genuine choice representations MUST continue to extract cleanly!
    valid_cases = [
        ("I considered (A). Final answer: B", "B"),
        ("After checking all steps, \\boxed{I}", "I"),
        ("Final answer: A", "A"),
        ("Answer: A.", "A"),
        ("Answer: I.", "I"),
        ("Answer: (G)", "G"),
        ("D", "D"),
        ("(J)", "J"),
        ("[F]", "F"),
        ("Step 1: compute flux.\nH.", "H"),
    ]
    for text, exp_letter in valid_cases:
        assert extract_single_multiple_choice_answer(text, num_choices=10) == exp_letter
        for gold in "ABCDEFGHIJ":
            assert grade_multiple_choice_response(text, gold, num_choices=10) is (
                gold == exp_letter
            )


def test_v15_item5_streamed_24_matrix_probex_dsprobe_no_dense_delta_bank_and_bound_labels() -> None:
    import gc
    import weakref

    from torch.utils._python_dispatch import TorchDispatchMode

    from model_zoo.muat_lib.m2_tokenization_gauge import canonical_balanced_lora_factors

    class _Qwen197MatrixMiniSubject(torch.nn.Module):
        """Exact 197-matrix 2D topology (28 layers x 7 trunk projs = 196 + 1 untied lm_head)."""

        def __init__(self, d_model: int = 16, d_ff: int = 24, n_layers: int = 28) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList()
            for _ in range(n_layers):
                blk = torch.nn.Module()
                blk.self_attn = torch.nn.Module()
                blk.self_attn.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
                blk.self_attn.k_proj = torch.nn.Linear(d_model, d_model, bias=False)
                blk.self_attn.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
                blk.self_attn.o_proj = torch.nn.Linear(d_model, d_model, bias=False)
                blk.mlp = torch.nn.Module()
                blk.mlp.gate_proj = torch.nn.Linear(d_model, d_ff, bias=False)
                blk.mlp.up_proj = torch.nn.Linear(d_model, d_ff, bias=False)
                blk.mlp.down_proj = torch.nn.Linear(d_ff, d_model, bias=False)
                self.layers.append(blk)
            self.lm_head = torch.nn.Linear(d_model, 32, bias=False)

    torch.manual_seed(20261505)
    subj_197 = _Qwen197MatrixMiniSubject().to(torch.bfloat16).eval()
    all_lin = [m for m in subj_197.modules() if isinstance(m, torch.nn.Linear)]
    assert len(all_lin) == 197
    bf16_weight_storage_ptrs = {
        int(m.weight.untyped_storage().data_ptr()) for m in all_lin
    }

    class _TrackFP32WeightCastsMode(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.total_weight_fp32_casts = 0
            self.live_cast_refs: list[weakref.ref[torch.Tensor]] = []
            self.max_concurrent_live_cast_matrices = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            _ = types
            src_is_bf16_weight = bool(
                args
                and isinstance(args[0], torch.Tensor)
                and args[0].dtype == torch.bfloat16
                and args[0].ndim == 2
                and int(args[0].untyped_storage().data_ptr()) in bf16_weight_storage_ptrs
            )
            out = func(*args, **(kwargs or {}))
            if (
                src_is_bf16_weight
                and isinstance(out, torch.Tensor)
                and out.dtype == torch.float32
                and out.ndim == 2
            ):
                self.total_weight_fp32_casts += 1
                self.live_cast_refs = [r for r in self.live_cast_refs if r() is not None]
                self.live_cast_refs.append(weakref.ref(out))
                self.max_concurrent_live_cast_matrices = max(
                    self.max_concurrent_live_cast_matrices, len(self.live_cast_refs)
                )
            return out

    gc.collect()
    with _TrackFP32WeightCastsMode() as px_tracker:
        px_vec = extract_probex_spectral_features(subj_197, max_layers=24)
    assert px_vec.shape == (16,) and torch.isfinite(px_vec).all()
    assert px_tracker.total_weight_fp32_casts == 24
    assert px_tracker.max_concurrent_live_cast_matrices == 1

    gc.collect()
    with _TrackFP32WeightCastsMode() as ds_tracker:
        ds_vec = extract_dsprobe_neuron_moment_features(subj_197, max_layers=24)
    assert ds_vec.shape == (16,) and torch.isfinite(ds_vec).all()
    assert ds_tracker.total_weight_fp32_casts == 24
    assert ds_tracker.max_concurrent_live_cast_matrices == 1

    # 2. Default retain_dense_delta=False omits dense delta_2d bank; streamed merging matches dense bit-for-bit!
    base_m = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=2).to(torch.bfloat16)
    specs_m = [copy.deepcopy(base_m) for _ in range(3)]
    for idx, sp_m in enumerate(specs_m):
        with torch.no_grad():
            for p in sp_m.parameters():
                p.add_((idx + 1) * 0.125 * torch.randn_like(p))
    descs_m = discover_adapted_subject_modules(
        base_m, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    compact_tgts = [
        extract_full_weight_specialist_balanced_targets(sp_m, base_m, descs_m, rank=4)
        for sp_m in specs_m
    ]
    for ct in compact_tgts:
        for mod_entry in ct.values():
            assert "delta_2d" not in mod_entry

    streamed_merge = compute_streamed_merging_baseline_factors(
        base_m,
        specs_m,
        descs_m,
        balanced_targets_by_specialist=compact_tgts,
        rank=4,
        ties_density=0.5,
        dare_drop_rate=0.3,
        output_dtype=torch.bfloat16,
    )
    dense_tgts = [
        extract_full_weight_specialist_balanced_targets(
            sp_m, base_m, descs_m, rank=4, retain_dense_delta=True
        )
        for sp_m in specs_m
    ]
    for d in descs_m:
        mn = d.module_name
        tvs = [dt[mn]["delta_2d"] for dt in dense_tgts]
        fps = [(dt[mn]["b_bal"], dt[mn]["a_bal"]) for dt in dense_tgts]
        exp_ta = canonical_balanced_lora_factors(merge_task_arithmetic(tvs), rank=4)
        exp_ti = canonical_balanced_lora_factors(merge_ties(tvs, density=0.5), rank=4)
        exp_da = canonical_balanced_lora_factors(
            merge_dare_ties(tvs, drop_rate=0.3, density=0.5), rank=4
        )
        exp_nv = canonical_balanced_lora_factors(merge_naive_lora_factors(fps), rank=4)
        for got_t, exp_t in (
            (streamed_merge["task_arithmetic"][mn], exp_ta),
            (streamed_merge["ties_merging"][mn], exp_ti),
            (streamed_merge["dare_ties"][mn], exp_da),
            (streamed_merge["naive_factor_avg"][mn], exp_nv),
        ):
            assert torch.equal(got_t[0], exp_t[0].to(torch.bfloat16))
            assert torch.equal(got_t[1], exp_t[1].to(torch.bfloat16))

    # 3. Analytical shape bounds vs empirical runtime measurements explicitly labeled & consistent!
    mem = audit_stage1b_memory_and_time_estimates()
    assert (
        mem["evidence_type"]
        == "pre_dispatch_analytical_shape_bound_and_time_projection"
    )
    assert mem["is_empirical_gpu_or_wall_clock_measurement"] is False
    spikes = mem["v15_eliminated_memory_spikes_audit"]
    assert spikes["probex_dsprobe_max_selected_matrices_cast"] == 24
    assert spikes["probex_dsprobe_max_concurrent_fp32_cast_matrices"] == 1
    assert spikes["shard2_q15_retain_dense_delta_default"] is False
    assert spikes["shard0_v14_197_matrix_fp32_cast_spike_eliminated_gib"] > 5.7
    assert spikes["shard2_v14_3x196_dense_delta2d_bank_eliminated_gib"] > 7.3

    bounds = mem["per_shard_coexisting_live_tensor_analytical_bounds_gib"]
    assert set(bounds.keys()) == {
        "isolated_cpu_code_judge_0",
        "isolated_cpu_code_judge_1",
        "shard_0_wave1_l4",
        "shard_1_wave1_l4",
        "shard_2_wave1_l4",
        "shard_3_wave2_l4",
        "shard_4_wave3_l4",
        "shard_5_wave3_l4",
        "shard_6_wave3_l4",
    }
    for sh_k, sh_doc in bounds.items():
        assert sh_doc["evidence_type"] == "pre_dispatch_analytical_shape_bound"
        if sh_k.startswith("isolated_cpu_"):
            assert sh_doc["peak_live_cuda_analytical_lower_bound_gib"] == 0.0
            assert sh_doc["peak_live_cuda_analytical_upper_bound_gib"] == 0.0
        else:
            assert (
                0.0
                < sh_doc["peak_live_cuda_analytical_lower_bound_gib"]
                <= sh_doc["peak_live_cuda_analytical_upper_bound_gib"]
                <= 7.5
            )
        assert (
            0.0
            < sh_doc["peak_live_host_ram_analytical_lower_bound_gib"]
            <= sh_doc["peak_live_host_ram_analytical_upper_bound_gib"]
            <= 8.2
        )
    for wc_doc in mem["per_shard_pre_dispatch_wall_clock_projections_sec"].values():
        assert wc_doc["evidence_type"] == "pre_dispatch_time_projection_not_measured"


# ==============================================================================
# v1.6 Release-Closure Direct Production-Path Pytest Proofs (Items 1..4)
# ==============================================================================


def _write_legacy_v4_vit_checkpoint(
    ckpt_dir: Path,
    *,
    num_hidden_layers: int = 12,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 4,
    image_size: int = 32,
    patch_size: int = 16,
    num_labels: int = 10,
    seed: int = 20261601,
) -> dict[str, torch.Tensor]:
    """Write a complete legacy-v4 HuggingFace ViT checkpoint (`model.safetensors` + `config.json`)."""
    from safetensors.torch import save_file as save_safetensors_file
    from transformers import ViTConfig

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = ViTConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        image_size=image_size,
        patch_size=patch_size,
        num_labels=num_labels,
        qkv_bias=True,
    )
    cfg.save_pretrained(str(ckpt_dir))
    cfg_json_path = ckpt_dir / "config.json"
    cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    cfg_dict["architectures"] = ["ViTForImageClassification"]
    cfg_dict["transformers_version"] = "4.40.0"
    cfg_json_path.write_text(
        json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_patches = (image_size // patch_size) ** 2
    tensors: dict[str, torch.Tensor] = {
        "vit.embeddings.cls_token": (
            0.05 * torch.randn((1, 1, hidden_size), generator=gen, dtype=torch.float32)
        ),
        "vit.embeddings.position_embeddings": (
            0.05
            * torch.randn(
                (1, 1 + num_patches, hidden_size), generator=gen, dtype=torch.float32
            )
        ),
        "vit.embeddings.patch_embeddings.projection.weight": (
            0.05
            * torch.randn(
                (hidden_size, 3, patch_size, patch_size),
                generator=gen,
                dtype=torch.float32,
            )
        ),
        "vit.embeddings.patch_embeddings.projection.bias": torch.zeros(
            (hidden_size,), dtype=torch.float32
        ),
        "vit.layernorm.weight": torch.ones((hidden_size,), dtype=torch.float32),
        "vit.layernorm.bias": torch.zeros((hidden_size,), dtype=torch.float32),
        "classifier.weight": (
            0.05
            * torch.randn((num_labels, hidden_size), generator=gen, dtype=torch.float32)
        ),
        "classifier.bias": torch.zeros((num_labels,), dtype=torch.float32),
    }
    for idx in range(num_hidden_layers):
        pref = f"vit.encoder.layer.{idx}"
        for attn_proj in ("query", "key", "value"):
            tensors[f"{pref}.attention.attention.{attn_proj}.weight"] = (
                0.08
                * torch.randn(
                    (hidden_size, hidden_size), generator=gen, dtype=torch.float32
                )
            ).contiguous()
            tensors[f"{pref}.attention.attention.{attn_proj}.bias"] = (
                0.01 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
            ).contiguous()
        tensors[f"{pref}.attention.output.dense.weight"] = (
            0.08
            * torch.randn(
                (hidden_size, hidden_size), generator=gen, dtype=torch.float32
            )
        ).contiguous()
        tensors[f"{pref}.attention.output.dense.bias"] = (
            0.01 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
        ).contiguous()
        tensors[f"{pref}.intermediate.dense.weight"] = (
            0.08
            * torch.randn(
                (intermediate_size, hidden_size), generator=gen, dtype=torch.float32
            )
        ).contiguous()
        tensors[f"{pref}.intermediate.dense.bias"] = (
            0.01
            * torch.randn((intermediate_size,), generator=gen, dtype=torch.float32)
        ).contiguous()
        tensors[f"{pref}.output.dense.weight"] = (
            0.08
            * torch.randn(
                (hidden_size, intermediate_size), generator=gen, dtype=torch.float32
            )
        ).contiguous()
        tensors[f"{pref}.output.dense.bias"] = (
            0.01 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
        ).contiguous()
        tensors[f"{pref}.layernorm_before.weight"] = torch.ones(
            (hidden_size,), dtype=torch.float32
        )
        tensors[f"{pref}.layernorm_before.bias"] = torch.zeros(
            (hidden_size,), dtype=torch.float32
        )
        tensors[f"{pref}.layernorm_after.weight"] = torch.ones(
            (hidden_size,), dtype=torch.float32
        )
        tensors[f"{pref}.layernorm_after.bias"] = torch.zeros(
            (hidden_size,), dtype=torch.float32
        )

    save_safetensors_file(tensors, str(ckpt_dir / "model.safetensors"))
    return tensors


def test_v16_item1_legacy_v4_vit_from_pretrained_scratch_72_of_72_and_two_arm_merge_parity(
    tmp_path: Path,
) -> None:
    from transformers import ViTForImageClassification

    raw_orig = _write_legacy_v4_vit_checkpoint(
        tmp_path / "vit_legacy_origin", num_labels=100, seed=20261610
    )
    raw_sp1 = _write_legacy_v4_vit_checkpoint(
        tmp_path / "vit_legacy_pets", num_labels=37, seed=20261611
    )
    raw_sp2 = _write_legacy_v4_vit_checkpoint(
        tmp_path / "vit_legacy_ul_base", num_labels=4, seed=20261612
    )
    assert "vit.encoder.layer.0.attention.attention.query.weight" in raw_orig

    loaded_orig = ViTForImageClassification.from_pretrained(
        str(tmp_path / "vit_legacy_origin"),
        local_files_only=True,
        output_loading_info=True,
    )
    vit_b0, info_0 = loaded_orig[0].eval(), loaded_orig[1]
    loaded_sp1 = ViTForImageClassification.from_pretrained(
        str(tmp_path / "vit_legacy_pets"),
        local_files_only=True,
        output_loading_info=True,
    )
    vit_sp1, info_1 = loaded_sp1[0].eval(), loaded_sp1[1]
    loaded_sp2 = ViTForImageClassification.from_pretrained(
        str(tmp_path / "vit_legacy_ul_base"),
        local_files_only=True,
        output_loading_info=True,
    )
    vit_sp2, info_2 = loaded_sp2[0].eval(), loaded_sp2[1]

    for info_doc in (info_0, info_1, info_2):
        assert not info_doc["missing_keys"]
        assert not info_doc["unexpected_keys"]

    vit_descs = discover_adapted_subject_modules(
        vit_b0, modality="vision", arch_family="vit_deit"
    )
    assert len(vit_descs) == 72

    # Reproduce exact ap-KjUiFW9psHE6ylYcg3grub failure on raw unconverted legacy-v4 safetensors keys
    with pytest.raises(KeyError, match="Missing trunk weight key"):
        resolve_matching_state_dict_weight_key(
            raw_sp1,
            vit_descs[0].module_name,
            expected_shape=(vit_descs[0].d_out, vit_descs[0].d_in),
        )

    # Verify every legacy-v4 matrix on disk landed bit-for-bit in the converted v5 ViT module hierarchy
    legacy_role_pairs = (
        ("attention.attention.query", "attention.q_proj"),
        ("attention.attention.key", "attention.k_proj"),
        ("attention.attention.value", "attention.v_proj"),
        ("attention.output.dense", "attention.o_proj"),
        ("intermediate.dense", "mlp.fc1"),
        ("output.dense", "mlp.fc2"),
    )
    for raw_map, mod_obj in (
        (raw_orig, vit_b0),
        (raw_sp1, vit_sp1),
        (raw_sp2, vit_sp2),
    ):
        sd_conv = mod_obj.state_dict()
        for layer_idx in range(12):
            for v4_suf, v5_suf in legacy_role_pairs:
                raw_t = raw_map[f"vit.encoder.layer.{layer_idx}.{v4_suf}.weight"]
                conv_t = sd_conv[f"vit.layers.{layer_idx}.{v5_suf}.weight"]
                assert float((raw_t - conv_t).abs().max().item()) == 0.0

    # Reference in-memory converted state_dict targets & 2-arm Vision merge (Task Arithmetic, TIES)
    ref_tgts_1 = extract_full_weight_specialist_balanced_targets(
        vit_sp1.state_dict(), vit_b0.state_dict(), vit_descs, rank=8
    )
    ref_tgts_2 = extract_full_weight_specialist_balanced_targets(
        vit_sp2.state_dict(), vit_b0.state_dict(), vit_descs, rank=8
    )
    assert len(ref_tgts_1) == 72 and len(ref_tgts_2) == 72
    ref_merge = compute_streamed_merging_baseline_factors(
        vit_b0.state_dict(),
        [vit_sp1.state_dict(), vit_sp2.state_dict()],
        vit_descs,
        balanced_targets_by_specialist=[ref_tgts_1, ref_tgts_2],
        rank=8,
        include_dare_and_naive=False,
    )
    assert set(ref_merge.keys()) == {"task_arithmetic", "ties_merging"}

    # Production converted_trunk_scratch_safetensors_scope -> streamed merge path
    scratch_dir = tmp_path / "vit_converted_scratch"
    created_scratch_files: list[Path] = []
    with converted_trunk_scratch_safetensors_scope(scratch_dir) as scope:
        p_sp1, loader_sp1 = scope.write_and_make_loader(
            vit_sp1, vit_descs, tag="pets_sp1"
        )
        p_sp2, loader_sp2 = scope.write_and_make_loader(
            vit_sp2, vit_descs, tag="ul_base_sp2"
        )
        created_scratch_files.extend([p_sp1, p_sp2])
        assert p_sp1.is_file() and p_sp2.is_file()

        scr_tgts_1 = extract_full_weight_specialist_balanced_targets(
            loader_sp1, vit_b0, vit_descs, rank=8
        )
        scr_tgts_2 = extract_full_weight_specialist_balanced_targets(
            loader_sp2, vit_b0, vit_descs, rank=8
        )
        assert len(scr_tgts_1) == 72 and len(scr_tgts_2) == 72
        for d in vit_descs:
            mn = d.module_name
            for k_f in ("b_bal", "a_bal", "singular_values"):
                assert (
                    float(
                        (scr_tgts_1[mn][k_f] - ref_tgts_1[mn][k_f]).abs().max().item()
                    )
                    <= 1e-6
                )
                assert (
                    float(
                        (scr_tgts_2[mn][k_f] - ref_tgts_2[mn][k_f]).abs().max().item()
                    )
                    <= 1e-6
                )

        scr_merge = compute_streamed_merging_baseline_factors(
            vit_b0,
            [loader_sp1, loader_sp2],
            vit_descs,
            balanced_targets_by_specialist=[scr_tgts_1, scr_tgts_2],
            rank=8,
            include_dare_and_naive=False,
        )

    assert all(not p.exists() for p in created_scratch_files)
    assert set(scr_merge.keys()) == {"task_arithmetic", "ties_merging"}

    pix = torch.randn((2, 3, 32, 32), dtype=torch.float32)
    for arm_key in ("task_arithmetic", "ties_merging"):
        assert len(scr_merge[arm_key]) == 72
        for d in vit_descs:
            mn = d.module_name
            b_scr, a_scr, s_scr = scr_merge[arm_key][mn]
            b_ref, a_ref, s_ref = ref_merge[arm_key][mn]
            assert float((b_scr - b_ref).abs().max().item()) <= 1e-6
            assert float((a_scr - a_ref).abs().max().item()) <= 1e-6
            assert float((s_scr - s_ref).abs().max().item()) <= 1e-6
        m_scr = materialize_merged_full_weight_subject(
            vit_b0, scr_merge[arm_key], vit_descs
        ).eval()
        m_ref = materialize_merged_full_weight_subject(
            vit_b0, ref_merge[arm_key], vit_descs
        ).eval()
        for k_sd, t_scr in m_scr.state_dict().items():
            assert float((t_scr - m_ref.state_dict()[k_sd]).abs().max().item()) <= 1e-6
        with torch.no_grad():
            assert float((m_scr(pix).logits - m_ref(pix).logits).abs().max().item()) <= 1e-6


def test_v16_item2_fail_closed_scratch_descriptor_rejection_and_exception_safe_finally_unlink(
    tmp_path: Path,
) -> None:
    from safetensors.torch import save_file as save_safetensors_file

    subj = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1).eval()
    descs = discover_adapted_subject_modules(
        subj, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    assert len(descs) == 7

    # 0 raw-key dict fallback: passing a dict instead of a converted nn.Module MUST raise TypeError!
    with pytest.raises(TypeError, match=r"converted nn\.Module"):
        write_converted_trunk_scratch_safetensors(
            subj.state_dict(),  # type: ignore[arg-type]
            descs,
            tmp_path / "illegal_raw.safetensors",
        )

    # Duplicate / ambiguous canonical trunk descriptors MUST raise ValueError
    ambig_desc = UniversalLayerDescriptor(
        module_name=f"model.{descs[0].module_name}",
        modality_id=descs[0].modality_id,
        arch_family_id=descs[0].arch_family_id,
        depth_frac=descs[0].depth_frac,
        matrix_role_id=descs[0].matrix_role_id,
        d_out=descs[0].d_out,
        d_in=descs[0].d_in,
        total_unique_params=descs[0].total_unique_params,
    )
    with pytest.raises(ValueError, match="Ambiguous or duplicate"):
        write_converted_trunk_scratch_safetensors(
            subj, [descs[0], ambig_desc], tmp_path / "ambig_desc.safetensors"
        )

    # Missing submodule descriptor MUST raise KeyError
    missing_desc = UniversalLayerDescriptor(
        module_name="layers.99.q_proj",
        modality_id=descs[0].modality_id,
        arch_family_id=descs[0].arch_family_id,
        depth_frac=0.0,
        matrix_role_id=descs[0].matrix_role_id,
        d_out=16,
        d_in=16,
        total_unique_params=descs[0].total_unique_params,
    )
    with pytest.raises(KeyError):
        write_converted_trunk_scratch_safetensors(
            subj, [*descs, missing_desc], tmp_path / "missing_mod.safetensors"
        )

    # Shape-drifted descriptor MUST raise ValueError
    bad_shape_desc = UniversalLayerDescriptor(
        module_name=descs[0].module_name,
        modality_id=descs[0].modality_id,
        arch_family_id=descs[0].arch_family_id,
        depth_frac=descs[0].depth_frac,
        matrix_role_id=descs[0].matrix_role_id,
        d_out=descs[0].d_out + 8,
        d_in=descs[0].d_in,
        total_unique_params=descs[0].total_unique_params,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        write_converted_trunk_scratch_safetensors(
            subj, [bad_shape_desc, *descs[1:]], tmp_path / "drift_mod.safetensors"
        )

    # On-disk safetensors validation: missing key, ambiguous canonical keys, shape drift, extra key
    missing_st = tmp_path / "missing_key.safetensors"
    save_safetensors_file(
        {d.module_name: torch.zeros((d.d_out, d.d_in)) for d in descs[:-1]},
        str(missing_st),
    )
    with pytest.raises(KeyError, match="Missing converted trunk key"):
        make_converted_scratch_safetensors_matrix_loader(missing_st, descs)

    ambig_st = tmp_path / "ambig_key.safetensors"
    ambig_tensors = {d.module_name: torch.zeros((d.d_out, d.d_in)) for d in descs}
    ambig_tensors[f"model.{descs[0].module_name}"] = torch.zeros(
        (descs[0].d_out, descs[0].d_in)
    )
    save_safetensors_file(ambig_tensors, str(ambig_st))
    with pytest.raises(ValueError, match="Ambiguous canonical trunk keys"):
        make_converted_scratch_safetensors_matrix_loader(ambig_st, descs)

    drift_st = tmp_path / "shape_drift.safetensors"
    drift_tensors = {d.module_name: torch.zeros((d.d_out, d.d_in)) for d in descs}
    drift_tensors[descs[0].module_name] = torch.zeros(
        (descs[0].d_out + 4, descs[0].d_in)
    )
    save_safetensors_file(drift_tensors, str(drift_st))
    with pytest.raises(ValueError, match="Shape drift"):
        make_converted_scratch_safetensors_matrix_loader(drift_st, descs)

    extra_st = tmp_path / "extra_key.safetensors"
    extra_tensors = {d.module_name: torch.zeros((d.d_out, d.d_in)) for d in descs}
    extra_tensors["layers.99.extra_proj"] = torch.zeros((16, 16))
    save_safetensors_file(extra_tensors, str(extra_st))
    with pytest.raises(ValueError, match="Unexpected extra keys"):
        make_converted_scratch_safetensors_matrix_loader(extra_st, descs)

    # Exception-safe finally: unlink when exception is raised mid-scope
    exc_scratch_dir = tmp_path / "exc_cleanup_dir"
    leaked_paths: list[Path] = []
    with (
        pytest.raises(RuntimeError, match="simulated_mid_stream_boom"),
        converted_trunk_scratch_safetensors_scope(exc_scratch_dir) as exc_scope,
    ):
        assert isinstance(exc_scope, ConvertedTrunkScratchScope)
        p1, load1 = exc_scope.write_and_make_loader(subj, descs, tag="s1")
        p2 = exc_scope.write(subj, descs, tag="s2")
        leaked_paths.extend([p1, p2])
        assert p1.exists() and p2.exists()
        with pytest.raises(ValueError, match="Requested shape drift"):
            load1(descs[0].module_name, (999, 999))
        with pytest.raises(KeyError, match="not registered"):
            load1("unregistered.layer", (16, 16))
        raise RuntimeError("simulated_mid_stream_boom")

    assert len(leaked_paths) == 2
    assert all(not p.exists() for p in leaked_paths)


def test_v16_item3_qwen_quartet_196_path_shape_coverage_and_bf16_four_arm_scratch_merge_parity(
    tmp_path: Path,
) -> None:
    from transformers import AutoModelForCausalLM, Qwen2Config

    # 1. Exact 196-path metadata & shape coverage across Qwen2.5-1.5B Quartet (tied + untied R1-Distill)
    q15_tied_cfg = Qwen2Config(
        vocab_size=151_936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    q15_r1_untied_cfg = Qwen2Config(
        vocab_size=151_936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    with torch.device("meta"):
        q15_meta_origin = AutoModelForCausalLM.from_config(q15_tied_cfg)
        q15_meta_origin.tie_weights()
        q15_meta_coder = AutoModelForCausalLM.from_config(q15_tied_cfg)
        q15_meta_coder.tie_weights()
        q15_meta_math = AutoModelForCausalLM.from_config(q15_tied_cfg)
        q15_meta_math.tie_weights()
        q15_meta_r1 = AutoModelForCausalLM.from_config(q15_r1_untied_cfg)
        q15_meta_r1.tie_weights()

    assert count_subject_unique_storage_params(q15_meta_origin) == 1_543_714_304
    assert count_subject_unique_storage_params(q15_meta_r1) == 1_777_088_000
    q15_descs_196 = discover_adapted_subject_modules(
        q15_meta_origin, modality="causal_llm", arch_family="qwen2_causal"
    )
    assert len(q15_descs_196) == 196
    exp_shape_map_196 = _validate_unique_trunk_descriptors(q15_descs_196)
    assert len(exp_shape_map_196) == 196

    expected_role_shapes = {
        "q_proj": (1536, 1536),
        "k_proj": (256, 1536),
        "v_proj": (256, 1536),
        "o_proj": (1536, 1536),
        "gate_proj": (8960, 1536),
        "up_proj": (8960, 1536),
        "down_proj": (1536, 8960),
    }
    for layer_idx in range(28):
        for proj_name, exp_sh in expected_role_shapes.items():
            full_mn = (
                f"model.layers.{layer_idx}.self_attn.{proj_name}"
                if proj_name in ("q_proj", "k_proj", "v_proj", "o_proj")
                else f"model.layers.{layer_idx}.mlp.{proj_name}"
            )
            assert exp_shape_map_196[full_mn] == exp_sh

    for meta_sp in (q15_meta_coder, q15_meta_math, q15_meta_r1):
        meta_params = dict(meta_sp.named_parameters())
        for d in q15_descs_196:
            m_name, _ = resolve_matching_subject_submodule(
                meta_sp, d.module_name, expected_shape=(d.d_out, d.d_in)
            )
            m_key = resolve_matching_state_dict_weight_key(
                meta_params, d.module_name, expected_shape=(d.d_out, d.d_in)
            )
            assert m_name == d.module_name
            assert m_key == f"{d.module_name}.weight"

    # 2. Reduced BF16 Qwen2 quartet: save_pretrained -> AutoModelForCausalLM.from_pretrained ->
    #    converted_trunk_scratch_safetensors_scope -> 4-arm streamed merge parity (TA, TIES, DARE-TIES, Naive)
    red_tied_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    red_untied_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    quartet_specs = (
        ("origin", red_tied_cfg, 20261630),
        ("coder", red_tied_cfg, 20261631),
        ("math", red_tied_cfg, 20261632),
        ("r1_distill", red_untied_cfg, 20261633),
    )
    ckpt_dirs: dict[str, Path] = {}
    for tag_s, q_cfg, seed_i in quartet_specs:
        torch.manual_seed(seed_i)
        m_init = AutoModelForCausalLM.from_config(q_cfg).to(torch.bfloat16).eval()
        m_init.tie_weights()
        c_dir = tmp_path / f"qwen_bf16_{tag_s}"
        m_init.save_pretrained(str(c_dir), safe_serialization=True)
        ckpt_dirs[tag_s] = c_dir

    q_origin = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dirs["origin"]),
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    q_descs = discover_adapted_subject_modules(
        q_origin, modality="causal_llm", arch_family="qwen2_causal"
    )
    assert len(q_descs) == 28

    sp_tags = ("coder", "math", "r1_distill")
    in_mem_sps = [
        AutoModelForCausalLM.from_pretrained(
            str(ckpt_dirs[t]),
            dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        for t in sp_tags
    ]
    ref_q_tgts = [
        extract_full_weight_specialist_balanced_targets(
            sp_m.state_dict(), q_origin.state_dict(), q_descs, rank=4
        )
        for sp_m in in_mem_sps
    ]
    ref_q_merge = compute_streamed_merging_baseline_factors(
        q_origin.state_dict(),
        [sp_m.state_dict() for sp_m in in_mem_sps],
        q_descs,
        balanced_targets_by_specialist=ref_q_tgts,
        rank=4,
        ties_density=0.5,
        dare_drop_rate=0.3,
        include_dare_and_naive=True,
        output_dtype=torch.bfloat16,
    )
    assert set(ref_q_merge.keys()) == {
        "task_arithmetic",
        "ties_merging",
        "dare_ties",
        "naive_factor_avg",
    }

    q_scratch_dir = tmp_path / "qwen_bf16_scratch"
    q_scratch_paths: list[Path] = []
    with converted_trunk_scratch_safetensors_scope(q_scratch_dir) as q_scope:
        p_orig, orig_loader = q_scope.write_and_make_loader(
            q_origin, q_descs, tag="q_origin"
        )
        q_scratch_paths.append(p_orig)
        scr_q_tgts = []
        sp_loaders = []
        for t_tag in sp_tags:
            # Bounded <= 1 specialist model loaded at a time, mirroring Shard-2 production loop
            sp_one = AutoModelForCausalLM.from_pretrained(
                str(ckpt_dirs[t_tag]),
                dtype=torch.bfloat16,
                local_files_only=True,
                trust_remote_code=False,
            ).eval()
            scr_q_tgts.append(
                extract_full_weight_specialist_balanced_targets(
                    sp_one, q_origin, q_descs, rank=4, retain_dense_delta=False
                )
            )
            p_sp, sp_load = q_scope.write_and_make_loader(
                sp_one, q_descs, tag=f"q_{t_tag}"
            )
            q_scratch_paths.append(p_sp)
            sp_loaders.append(sp_load)
            del sp_one

        scr_q_merge = compute_streamed_merging_baseline_factors(
            orig_loader,
            sp_loaders,
            q_descs,
            balanced_targets_by_specialist=scr_q_tgts,
            rank=4,
            ties_density=0.5,
            dare_drop_rate=0.3,
            include_dare_and_naive=True,
            output_dtype=torch.bfloat16,
        )

    assert len(q_scratch_paths) == 4
    assert all(not p.exists() for p in q_scratch_paths)
    assert set(scr_q_merge.keys()) == {
        "task_arithmetic",
        "ties_merging",
        "dare_ties",
        "naive_factor_avg",
    }

    tok_ids = torch.randint(1, 100, (2, 6), dtype=torch.long)
    for arm_name in ("task_arithmetic", "ties_merging", "dare_ties", "naive_factor_avg"):
        for d in q_descs:
            mn = d.module_name
            b_s, a_s, sv_s = scr_q_merge[arm_name][mn]
            b_r, a_r, sv_r = ref_q_merge[arm_name][mn]
            assert b_s.dtype == torch.bfloat16 and a_s.dtype == torch.bfloat16
            assert float((b_s.float() - b_r.float()).abs().max().item()) <= 1e-6
            assert float((a_s.float() - a_r.float()).abs().max().item()) <= 1e-6
            assert float((sv_s.float() - sv_r.float()).abs().max().item()) <= 1e-6
        m_scr_q = materialize_merged_full_weight_subject(
            q_origin, scr_q_merge[arm_name], q_descs, export_dtype=torch.bfloat16
        ).eval()
        m_ref_q = materialize_merged_full_weight_subject(
            q_origin, ref_q_merge[arm_name], q_descs, export_dtype=torch.bfloat16
        ).eval()
        for k_sd, w_scr in m_scr_q.state_dict().items():
            w_ref = m_ref_q.state_dict()[k_sd]
            assert float((w_scr.float() - w_ref.float()).abs().max().item()) <= 1e-6
        with torch.no_grad():
            lg_scr = m_scr_q(tok_ids).logits.float()
            lg_ref = m_ref_q(tok_ids).logits.float()
            assert float((lg_scr - lg_ref).abs().max().item()) <= 1e-6


def test_v16_item4_historical_shas_7shard_budget_svd_telemetry_and_chunked_sha256(
    tmp_path: Path,
) -> None:
    import hashlib

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        FLAGSHIP1_STUDY_SUBCAP_USD,
        PINNED_CONTAINER_PACKAGE_VERSIONS,
        PINNED_HISTORICAL_CENSUS_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        build_flagship1_phase1a_manifest_v1_1,
        build_flagship1_phase1a_manifest_v1_2,
        build_flagship1_phase1a_manifest_v1_3,
        build_flagship1_phase1a_manifest_v1_4,
        build_flagship1_phase1a_manifest_v1_5,
        build_flagship1_phase1a_manifest_v1_6,
    )

    repo_root = Path(__file__).resolve().parents[3]
    m6_dir = repo_root / "milestones" / "06_empirical_and_open_llms"

    # 1. All 13 historical on-disk files untouched + v1.1..v1.5 builders round-trip identically
    expected_files = {
        "flagship1_phase1a_census.json": PINNED_HISTORICAL_CENSUS_SHA256,
        "flagship1_phase1a_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1.json": PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        "flagship1_phase1a_manifest_v1_1.json": PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_1.json": PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        "flagship1_phase1a_manifest_v1_2.json": PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_2.json": PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        "flagship1_phase1a_manifest_v1_3.json": PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_3.json": PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        "flagship1_phase1a_manifest_v1_4.json": PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_4.json": PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        "flagship1_phase1a_manifest_v1_5.json": PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_5.json": PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
    }
    for fn, exp_sha in expected_files.items():
        got_sha = hashlib.sha256((m6_dir / fn).read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"Historical artifact {fn} drifted: {got_sha} != {exp_sha}"

    census_doc = json.loads((m6_dir / "flagship1_phase1a_census.json").read_text(encoding="utf-8"))
    for builder_fn, exp_sha in (
        (build_flagship1_phase1a_manifest_v1_1, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        (build_flagship1_phase1a_manifest_v1_2, PINNED_HISTORICAL_MANIFEST_V1_2_SHA256),
        (build_flagship1_phase1a_manifest_v1_3, PINNED_HISTORICAL_MANIFEST_V1_3_SHA256),
        (build_flagship1_phase1a_manifest_v1_4, PINNED_HISTORICAL_MANIFEST_V1_4_SHA256),
        (build_flagship1_phase1a_manifest_v1_5, PINNED_HISTORICAL_MANIFEST_V1_5_SHA256),
    ):
        built_doc = builder_fn(census_doc, PINNED_HISTORICAL_CENSUS_SHA256)
        assert built_doc["study_subcap_usd"] == 12.0
        built_txt = json.dumps(built_doc, indent=2, sort_keys=True) + "\n"
        assert hashlib.sha256(built_txt.encode("utf-8")).hexdigest() == exp_sha

    man_v1_6 = build_flagship1_phase1a_manifest_v1_6(
        census_doc, PINNED_HISTORICAL_CENSUS_SHA256
    )
    assert FLAGSHIP1_STUDY_SUBCAP_USD == 16.5
    assert man_v1_6["study_subcap_usd"] == 16.5
    plan_v16 = man_v1_6["stage1b_gpu_execution_and_cost_plan"]
    rec_v16 = plan_v16["budget_envelope_reconciliation"]
    assert plan_v16["n_workers"] == 7
    assert plan_v16["wave12_fit_gpu_workers"] == 4
    assert plan_v16["wave12_fit_gpu_worker_timeout_sec"] == 3600
    assert plan_v16["wave3_eval_gpu_workers"] == 3
    assert plan_v16["wave3_eval_gpu_worker_timeout_sec"] == 2400
    assert plan_v16["isolated_cpu_judge_workers"] == 2
    assert plan_v16["isolated_cpu_judge_timeout_sec"] == 600
    assert plan_v16["exact_published_resource_upper_bound_usd"] == 7.3250864
    assert plan_v16["required_authoritative_reservation_usd"] == 7.35
    assert rec_v16["retained_v15_aborted_stage1b_app_id"] == "ap-KjUiFW9psHE6ylYcg3grub"
    assert rec_v16["retained_v15_aborted_stage1b_reservation_usd"] == 7.35
    assert rec_v16["projected_flagship1_total_after_v16_stage1b_usd"] == 16.088576
    assert rec_v16["projected_global_total_after_v16_stage1b_usd"] == 46.031898
    assert len(PINNED_CONTAINER_PACKAGE_VERSIONS) == 20

    # 2. Device-capable FP64 balanced SVD + SVD/runtime telemetry
    t0 = time.perf_counter()
    svd_stats = init_svd_telemetry_accumulator()
    assert finalize_svd_telemetry(svd_stats) == "not_applicable"
    gen = torch.Generator(device="cpu").manual_seed(20261640)
    delta_mat = torch.randn((48, 32), generator=gen, dtype=torch.float32)
    b_cpu, a_cpu, s_cpu, call_tel = canonical_balanced_lora_factors_on_device(
        delta_mat,
        rank=8,
        svd_device="cpu",
        output_dtype=torch.float32,
        svd_stats=svd_stats,
        return_call_telemetry=True,
    )
    assert b_cpu.device.type == "cpu" and b_cpu.dtype == torch.float32
    assert a_cpu.device.type == "cpu" and a_cpu.dtype == torch.float32
    assert s_cpu.shape == (8,)
    assert 0.0 <= float(call_tel["rank_r_fro_residual"]) < 1.0
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="svd_device"):
            canonical_balanced_lora_factors_on_device(
                delta_mat, rank=8, svd_device="cuda"
            )
    tel_doc = collect_shard_runtime_telemetry(t0, svd_stats)
    assert isinstance(tel_doc["svd_telemetry"], dict)
    assert tel_doc["svd_telemetry"]["call_count"] == 1
    assert tel_doc["svd_telemetry"]["svd_device"] == "cpu"

    # 3. Chunked SHA-256 streaming + Shard-3 BF16 INT8-grid memory accounting
    assert STREAMING_SHA256_CHUNK_BYTES == 64 * 1024 * 1024
    blob = os.urandom(37_000)
    blob_path = tmp_path / "chunked_test.bin"
    blob_path.write_bytes(blob)
    assert _sha256_file_chunked(blob_path, chunk_bytes=4096) == hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError, match="positive"):
        _sha256_file_chunked(blob_path, chunk_bytes=0)

    mini_q = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1)
    mini_descs = discover_adapted_subject_modules(
        mini_q, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    mini_frames = build_subject_base_tangent_frames(mini_q, mini_descs, basis_k=6)
    mini_dec = HyperTangentUnifiedDecoder(basis_k=6, lora_rank=2, hidden_dim=24)
    mini_facs = mini_dec.decode_subject(
        torch.tensor([0.3, 0.2, 0.1, 0.1, 0, 0, 0, 0.1, 0, 0], dtype=torch.float32),
        mini_descs,
        mini_frames,
    )
    exp_rec = export_standalone_merged_hf_pretrained(
        mini_q, mini_facs, mini_descs, tmp_path / "exp_chunked"
    )
    assert exp_rec["sha256_streaming_chunk_bytes"] == STREAMING_SHA256_CHUNK_BYTES

    mem_v16 = audit_stage1b_memory_and_time_estimates()
    sh3_mem = mem_v16["per_shard_coexisting_live_tensor_analytical_bounds_gib"][
        "shard_3_wave2_l4"
    ]
    assert sh3_mem["q15_plus_q05_simulated_int8_grid_bf16_cuda_gib"] == 3.7956
    assert sh3_mem["standalone_export_merged_bf16_copy_gib"] == 2.8754
    assert sh3_mem["standalone_export_sha256_streaming_chunk_mib"] == 64
    assert mem_v16["cuda_svd_pre_dispatch_measured"] is False
    v16_reconcil = mem_v16["v16_svd_and_wave3_throughput_reconciliation"]
    assert v16_reconcil["registered_llm_640_item_arms_total"] == 45
    assert (
        v16_reconcil["shard4_sub1b_llm_arm_count"]
        + v16_reconcil["shard5_1b_plus_anchor_arm_count"]
        + v16_reconcil["shard6_1b_plus_decoded_and_baseline_arm_count"]
        == 45
    )


def _build_synthetic_640_aa_mirror_eval_items() -> list[dict[str, object]]:
    """Build 640 synthetic AA-Mirror items in exact production subbenchmark order & caps."""
    specs: list[tuple[str, str, int]] = [
        ("LiveCodeBench-PublicIO-64", "coding", 192),
        ("HumanEval-OfficialCheck-64", "coding", 192),
        ("MBPP-TestList-64", "coding", 192),
        ("TheoremQA-64", "science_math", 160),
        ("MATH-500-64", "science_math", 192),
        ("GSM8K-64", "science_math", 160),
        ("MMLU-Pro-64", "general_knowledge", 48),
        ("ARC-Challenge-64", "general_knowledge", 48),
        ("IFEval-64", "knowledge_work_if", 192),
        ("BBH-64", "knowledge_work_if", 64),
    ]
    rows: list[dict[str, object]] = []
    orig_idx = 0
    for sb_name, pillar_name, cap_tokens in specs:
        for r_i in range(64):
            item_id = f"{sb_name}:row_{r_i:03d}"
            base_doc: dict[str, object] = {
                "item_id": item_id,
                "local_row_idx": r_i,
                "max_new_tokens": cap_tokens,
                "orig_idx": orig_idx,
                "pillar": pillar_name,
                "prompt": f"[ORIG_IDX={orig_idx}] Solve {item_id}",
                "sub_benchmark": sb_name,
            }
            if sb_name == "LiveCodeBench-PublicIO-64":
                base_doc["coding_harness"] = {
                    "io_cases": [{"input": "1\n", "output": "1\n"}],
                    "sub_benchmark": sb_name,
                }
            elif sb_name == "HumanEval-OfficialCheck-64":
                base_doc["coding_harness"] = {
                    "sub_benchmark": sb_name,
                    "test_code": "assert add_one(1) == 2\n",
                }
                base_doc["prefix_code"] = "def add_one(x):\n"
            elif sb_name == "MBPP-TestList-64":
                base_doc["coding_harness"] = {
                    "sub_benchmark": sb_name,
                    "test_code": "assert double_val(3) == 6\n",
                }
            elif sb_name == "TheoremQA-64":
                base_doc["ground_truth"] = "7"
            elif sb_name == "MATH-500-64":
                base_doc["ground_truth"] = "42"
            elif sb_name == "GSM8K-64":
                base_doc["ground_truth"] = "2"
            elif sb_name == "MMLU-Pro-64":
                base_doc["correct_letter"] = "D"
                base_doc["num_choices"] = 10
            elif sb_name == "ARC-Challenge-64":
                base_doc["correct_letter"] = "B"
                base_doc["num_choices"] = 4
            elif sb_name == "IFEval-64":
                base_doc["instruction_id_list"] = ["punctuation:no_comma"]
                base_doc["kwargs_list"] = [{}]
            elif sb_name == "BBH-64":
                base_doc["target"] = "True"
            rows.append(base_doc)
            orig_idx += 1
    assert len(rows) == 640
    return rows


def test_v17_item1_bucketed_max_new_tokens_zero_overage_and_late_answer_invariance() -> None:
    import hashlib
    import re

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        _generate_and_grade_nonexec_llm_on_640_aa_mirror,
    )

    eval_items_640 = _build_synthetic_640_aa_mirror_eval_items()
    ordered_ids = [str(it["item_id"]) for it in eval_items_640]
    manifest_sha = hashlib.sha256(
        json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fit_sha = "1" * 64
    eval_sha = "2" * 64
    sel_sha = "3" * 64
    freeze_sha = "4" * 64

    tok_vocab: dict[int, str] = {
        0: "",
        1: "",
        2: "x ",
        3: "\n\\boxed{B}\n",
        4: "\n\\boxed{C}\n",
        5: "\n#### 2\n",
        6: "\n#### 9\n",
        7: "\n\\boxed{7}\n",
        8: "\n\\boxed{42}\n",
        9: "\n\\boxed{D}\n",
        10: "clean response without comma",
        11: "with, forbidden, comma",
        12: "Answer: True",
        13: "Answer: False",
        14: "print(1)\n",
        15: "    return x + 1\n",
        16: "def double_val(x):\n    return 2 * x\n",
    }

    class _EncodedBatchStub(dict):
        def to(self, _device: object) -> _EncodedBatchStub:
            return self

    class _DeterministicCapAuditTokenizer:
        pad_token_id = 0
        chat_template = None

        def __call__(
            self,
            prompts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 1024,
        ) -> _EncodedBatchStub:
            assert return_tensors == "pt"
            assert padding and truncation and max_length == 1024
            orig_indices: list[int] = []
            for p_str in prompts:
                m = re.search(r"\[ORIG_IDX=(\d+)\]", p_str)
                assert m is not None
                orig_indices.append(int(m.group(1)))
            inp_ids = torch.tensor(
                [[1000 + idx, 1] for idx in orig_indices],
                dtype=torch.long,
            )
            attn_mask = torch.ones_like(inp_ids)
            return _EncodedBatchStub(
                {"attention_mask": attn_mask, "input_ids": inp_ids}
            )

        def batch_decode(
            self,
            token_ids: torch.Tensor,
            *,
            skip_special_tokens: bool = True,
        ) -> list[str]:
            assert skip_special_tokens is True
            decoded_rows: list[str] = []
            for row in token_ids.tolist():
                decoded_rows.append("".join(tok_vocab.get(int(t), "") for t in row))
            return decoded_rows

    class _DeterministicLateAnswerSubjectStub(torch.nn.Module):
        def __init__(self, *, enforce_exact_row_caps: bool = True, extra_overage_tokens: int = 0) -> None:
            super().__init__()
            self.anchor_param = torch.nn.Parameter(torch.tensor([1.0, -0.5], dtype=torch.float32))
            self.enforce_exact_row_caps = enforce_exact_row_caps
            self.extra_overage_tokens = extra_overage_tokens
            self.recorded_calls: list[tuple[tuple[int, ...], int]] = []

        def generate(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            max_new_tokens: int,
            do_sample: bool = False,
            pad_token_id: int = 0,
            use_cache: bool = True,
        ) -> torch.Tensor:
            assert input_ids.shape == attention_mask.shape
            assert do_sample is False and pad_token_id == 0 and use_cache is True
            batch_orig_idxs = [int(v) - 1000 for v in input_ids[:, 0].tolist()]
            self.recorded_calls.append((tuple(batch_orig_idxs), max_new_tokens))
            if self.enforce_exact_row_caps:
                for orig_i in batch_orig_idxs:
                    exp_cap = int(eval_items_640[orig_i]["max_new_tokens"])
                    assert max_new_tokens == exp_cap, (
                        f"Cap overage/mismatch on orig_idx={orig_i}: "
                        f"max_new_tokens={max_new_tokens} != declared={exp_cap}"
                    )

            gen_len = max_new_tokens + self.extra_overage_tokens
            new_toks = torch.full(
                (len(batch_orig_idxs), gen_len),
                2,
                dtype=torch.long,
            )
            for b_i, orig_i in enumerate(batch_orig_idxs):
                row_doc = eval_items_640[orig_i]
                sb = str(row_doc["sub_benchmark"])
                r_loc = int(row_doc["local_row_idx"])
                if sb == "ARC-Challenge-64":
                    if r_loc < 16:
                        # Early in-budget answer at generated token 10 (<= 48)
                        new_toks[b_i, 9] = 3
                    elif r_loc < 48:
                        new_toks[b_i, 5] = 4
                    elif gen_len >= 49:
                        # Late answer emitted ONLY after token 48 (token position 49..64)
                        new_toks[b_i, 48] = 3
                elif sb == "GSM8K-64":
                    if r_loc < 16:
                        # Early in-budget answer at generated token 20 (<= 160)
                        new_toks[b_i, 19] = 5
                    elif r_loc < 48:
                        new_toks[b_i, 5] = 6
                    elif gen_len >= 161:
                        # Late answer emitted ONLY after token 160 (token position 161..192)
                        new_toks[b_i, 160] = 5
                elif sb == "MMLU-Pro-64":
                    new_toks[b_i, 7] = 9 if (r_loc % 2 == 1) else 4
                elif sb == "TheoremQA-64":
                    new_toks[b_i, 11] = 7 if (r_loc % 2 == 1) else 8
                elif sb == "MATH-500-64":
                    new_toks[b_i, 15] = 8 if (r_loc % 2 == 1) else 7
                elif sb == "IFEval-64":
                    new_toks[b_i, :] = 0
                    new_toks[b_i, 0] = 10 if (r_loc % 2 == 1) else 11
                elif sb == "BBH-64":
                    new_toks[b_i, :] = 0
                    new_toks[b_i, 0] = 12 if (r_loc % 2 == 1) else 13
                elif sb == "LiveCodeBench-PublicIO-64":
                    new_toks[b_i, :] = 0
                    new_toks[b_i, 0] = 14
                elif sb == "HumanEval-OfficialCheck-64":
                    new_toks[b_i, :] = 0
                    new_toks[b_i, 0] = 15
                elif sb == "MBPP-TestList-64":
                    new_toks[b_i, :] = 0
                    new_toks[b_i, 0] = 16
            return torch.cat([input_ids, new_toks], dim=1)

    tok_stub = _DeterministicCapAuditTokenizer()

    # Non-vacuous trap proof: if ARC boundary row 63 were given max_new_tokens=64 (or GSM8K row 63
    # were given max_new_tokens=192), the stub WOULD emit the late correct answer after 48 / 160.
    probe_stub = _DeterministicLateAnswerSubjectStub(enforce_exact_row_caps=False)
    arc_late_orig = next(
        int(r["orig_idx"])
        for r in eval_items_640
        if r["sub_benchmark"] == "ARC-Challenge-64" and int(r["local_row_idx"]) == 63
    )
    gsm_late_orig = next(
        int(r["orig_idx"])
        for r in eval_items_640
        if r["sub_benchmark"] == "GSM8K-64" and int(r["local_row_idx"]) == 63
    )
    enc_arc_late = tok_stub([str(eval_items_640[arc_late_orig]["prompt"])])
    dec_arc_over = tok_stub.batch_decode(
        probe_stub.generate(**enc_arc_late, max_new_tokens=64)[:, 2:]
    )[0]
    assert grade_multiple_choice_response(dec_arc_over, "B", num_choices=4) is True
    enc_gsm_late = tok_stub([str(eval_items_640[gsm_late_orig]["prompt"])])
    dec_gsm_over = tok_stub.batch_decode(
        probe_stub.generate(**enc_gsm_late, max_new_tokens=192)[:, 2:]
    )[0]
    assert grade_science_math_response(dec_gsm_over, "2") is True

    outputs_by_bs: dict[int, dict[str, object]] = {}
    for bs in (16, 24, 32):
        subj_stub = _DeterministicLateAnswerSubjectStub(enforce_exact_row_caps=True)
        out_b = _generate_and_grade_nonexec_llm_on_640_aa_mirror(
            f"synthetic_v17_bs{bs}",
            subj_stub,
            tok_stub,
            [dict(x) for x in eval_items_640],
            pre_eval_freeze_sha256=freeze_sha,
            eval_item_manifest_sha256=manifest_sha,
            fit_bank_sha256=fit_sha,
            eval_bank_sha256=eval_sha,
            selected_weights_and_readouts_sha256=sel_sha,
            batch_size=bs,
            device="cpu",
        )
        # Verify 0 cap overages and exact 0..639 index coverage across all recorded batches
        seen_idxs: list[int] = []
        for idxs_tuple, call_cap in subj_stub.recorded_calls:
            assert 1 <= len(idxs_tuple) <= bs
            for idx_i in idxs_tuple:
                assert int(eval_items_640[idx_i]["max_new_tokens"]) == call_cap
                seen_idxs.append(idx_i)
        assert sorted(seen_idxs) == list(range(640))

        nonexec_res = list(out_b["nonexec_item_results"])
        coding_jobs = list(out_b["coding_judge_jobs"])
        assert len(nonexec_res) == 448
        assert len(coding_jobs) == 192
        assert out_b["ordered_item_ids"] == ordered_ids

        score_by_iid = {str(r["item_id"]): float(r["score"]) for r in nonexec_res}
        # Early controls (0..15) score 1.0; late answers after 48 / 160 (48..63) score 0.0!
        for r_loc in range(16):
            assert score_by_iid[f"ARC-Challenge-64:row_{r_loc:03d}"] == 1.0
            assert score_by_iid[f"GSM8K-64:row_{r_loc:03d}"] == 1.0
        for r_loc in range(48, 64):
            assert score_by_iid[f"ARC-Challenge-64:row_{r_loc:03d}"] == 0.0
            assert score_by_iid[f"GSM8K-64:row_{r_loc:03d}"] == 0.0
        outputs_by_bs[bs] = out_b

    # 100% batch-size invariance across batch_size = 16, 24, 32
    ref_16 = outputs_by_bs[16]
    for bs_cmp in (24, 32):
        cmp_doc = outputs_by_bs[bs_cmp]
        assert cmp_doc["ordered_item_ids"] == ref_16["ordered_item_ids"]
        assert cmp_doc["nonexec_item_results"] == ref_16["nonexec_item_results"]
        ref_jobs_stripped = [
            {k: v for k, v in j.items() if k != "arm_id"}
            for j in ref_16["coding_judge_jobs"]
        ]
        cmp_jobs_stripped = [
            {k: v for k, v in j.items() if k != "arm_id"}
            for j in cmp_doc["coding_judge_jobs"]
        ]
        assert cmp_jobs_stripped == ref_jobs_stripped

    # Fail-closed post-generate token length guard when generate() exceeds cap
    overage_stub = _DeterministicLateAnswerSubjectStub(
        enforce_exact_row_caps=False,
        extra_overage_tokens=1,
    )
    with pytest.raises(RuntimeError, match="exceeded max_new_tokens"):
        _generate_and_grade_nonexec_llm_on_640_aa_mirror(
            "synthetic_overage_guard",
            overage_stub,
            tok_stub,
            [dict(x) for x in eval_items_640[:4]],
            pre_eval_freeze_sha256=freeze_sha,
            eval_item_manifest_sha256=manifest_sha,
            batch_size=4,
            device="cpu",
        )


def test_v17_item2_pre_judge_cross_shard_pairing_and_absent_reference_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    import model_zoo.muat_lib.hyper_tangent_flagship1 as ht_lib
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        PINNED_DISPATCH_MANIFEST_V1_10_SHA256,
        _compute_fail_closed_paired_deltas_for_finalized_arms,
        run_flagship1_isolated_cpu_code_judge_remote,
    )

    # 0. Verify deterministic canonical JSON eval_bank_sha256 invariance across separate .pt writes
    eval_items_640 = _build_synthetic_640_aa_mirror_eval_items()
    ordered_ids = [str(it["item_id"]) for it in eval_items_640]
    manifest_sha = hashlib.sha256(
        json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    vis_u8 = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    vis_u8[1, :, :, :] = 255
    vis_y = torch.tensor([3, 7], dtype=torch.long)
    vis_idents = build_vision_eval_item_identities("v1_fine", vis_u8, labels=vis_y)
    assert [r["label"] for r in vis_idents] == [3, 7]
    payload_a = {
        "d_eval_item_manifest_sha256": manifest_sha,
        "d_eval_llm_640": eval_items_640,
        "d_eval_vision": {"v1_fine": (torch.zeros((2, 3, 8, 8)), vis_y)},
        "d_eval_vision_item_identities": {"v1_fine": vis_idents},
        "worker_transient_note": "container_shard_4",
    }
    payload_b = {
        "d_eval_item_manifest_sha256": manifest_sha,
        "d_eval_llm_640": copy.deepcopy(eval_items_640),
        "d_eval_vision": {"v1_fine": (torch.ones((2, 3, 8, 8)), vis_y.clone())},
        "d_eval_vision_item_identities": {"v1_fine": copy.deepcopy(vis_idents)},
        "worker_transient_note": "container_shard_5_different_pt_bytes",
    }
    meta_a = save_hash_verified_split_cache(
        payload_a,
        tmp_path / "sh4_cache" / "eval_splits.pt",
        tmp_path / "sh4_cache" / "eval_splits_meta.json",
        split_role="eval_only",
        dataset_revisions=PINNED_STAGE1B_DATASET_REVISIONS,
        ordered_item_ids=ordered_ids,
    )
    meta_b = save_hash_verified_split_cache(
        payload_b,
        tmp_path / "sh5_cache" / "eval_splits.pt",
        tmp_path / "sh5_cache" / "eval_splits_meta.json",
        split_role="eval_only",
        dataset_revisions=PINNED_STAGE1B_DATASET_REVISIONS,
        ordered_item_ids=ordered_ids,
    )
    assert meta_a["pt_file_sha256"] != meta_b["pt_file_sha256"]
    assert meta_a["eval_splits_pt_file_sha256"] == meta_a["pt_file_sha256"]
    assert meta_a["content_sha256"] == meta_b["content_sha256"]
    assert meta_a["content_sha256"] == compute_deterministic_eval_bank_content_sha256(
        payload_a
    )
    mutated_payload = copy.deepcopy(payload_a)
    mutated_payload["d_eval_vision_item_identities"]["v1_fine"][0]["label"] = 99
    assert (
        compute_deterministic_eval_bank_content_sha256(mutated_payload)
        != meta_a["content_sha256"]
    )

    # 1. Build full 640-item (64 x 10) alternating 0/1 Wave-3 bundles across all 42 canonical arms
    roster_spec = derive_canonical_wave3_arm_roster_spec()
    fit_sha = "a" * 64
    eval_sha = str(meta_a["content_sha256"])
    sel_sha = "b" * 64
    freeze_sha = "c" * 64
    five_digests = {
        "eval_bank_sha256": eval_sha,
        "eval_item_manifest_sha256": manifest_sha,
        "fit_bank_sha256": fit_sha,
        "pre_eval_freeze_sha256": freeze_sha,
        "selected_weights_and_readouts_sha256": sel_sha,
    }

    def _make_alternating_640_arm_bundle(arm_id: str) -> dict[str, object]:
        nonexec_list: list[dict[str, object]] = []
        jobs_list: list[dict[str, object]] = []
        for it in eval_items_640:
            sb = str(it["sub_benchmark"])
            iid = str(it["item_id"])
            r_loc = int(it["local_row_idx"])
            want_pass = (r_loc % 2) == 1
            if sb == "LiveCodeBench-PublicIO-64":
                jobs_list.append(
                    {
                        "arm_id": arm_id,
                        "candidate_code": "print(1)\n" if want_pass else "print(0)\n",
                        "harness": {
                            "io_cases": [{"input": "1\n", "output": "1\n"}],
                            "sub_benchmark": sb,
                        },
                        "item_id": iid,
                        "sub_benchmark": sb,
                    }
                )
            elif sb in ("HumanEval-OfficialCheck-64", "MBPP-TestList-64"):
                jobs_list.append(
                    {
                        "arm_id": arm_id,
                        "candidate_code": "ans = 1\n" if want_pass else "ans = 0\n",
                        "harness": {
                            "sub_benchmark": sb,
                            "test_code": "assert ans == 1\n",
                        },
                        "item_id": iid,
                        "sub_benchmark": sb,
                    }
                )
            else:
                nonexec_list.append(
                    {
                        "item_id": iid,
                        "score": 1.0 if want_pass else 0.0,
                        "sub_benchmark": sb,
                    }
                )
        return {
            "arm_id": arm_id,
            "arm_materialized_digest_sha256": "d" * 64,
            "coding_judge_jobs": jobs_list,
            "efficiency_metrology": {
                "latency_ms": 1.0,
                "live_peak_vram_bytes": 0,
                "mean_output_tokens_per_problem": 16.0,
                "tokens_per_sec": 100.0,
            },
            **five_digests,
            "n_coding_candidates": len(jobs_list),
            "n_nonexec_graded": len(nonexec_list),
            "nonexec_item_results": nonexec_list,
            "ordered_item_ids": list(ordered_ids),
        }

    per_sh_arms = roster_spec["per_shard_ordered_llm_arm_ids"]
    per_sh_refs = roster_spec["paired_reference_by_shard"]
    vis_anchors_doc = {
        str(v_id).removeprefix("vision_anchor:"): {"composite": 0.5}
        for v_id in roster_spec["vision_anchor_arm_ids"]
    }
    vis_rows_doc = [
        {"backbone": "google/vit-base-patch16-224", "method_label": str(lbl)}
        for lbl in roster_spec["vision_regime_a_method_labels"]
    ]
    valid_shards = [
        {
            "arm_bundles": [
                _make_alternating_640_arm_bundle(aid) for aid in per_sh_arms["shard_4"]
            ],
            **five_digests,
            "paired_reference_by_arm": dict(per_sh_refs["shard_4"]),
            "shard_id": 4,
            "vision_anchor_results": vis_anchors_doc,
            "vision_eval_rows": vis_rows_doc,
        },
        {
            "arm_bundles": [
                _make_alternating_640_arm_bundle(aid) for aid in per_sh_arms["shard_5"]
            ],
            **five_digests,
            "paired_reference_by_arm": dict(per_sh_refs["shard_5"]),
            "shard_id": 5,
        },
        {
            "arm_bundles": [
                _make_alternating_640_arm_bundle(aid) for aid in per_sh_arms["shard_6"]
            ],
            **five_digests,
            "paired_reference_by_arm": dict(per_sh_refs["shard_6"]),
            "shard_id": 6,
        },
    ]

    pre_audit = validate_wave3_cross_shard_pairing_and_roster(
        valid_shards,
        expected_ordered_llm_arm_ids=roster_spec["ordered_llm_arm_ids"],
        expected_paired_references=roster_spec["paired_reference_by_arm"],
        expected_n_per_subbenchmark=64,
        expected_vision_row_count=14,
    )
    assert pre_audit["all_pre_judge_checks_passed"] is True
    assert pre_audit["n_total_llm_arms_verified"] == 42
    assert pre_audit["n_paired_references_verified"] == 23
    assert pre_audit["n_vision_rows_verified"] == 14
    assert pre_audit["per_shard_llm_arm_counts"] == [15, 15, 12]

    # Valid 640-item (64 x 10) target + reference judge aggregation -> exact paired CI [0.0, 0.0]
    tgt_aid = "rega_0p5b:hyper_tangent_bf16"
    ref_aid = "anchor:Qwen/Qwen2.5-0.5B-Instruct"
    tgt_bundle = _make_alternating_640_arm_bundle(tgt_aid)
    ref_bundle = _make_alternating_640_arm_bundle(ref_aid)
    pair_bundle_audit = validate_eval_arm_bundles_bijection_and_order(
        [ref_bundle, tgt_bundle],
        expected_n_per_subbenchmark=64,
    )
    assert pair_bundle_audit["n_arms_validated"] == 2
    assert pair_bundle_audit["n_total_items_per_arm"] == 640
    two_arm_jobs = [
        *list(ref_bundle["coding_judge_jobs"]),
        *list(tgt_bundle["coding_judge_jobs"]),
    ]
    for secret_var in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "MODAL_TOKEN_SECRET",
    ):
        monkeypatch.delenv(secret_var, raising=False)
    valid_judge_res = run_flagship1_isolated_cpu_code_judge_remote.local(
        {
            "arm_bundles": [ref_bundle, tgt_bundle],
            "expected_manifest_sha256": PINNED_DISPATCH_MANIFEST_V1_10_SHA256,
            "jobs": two_arm_jobs,
            "n_bootstrap": 200,
            "paired_reference_by_arm": {tgt_aid: ref_aid},
            "timeout_sec": 2.5,
        }
    )
    fin_tgt = valid_judge_res["finalized_arms"][tgt_aid]
    fin_ref = valid_judge_res["finalized_arms"][ref_aid]
    assert fin_tgt["n_total_items"] == 640 and fin_ref["n_total_items"] == 640
    assert fin_tgt["aa_mirror_composite_index"] == 0.5
    assert fin_ref["aa_mirror_composite_index"] == 0.5
    assert fin_tgt["paired_delta_vs_origin"]["composite_delta_point"] == 0.0
    assert fin_tgt["paired_delta_vs_origin"]["composite_delta_95ci"] == [0.0, 0.0]
    for p_delta in fin_tgt["paired_delta_vs_origin"]["pillar_deltas"].values():
        assert p_delta["delta_point"] == 0.0
        assert p_delta["delta_95ci"] == [0.0, 0.0]

    # From here on, arm a sentinel on run_isolated_cpu_code_judge_batch to PROVE every
    # invalid perturbation is rejected BEFORE judge candidate execution begins!
    def _must_not_enter_code_judge(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("Code judge scoring executed despite invalid Wave-3 bundle!")

    monkeypatch.setattr(
        ht_lib, "run_isolated_cpu_code_judge_batch", _must_not_enter_code_judge
    )

    def _assert_pre_judge_and_judge_reject(
        bad_shards: list[dict[str, object]],
        bad_judge_payload: dict[str, object] | None = None,
        *,
        exc_types: tuple[type[BaseException], ...] = (ValueError, KeyError),
    ) -> None:
        with pytest.raises(exc_types):
            validate_wave3_cross_shard_pairing_and_roster(
                bad_shards,
                expected_ordered_llm_arm_ids=roster_spec["ordered_llm_arm_ids"],
                expected_paired_references=roster_spec["paired_reference_by_arm"],
                expected_n_per_subbenchmark=64,
                expected_vision_row_count=14,
            )
        if bad_judge_payload is not None:
            with pytest.raises(exc_types):
                run_flagship1_isolated_cpu_code_judge_remote.local(
                    {
                        "expected_manifest_sha256": (
                            PINNED_DISPATCH_MANIFEST_V1_10_SHA256
                        ),
                        **bad_judge_payload,
                    }
                )

    # Perturbation 1: Reversing one arm's ordered_item_ids (both stale AND recomputed manifest SHA)
    rev_ids = list(reversed(ordered_ids))
    rev_man_sha = hashlib.sha256(
        json.dumps(rev_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sh_rev_stale = copy.deepcopy(valid_shards)
    sh_rev_stale[0]["arm_bundles"][8]["ordered_item_ids"] = rev_ids
    _assert_pre_judge_and_judge_reject(
        sh_rev_stale,
        {
            "arm_bundles": [copy.deepcopy(ref_bundle), sh_rev_stale[0]["arm_bundles"][8]],
            "jobs": [],
            "paired_reference_by_arm": {tgt_aid: ref_aid},
        },
        exc_types=(ValueError,),
    )
    sh_rev_rehashed = copy.deepcopy(valid_shards)
    sh_rev_rehashed[0]["arm_bundles"][8]["ordered_item_ids"] = rev_ids
    sh_rev_rehashed[0]["arm_bundles"][8]["eval_item_manifest_sha256"] = rev_man_sha
    _assert_pre_judge_and_judge_reject(
        sh_rev_rehashed,
        {
            "arm_bundles": [
                copy.deepcopy(ref_bundle),
                sh_rev_rehashed[0]["arm_bundles"][8],
            ],
            "jobs": [],
            "paired_reference_by_arm": {tgt_aid: ref_aid},
        },
        exc_types=(ValueError,),
    )
    # Direct bootstrap item_ids order guard on alternating 0/1 reversal
    alt_scores = {
        sb: [float(i % 2) for i in range(64)]
        for p in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.values()
        for sb in p
    }
    id_map_fwd = {
        sb: [f"{sb}:row_{i:03d}" for i in range(64)]
        for p in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.values()
        for sb in p
    }
    id_map_rev = {sb: list(reversed(ids)) for sb, ids in id_map_fwd.items()}
    with pytest.raises(ValueError, match="item_ids order mismatch"):
        compute_hierarchical_aa_mirror_bootstrap(
            alt_scores,
            reference_subbenchmark_scores=alt_scores,
            item_ids_by_subbenchmark=id_map_fwd,
            reference_item_ids_by_subbenchmark=id_map_rev,
            n_bootstrap=50,
        )

    # Perturbation 2: Mismatched or empty 5-tuple SHA-256 digests
    for sha_key in (
        "eval_bank_sha256",
        "fit_bank_sha256",
        "selected_weights_and_readouts_sha256",
        "pre_eval_freeze_sha256",
        "eval_item_manifest_sha256",
    ):
        for bad_val in ("", "f" * 64):
            sh_bad_sha = copy.deepcopy(valid_shards)
            sh_bad_sha[0]["arm_bundles"][8][sha_key] = bad_val
            _assert_pre_judge_and_judge_reject(
                sh_bad_sha,
                {
                    "arm_bundles": [
                        copy.deepcopy(ref_bundle),
                        sh_bad_sha[0]["arm_bundles"][8],
                    ],
                    "jobs": [],
                    "paired_reference_by_arm": {tgt_aid: ref_aid},
                },
                exc_types=(ValueError,),
            )

    # Perturbation 3: Imbalanced subbenchmark counts (63 + 65 = 640) or swapped sub_benchmark label
    sh_imbal = copy.deepcopy(valid_shards)
    for sh_doc in sh_imbal:
        for ab_doc in sh_doc["arm_bundles"]:
            for nr_doc in ab_doc["nonexec_item_results"]:
                if nr_doc["item_id"] == "GSM8K-64:row_000":
                    nr_doc["sub_benchmark"] = "MATH-500-64"
                    break
    _assert_pre_judge_and_judge_reject(
        sh_imbal,
        {
            "arm_bundles": sh_imbal[0]["arm_bundles"][:2],
            "jobs": [],
        },
        exc_types=(ValueError,),
    )
    sh_swapped_sb = copy.deepcopy(valid_shards)
    one_ab = sh_swapped_sb[0]["arm_bundles"][8]
    for nr_doc in one_ab["nonexec_item_results"]:
        if nr_doc["item_id"] == "GSM8K-64:row_000":
            nr_doc["sub_benchmark"] = "MATH-500-64"
        elif nr_doc["item_id"] == "MATH-500-64:row_000":
            nr_doc["sub_benchmark"] = "GSM8K-64"
    _assert_pre_judge_and_judge_reject(
        sh_swapped_sb,
        {
            "arm_bundles": [copy.deepcopy(ref_bundle), one_ab],
            "jobs": [],
        },
        exc_types=(ValueError,),
    )

    # Perturbation 4: Missing, duplicate, or overlapping nonexec_item_results / coding_judge_jobs IDs
    sh_missing_item = copy.deepcopy(valid_shards)
    sh_missing_item[0]["arm_bundles"][8]["nonexec_item_results"].pop()
    _assert_pre_judge_and_judge_reject(
        sh_missing_item,
        {"arm_bundles": [sh_missing_item[0]["arm_bundles"][8]], "jobs": []},
        exc_types=(ValueError,),
    )
    sh_dup_item = copy.deepcopy(valid_shards)
    dup_nr = copy.deepcopy(sh_dup_item[0]["arm_bundles"][8]["nonexec_item_results"][0])
    sh_dup_item[0]["arm_bundles"][8]["nonexec_item_results"][1] = dup_nr
    _assert_pre_judge_and_judge_reject(
        sh_dup_item,
        {"arm_bundles": [sh_dup_item[0]["arm_bundles"][8]], "jobs": []},
        exc_types=(ValueError,),
    )
    sh_overlap_item = copy.deepcopy(valid_shards)
    ov_ab = sh_overlap_item[0]["arm_bundles"][8]
    ov_code_id = str(ov_ab["coding_judge_jobs"][0]["item_id"])
    ov_ab["nonexec_item_results"].append(
        {"item_id": ov_code_id, "score": 1.0, "sub_benchmark": "LiveCodeBench-PublicIO-64"}
    )
    _assert_pre_judge_and_judge_reject(
        sh_overlap_item,
        {"arm_bundles": [ov_ab], "jobs": []},
        exc_types=(ValueError,),
    )

    # Perturbation 5: Missing or duplicate arm_id across Shards 4..6 (and missing Vision row)
    sh_missing_arm = copy.deepcopy(valid_shards)
    sh_missing_arm[2]["arm_bundles"].pop()
    _assert_pre_judge_and_judge_reject(sh_missing_arm, None, exc_types=(ValueError,))

    sh_dup_arm = copy.deepcopy(valid_shards)
    sh_dup_arm[2]["arm_bundles"][-1]["arm_id"] = sh_dup_arm[1]["arm_bundles"][0]["arm_id"]
    for cj in sh_dup_arm[2]["arm_bundles"][-1]["coding_judge_jobs"]:
        cj["arm_id"] = sh_dup_arm[1]["arm_bundles"][0]["arm_id"]
    _assert_pre_judge_and_judge_reject(
        sh_dup_arm,
        {
            "arm_bundles": [
                sh_dup_arm[1]["arm_bundles"][0],
                sh_dup_arm[2]["arm_bundles"][-1],
            ],
            "jobs": [],
        },
        exc_types=(ValueError,),
    )

    sh_missing_vis = copy.deepcopy(valid_shards)
    sh_missing_vis[0]["vision_eval_rows"].pop()
    _assert_pre_judge_and_judge_reject(sh_missing_vis, None, exc_types=(ValueError,))

    # Perturbation 6: Absent ref_aid in paired_reference_by_arm BOTH pre-judge AND directly
    # inside the paired-delta loop (lines 5459-5469), plus Judge #2 report-assembly guards
    sh_absent_ref = copy.deepcopy(valid_shards)
    sh_absent_ref[0]["paired_reference_by_arm"][tgt_aid] = "anchor:ABSENT_ORIGIN_MODEL"
    _assert_pre_judge_and_judge_reject(
        sh_absent_ref,
        {
            "arm_bundles": [copy.deepcopy(ref_bundle), copy.deepcopy(tgt_bundle)],
            "jobs": [],
            "paired_reference_by_arm": {tgt_aid: "anchor:ABSENT_ORIGIN_MODEL"},
        },
        exc_types=(KeyError,),
    )

    # Direct invocation of _compute_fail_closed_paired_deltas_for_finalized_arms (lines 5459-5469)
    fin_map_direct = {tgt_aid: copy.deepcopy(fin_tgt), ref_aid: copy.deepcopy(fin_ref)}
    scores_direct = {tgt_aid: alt_scores, ref_aid: alt_scores}
    ids_direct = {tgt_aid: id_map_fwd, ref_aid: id_map_fwd}
    with pytest.raises(KeyError, match="absent from sub_scores_by_arm"):
        _compute_fail_closed_paired_deltas_for_finalized_arms(
            copy.deepcopy(fin_map_direct),
            scores_direct,
            ids_direct,
            {tgt_aid: "anchor:ABSENT_ORIGIN_MODEL"},
            n_bootstrap=50,
        )
    with pytest.raises(KeyError, match="absent from sub_scores_by_arm"):
        _compute_fail_closed_paired_deltas_for_finalized_arms(
            copy.deepcopy(fin_map_direct),
            scores_direct,
            ids_direct,
            {"rega_ABSENT_TARGET": ref_aid},
            n_bootstrap=50,
        )
    fin_mismatch_ids = copy.deepcopy(fin_map_direct)
    fin_mismatch_ids[ref_aid]["item_ids"] = rev_ids
    with pytest.raises(ValueError, match="item_ids mismatch"):
        _compute_fail_closed_paired_deltas_for_finalized_arms(
            fin_mismatch_ids,
            scores_direct,
            ids_direct,
            {tgt_aid: ref_aid},
            n_bootstrap=50,
        )

    # Report assembly disjointness & anchor_repo_to_arm_id target checks in Judge #2
    with pytest.raises(ValueError, match="Overlapping arm_ids"):
        run_flagship1_isolated_cpu_code_judge_remote.local(
            {
                "arm_bundles": [copy.deepcopy(ref_bundle), copy.deepcopy(tgt_bundle)],
                "assemble_stage1_report_bundle": {
                    "anchor_repo_to_arm_id": {},
                    "shard4_finalized_arms": {tgt_aid: copy.deepcopy(fin_tgt)},
                },
                "expected_manifest_sha256": PINNED_DISPATCH_MANIFEST_V1_10_SHA256,
                "jobs": [],
                "paired_reference_by_arm": {tgt_aid: ref_aid},
            }
        )
    with pytest.raises(KeyError, match="missing from combined Wave-3 finalized arms"):
        run_flagship1_isolated_cpu_code_judge_remote.local(
            {
                "arm_bundles": [copy.deepcopy(ref_bundle), copy.deepcopy(tgt_bundle)],
                "assemble_stage1_report_bundle": {
                    "anchor_repo_to_arm_id": {
                        "Qwen/Qwen2.5-99B-Ghost": "anchor:Qwen/Qwen2.5-99B-Ghost"
                    },
                    "shard4_finalized_arms": {},
                },
                "expected_manifest_sha256": PINNED_DISPATCH_MANIFEST_V1_10_SHA256,
                "jobs": [],
                "paired_reference_by_arm": {tgt_aid: ref_aid},
            }
        )


def test_v17_item3_driver_derived_roster_42_arms_15_15_12_and_sha256() -> None:
    import hashlib

    from milestones.scripts.modal_flagship1_hyper_decoder import (
        FLAGSHIP1_STUDY_SUBCAP_USD,
        PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256,
        PINNED_HISTORICAL_CENSUS_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_6_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_6_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        build_flagship1_phase1a_manifest_v1_1,
        build_flagship1_phase1a_manifest_v1_2,
        build_flagship1_phase1a_manifest_v1_3,
        build_flagship1_phase1a_manifest_v1_4,
        build_flagship1_phase1a_manifest_v1_5,
        build_flagship1_phase1a_manifest_v1_6,
        build_flagship1_phase1a_manifest_v1_7,
        verify_flagship1_driver_ast_and_phase1b_gate,
    )
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        derive_canonical_wave3_arm_roster_spec as driver_derive_roster_spec,
    )

    expected_roster_sha = (
        "9adcca618d2ba7f7832d9c806e64fd531b1d5404d297dc17ddb52467d3aaf8d9"
    )
    assert expected_roster_sha == PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
    assert (
        PINNED_HISTORICAL_MANIFEST_V1_6_SHA256
        == "6c97368141bbb46253d75394cb6bc3b65bb5569ecbab8fbbe4bdfd03295c7238"
    )
    assert (
        PINNED_HISTORICAL_RECEIPT_V1_6_SHA256
        == "636fed5d1692b8d6b64167619be287a990bf8ca16b3e0ba7f4ffb8e5321dd1a4"
    )

    # 1. Verify driver-derived canonical Wave-3 roster (0 hand-counted magic integers)
    roster_spec = derive_canonical_wave3_arm_roster_spec()
    assert roster_spec == driver_derive_roster_spec()
    ordered_ids = roster_spec["ordered_llm_arm_ids"]
    assert len(ordered_ids) == 42
    assert len(set(ordered_ids)) == 42
    assert roster_spec["n_total_llm_arms"] == 42
    assert roster_spec["n_llm_anchor_arms"] == 23
    assert roster_spec["n_llm_derived_arms"] == 19
    assert len(roster_spec["llm_anchor_arm_ids"]) == 23
    assert len(roster_spec["llm_derived_arm_ids"]) == 19
    assert roster_spec["n_valid_paired_references"] == 23
    assert len(roster_spec["paired_reference_by_arm"]) == 23
    assert roster_spec["per_shard_llm_arm_counts"] == {
        "shard_4": 15,
        "shard_5": 15,
        "shard_6": 12,
    }
    assert roster_spec["per_shard_anchor_and_derived_counts"] == {
        "shard_4": {"anchors": 8, "derived": 7},
        "shard_5": {"anchors": 15, "derived": 0},
        "shard_6": {"anchors": 0, "derived": 12},
    }
    assert roster_spec["n_vision_anchor_rows"] == 7
    assert roster_spec["n_vision_regime_a_rows"] == 7
    assert roster_spec["n_vision_rows"] == 14
    recomputed_sha = hashlib.sha256(
        json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recomputed_sha == expected_roster_sha
    assert roster_spec["ordered_llm_arm_ids_sha256"] == expected_roster_sha

    # Verify per-judge reference co-location in derived schedule
    sh4_set = set(roster_spec["per_shard_ordered_llm_arm_ids"]["shard_4"])
    sh56_set = set(roster_spec["per_shard_ordered_llm_arm_ids"]["shard_5"]) | set(
        roster_spec["per_shard_ordered_llm_arm_ids"]["shard_6"]
    )
    for aid, ref_aid in roster_spec["paired_reference_by_shard"]["shard_4"].items():
        assert aid in sh4_set and ref_aid in sh4_set
    for aid, ref_aid in roster_spec["paired_reference_by_shard"]["shard_6"].items():
        assert aid in sh56_set and ref_aid in sh56_set

    # 2. All 15 historical v1.0..v1.6 files untouched + all 6 v1.1..v1.6 builders round-trip identically
    repo_root = Path(__file__).resolve().parents[3]
    m6_dir = repo_root / "milestones" / "06_empirical_and_open_llms"
    expected_15_historical_files = {
        "flagship1_phase1a_census.json": PINNED_HISTORICAL_CENSUS_SHA256,
        "flagship1_phase1a_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1.json": PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        "flagship1_phase1a_manifest_v1_1.json": PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_1.json": PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        "flagship1_phase1a_manifest_v1_2.json": PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_2.json": PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        "flagship1_phase1a_manifest_v1_3.json": PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_3.json": PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        "flagship1_phase1a_manifest_v1_4.json": PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_4.json": PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        "flagship1_phase1a_manifest_v1_5.json": PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_5.json": PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        "flagship1_phase1a_manifest_v1_6.json": PINNED_HISTORICAL_MANIFEST_V1_6_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_6.json": PINNED_HISTORICAL_RECEIPT_V1_6_SHA256,
    }
    assert len(expected_15_historical_files) == 15
    for fn, exp_sha in expected_15_historical_files.items():
        got_sha = hashlib.sha256((m6_dir / fn).read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"Historical artifact {fn} drifted: {got_sha} != {exp_sha}"

    census_doc = json.loads(
        (m6_dir / "flagship1_phase1a_census.json").read_text(encoding="utf-8")
    )
    for builder_fn, exp_sha in (
        (build_flagship1_phase1a_manifest_v1_1, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        (build_flagship1_phase1a_manifest_v1_2, PINNED_HISTORICAL_MANIFEST_V1_2_SHA256),
        (build_flagship1_phase1a_manifest_v1_3, PINNED_HISTORICAL_MANIFEST_V1_3_SHA256),
        (build_flagship1_phase1a_manifest_v1_4, PINNED_HISTORICAL_MANIFEST_V1_4_SHA256),
        (build_flagship1_phase1a_manifest_v1_5, PINNED_HISTORICAL_MANIFEST_V1_5_SHA256),
        (build_flagship1_phase1a_manifest_v1_6, PINNED_HISTORICAL_MANIFEST_V1_6_SHA256),
    ):
        built_doc = builder_fn(census_doc, PINNED_HISTORICAL_CENSUS_SHA256)
        built_txt = json.dumps(built_doc, indent=2, sort_keys=True) + "\n"
        assert hashlib.sha256(built_txt.encode("utf-8")).hexdigest() == exp_sha

    # 3. Verify v1.7 manifest & audit_stage1b_memory_and_time_estimates_v1_7 match derived roster
    man_v1_7 = build_flagship1_phase1a_manifest_v1_7(
        census_doc, PINNED_HISTORICAL_CENSUS_SHA256
    )
    mem_v17 = audit_stage1b_memory_and_time_estimates_v1_7()
    assert man_v1_7["protocol_version"] == "v1.7"
    assert man_v1_7["schema_version"] == "muat_flagship1_phase1a_manifest_v1_7"
    assert man_v1_7["study_subcap_usd"] == FLAGSHIP1_STUDY_SUBCAP_USD == 16.5
    assert (
        man_v1_7["pinned_historical_manifest_v1_6_sha256"]
        == PINNED_HISTORICAL_MANIFEST_V1_6_SHA256
    )
    assert (
        man_v1_7["pinned_historical_falsifier_receipt_v1_6_sha256"]
        == PINNED_HISTORICAL_RECEIPT_V1_6_SHA256
    )
    assert man_v1_7["wave3_driver_derived_arm_roster_spec"] == roster_spec
    assert man_v1_7["stage1b_memory_and_time_audit"] == mem_v17

    v17_rec = mem_v17["v17_driver_derived_wave3_roster_reconciliation"]
    assert v17_rec["n_total_llm_arms"] == 42
    assert v17_rec["n_llm_anchor_arms"] == 23
    assert v17_rec["n_llm_derived_arms"] == 19
    assert v17_rec["n_valid_paired_references"] == 23
    assert v17_rec["n_vision_rows"] == 14
    assert v17_rec["per_shard_llm_arm_counts"] == {
        "shard_4": 15,
        "shard_5": 15,
        "shard_6": 12,
    }
    assert v17_rec["ordered_llm_arm_ids_sha256"] == expected_roster_sha
    v16_updated = mem_v17["v16_svd_and_wave3_throughput_reconciliation"]
    assert v16_updated["registered_llm_640_item_arms_total"] == 42
    assert (
        v16_updated["shard4_sub1b_llm_arm_count"]
        + v16_updated["shard5_1b_plus_anchor_arm_count"]
        + v16_updated["shard6_1b_plus_decoded_and_baseline_arm_count"]
        == 42
    )

    plan_v17 = man_v1_7["stage1b_gpu_execution_and_cost_plan"]
    bud_v17 = plan_v17["budget_envelope_reconciliation"]
    assert plan_v17["exact_published_resource_upper_bound_usd"] == 7.3250864
    assert plan_v17["required_authoritative_reservation_usd"] == 7.35
    assert bud_v17["retained_v16_astra_review_app_id"] == "ap-6681VxegknH4Luyeo4VxUB"
    assert bud_v17["projected_flagship1_total_after_v17_stage1b_usd"] == 16.289004
    assert bud_v17["projected_global_total_after_v17_stage1b_usd"] == 46.232326
    ast_v17 = verify_flagship1_driver_ast_and_phase1b_gate()
    assert ast_v17["reconciled_study_worst_case_after_v17_stage1b_usd"] == 16.289004
    assert ast_v17["reconciled_global_worst_case_after_v17_stage1b_usd"] == 46.232326


def test_v1_8_safe_weights_only_bin_loader_legacy_canonicalization_and_fail_closed(
    tmp_path: Path,
) -> None:
    from transformers import (
        BertConfig,
        BertForMaskedLM,
        ViTConfig,
        ViTForImageClassification,
    )

    ast_res = verify_safe_weights_only_ast()
    assert ast_res["all_weights_only_true"] is True
    assert ast_res["torch_load_calls_checked"] >= 2

    # 1. Synthetic .bin-only Vision classifier preserving native classification head
    vis_dir = tmp_path / "bin_only_vision"
    vis_dir.mkdir()
    vis_cfg = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_labels=17,
    )
    vis_cfg.architectures = ["ViTForImageClassification"]
    vis_cfg.save_pretrained(vis_dir)
    torch.manual_seed(20261811)
    vis_orig = ViTForImageClassification(vis_cfg).eval()
    torch.save(vis_orig.state_dict(), vis_dir / "pytorch_model.bin")
    assert not (vis_dir / "model.safetensors").exists()

    vis_loaded, vis_aud = load_pinned_hf_checkpoint_safe_weights_only(
        vis_dir,
        modality="vision",
        config=SafeBinLoadConfig(local_files_only=True),
    )
    assert vis_aud["weights_only_enforced"] is True
    assert vis_aud["source_kind"] == "local_pytorch_bin_weights_only_true"
    assert vis_aud["missing_weight_keys"] == []
    assert vis_aud["unexpected_non_head_keys"] == []
    x_img = torch.randn((2, 3, 32, 32))
    with torch.no_grad():
        assert torch.equal(vis_loaded(x_img).logits, vis_orig(x_img).logits)

    # 2. Synthetic .bin-only legacy bert-tiny checkpoint (no model_type, no architectures, gamma/beta + cls.* head)
    bert_dir = tmp_path / "bin_only_bert_tiny"
    bert_dir.mkdir()
    bert_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
    )
    bert_cfg.architectures = None
    bert_cfg.save_pretrained(bert_dir)
    raw_bert_cfg_json = json.loads((bert_dir / "config.json").read_text(encoding="utf-8"))
    raw_bert_cfg_json.pop("model_type", None)
    (bert_dir / "config.json").write_text(
        json.dumps(raw_bert_cfg_json, indent=2), encoding="utf-8"
    )
    vocab_lines = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [
        f"tok{i}" for i in range(123)
    ]
    (bert_dir / "vocab.txt").write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
    from transformers import AutoConfig

    with pytest.raises(ValueError, match="model_type"):
        _ = AutoConfig.from_pretrained(bert_dir, local_files_only=True)
    torch.manual_seed(20261812)
    mlm_src = BertForMaskedLM(bert_cfg).eval()
    legacy_sd: dict[str, torch.Tensor] = {}
    for k, v in mlm_src.state_dict().items():
        if "LayerNorm.weight" in k:
            legacy_sd[k.replace("LayerNorm.weight", "LayerNorm.gamma")] = v.clone()
        elif "LayerNorm.bias" in k:
            legacy_sd[k.replace("LayerNorm.bias", "LayerNorm.beta")] = v.clone()
        else:
            legacy_sd[k] = v.clone()
    torch.save(legacy_sd, bert_dir / "pytorch_model.bin")

    b_mod1, b_aud1 = load_deterministic_masked_encoder_subject(
        bert_dir, local_files_only=True
    )
    b_mod2, b_aud2 = load_deterministic_masked_encoder_subject(
        bert_dir, local_files_only=True
    )
    b_tok = load_pinned_stage1_tokenizer_for_subject(
        bert_dir,
        None,
        "masked_text_encoder",
        b_mod1.config,
        family_group="bert_encoder",
        local_files_only=True,
    )
    assert b_tok.vocab_size == 128
    assert b_tok.padding_side == "right"
    assert isinstance(b_mod1.config, BertConfig)
    assert b_aud1["readout_mode"] == "deterministic_backbone_cosine"
    assert b_aud2["readout_mode"] == "deterministic_backbone_cosine"
    assert b_aud1["missing_weight_keys"] == []
    tok_ids = torch.tensor([[1, 7, 13, 19], [2, 8, 14, 20]], dtype=torch.long)
    with torch.no_grad():
        out1 = b_mod1(tok_ids).last_hidden_state
        out2 = b_mod2(tok_ids).last_hidden_state
    assert torch.equal(out1, out2)

    # Negative controls on legacy-BERT fallback:
    # (a) Same generic + BERT fields with contradictory non-BERT architecture -> reject!
    non_bert_arch_dir = tmp_path / "neg_non_bert_arch"
    non_bert_arch_dir.mkdir()
    (non_bert_arch_dir / "config.json").write_text(
        json.dumps(
            {**raw_bert_cfg_json, "architectures": ["RobertaForMaskedLM"]}, indent=2
        ),
        encoding="utf-8",
    )
    torch.save(legacy_sd, non_bert_arch_dir / "pytorch_model.bin")
    with pytest.raises(ValueError, match="model_type"):
        _ = load_deterministic_masked_encoder_subject(
            non_bert_arch_dir, local_files_only=True
        )

    # (b) Blank model_type="" key present -> reject!
    blank_mt_dir = tmp_path / "neg_blank_model_type"
    blank_mt_dir.mkdir()
    (blank_mt_dir / "config.json").write_text(
        json.dumps({**raw_bert_cfg_json, "model_type": ""}, indent=2),
        encoding="utf-8",
    )
    torch.save(legacy_sd, blank_mt_dir / "pytorch_model.bin")
    with pytest.raises(ValueError, match=r"model[_ ]type"):
        _ = load_deterministic_masked_encoder_subject(
            blank_mt_dir, local_files_only=True
        )

    # (c) Generic hidden_size/layers/heads/vocab only (no BERT-specific config/key evidence) -> reject!
    generic_only_dir = tmp_path / "neg_generic_only"
    generic_only_dir.mkdir()
    (generic_only_dir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "vocab_size": 128,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.save(
        {"model.layers.0.self_attn.q_proj.weight": torch.ones((32, 32))},
        generic_only_dir / "pytorch_model.bin",
    )
    with pytest.raises(ValueError, match="model_type"):
        _ = load_deterministic_masked_encoder_subject(
            generic_only_dir, local_files_only=True
        )

    # (d) Vision modality with model_type-less BERT config -> reject!
    with pytest.raises(ValueError, match="model_type"):
        _ = load_pinned_hf_checkpoint_safe_weights_only(
            bert_dir,
            modality="vision",
            config=SafeBinLoadConfig(local_files_only=True),
        )

    # (e) Unpinned tokenizer revision on non-local Hub repo -> reject!
    with pytest.raises(RuntimeError, match="unpinned tokenizer load"):
        _ = load_pinned_stage1_tokenizer_for_subject(
            "prajjwal1/bert-tiny",
            "main",
            "masked_text_encoder",
            b_mod1.config,
            family_group="bert_encoder",
        )

    # ConvNextV2GRN singleton shape canonicalization [1, 1, 1, C] -> [1, C]
    class _DummyStage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grn = nn.Linear(4, 4, bias=False)
            self.grn.weight = nn.Parameter(torch.zeros((1, 16)))

    grn_t = _DummyStage()
    mapped_grn, unexp_grn = canonicalize_legacy_hf_state_dict(
        {"grn.gamma": torch.ones((1, 1, 1, 16))}, grn_t
    )
    assert unexp_grn == []
    assert tuple(mapped_grn["grn.weight"].shape) == (1, 16)

    # 3. Fail-closed checks: unexpected non-head key, missing trunk key, unpinned Hub SHA
    rogue_dir = tmp_path / "rogue_bin"
    rogue_dir.mkdir()
    bert_cfg.save_pretrained(rogue_dir)
    torch.save(
        {**legacy_sd, "rogue_backdoor.weight": torch.ones((4, 4))},
        rogue_dir / "pytorch_model.bin",
    )
    with pytest.raises(RuntimeError, match="Unexpected non-head keys"):
        _ = load_pinned_hf_checkpoint_safe_weights_only(
            rogue_dir,
            modality="masked_text_encoder",
            config=SafeBinLoadConfig(local_files_only=True),
        )

    missing_dir = tmp_path / "missing_trunk_bin"
    missing_dir.mkdir()
    vis_cfg.save_pretrained(missing_dir)
    orig_vis_sd = vis_orig.state_dict()
    incomplete_sd = {
        k: v
        for k, v in orig_vis_sd.items()
        if "intermediate" not in k and "mlp.fc1" not in k
    }
    assert len(incomplete_sd) < len(orig_vis_sd)
    torch.save(incomplete_sd, missing_dir / "pytorch_model.bin")
    with pytest.raises(
        RuntimeError, match="Missing real trunk/head weight keys"
    ) as exc_v5:
        _ = load_pinned_hf_checkpoint_safe_weights_only(
            missing_dir,
            modality="vision",
            config=SafeBinLoadConfig(local_files_only=True),
        )
    assert "ViT" in str(exc_v5.value)
    assert "layers.0.mlp.fc1.weight" in str(exc_v5.value)

    # 4. Legacy v4-keyed .bin-only ViT checkpoint (encoder.layer.0.intermediate.dense.*)
    v4_bin_dir = tmp_path / "legacy_v4_vit_bin_only"
    raw_v4_vit = _write_legacy_v4_vit_checkpoint(
        v4_bin_dir,
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_labels=11,
        seed=20261819,
    )
    (v4_bin_dir / "model.safetensors").unlink()
    torch.save(raw_v4_vit, v4_bin_dir / "pytorch_model.bin")
    v4_loaded, v4_aud = load_pinned_hf_checkpoint_safe_weights_only(
        v4_bin_dir,
        modality="vision",
        config=SafeBinLoadConfig(local_files_only=True),
    )
    assert v4_aud["weights_only_enforced"] is True
    assert v4_aud["missing_weight_keys"] == []
    with torch.no_grad():
        assert tuple(v4_loaded(x_img).logits.shape) == (2, 11)

    v4_miss_dir = tmp_path / "legacy_v4_vit_missing_bin"
    v4_miss_dir.mkdir()
    (v4_miss_dir / "config.json").write_bytes(
        (v4_bin_dir / "config.json").read_bytes()
    )
    v4_incomplete = {
        k: v
        for k, v in raw_v4_vit.items()
        if "encoder.layer.0.intermediate" not in k
    }
    assert len(v4_incomplete) < len(raw_v4_vit)
    torch.save(v4_incomplete, v4_miss_dir / "pytorch_model.bin")
    with pytest.raises(
        RuntimeError, match="Missing real trunk/head weight keys"
    ) as exc_v4:
        _ = load_pinned_hf_checkpoint_safe_weights_only(
            v4_miss_dir,
            modality="vision",
            config=SafeBinLoadConfig(local_files_only=True),
        )
    assert "ViT" in str(exc_v4.value)
    assert "layers.0.mlp.fc1.weight" in str(exc_v4.value)

    with pytest.raises(RuntimeError, match="Refusing unpinned Hub weight download"):
        _ = load_pinned_hf_checkpoint_safe_weights_only(
            "nonexistent_org/nonexistent_repo",
            modality="vision",
            revision="main",
        )


def test_v1_8_convnextv2_roles_non_regression_and_0_1_layer_probex_dsprobe_warnings() -> None:
    from transformers import (
        BertConfig,
        BertModel,
        ConvNextV2Config,
        ConvNextV2ForImageClassification,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
        ViTConfig,
        ViTForImageClassification,
    )

    # 1. ConvNeXtV2-femto topology: 2+2+6+2 = 12 blocks -> 24 pointwise linear modules matched
    cn_cfg = ConvNextV2Config(
        num_channels=3,
        patch_size=4,
        num_stages=4,
        hidden_sizes=[40, 80, 160, 320],
        depths=[2, 2, 6, 2],
        num_labels=10,
    )
    cn_mod = ConvNextV2ForImageClassification(cn_cfg).eval()
    cn_roles = [
        (n, classify_module_matrix_role(n))
        for n, sub in cn_mod.named_modules()
        if isinstance(sub, (nn.Linear, nn.Conv2d))
        and n
        and classify_module_matrix_role(n) is not None
    ]
    assert len(cn_roles) == 24
    assert {r for _, r in cn_roles} == {"ffn_up_or_pw1", "ffn_down_or_pw2"}

    # 2. Non-regression across ViT (72), BERT (72 on L=12 / 24 on L=4), Qwen (196), Llama (112)
    with torch.device("meta"):
        vit_12 = ViTForImageClassification(
            ViTConfig(
                hidden_size=192,
                num_hidden_layers=12,
                num_attention_heads=3,
                intermediate_size=768,
            )
        )
        bert_12 = BertModel(
            BertConfig(
                hidden_size=192,
                num_hidden_layers=12,
                num_attention_heads=3,
                intermediate_size=768,
            )
        )
        bert_4 = BertModel(
            BertConfig(
                hidden_size=128,
                num_hidden_layers=4,
                num_attention_heads=2,
                intermediate_size=512,
            )
        )
        qwen_28 = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=384,
                num_hidden_layers=28,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
        llama_16 = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=384,
                num_hidden_layers=16,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )

    assert (
        len(
            discover_adapted_subject_modules(
                vit_12, modality="vision", arch_family="vit_deit"
            )
        )
        == 72
    )
    assert (
        len(
            discover_adapted_subject_modules(
                bert_12, modality="masked_text_encoder", arch_family="bert_encoder"
            )
        )
        == 72
    )
    assert (
        len(
            discover_adapted_subject_modules(
                bert_4, modality="masked_text_encoder", arch_family="bert_encoder"
            )
        )
        == 24
    )
    assert (
        len(
            discover_adapted_subject_modules(
                qwen_28, modality="causal_llm", arch_family="qwen2_causal"
            )
        )
        == 196
    )
    assert (
        len(
            discover_adapted_subject_modules(
                llama_16,
                modality="causal_llm",
                arch_family="llama_smollm_falcon_olmo_pythia",
            )
        )
        == 112
    )

    # 3. ProbeX & DSProbe under -W error::RuntimeWarning across ConvNeXtV2, 0-layer, 1-layer, d=1
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=RuntimeWarning)

        px_cn = extract_probex_spectral_features(cn_mod)
        ds_cn = extract_dsprobe_neuron_moment_features(cn_mod)
        assert px_cn.shape == (16,) and bool(torch.isfinite(px_cn).all())
        assert ds_cn.shape == (16,) and bool(torch.isfinite(ds_cn).all())

        empty_mod = nn.Module()
        with pytest.raises(ValueError, match="0 usable 2D"):
            _ = extract_probex_spectral_features(empty_mod)
        with pytest.raises(ValueError, match="0 usable 2D"):
            _ = extract_dsprobe_neuron_moment_features(empty_mod)

        one_layer = nn.Sequential(nn.Linear(12, 6))
        px_1 = extract_probex_spectral_features(one_layer)
        ds_1 = extract_dsprobe_neuron_moment_features(one_layer)
        assert bool(torch.isfinite(px_1).all()) and bool(torch.isfinite(ds_1).all())
        assert float(px_1[14].item()) == 0.0 and float(px_1[15].item()) == 0.0
        assert float(ds_1[14].item()) == 0.0 and float(ds_1[15].item()) == 0.0

        for edge_mod in (
            nn.Sequential(nn.Linear(8, 1)),
            nn.Sequential(nn.Linear(1, 8)),
            nn.Sequential(nn.Conv2d(4, 4, kernel_size=7, groups=4)),
            nn.Sequential(nn.Conv2d(1, 1, kernel_size=1)),
        ):
            px_e = extract_probex_spectral_features(edge_mod)
            ds_e = extract_dsprobe_neuron_moment_features(edge_mod)
            assert bool(torch.isfinite(px_e).all())
            assert bool(torch.isfinite(ds_e).all())

        bad_nan = nn.Sequential(nn.Linear(4, 4))
        with torch.no_grad():
            bad_nan[0].weight[0, 0] = float("nan")
        with pytest.raises((RuntimeError, torch._C._LinAlgError)):
            _ = extract_probex_spectral_features(bad_nan)
        with pytest.raises(RuntimeError, match="Non-finite"):
            _ = extract_dsprobe_neuron_moment_features(bad_nan)


def test_v1_8_shard0_phase_ledger_dependency_skip_redaction_and_reconcile_details() -> None:
    manifest_stub = {
        "stage1_active_models": [
            {"repo_id": "org/ok-base"},
            {"repo_id": "org/fail-base"},
        ],
        "stage1_precision_trajectory_nodes": [
            {"node_id": "org/fail-base@NF4_group64"},
        ],
        "stage1_verified_peft_lora_nodes": [
            {"adapter_repo_id": "org/fail-lora"},
        ],
    }
    sched = enumerate_scheduled_stage1_atlas_node_ids(manifest_stub)
    mandatory = ["org/ok-base", "org/fail-base", "org/fail-base@NF4_group64"]
    tracker = Shard0NodePhaseTracker(sched, mandatory_node_ids=mandatory)

    tracker.mark_phase_completed("org/ok-base", "base_load")
    tracker.mark_node_sensed("org/ok-base", "base_dsprobe")

    leaky_err = RuntimeError(
        "Auth failed token=hf_SecretToken123456789 at https://huggingface.co/priv "
        "saving /home/agent/private/weights.bin"
    )
    up_fail = tracker.mark_node_disposition(
        "org/fail-base",
        phase="base_load",
        disposition="EXPLICIT_UNLOADED_DISPOSITION",
        error=leaky_err,
    )
    dep_traj = tracker.mark_dependency_skipped(
        "org/fail-base@NF4_group64",
        upstream_base_repo_id="org/fail-base",
        upstream_failure=up_fail,
    )
    dep_lora = tracker.mark_dependency_skipped(
        "lora:org/fail-lora",
        upstream_base_repo_id="org/fail-base",
        upstream_failure=up_fail,
    )

    ledger_doc = tracker.build_ledger_doc()
    ledger_json = json.dumps(ledger_doc)
    assert "hf_SecretToken" not in ledger_json
    assert "https://huggingface.co" not in ledger_json
    assert "/home/agent/private" not in ledger_json
    assert "<REDACTED_TOKEN>" in ledger_json
    assert "<REDACTED_URL>" in ledger_json
    assert "<REDACTED_PATH>" in ledger_json
    assert ledger_doc["scheduled_total"] == 4
    assert ledger_doc["sensed_total"] == 1
    assert ledger_doc["dependency_skips_total"] == 2
    assert ledger_doc["dependency_skips_by_kind"] == {
        "base_model": 0,
        "peft_lora": 1,
        "precision_trajectory": 1,
    }
    assert ledger_doc["mandatory_failures_by_kind"] == {
        "base_model": 1,
        "peft_lora": 0,
        "precision_trajectory": 1,
    }

    sensed_recs = [{"node_id": "org/ok-base", "z": [0.1] * 10}]
    disps = [up_fail, dep_traj, dep_lora]
    with pytest.raises(RuntimeError) as exc_info:
        _ = reconcile_scheduled_vs_sensed_atlas_nodes(
            manifest_stub,
            sensed_recs,
            disps,
            mandatory_node_ids=mandatory,
            min_coverage_fraction=0.20,
        )
    msg = str(exc_info.value)
    assert "org/fail-base" in msg
    assert "base_load" in msg
    assert "RuntimeError" in msg
    assert DEPENDENCY_SKIPPED_DISPOSITION in msg
    assert "hf_SecretToken" not in msg

    rec_ok = reconcile_scheduled_vs_sensed_atlas_nodes(
        manifest_stub,
        sensed_recs,
        disps,
        mandatory_node_ids=["org/ok-base"],
        min_coverage_fraction=0.20,
    )
    assert rec_ok["dependency_skipped_base_unavailable_count"] == 2


def test_v1_8_svd_device_routing_and_17_historical_artifacts_and_v1_8_manifest() -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        PINNED_HISTORICAL_CENSUS_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_6_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_7_SHA256,
        PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_6_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_7_SHA256,
        PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        build_flagship1_phase1a_manifest_v1_8,
    )

    torch.manual_seed(20261815)
    w_test = torch.randn((48, 32), dtype=torch.bfloat16)
    svd_stats = init_svd_telemetry_accumulator()
    fr_auto = extract_base_origin_tangent_frame(
        "layers.0.q_proj", w_test, basis_k=12, svd_device="auto", svd_stats=svd_stats
    )
    fr_cpu = extract_base_origin_tangent_frame(
        "layers.0.q_proj", w_test, basis_k=12, svd_device="cpu"
    )
    assert fr_auto.u0.device.type == "cpu"
    assert torch.allclose(fr_auto.u0, fr_cpu.u0, atol=1e-6)
    assert torch.allclose(fr_auto.v0, fr_cpu.v0, atol=1e-6)
    assert svd_stats["call_count"] == 1
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="without CUDA"):
            _ = extract_base_origin_tangent_frame(
                "layers.0.q_proj", w_test, basis_k=12, svd_device="cuda"
            )

    repo_root = Path(__file__).resolve().parents[3]
    m6_dir = repo_root / "milestones" / "06_empirical_and_open_llms"
    expected_17 = {
        "flagship1_phase1a_census.json": PINNED_HISTORICAL_CENSUS_SHA256,
        "flagship1_phase1a_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1.json": PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        "flagship1_phase1a_manifest_v1_1.json": PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_1.json": PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        "flagship1_phase1a_manifest_v1_2.json": PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_2.json": PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        "flagship1_phase1a_manifest_v1_3.json": PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_3.json": PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        "flagship1_phase1a_manifest_v1_4.json": PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_4.json": PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        "flagship1_phase1a_manifest_v1_5.json": PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_5.json": PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        "flagship1_phase1a_manifest_v1_6.json": PINNED_HISTORICAL_MANIFEST_V1_6_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_6.json": PINNED_HISTORICAL_RECEIPT_V1_6_SHA256,
        "flagship1_phase1a_manifest_v1_7.json": PINNED_HISTORICAL_MANIFEST_V1_7_SHA256,
        "flagship1_phase1a_falsifier_receipt_v1_7.json": PINNED_HISTORICAL_RECEIPT_V1_7_SHA256,
    }
    assert len(expected_17) == 17
    for fn, exp_sha in expected_17.items():
        got_sha = hashlib.sha256((m6_dir / fn).read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"Historical {fn} mutated: {got_sha} != {exp_sha}"

    census_doc = json.loads(
        (m6_dir / "flagship1_phase1a_census.json").read_text(encoding="utf-8")
    )
    man_v1_8 = build_flagship1_phase1a_manifest_v1_8(
        census_doc, PINNED_HISTORICAL_CENSUS_SHA256
    )
    mem_v1_8 = audit_stage1b_memory_and_time_estimates_v1_8(man_v1_8)
    timing_doc = build_v1_8_forensics_and_199_node_timing_model()
    assert man_v1_8["protocol_version"] == "v1.8"
    assert man_v1_8["schema_version"] == "muat_flagship1_phase1a_manifest_v1_8"
    assert man_v1_8["stage1b_memory_and_time_audit"] == mem_v1_8
    w1_f = timing_doc["ap_ChgS3Hc5XmQb89Um0N2wbX_wave1_forensics"]
    assert (
        w1_f["measured_facts"]["shard2_exact_matrix_index_at_abort"]
        == "UNKNOWN_INTERLEAVED_STDOUT"
    )
    assert w1_f["shard2_code_audit_root_cause"]["cpu_fp64_svd_calls_identified"] == 504
    assert timing_doc["reconciliation_gate_preserved"]["scheduled_total_nodes"] == 199


def test_v1_8_astra_prereview_10m_tied_math_parser_val_kl_and_arch_emb_disclosure() -> None:
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        PINNED_HISTORICAL_CENSUS_SHA256,
        build_flagship1_phase1a_manifest_v1_8,
    )

    # 1. Tied >10M (10,001,256 unique storage params) toy succeeds under 2B on Wave 2 & Wave 3
    #    while legacy default quantize_full_module_with_audit (10M) still rejects it.
    class _TiedOver10MToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(10_001, 1_000, dtype=torch.bfloat16)
            self.q_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(1_000, 10_001, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.embed_tokens.weight

        def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            _ = attention_mask
            return self.q_proj(x)

    toy_10m = _TiedOver10MToy().eval()
    n_uniq = count_subject_unique_storage_params(toy_10m)
    assert n_uniq == 10_001_256
    assert n_uniq > 10_000_000
    with pytest.raises(RuntimeError, match="10000000"):
        _ = quantize_full_module_with_audit(toy_10m, "INT8_per_channel_sym")

    q_s2, aud_s2 = load_subject_int8_quantized(toy_10m)
    assert aud_s2["unique_params_by_data_ptr"] == n_uniq
    assert q_s2.lm_head.weight is q_s2.embed_tokens.weight
    del q_s2

    descs_10m = discover_adapted_subject_modules(
        toy_10m, modality="causal_llm", arch_family="qwen2_causal"
    )
    assert len(descs_10m) == 1
    b_fac = torch.zeros((16, 2), dtype=torch.float32)
    a_fac = torch.zeros((2, 16), dtype=torch.float32)
    seen_variants: list[str] = []
    for v_name, v_mod, _v_aud in iter_subject_precision_variants_streaming(
        toy_10m,
        {descs_10m[0].module_name: (b_fac, a_fac, None)},
        descs_10m,
        int8_compute_dtype=torch.bfloat16,
    ):
        seen_variants.append(v_name)
        assert count_subject_unique_storage_params(v_mod) == n_uniq
        del v_mod
    assert seen_variants == [
        "bf16_merged",
        "int8_unmerged_qlora",
        "int8_fixed_scale_merged",
    ]
    del toy_10m

    # 2. Truncated "####", empty prediction, numeric overflow, and nonfinite rejection
    assert extract_boxed_or_final_answer("Step 1: compute sum\n####") == ""
    assert extract_boxed_or_final_answer("####   \n") == ""
    assert extract_boxed_or_final_answer("Work\n#### 42\ntrailing") == "42"
    assert grade_science_math_response("Step 1\n####", "42") is False
    assert grade_science_math_response("Step 1\n####", "") is False
    assert grade_science_math_response("", "") is False
    assert grade_science_math_response("#### " + ("9" * 600), "42") is False
    assert grade_science_math_response("#### 1e500", "1e500") is False
    assert grade_science_math_response("#### nan", "nan") is False
    assert grade_science_math_response("#### inf", "inf") is False
    assert grade_science_math_response("#### -inf", "-inf") is False
    assert grade_science_math_response("Work\n#### 42\nextra", "42") is True

    # 3. select_generalist_z_on_d_kl_val rejects empty batches and nonfinite val_kl
    mini_llm = TinyQwen3(vocab_size=32, d_model=16, d_ff=32, n_layers=1).eval()
    mini_descs = discover_adapted_subject_modules(
        mini_llm, modality="causal_llm", arch_family="qwen2_causal"
    )
    mini_frames = build_subject_base_tangent_frames(mini_llm, mini_descs, basis_k=4)
    mini_dec = HyperTangentUnifiedDecoder(z_dim=BEHAVIORAL_Z_DIM, basis_k=4, lora_rank=2, hidden_dim=16).eval()
    z_map = {"sp0": torch.ones(BEHAVIORAL_Z_DIM, dtype=torch.float32) * 0.2}
    with pytest.raises(ValueError, match="non-empty"):
        _ = select_generalist_z_on_d_kl_val(
            mini_dec, mini_llm, mini_descs, mini_frames, z_map, []
        )
    with pytest.raises(ValueError, match="Empty D_kl_val batch"):
        _ = select_generalist_z_on_d_kl_val(
            mini_dec,
            mini_llm,
            mini_descs,
            mini_frames,
            z_map,
            [
                {
                    "inputs": torch.zeros((0, 4), dtype=torch.long),
                    "teacher_probs": torch.zeros((0, 4, 32), dtype=torch.float32),
                }
            ],
        )
    bad_tp = torch.full((2, 4, 32), float("nan"), dtype=torch.float32)
    with pytest.raises(ValueError, match="Non-finite"):
        _ = select_generalist_z_on_d_kl_val(
            mini_dec,
            mini_llm,
            mini_descs,
            mini_frames,
            z_map,
            [
                {
                    "inputs": torch.ones((2, 4), dtype=torch.long),
                    "teacher_probs": bad_tp,
                }
            ],
        )

    # 4. Regime B arch_emb rows 4 and 6 disclosure under frozen primary design
    repo_root = Path(__file__).resolve().parents[3]
    census_doc = json.loads(
        (
            repo_root
            / "milestones"
            / "06_empirical_and_open_llms"
            / "flagship1_phase1a_census.json"
        ).read_text(encoding="utf-8")
    )
    man_v18 = build_flagship1_phase1a_manifest_v1_8(
        census_doc, PINNED_HISTORICAL_CENSUS_SHA256
    )
    disc = man_v18["v1_8_pre_gpu_remediation_closure"]["regime_b_arch_embedding_disclosure"]
    assert disc["frozen_primary_design_kept"] is True
    assert set(disc["untrained_init_only_regime_b_arch_emb_rows"].keys()) == {"4", "6"}

    # 5. Mixed-length unsorted parity witness with equal-length ties, partial final
    #    batches ([6, 3]), inverse-scattered token counts / log-probs / entropies, & CUDA cap 8
    ls_aud = verify_length_sorted_microbatch_parity_witness()
    assert ls_aud["cuda_micro_batch_cap"] == 8
    assert ls_aud["cpu_micro_batch_cap"] == 32
    assert ls_aud["unsorted_input_verified"] is True
    assert ls_aud["equal_length_tie_groups_count"] >= 4
    assert ls_aud["partial_final_batch_sizes"] == [6, 3]
    assert ls_aud["max_valid_token_count_abs_diff"] == 0
    assert ls_aud["max_ref_logprob_abs_err"] <= 1e-5
    assert ls_aud["max_foil_logprob_abs_err"] <= 1e-5
    assert ls_aud["max_probe_delta_logprob_abs_err"] <= 1e-5
    assert ls_aud["max_entropy_abs_err"] <= 1e-5

    # 6. MobileViT & ConvNeXtV2 vision subjects (whose PreTrainedModel.get_input_embeddings()
    #    raises NotImplementedError in transformers v5) encode cleanly in vision behavioral packets
    from transformers import (
        ConvNextV2Config,
        ConvNextV2ForImageClassification,
        MobileViTConfig,
        MobileViTForImageClassification,
    )

    vis_probes_4 = build_disjoint_keyed_vision_probe_suite(image_size=64)[:4]
    mvit_tiny = MobileViTForImageClassification(
        MobileViTConfig(
            image_size=64,
            patch_size=2,
            hidden_sizes=[16, 24, 32],
            neck_hidden_sizes=[16, 16, 24, 24, 32, 32, 64],
            num_labels=7,
        )
    ).eval()
    cnx_tiny = ConvNextV2ForImageClassification(
        ConvNextV2Config(
            image_size=64,
            patch_size=4,
            num_stages=2,
            hidden_sizes=[16, 32],
            depths=[1, 1],
            num_labels=7,
        )
    ).eval()
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        _infer_subject_vocab_size_and_device,
    )

    x_vis_chk = torch.randn((2, 3, 64, 64), dtype=torch.float32)
    torch.manual_seed(20261899)
    for vis_subj in (mvit_tiny, cnx_tiny):
        with torch.no_grad():
            for p_v in vis_subj.parameters():
                if p_v.is_floating_point():
                    nn.init.normal_(p_v, mean=0.0, std=0.05)
        with pytest.raises(NotImplementedError):
            _ = vis_subj.get_input_embeddings()
        _, auto_dev = _infer_subject_vocab_size_and_device(vis_subj, None)
        _, explicit_dev = _infer_subject_vocab_size_and_device(vis_subj, "cpu")
        assert auto_dev == torch.device("cpu")
        assert next(vis_subj.parameters()).device == torch.device("cpu")
        assert explicit_dev == torch.device("cpu")
        with torch.no_grad():
            raw_v_logits = vis_subj(pixel_values=x_vis_chk).logits
        assert tuple(raw_v_logits.shape) == (2, 7)
        assert bool(torch.isfinite(raw_v_logits).all())
        assert float(raw_v_logits.std().item()) > 0.0
        vpkt = encode_hf_subject_keyed_behavioral_packet(
            vis_subj,
            modality="vision",
            vision_probes=vis_probes_4,
            batch_size=4,
            device="cpu",
        )
        assert vpkt["probe_count"] == 4
        assert tuple(vpkt["probe_response_256"].shape) == (4,)
        assert bool(torch.isfinite(vpkt["z_universal"]).all())


