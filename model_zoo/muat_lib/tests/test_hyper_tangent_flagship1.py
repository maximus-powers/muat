"""Unit tests & `<1s` falsifier checks for Flagship 1 (`MUAT-Atlas` & `Hyper-TANGENT`)."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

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
    SUPPORTED_IFEVAL_INSTRUCTION_IDS,
    AAEfficiencyMetrology,
    BalancedSVDMSEHyperDecoder,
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
    analyze_continuous_spectrum_and_qr_probe_leverage,
    analyze_post_training_capability_geometry,
    apply_and_audit_peft_lora_on_subject,
    apply_deterministic_cifar_c_corruption,
    assert_eval_split_access_allowed,
    audit_stage1b_memory_and_time_estimates,
    audit_zero_label_forensics_and_quant_collapse,
    build_disjoint_keyed_text_probe_suite,
    build_disjoint_keyed_vision_probe_suite,
    build_five_heterogeneous_toy_subjects,
    build_subject_base_tangent_frames,
    build_subject_zero_shot_behavioral_jacobian_frames,
    build_synthetic_orthonormal_tangent_frame,
    compute_aa_mirror_intelligence_index,
    compute_continuous_spectral_effective_rank_metrics,
    compute_hierarchical_aa_mirror_bootstrap,
    compute_masked_behavioral_forward_kl,
    compute_masked_causal_jacobian_loss,
    count_subject_unique_storage_params,
    deploy_subject_precision_variants,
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
    extract_dsprobe_neuron_moment_features,
    extract_full_weight_specialist_balanced_targets,
    extract_peft_lora_balanced_targets,
    extract_probex_dsprobe_weight_summary,
    extract_probex_spectral_features,
    extract_trained_backbone_skill_tangent_frame,
    fingerprint_distillation_ancestry,
    fit_firewalled_vision_readout_head,
    forward_subject_with_decoded_factors,
    grade_bbh_response,
    grade_coding_candidate_sandboxed,
    grade_multiple_choice_response,
    grade_science_math_response,
    is_ifeval_item_fully_supported,
    iter_subject_precision_variants_streaming,
    load_deterministic_masked_encoder_subject,
    load_hash_verified_split_cache,
    load_subject_int8_quantized,
    merge_dare_ties,
    merge_naive_lora_factors,
    merge_task_arithmetic,
    merge_ties,
    partition_and_analyze_capability_shift_geometries,
    predict_with_frozen_vision_readout_head,
    reconcile_scheduled_vs_sensed_atlas_nodes,
    reload_standalone_merged_full_weight_model,
    run_flagship1_unified_subsecond_falsifiers,
    run_isolated_cpu_code_judge_batch,
    run_stage1b_miniature_cpu_dry_run_pipeline,
    save_hash_verified_split_cache,
    search_cross_architecture_functional_neighbors,
    select_generalist_z_on_d_kl_val,
    train_unified_hyper_tangent_and_ablations,
    try_load_verified_eval_arm_receipt,
    validate_all_stage1b_referenced_repos_against_manifest,
    validate_coding_benchmark_item_harness,
    validate_peft_lora_adapter_eligibility,
    validate_pinned_dataset_revisions,
    verify_isolated_code_judge_environment,
    verify_pre_eval_freeze_manifest,
    verify_quarantine_digest_index_is_one_way_only,
    verify_stage1_manifest_ceiling_and_peft_hygiene,
    write_idempotent_eval_arm_receipt,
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
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        verify_flagship1_driver_ast_and_phase1b_gate,
    )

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
    assert STAGE1B_LLM_EVAL_SAMPLE_SPEC in rep_text
    assert REGIME_A_WITHIN_BACKBONE_LABEL in rep_text
    assert REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL in rep_text
    assert "STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS" in rep_text
    assert "file:///" not in rep_text
    assert out["report_audit"]["total_cells_verified"] > 100

    # Verify AST gate on modal_flagship1_hyper_decoder.py
    ast_audit = verify_flagship1_driver_ast_and_phase1b_gate()
    assert ast_audit["phase1b_gate_cli_flag"] == "--confirm-astra-flagship1-stage1b-approved"
    assert ast_audit["authoritative_reservation_cli_flag"] == "--authoritative-reservation-entry-id"
    assert ast_audit["phase1b_gate_default"] is False
    assert ast_audit["phase1b_gpu_worker_count"] == 6
    assert ast_audit["phase1b_gpu_worker_timeout_sec"] == 3600
    assert ast_audit["gpu_worker_memory_mb"] == 32768
    assert ast_audit["isolated_cpu_judge_ast_verified"] is True
    assert ast_audit["gpu_worker_code_exec_calls_found"] == 0
    assert abs(ast_audit["phase1b_l4_worst_case_reservation_usd"] - 6.9575) < 1e-6
    assert abs(ast_audit["isolated_cpu_judge_worst_case_reservation_usd"] - 0.14) < 1e-6
    assert abs(ast_audit["phase1b_total_worst_case_reservation_usd"] - 7.0975) < 1e-6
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
    with pytest.raises(RuntimeError, match="below required 0.9500"):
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
        torch.save({"z_star": z_sel["selected_z_star"]}, ckpt_file)
        freeze_path = tmp_path / "pre_eval_freeze_manifest.json"
        eval_res_dir = tmp_path / "eval_results"
        freeze_doc = write_pre_eval_freeze_manifest(
            freeze_path,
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
    assert res_spec["l4_gpu_workers_reservation_usd"] == 6.9575
    assert res_spec["isolated_cpu_judge_reservation_usd"] == 0.14
    assert res_spec["total_stage1b_reservation_usd"] == 7.0975

    under_reg_file = tmp_path / "temp_under_billing_registry.json"
    seed_under = {
        "entries": [
            {
                "app_id": "",
                "container_overhead_sec": 30.0,
                "entry_id": "flagship1_stage1b_under_reserved:001",
                "metered_upper_usd": None,
                "n_workers": 6,
                "rate_usd_per_hr": 1.15,
                "reserved_upper_bound_usd": 6.9575,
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

    # Under-reserved ($6.9575 < $7.0975) MUST fail closed!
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
                "app_id": "",
                "container_overhead_sec": 30.0,
                "entry_id": "flagship1_stage1b_valid:002",
                "metered_upper_usd": None,
                "n_workers": 6,
                "rate_usd_per_hr": 1.15,
                "reserved_upper_bound_usd": 7.0975,
                "stage": "flagship1_stage1b_6xl4_plus_2xjudge",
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
    reg_file.write_text(json.dumps(seed_registry, indent=2), encoding="utf-8")
    guard = ProjectBillingGuard(reg_file)

    # Valid pre-created $7.0975 RESERVED entry binds live app_id atomically!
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

    # Finalize with combined 6xL4 + 2xCPU Judge elapsed seconds and verify exact metered math!
    gpu_secs = [1200.0, 1100.0, 1300.0, 900.0, 1250.0, 1400.0]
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
        sum((s + 30.0) * 1.15 / 3600.0 for s in gpu_secs)
        + sum((cs + 30.0) * 0.40 / 3600.0 for cs in judge_secs),
        6,
    )
    assert fin["status"] == "COMPLETED_LOCAL"
    assert abs(float(fin["metered_upper_usd"]) - expected_metered) <= 2e-6
