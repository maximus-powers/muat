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
    ATLAS_CANONICAL_FILENAME,
    ATLAS_SCHEMA_VERSION,
    BEHAVIORAL_Z_DIM,
    CIFAR_C_15_CORRUPTIONS,
    REGIME_A_WITHIN_BACKBONE_LABEL,
    REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
    STAGE1_HARD_UNIQUE_PARAM_CEILING,
    STAGE1B_LLM_EVAL_SAMPLE_SPEC,
    AAEfficiencyMetrology,
    BalancedSVDMSEHyperDecoder,
    HyperTangentUnifiedDecoder,
    RawFactorMSEHyperDecoder,
    SingleModalityHyperDecoderBank,
    TextContaminationFirewall,
    TinyBERT,
    TinyQwen3,
    UniversalLayerDescriptor,
    VisionContaminationFirewall,
    analyze_continuous_spectrum_and_qr_probe_leverage,
    analyze_post_training_capability_geometry,
    apply_deterministic_cifar_c_corruption,
    audit_zero_label_forensics_and_quant_collapse,
    build_disjoint_keyed_text_probe_suite,
    build_disjoint_keyed_vision_probe_suite,
    build_five_heterogeneous_toy_subjects,
    build_subject_base_tangent_frames,
    build_subject_zero_shot_behavioral_jacobian_frames,
    build_synthetic_orthonormal_tangent_frame,
    compute_aa_mirror_intelligence_index,
    compute_continuous_spectral_effective_rank_metrics,
    count_subject_unique_storage_params,
    deploy_subject_precision_variants,
    discover_adapted_subject_modules,
    encode_full_subject_behavioral_signature,
    encode_hf_subject_keyed_behavioral_packet,
    evaluate_cross_arch_merge_applicability,
    evaluate_held_out_family_linear_geometry,
    evaluate_ifeval_constraints,
    evaluate_vision_three_domains,
    execute_python_code_sandboxed,
    export_muat_behavioral_atlas_json,
    export_standalone_merged_full_weight_model,
    extract_full_weight_specialist_balanced_targets,
    extract_peft_lora_balanced_targets,
    extract_probex_dsprobe_weight_summary,
    extract_trained_backbone_skill_tangent_frame,
    fingerprint_distillation_ancestry,
    forward_subject_with_decoded_factors,
    grade_bbh_response,
    grade_multiple_choice_response,
    grade_science_math_response,
    load_subject_int8_quantized,
    merge_dare_ties,
    merge_naive_lora_factors,
    merge_task_arithmetic,
    merge_ties,
    reload_standalone_merged_full_weight_model,
    run_flagship1_unified_subsecond_falsifiers,
    run_stage1b_miniature_cpu_dry_run_pipeline,
    search_cross_architecture_functional_neighbors,
    validate_peft_lora_adapter_eligibility,
    verify_stage1_manifest_ceiling_and_peft_hygiene,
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
    assert ast_audit["phase1b_gate_default"] is False
    assert ast_audit["phase1b_gpu_worker_count"] == 6
    assert ast_audit["phase1b_gpu_worker_timeout_sec"] == 3600
    assert abs(ast_audit["phase1b_l4_worst_case_reservation_usd"] - 6.9575) < 1e-6
    assert ast_audit["hf_hub_upload_calls_found"] == 0
