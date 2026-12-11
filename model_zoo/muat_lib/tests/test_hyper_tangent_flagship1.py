"""Unit tests & `<1s` falsifier checks for Flagship 1 (`MUAT-Atlas` & `Hyper-TANGENT`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model_zoo.muat_lib.hyper_tangent_flagship1 import (
    ATLAS_CANONICAL_FILENAME,
    ATLAS_SCHEMA_VERSION,
    BEHAVIORAL_Z_DIM,
    CIFAR_C_15_CORRUPTIONS,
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
    analyze_post_training_capability_geometry,
    apply_deterministic_cifar_c_corruption,
    audit_zero_label_forensics_and_quant_collapse,
    build_five_heterogeneous_toy_subjects,
    build_subject_base_tangent_frames,
    build_synthetic_orthonormal_tangent_frame,
    compute_aa_mirror_intelligence_index,
    count_subject_unique_storage_params,
    deploy_subject_precision_variants,
    discover_adapted_subject_modules,
    encode_full_subject_behavioral_signature,
    evaluate_cross_arch_merge_applicability,
    evaluate_held_out_family_linear_geometry,
    evaluate_ifeval_constraints,
    evaluate_vision_three_domains,
    execute_python_code_sandboxed,
    export_muat_behavioral_atlas_json,
    export_standalone_merged_full_weight_model,
    extract_full_weight_specialist_balanced_targets,
    extract_peft_lora_balanced_targets,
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
    search_cross_architecture_functional_neighbors,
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
