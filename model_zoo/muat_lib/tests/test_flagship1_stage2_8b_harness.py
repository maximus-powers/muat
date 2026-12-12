"""Unit tests for Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness & Eval Prep (v1.8)."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
from transformers import AutoModelForCausalLM, AutoTokenizer

import model_zoo.muat_lib.flagship1_stage2_8b_harness as harness_mod
from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
    A100_80GB_PUBLISHED_USD_PER_SEC,
    BUDGET_SUM_ABS_TOL,
    CPU_JUDGE_4CPU_USD_PER_HR,
    DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES,
    DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES,
    FLAGSHIP_8B_ARCH_SPECS,
    GATE_2A_HARD_RESERVATION_CEILING_USD,
    GATE_2B_HARD_RESERVATION_CEILING_USD,
    L40S_48GB_PUBLISHED_USD_PER_SEC,
    MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL,
    PEAK_CONCURRENT_FP64_MERGE_MATRICES,
    PEAK_CONCURRENT_FULL_BF16_MODELS,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_2_SHA256,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_3_SHA256,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_SHA256,
    PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD,
    PRE_STAGE2_TOTAL_BASELINE_USD,
    PROJECT_ABSOLUTE_CEILING_USD,
    PROMPT_ONLY_WHITELIST_KEYS,
    RELOAD_LOGIT_ABS_TOL,
    RELOAD_STREAM_CHUNK_ELEMS,
    STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS,
    STAGE1_EXACT_REPEATED_PANEL_SPEC,
    STAGE1B_REFERENCE_COMMIT_SHA,
    STAGE2_CANONICAL_20_ARM_RECIPES,
    STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD,
    STAGE2_CPU_JUDGE_EXPORT_PUBLISHED_RATE_USD_PER_HR,
    STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB,
    STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
    STAGE2_EVAL_SEQ_LEN_BUDGET,
    STAGE2_FP64_MAX_SINGLE_MATRIX_MIB,
    STAGE2_FROZEN_WORKER_DECORATOR_SPECS,
    STAGE2_GATE_2A_DECISION_ARMS,
    STAGE2_GATE_2B_REMAINING_ARMS,
    STAGE2_GRADER_BUNDLE_SHA256,
    STAGE2_GRADER_VERSION_SHA256,
    STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB,
    STAGE2_PEAK_VRAM_CEILING_GIB,
    STAGE2_REGIME_A_QWEN25_7B_ARMS,
    STAGE2_REGIME_B_UNSEEN_8B_ARMS,
    STAGE2_REQUIRED_ROLE_MODULE_KEYS,
    STAGE2_TOTAL_EVAL_ITEMS,
    STAGE2_WAVE3_NAMED_ARM_ROSTER,
    STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC,
    AstSecurityGateConfig,
    BalancedSvdStreamConfig,
    CapturedSourceExportReference,
    FourArmMergeConfig,
    Freeze2BBuildConfig,
    Gate2BConditionalConfig,
    HierarchicalBootstrapConfig,
    PreJudgeValidationContract,
    PromptOnlyEvalRequest,
    ScratchScopeConfig,
    SealedEvalAccessViolationError,
    ShardedConvertedTrunkScratchScope,
    ShardedExportConfig,
    SharedShardWriterMemoryBudget,
    Stage2ArchSpec,
    Stage2ContractViolationError,
    Stage2EvalBenchmarkSpec,
    Stage2EvalSplitAccessGuard,
    Stage2FiveHashProvenance,
    StreamedSafetensorsShardWriter,
    SyntheticCausalLMConfig,
    TextContaminationFirewall,
    VramPlannerConfig,
    adapt_stage1_eval_bundle_to_stage2_panel,
    apply_balanced_lowrank_edit_with_lm_head,
    assemble_candidate_code_with_prefix,
    benchmark_int8_four_arms_across_delta_regimes,
    build_arch_spec_from_model_record,
    build_compact_synthetic_causal_lm,
    build_freeze_2a_manifest,
    build_freeze_2b_manifest,
    build_offline_synthetic_fast_tokenizer,
    build_stage2_aa_mirror_eval_bank_skeleton,
    build_stage2_lineage_components_and_lofo_folds,
    build_valid_wave3_arm_shards_fixture,
    canonicalize_stage2_eval_row,
    compare_int8_unmerged_adapter_vs_fixed_scale_merged,
    compute_aa_mirror_equal_pillar_composite,
    compute_and_verify_four_role_module_sha256s,
    compute_eval_bank_sha256,
    compute_freeze_2a_commitment_weights_sha256,
    compute_gold_test_payload_sha256,
    compute_hierarchical_aa_mirror_bootstrap,
    compute_ordered_640_item_ids_sha256,
    compute_prompt_sha256,
    compute_real_materialized_arm_weight_sha256,
    compute_role_bank_sha256,
    compute_sealed_panel_public_sha256,
    compute_sealed_panel_sha256,
    compute_single_matrix_fp64_mib,
    compute_stage2_8b_vram_and_throughput_plan,
    default_repeated_panel_source_metadata,
    encode_stage2_8b_matrix_descriptors,
    evaluate_gate_2a_decision_consume_once,
    evaluate_gate_2b_conditional_remaining14_consume_once,
    evaluate_ifeval_constraints,
    evaluate_sealed_wave3_arms_consume_once,
    export_and_verify_standalone_sharded_bf16_checkpoint,
    grade_coding_submission_isolated_subprocess,
    grade_non_coding_eval_item,
    measure_live_cpu_tensor_storage_bytes,
    parse_and_validate_canonical_coding_test_payload,
    parse_safetensors_header_json,
    quantize_per_channel_symmetric_int8,
    recompute_freeze_manifest_sha256,
    reconcile_model_safetensors_headers,
    resolve_explicit_head_dim,
    run_exact_cap_bucketed_generation,
    run_stage2_8b_red_team_falsifiers,
    serialize_stage2_aa_mirror_spec,
    split_eval_panel_public_and_sealed_views,
    stream_four_arm_merges_to_disk,
    stream_fp64_balanced_svd_factors,
    validate_dataset_provenance_bindings,
    validate_pre_judge_eval_shards,
    validate_sharded_safetensors_index,
    validate_strict_binary_item_score,
    verify_exported_sharded_bf16_reload,
    verify_four_role_probe_firewall,
    verify_ifeval_runtime_dependency_fingerprint,
    verify_panel_cross_scale_eligibility,
    verify_repeated_panel_cross_scale_eligibility,
    verify_rotary_buffers_preserved_fp32,
    verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload,
    verify_zero_cross_fold_lineage_edges,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

EXPECTED_3_FOLDS = 3
EXPECTED_2_FOLDS = 2
EXPECTED_59_MODELS = 59
EXPECTED_12936_CANONICAL_MATRICES = 12936
EXPECTED_QWEN3_4B_HEAD_DIM = 128
EXPECTED_QWEN3_4B_Q_OUT = 4096
EXPECTED_QWEN3_4B_KV_OUT = 1024
EXPECTED_QWEN3_4B_HIDDEN = 2560
EXPECTED_PADDING_655360 = 655360
EXPECTED_EMBED_PARAMS = 512
EXPECTED_28_TRUNK_KEYS = 28
EXPECTED_8_SPECS = 8
EXPECTED_7_WAVES = 7
EXPECTED_15_REGIME_A_ARMS = 15
EXPECTED_5_REGIME_B_ARMS = 5
EXPECTED_6_GATE_2A_ARMS = 6
EXPECTED_14_GATE_2B_ARMS = 14
EXPECTED_20_WAVE3_ARMS = 20
EXPECTED_10_BENCHMARKS = 10
EXPECTED_64_HEX_LEN = 64
EXPECTED_8_FALSIFIERS = 8
EXPECTED_23_PROBE_TOKENS = 23
EXPECTED_22_SHORTENED_TOKENS = 22
EXPECTED_CUMULATIVE_WORST_CASE_USD = 84.864792
EXPECTED_REMAINING_BUFFER_USD = 15.135208
EXPECTED_PUBLISHED_A100_PER_SEC = 0.000747
EXPECTED_PUBLISHED_L40S_PER_SEC = 0.000553
EXPECTED_CODING_ONLY_EQUAL_PILLAR_SCORE = 0.25
EXPECTED_CODING_ONLY_UNWEIGHTED_ITEM_MEAN = 0.30
UNCHUNKED_3X_FP32_8M_ELEMS_BYTES = 3 * 4096 * 2048 * 4
QWEN3_8B_PHASE3_CEILING_GIB = 16.0
TIGHT_SHARED_BUDGET_BYTES = 512
MAX_CPU_PREP_SUBCAP_USD = 0.95
FALSIFIER_SECONDS_LIMIT = 0.50
MIN_DISTINCT_EDIT_SHIFT = 1e-3
MIN_SHARDS_FOR_MULTI = 2
PEAK_HOST_MULTIPLIER_LIMIT = 2.0
ZERO_DUAL_MODEL_RELOAD_FACTOR = 1.5
BETWEEN_MODELS_RESIDUAL_FACTOR = 0.25


def _make_synthetic_arm_tensors_map(
    arm_names: Sequence[str] = STAGE2_GATE_2A_DECISION_ARMS,
    *,
    seed_base: int = 7100,
) -> dict[str, dict[str, torch.Tensor]]:
    """Test-only fixture materializing real `torch.Tensor` weights per arm."""
    out: dict[str, dict[str, torch.Tensor]] = {}
    for idx, arm_id in enumerate(arm_names):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_base + idx)
        out[arm_id] = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(
                (8, 8), generator=gen, dtype=torch.bfloat16
            ),
            "model.layers.0.mlp.down_proj.weight": torch.randn(
                (8, 12), generator=gen, dtype=torch.bfloat16
            ),
        }
    return out


def _make_tensor_materializer(
    arm_names: Sequence[str] = STAGE2_GATE_2A_DECISION_ARMS,
    *,
    seed_base: int = 7100,
) -> Any:
    """Return a real `torch.Tensor` materializer callback without lambda assignment."""

    def _materialize() -> dict[str, dict[str, torch.Tensor]]:
        return _make_synthetic_arm_tensors_map(arm_names, seed_base=seed_base)

    return _materialize


def _fixture_freeze(
    directory: Path,
    rows: list[dict[str, Any]],
    materialize: Any,
    provenance: Stage2FiveHashProvenance | None = None,
    study: str = harness_mod.DEFAULT_STAGE2_STUDY_ID,
) -> dict[str, Any]:
    public, header = harness_mod.custodian_commit_panel(rows)
    return build_freeze_2a_manifest(
        public, claim_dir=directory, committed_sealed_digest_header=header,
        gate2a_weight_materializer_fn=materialize,
        config=harness_mod.Freeze2ABuildConfig(five_hashes=provenance, study_id=study),
    )


def test_historical_v1_through_v1_4_artifacts_sha256_immutability() -> None:
    """Historical v1.0, v1.1, v1.2, v1.3 and v1.4 JSONs stay 100% untouched."""
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    expected_files = {
        "flagship1_stage2_8b_manifest_v1_4.json": (
            "020c22f338ad19717aaf0c97630539bc1c4da234ce2130a3c38c7e4e0d2ce600"
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_4.json": (
            "195c1aebcd66132fbf41c7fdee37880a48a3c95ac3a08f8de59a5699aa335f2b"
        ),
        "flagship1_stage2_8b_cpu_receipt_v1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_2.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_2_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_3.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_3_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_stage2_8b_manifest_v1_1.json": (
            PINNED_HISTORICAL_MANIFEST_V1_1_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_2.json": (
            PINNED_HISTORICAL_MANIFEST_V1_2_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_3.json": (
            PINNED_HISTORICAL_MANIFEST_V1_3_SHA256
        ),
    }
    for fname, exp_sha in expected_files.items():
        fpath = m6_dir / fname
        assert fpath.exists(), f"Missing frozen artifact {fname}"
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == exp_sha


def test_qwen3_4b_explicit_head_dim_128_and_per_key_shapes() -> None:
    """Qwen3-4B explicit head_dim=128 (!= 80) produces (4096,2560) & (1024,2560)."""
    q3_4b_cfg = {
        "head_dim": 128,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    }
    assert resolve_explicit_head_dim(q3_4b_cfg) == EXPECTED_QWEN3_4B_HEAD_DIM
    q3_4b_spec = next(s for s in FLAGSHIP_8B_ARCH_SPECS if s.name == "Qwen3-4B")
    assert q3_4b_spec.head_dim == EXPECTED_QWEN3_4B_HEAD_DIM
    assert q3_4b_spec.q_proj_out_dim == EXPECTED_QWEN3_4B_Q_OUT
    assert q3_4b_spec.kv_proj_out_dim == EXPECTED_QWEN3_4B_KV_OUT

    shapes = q3_4b_spec.expected_projection_shapes()
    assert shapes["self_attn.q_proj"] == (
        EXPECTED_QWEN3_4B_Q_OUT,
        EXPECTED_QWEN3_4B_HIDDEN,
    )
    assert shapes["self_attn.k_proj"] == (
        EXPECTED_QWEN3_4B_KV_OUT,
        EXPECTED_QWEN3_4B_HIDDEN,
    )
    assert shapes["self_attn.v_proj"] == (
        EXPECTED_QWEN3_4B_KV_OUT,
        EXPECTED_QWEN3_4B_HIDDEN,
    )
    assert shapes["self_attn.o_proj"] == (
        EXPECTED_QWEN3_4B_HIDDEN,
        EXPECTED_QWEN3_4B_Q_OUT,
    )

    actual_per_key = {
        f"model.layers.{layer}.{proj}.weight": dim_pair
        for layer in range(q3_4b_spec.num_hidden_layers)
        for proj, dim_pair in shapes.items()
    }
    desc = encode_stage2_8b_matrix_descriptors(
        q3_4b_spec, actual_per_key_shapes=actual_per_key
    )
    assert desc["actual_per_key_shapes_verified"] is True
    assert desc["saturated_count"] == 0

    bad_per_key = dict(actual_per_key)
    bad_per_key["model.layers.0.self_attn.q_proj.weight"] = (2560, 2560)
    with pytest.raises(Stage2ContractViolationError, match="actual key shape"):
        encode_stage2_8b_matrix_descriptors(
            q3_4b_spec, actual_per_key_shapes=bad_per_key
        )


def test_all_59_manifest_models_vram_under_38gib_and_3phase_host_ram_under_18gib() -> (
    None
):
    """All 59 census models pass descriptors, <=38 GiB VRAM, & <18.0 GiB 3-phase RAM."""
    man_v1_1 = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_stage2_8b_manifest_v1_1.json"
    )
    raw_models = json.loads(man_v1_1.read_text(encoding="utf-8"))[
        "full_weight_3b_8b_models"
    ]
    assert len(raw_models) == EXPECTED_59_MODELS

    specs: list[Stage2ArchSpec] = []
    total_descriptors = 0
    for rec in raw_models:
        sp = build_arch_spec_from_model_record(rec)
        specs.append(sp)
        d_res = encode_stage2_8b_matrix_descriptors(sp)
        assert d_res["zero_saturation_verified"] is True
        total_descriptors += int(d_res["descriptor_count"])

    assert total_descriptors == EXPECTED_12936_CANONICAL_MATRICES
    vram_plan = compute_stage2_8b_vram_and_throughput_plan(specs)
    assert vram_plan["models_evaluated_count"] == EXPECTED_59_MODELS
    assert vram_plan["worst_case_peak_vram_gib"] <= STAGE2_PEAK_VRAM_CEILING_GIB
    assert (
        vram_plan["worst_case_streamed_host_ram_gib"]
        < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
    )

    by_repo = {p["repo_id"]: p for p in vram_plan["per_model_plans"]}
    qwen25 = by_repo["Qwen/Qwen2.5-7B"]
    qwen3_8b = by_repo["Qwen/Qwen3-8B"]
    assert qwen25["largest_matrix_shape"] == [18944, 3584]
    assert qwen3_8b["largest_matrix_shape"] == [12288, 4096]
    for model_plan in vram_plan["per_model_plans"]:
        assert (
            model_plan["phase1_single_trunk_conversion_gib"]
            < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
        )
        assert (
            model_plan["phase2_four_writer_streamed_merge_and_svd_gib"]
            < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
        )
        assert (
            model_plan["reload_only_verification_ram_gib"]
            < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
        )


def test_safetensors_header_byte_span_and_metadata_padding_disclosure() -> None:
    """Header parser discloses metadata.total_size padding & derives unique params."""
    shard_doc = {
        "__metadata__": {"format": "pt"},
        "lm_head.weight": {
            "data_offsets": [0, 1024],
            "dtype": "BF16",
            "shape": [32, 16],
        },
        "model.embed_tokens.weight": {
            "data_offsets": [1024, 2048],
            "dtype": "BF16",
            "shape": [32, 16],
        },
        "model.layers.0.self_attn.rotary_emb.inv_freq": {
            "data_offsets": [2048, 2080],
            "dtype": "F32",
            "shape": [8],
        },
    }
    parsed = parse_safetensors_header_json(shard_doc)
    reconciled = reconcile_model_safetensors_headers(
        {"model-00001-of-00001.safetensors": parsed},
        weight_map={
            "lm_head.weight": "model-00001-of-00001.safetensors",
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            "model.layers.0.self_attn.rotary_emb.inv_freq": (
                "model-00001-of-00001.safetensors"
            ),
        },
        index_metadata_total_size_bytes=2080 + EXPECTED_PADDING_655360,
        tie_word_embeddings=True,
    )
    assert reconciled["has_metadata_total_size_padding"] is True
    assert (
        reconciled["index_metadata_minus_tensor_span_bytes"] == EXPECTED_PADDING_655360
    )
    assert reconciled["verified_unique_tensor_params"] == EXPECTED_EMBED_PARAMS

    bad_overlap = {
        "a": {"data_offsets": [0, 64], "dtype": "BF16", "shape": [8, 4]},
        "b": {"data_offsets": [32, 96], "dtype": "BF16", "shape": [8, 4]},
    }
    with pytest.raises(Stage2ContractViolationError, match="Overlapping"):
        parse_safetensors_header_json(bad_overlap)


def test_union_find_lineage_components_and_zero_cross_fold_leakage() -> None:
    """Lineage-linked ancestors & fine-tunes stay in one LOFO fold with 0 leaks."""
    models = [
        {
            "base_model_ancestors": [],
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "model_type": "qwen2",
            "repo_id": "Qwen/Qwen2.5-7B",
        },
        {
            "base_model_ancestors": ["Qwen/Qwen2.5-7B"],
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "model_type": "qwen2",
            "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        },
        {
            "base_model_ancestors": ["Qwen/Qwen2.5-Math-7B"],
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "model_type": "qwen2",
            "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        },
        {
            "base_model_ancestors": ["Qwen/Qwen3-8B-Base"],
            "family_group": "qwen3",
            "lineage_root": "Qwen/Qwen3-8B-Base",
            "model_type": "qwen3",
            "repo_id": "Qwen/Qwen3-8B",
        },
        {
            "base_model_ancestors": [],
            "family_group": "qwen3",
            "lineage_root": "Qwen/Qwen3-8B-Base",
            "model_type": "qwen3",
            "repo_id": "Qwen/Qwen3-8B-Base",
        },
        {
            "base_model_ancestors": [],
            "family_group": "olmo2",
            "lineage_root": "allenai/OLMo-2-1124-7B",
            "model_type": "olmo2",
            "repo_id": "allenai/OLMo-2-1124-7B",
        },
    ]
    res = build_stage2_lineage_components_and_lofo_folds(models)
    assert res["num_components"] == EXPECTED_3_FOLDS
    assert res["num_lofo_folds"] == EXPECTED_3_FOLDS
    assert res["leakage_audit"]["zero_cross_fold_leakage_verified"] is True


def test_latent_out_of_roster_parent_merges_synthetic_families() -> None:
    """Two distinct families sharing an out-of-roster parent merge into 1 LOFO fold."""
    models = [
        {
            "base_model_ancestors": ["external-org/Latent-OutOfRoster-Parent-8B"],
            "family_group": "synthetic_family_alpha",
            "lineage_root": "",
            "model_type": "llama",
            "repo_id": "alpha-lab/Alpha-Specialist-8B",
        },
        {
            "base_model_ancestors": [
                "base_model:finetune:External-Org/latent-outofroster-parent-8b/"
            ],
            "family_group": "synthetic_family_beta",
            "lineage_root": "",
            "model_type": "llama",
            "repo_id": "beta-lab/Beta-Specialist-8B",
        },
        {
            "base_model_ancestors": [],
            "family_group": "synthetic_family_gamma",
            "lineage_root": "gamma-lab/Gamma-Base-7B",
            "model_type": "qwen2",
            "repo_id": "gamma-lab/Gamma-Base-7B",
        },
    ]
    res = build_stage2_lineage_components_and_lofo_folds(models)
    assert res["num_components"] == EXPECTED_2_FOLDS
    folds = res["fold_assignments"]
    assert (
        folds["alpha-lab/Alpha-Specialist-8B"]
        == folds["beta-lab/Beta-Specialist-8B"]
    )
    assert folds["alpha-lab/Alpha-Specialist-8B"] != folds["gamma-lab/Gamma-Base-7B"]
    assert (
        "external-org/latent-outofroster-parent-8b"
        in res["external_out_of_roster_ancestor_nodes"]
    )

    with pytest.raises(Stage2ContractViolationError, match="latent_parent_splits"):
        verify_zero_cross_fold_lineage_edges(
            repo_ids=["alpha-lab/Alpha-Specialist-8B", "beta-lab/Beta-Specialist-8B"],
            lineage_edges=[
                (
                    "external-org/Latent-OutOfRoster-Parent-8B",
                    "alpha-lab/Alpha-Specialist-8B",
                    "hf_base_model_tag",
                ),
                (
                    "External-Org/latent-outofroster-parent-8b",
                    "beta-lab/Beta-Specialist-8B",
                    "hf_base_model_tag",
                ),
            ],
            fold_assignments={
                "alpha-lab/Alpha-Specialist-8B": "fold_alpha",
                "beta-lab/Beta-Specialist-8B": "fold_beta",
            },
        )


def test_cross_fold_lineage_leakage_fails_closed() -> None:
    """Splitting a direct parent-child pair across LOFO folds raises fail-closed."""
    with pytest.raises(Stage2ContractViolationError):
        verify_zero_cross_fold_lineage_edges(
            repo_ids=["allenai/OLMo-2-1124-7B", "allenai/OLMo-2-1124-7B-Instruct"],
            lineage_edges=[
                (
                    "allenai/OLMo-2-1124-7B",
                    "allenai/OLMo-2-1124-7B-Instruct",
                    "hf_base_model_tag",
                )
            ],
            fold_assignments={
                "allenai/OLMo-2-1124-7B": "fold_a",
                "allenai/OLMo-2-1124-7B-Instruct": "fold_b",
            },
        )


@pytest.mark.parametrize(
    "arch_case",
    [
        ("qwen3", 36, 252, 72),
        ("qwen2", 28, 196, 0),
        ("llama", 32, 224, 0),
    ],
)
def test_sharded_converted_trunk_exact_8b_layer_counts(
    tmp_path: Path,
    arch_case: tuple[str, int, int, int],
) -> None:
    """Multi-shard trunk streamer matches 252/196/224 projections + per-shard SHA256."""
    model_type, num_layers, expected_trunk_count, expected_qk_norm_count = arch_case
    model = build_compact_synthetic_causal_lm(
        model_type,
        SyntheticCausalLMConfig(
            num_hidden_layers=num_layers,
            hidden_size=16,
            intermediate_size=24,
            vocab_size=64,
            seed=7,
        ),
    )
    qk_norm_keys = [
        k
        for k in model.state_dict()
        if k.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight"))
    ]
    assert len(qk_norm_keys) == expected_qk_norm_count

    scratch_dir = tmp_path / f"scratch_{model_type}"
    with ShardedConvertedTrunkScratchScope(
        model,
        scratch_dir,
        num_hidden_layers=num_layers,
        config=ScratchScopeConfig(max_shard_bytes=32768, scope_label=model_type),
    ) as scope:
        meta = scope.validate_weight_map()
        assert meta["canonical_trunk_count"] == expected_trunk_count
        assert meta["shard_count"] >= MIN_SHARDS_FOR_MULTI
        assert meta["verified_per_shard_key_placement"] is True
        assert meta["verified_byte_digests"] is True
        assert len(meta["shard_sha256s"]) == meta["shard_count"]
        streamed_keys = [k for k, _ in scope.stream_trunk_matrices()]
        assert len(streamed_keys) == expected_trunk_count

    assert not scratch_dir.exists()


@pytest.mark.parametrize("model_type", ["qwen3", "qwen2", "llama"])
def test_swapped_weight_map_entries_fail_closed_across_architectures(
    tmp_path: Path,
    model_type: str,
) -> None:
    """Swapping two key -> shard_filename entries in index.json MUST fail closed."""
    cfg = SyntheticCausalLMConfig(
        num_hidden_layers=4, hidden_size=16, intermediate_size=24, vocab_size=64, seed=9
    )
    sdir = tmp_path / f"swap_{model_type}"
    with ShardedConvertedTrunkScratchScope(
        lambda: build_compact_synthetic_causal_lm(model_type, cfg),
        sdir,
        num_hidden_layers=4,
        config=ScratchScopeConfig(max_shard_bytes=2048, scope_label=model_type),
    ) as scope:
        idx_doc = json.loads(scope.index_path.read_text(encoding="utf-8"))
        wmap = idx_doc["weight_map"]
        first_key = next(iter(wmap))
        second_key = next(k for k, sf in wmap.items() if sf != wmap[first_key])
        wmap[first_key], wmap[second_key] = wmap[second_key], wmap[first_key]
        scope.index_path.write_text(json.dumps(idx_doc), encoding="utf-8")
        with pytest.raises(ValueError, match="Swapped/misplaced weight_map entry"):
            scope.validate_weight_map()
    assert not sdir.exists()


def test_sharded_converted_trunk_fails_closed_on_drift_and_cleans_on_exc(
    tmp_path: Path,
) -> None:
    """Missing key, shape drift, and exception cleanup enforce strict invariants."""
    cfg_base = SyntheticCausalLMConfig(
        num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=11
    )
    cfg_wide = SyntheticCausalLMConfig(
        num_hidden_layers=4, hidden_size=16, intermediate_size=32, seed=12
    )
    d_base = tmp_path / "base"
    d_wide = tmp_path / "wide"
    with (
        ShardedConvertedTrunkScratchScope(
            lambda: build_compact_synthetic_causal_lm("qwen2", cfg_base),
            d_base,
            num_hidden_layers=4,
            config=ScratchScopeConfig(max_shard_bytes=8192),
        ) as sc_base,
        ShardedConvertedTrunkScratchScope(
            lambda: build_compact_synthetic_causal_lm("qwen2", cfg_wide),
            d_wide,
            num_hidden_layers=4,
            config=ScratchScopeConfig(max_shard_bytes=8192),
        ) as sc_wide,
    ):
        with pytest.raises(Stage2ContractViolationError, match="Shape drift"):
            sc_wide.validate_weight_map(expected_shapes=sc_base.shapes_map)

        doc = json.loads(sc_base.index_path.read_text(encoding="utf-8"))
        del doc["weight_map"][next(iter(doc["weight_map"]))]
        sc_base.index_path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(Stage2ContractViolationError, match="bijection breach"):
            sc_base.validate_weight_map()

    assert not d_base.exists()
    assert not d_wide.exists()

    d_exc = tmp_path / "exc_dir"
    with (
        pytest.raises(RuntimeError, match="boom"),
        ShardedConvertedTrunkScratchScope(
            lambda: build_compact_synthetic_causal_lm("qwen2", cfg_base),
            d_exc,
            num_hidden_layers=4,
            config=ScratchScopeConfig(max_shard_bytes=8192),
        ),
    ):
        raise RuntimeError("boom")
    assert not d_exc.exists()


def test_streamed_writer_rejects_nan_tensor_and_enforces_shared_2gib_cap(
    tmp_path: Path,
) -> None:
    """SharedShardWriterMemoryBudget enforces 4 x 0.50 = 2.00 GiB & rejects NaN/over."""
    default_writer = StreamedSafetensorsShardWriter(tmp_path / "default_cap")
    assert (
        default_writer.max_shard_buffer_bytes
        == DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES
    )

    bad = torch.ones((8, 8), dtype=torch.bfloat16)
    bad[0, 0] = float("nan")
    with pytest.raises(Stage2ContractViolationError, match="Non-finite"):
        default_writer.add_tensor("model.layers.0.self_attn.q_proj.weight", bad)

    # Item 4.1: Attempting 4 x 4 GiB = 16 GiB writers under 2 GiB shared budget FAILS!
    shared_2gib = SharedShardWriterMemoryBudget()
    assert (
        shared_2gib.max_total_buffer_bytes
        == DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES
    )
    with pytest.raises(Stage2ContractViolationError, match="exceed shared writer cap"):
        StreamedSafetensorsShardWriter(
            tmp_path / "oversized_4gib",
            max_shard_bytes=4 * 1024**3,
            shared_budget=shared_2gib,
        )

    # Tight shared budget flushes buffered peers and rejects an oversized tensor
    tight_budget = SharedShardWriterMemoryBudget(
        max_total_buffer_bytes=TIGHT_SHARED_BUDGET_BYTES
    )
    w1 = StreamedSafetensorsShardWriter(
        tmp_path / "w1", max_shard_bytes=256, shared_budget=tight_budget
    )
    w2 = StreamedSafetensorsShardWriter(
        tmp_path / "w2", max_shard_bytes=256, shared_budget=tight_budget
    )
    t_small = torch.ones((8, 8), dtype=torch.bfloat16)  # 128 bytes
    w1.add_tensor("k0", t_small)
    w2.add_tensor("k0", t_small)
    assert tight_budget.peak_total_buffer_bytes <= TIGHT_SHARED_BUDGET_BYTES

    t_huge = torch.ones((16, 16), dtype=torch.bfloat16)  # 512 bytes > 256 per-writer
    with pytest.raises(Stage2ContractViolationError, match="exceeds writer"):
        w1.add_tensor("k_huge", t_huge)


def test_single_model_streaming_and_sequential_6fp64_merge_sinks(
    tmp_path: Path,
) -> None:
    """1-model-at-a-time conversion & <=6 FP64 sequential 4-arm disk streaming."""
    assert (
        compute_single_matrix_fp64_mib(18944, 4096) == STAGE2_FP64_MAX_SINGLE_MATRIX_MIB
    )
    baseline_bytes = measure_live_cpu_tensor_storage_bytes()
    ref_model = build_compact_synthetic_causal_lm(
        "qwen3",
        SyntheticCausalLMConfig(
            num_hidden_layers=12,
            hidden_size=128,
            intermediate_size=256,
            vocab_size=256,
            seed=99,
        ),
    )
    single_model_bytes = max(
        1, measure_live_cpu_tensor_storage_bytes() - baseline_bytes
    )
    del ref_model

    peak_conversion_delta = {"bytes": 0}

    def _make_factory(seed: int) -> Any:
        def _build() -> Any:
            mdl = build_compact_synthetic_causal_lm(
                "qwen3",
                SyntheticCausalLMConfig(
                    num_hidden_layers=12,
                    hidden_size=128,
                    intermediate_size=256,
                    vocab_size=256,
                    seed=seed,
                ),
            )
            cur = max(0, measure_live_cpu_tensor_storage_bytes() - baseline_bytes)
            peak_conversion_delta["bytes"] = max(peak_conversion_delta["bytes"], cur)
            return mdl

        return _build

    sc_cfg = ScratchScopeConfig(max_shard_bytes=262144, max_active_scopes=3)
    with (
        ShardedConvertedTrunkScratchScope(
            _make_factory(100), tmp_path / "b", num_hidden_layers=12, config=sc_cfg
        ) as sc_b,
        ShardedConvertedTrunkScratchScope(
            _make_factory(101), tmp_path / "s1", num_hidden_layers=12, config=sc_cfg
        ) as sc_s1,
        ShardedConvertedTrunkScratchScope(
            _make_factory(102), tmp_path / "s2", num_hidden_layers=12, config=sc_cfg
        ) as sc_s2,
    ):
        after_conversion_delta = max(
            0, measure_live_cpu_tensor_storage_bytes() - baseline_bytes
        )
        assert (
            peak_conversion_delta["bytes"]
            < PEAK_HOST_MULTIPLIER_LIMIT * single_model_bytes
        )
        assert after_conversion_delta < single_model_bytes

        svd_res = stream_fp64_balanced_svd_factors(
            sc_b,
            sc_s1,
            config=BalancedSvdStreamConfig(
                rank=16,
                output_dir=tmp_path / "svd_out",
                max_shard_bytes=131072,
                svd_device="auto",
            ),
        )
        assert svd_res["streamed_to_disk"] is True
        assert svd_res["actual_svd_execution_device"] == "cpu"
        assert len(svd_res["factors"]) == 0

        if not torch.cuda.is_available():
            with pytest.raises(
                Stage2ContractViolationError, match="CUDA is unavailable"
            ):
                stream_fp64_balanced_svd_factors(
                    sc_b,
                    sc_s1,
                    config=BalancedSvdStreamConfig(rank=4, svd_device="cuda"),
                )

        disk_merges = stream_four_arm_merges_to_disk(
            sc_b,
            [sc_s1, sc_s2],
            tmp_path / "merged_arms",
            config=FourArmMergeConfig(rank=8, max_shard_bytes=262144),
        )
        peak_after_merge_delta = max(
            0, measure_live_cpu_tensor_storage_bytes() - baseline_bytes
        )
        assert disk_merges["retained_full_trunks_in_ram"] == 0
        assert (
            disk_merges["max_concurrent_fp64_matrix_equivalents"]
            == PEAK_CONCURRENT_FP64_MERGE_MATRICES
        )
        assert (
            disk_merges["peak_combined_writer_buffer_bytes"]
            < PEAK_HOST_MULTIPLIER_LIMIT * single_model_bytes
        )
        assert peak_after_merge_delta < single_model_bytes


def test_item5_funded_two_gate_within_100_budget_and_prospective_svd_labels() -> None:
    """All 8 flagship specs fit <=38 GiB VRAM, <18 GiB RAM, & <=$100/$100 cap."""
    plan = compute_stage2_8b_vram_and_throughput_plan()
    assert plan["config"]["eval_seq_len"] == STAGE2_EVAL_SEQ_LEN_BUDGET
    assert plan["worst_case_peak_vram_gib"] <= STAGE2_PEAK_VRAM_CEILING_GIB
    assert (
        plan["worst_case_streamed_host_ram_gib"]
        < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
    )
    assert len(plan["per_model_plans"]) == EXPECTED_8_SPECS

    svd_acc = plan["svd_and_disk_io_accounting"]
    assert svd_acc["currently_verified_execution_device"] == "cpu"
    assert (
        svd_acc["cuda_svd_timing_status"]
        == "prospective_estimate_pending_stage2_gpu_gate"
    )

    proposal = plan["budget_proposal_for_max_gate"]
    assert proposal["current_stage2_gpu_authority_usd"] == 0.0
    assert proposal["funded_within_100_project_cap_verified"] is True
    assert proposal["project_absolute_ceiling_usd"] == PROJECT_ABSOLUTE_CEILING_USD
    assert (
        proposal["pre_stage2_baseline_breakdown_usd"]["pre_stage2_total_baseline_usd"]
        == PRE_STAGE2_TOTAL_BASELINE_USD
    )
    assert (
        proposal["gates"]["gate_2a"]["hard_decorator_reservation_bound_usd"]
        == GATE_2A_HARD_RESERVATION_CEILING_USD
    )
    assert (
        proposal["gates"]["gate_2b"]["hard_decorator_reservation_bound_usd"]
        == GATE_2B_HARD_RESERVATION_CEILING_USD
    )
    assert (
        proposal["combined_gate_2a_plus_2b_hard_reservation_ceiling_usd"]
        == STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD
    )
    assert (
        proposal["cumulative_all_time_project_worst_case_usd"]
        == EXPECTED_CUMULATIVE_WORST_CASE_USD
    )
    assert (
        proposal["remaining_project_buffer_after_gate_2a_2b_usd"]
        == EXPECTED_REMAINING_BUFFER_USD
    )
    assert len(proposal["waves"]) == EXPECTED_7_WAVES

    with pytest.raises(Stage2ContractViolationError, match="eval_seq_len"):
        compute_stage2_8b_vram_and_throughput_plan(
            config=VramPlannerConfig(eval_seq_len=1280)
        )
    with pytest.raises(Stage2ContractViolationError, match="logit slab"):
        compute_stage2_8b_vram_and_throughput_plan(
            config=VramPlannerConfig(
                sensing_micro_batch_size=16, sensing_seq_len=1024
            )
        )


def test_int8_four_arms_realistic_regimes_and_zero_delta_exact_clamps() -> None:
    """Delta=0 logs exact 0 post-round clamps across all 4 INT8 arms."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)
    w_base = torch.randn((48, 48), generator=gen) * 0.04
    w_q, scales = quantize_per_channel_symmetric_int8(w_base)
    assert w_q.dtype == torch.int8
    assert (scales > 0).all()

    zero_cmp = compare_int8_unmerged_adapter_vs_fixed_scale_merged(
        w_base,
        torch.zeros((48, 4)),
        torch.zeros((4, 48)),
        torch.randn((12, 48), generator=gen),
    )
    assert zero_cmp["clipped_count_in_fixed_scale_merge"] == 0
    assert zero_cmp["clipped_fraction_in_fixed_scale_merge"] == 0.0
    assert zero_cmp["regime_label"] == "zero_delta_control"

    sweep = benchmark_int8_four_arms_across_delta_regimes(
        d_out=64, d_in=64, rank=4, seed=20261212
    )
    assert sweep["zero_delta_exact_zero_clamps_verified"] is True
    regimes = sweep["regimes"]
    assert set(regimes.keys()) == {
        "high_norm_saturation_stress_test",
        "rel_delta_0p00_zero_shift_control",
        "rel_delta_0p01_realistic_sft",
        "rel_delta_0p05_realistic_specialist",
    }
    for cell in regimes.values():
        recal = cell["arms"]["merged_recalibrated_per_channel_scale_int8"]
        assert recal["clamp_count"] == 0


def test_hyper_tangent_8b_descriptors_zero_saturation() -> None:
    """Zero saturation across all 8 flagship specs; oversize L=80 rejected."""
    for sp in FLAGSHIP_8B_ARCH_SPECS:
        res = encode_stage2_8b_matrix_descriptors(sp)
        assert res["descriptor_count"] == sp.trunk_projection_count
        assert res["saturated_count"] == 0
        assert res["zero_saturation_verified"] is True

    over_spec = Stage2ArchSpec(
        name="Oversize-99B",
        repo_id="test/over",
        model_type="llama",
        family_group="test",
        unique_params=8_000_000_000,
        num_hidden_layers=80,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
    )
    with pytest.raises(Stage2ContractViolationError):
        encode_stage2_8b_matrix_descriptors(over_spec)


@pytest.mark.parametrize("model_type", ["qwen3", "qwen2", "llama"])
def test_edited_standalone_sharded_bf16_zero_dual_model_and_23_token_parity(
    tmp_path: Path,
    model_type: str,
) -> None:
    """Zero-dual-model (`peak_concurrent_full_models == 1`) export + 23-token parity."""
    model = build_compact_synthetic_causal_lm(
        model_type,
        SyntheticCausalLMConfig(
            num_hidden_layers=6,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=128,
            seed=303,
        ),
    ).eval()
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)

    fast_tok = build_offline_synthetic_fast_tokenizer(vocab_size=128)
    probe_text = "tok4 tok7 tok11 tok19 tok23"
    probe_ids = fast_tok(probe_text, return_tensors="pt")["input_ids"]
    assert int(probe_ids.shape[-1]) == EXPECTED_23_PROBE_TOKENS
    with torch.no_grad():
        unedited_logits = model(input_ids=probe_ids).logits.to(torch.float32)

    edit_meta = apply_balanced_lowrank_edit_with_lm_head(
        model, rank=4, scale=0.40, seed=404
    )
    assert edit_meta["lm_head_edited"] is True

    exp_dir = tmp_path / f"edited_export_{model_type}"
    res = export_and_verify_standalone_sharded_bf16_checkpoint(
        model,
        exp_dir,
        tokenizer=fast_tok,
        config=ShardedExportConfig(
            max_shard_size="50KB",
            probe_text=probe_text,
            require_multi_shard=True,
        ),
    )
    assert res["shard_count"] >= MIN_SHARDS_FOR_MULTI
    assert res["offline_tokenizer_reload_verified"] is True
    assert res["finite_weights_and_logits_verified"] is True
    assert res["max_weight_abs_diff"] == 0.0
    assert res["max_logit_abs_diff"] <= RELOAD_LOGIT_ABS_TOL
    assert res["probe_token_count"] == EXPECTED_23_PROBE_TOKENS
    assert res["peak_concurrent_full_models"] == PEAK_CONCURRENT_FULL_BF16_MODELS
    assert (
        res["between_models_live_tensor_bytes"]
        <= BETWEEN_MODELS_RESIDUAL_FACTOR * res["single_model_tensor_bytes"]
    )
    assert (
        res["peak_reload_live_tensor_bytes"]
        < ZERO_DUAL_MODEL_RELOAD_FACTOR * res["single_model_tensor_bytes"]
    )

    reloaded = AutoModelForCausalLM.from_pretrained(
        exp_dir, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
    ).eval()
    with torch.no_grad():
        rel_logits = reloaded(input_ids=probe_ids).logits.to(torch.float32)
    shift_vs_w0 = float((rel_logits - unedited_logits).abs().max().item())
    assert shift_vs_w0 > MIN_DISTINCT_EDIT_SHIFT


def test_item5_plus_one_safetensors_perturbation_fails_closed(
    tmp_path: Path,
) -> None:
    """`+1` shard tensor perturbation without shape/dtype change raises ValueError."""
    cfg = SyntheticCausalLMConfig(
        num_hidden_layers=4,
        hidden_size=16,
        intermediate_size=24,
        vocab_size=64,
        seed=41,
    )
    sdir = tmp_path / "scratch_plus_one"
    with ShardedConvertedTrunkScratchScope(
        lambda: build_compact_synthetic_causal_lm("qwen2", cfg),
        sdir,
        num_hidden_layers=4,
        config=ScratchScopeConfig(max_shard_bytes=2048),
    ) as scope:
        with pytest.raises(ValueError, match="mandatory"):
            validate_sharded_safetensors_index(sdir)

        first_shard_name = min(scope.shard_sha256s)
        shard_path = sdir / first_shard_name
        tensors_in_shard: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            shard_keys = list(fh.keys())
            for k in shard_keys:
                tensors_in_shard[k] = fh.get_tensor(k).clone()
        target_key = next(iter(tensors_in_shard))
        tensors_in_shard[target_key] = tensors_in_shard[target_key] + 1.0
        save_safetensors_file(tensors_in_shard, str(shard_path))

        with pytest.raises(ValueError, match="byte-digest tamper"):
            scope.validate_weight_map()
        with pytest.raises(ValueError, match="byte-digest tamper"):
            scope.get_tensor(target_key)


def test_item5_23_to_22_reloaded_tokenizer_shortening_fails_closed(
    tmp_path: Path,
) -> None:
    """`23 -> 22` reloaded tokenizer shortening raises ValueError unconditionally."""
    cfg = SyntheticCausalLMConfig(
        num_hidden_layers=6,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        seed=41,
    )
    fast_tok = build_offline_synthetic_fast_tokenizer(vocab_size=128)
    probe_text = "tok4 tok7 tok11 tok19 tok23"
    src_ids = fast_tok(probe_text, return_tensors="pt")["input_ids"]
    assert int(src_ids.shape[-1]) == EXPECTED_23_PROBE_TOKENS

    mdl = build_compact_synthetic_causal_lm("qwen2", cfg).eval()
    for p in mdl.parameters():
        p.data = p.data.to(torch.bfloat16)
    with torch.no_grad():
        src_logits = mdl(input_ids=src_ids).logits.detach().to(torch.float32).clone()

    exp_dir = tmp_path / "export_23_to_22"
    exp_res = export_and_verify_standalone_sharded_bf16_checkpoint(
        mdl,
        exp_dir,
        tokenizer=fast_tok,
        config=ShardedExportConfig(
            max_shard_size="50KB",
            probe_text=probe_text,
            require_multi_shard=True,
        ),
    )
    shard_hashes = {
        k: v for k, v in exp_res["file_sha256s"].items() if k.endswith(".safetensors")
    }
    ref = CapturedSourceExportReference(
        src_ids=src_ids,
        source_logits=src_logits,
        tensor_digests={},
        expected_index_sha256=exp_res["file_sha256s"]["model.safetensors.index.json"],
        expected_shard_sha256_by_filename=shard_hashes,
    )

    short_22_tok = build_offline_synthetic_fast_tokenizer(
        vocab_size=128,
        unnormalized_added_substrings=("23",),
    )
    direct_short_ids = short_22_tok(probe_text, return_tensors="pt")["input_ids"]
    assert int(direct_short_ids.shape[-1]) == EXPECTED_22_SHORTENED_TOKENS
    for tok_file in exp_dir.glob("*token*"):
        tok_file.unlink()
    short_22_tok.save_pretrained(exp_dir)

    tampered_tok = AutoTokenizer.from_pretrained(exp_dir, local_files_only=True)
    short_ids = tampered_tok(probe_text, return_tensors="pt")["input_ids"]
    assert int(short_ids.shape[-1]) == EXPECTED_22_SHORTENED_TOKENS

    with pytest.raises(ValueError, match="ID/shape mismatch"):
        verify_exported_sharded_bf16_reload(
            exp_dir,
            ref,
            expect_tokenizer=True,
            config=ShardedExportConfig(
                max_shard_size="50KB",
                probe_text=probe_text,
                require_multi_shard=True,
            ),
        )


def test_export_rejects_nan_or_inf_in_lm_head_and_empty_probe(tmp_path: Path) -> None:
    """Injecting a single NaN in lm_head or omitting token probe fails closed."""
    model = build_compact_synthetic_causal_lm(
        "qwen2",
        SyntheticCausalLMConfig(
            num_hidden_layers=4, hidden_size=16, intermediate_size=32, seed=55
        ),
    )
    probe_ids = torch.tensor([[1, 4, 9]], dtype=torch.long)

    with pytest.raises(ValueError, match="Non-empty test_input_ids"):
        export_and_verify_standalone_sharded_bf16_checkpoint(
            model,
            tmp_path / "no_probe",
            config=ShardedExportConfig(require_multi_shard=False),
        )

    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        export_and_verify_standalone_sharded_bf16_checkpoint(
            model,
            tmp_path / "nan_lm_head",
            test_input_ids=probe_ids,
            config=ShardedExportConfig(require_multi_shard=False),
        )


def _spy_prompt_only_batch_cb(
    batch: list[PromptOnlyEvalRequest],
    cap: int,
) -> list[dict[str, Any]]:
    forbidden_keys = (
        "gold_target",
        "answer",
        "ground_truth",
        "correct_letter",
        "target",
        "unit_tests",
        "executable_tests",
        "coding_harness",
        "constraints",
        "ifeval_instruction_ids",
        "ifeval_kwargs",
        "declared_cap",
    )
    for req in batch:
        assert isinstance(req, PromptOnlyEvalRequest)
        assert tuple(req.keys()) == PROMPT_ONLY_WHITELIST_KEYS
        assert not hasattr(req, "__dict__")
        assert not hasattr(req, "__setitem__")
        for fk in forbidden_keys:
            assert fk not in req
            assert not hasattr(req, fk)
            with pytest.raises(KeyError):
                _ = req[fk]
        attr_name = "item_id"
        with pytest.raises(AttributeError):
            setattr(req, attr_name, "mutated")
    return [
        {
            "actual_generated_tokens": cap,
            "item_id": r.item_id,
            "max_new_tokens": r.max_new_tokens,
            "prompt_sha256": r.prompt_sha256,
            "response_text": f"clean::{r.item_id}",
            "sub_benchmark": r.sub_benchmark,
        }
        for r in batch
    ]


def test_item1_prompt_only_gold_isolation_and_five_astra_attacks() -> None:
    """PromptOnlyEvalRequest blocks gold leak; all 5 Astra Item-1 attacks fail."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    fast_tok = build_offline_synthetic_fast_tokenizer()

    clean_out = run_exact_cap_bucketed_generation(
        eval_bank, _spy_prompt_only_batch_cb, tokenizer=fast_tok, batch_size=16
    )
    assert clean_out["total_rows"] == STAGE2_TOTAL_EVAL_ITEMS
    assert clean_out["prompt_only_whitelisted_input_enforced"] is True

    # Attack 1: Reversed unkeyed callback list (missing item_id) -> ValueError
    with pytest.raises(ValueError, match="item_id"):
        run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {
                    "actual_generated_tokens": cap,
                    "max_new_tokens": r.max_new_tokens,
                    "prompt_sha256": r.prompt_sha256,
                    "response_text": f"rev::{r.item_id}",
                    "sub_benchmark": r.sub_benchmark,
                }
                for r in reversed(batch)
            ],
            tokenizer=fast_tok,
        )

    # Attack 2: Reversed callback list WITH item_ids -> ValueError
    with pytest.raises(ValueError, match="item_id"):
        run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {
                    "actual_generated_tokens": cap,
                    "item_id": r.item_id,
                    "max_new_tokens": r.max_new_tokens,
                    "prompt_sha256": r.prompt_sha256,
                    "response_text": f"rev::{r.item_id}",
                    "sub_benchmark": r.sub_benchmark,
                }
                for r in reversed(batch)
            ],
            tokenizer=fast_tok,
        )

    # Attack 3a & 3b: Changing declared_cap -> 1024 on MMLU-Pro-64::000 -> ValueError
    tampered_bank = copy.deepcopy(eval_bank)
    mmlu_row = next(r for r in tampered_bank if r["item_id"] == "MMLU-Pro-64::000")
    mmlu_row["declared_cap"] = 1024
    with pytest.raises(ValueError, match="declared_cap"):
        run_exact_cap_bucketed_generation(
            tampered_bank, _spy_prompt_only_batch_cb, tokenizer=fast_tok
        )
    with pytest.raises(ValueError, match="declared_cap"):
        compute_eval_bank_sha256(tampered_bank)
    with pytest.raises(ValueError, match="declared_cap"):
        run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {
                    "actual_generated_tokens": cap,
                    "declared_cap": 1024,
                    "item_id": r.item_id,
                    "max_new_tokens": r.max_new_tokens,
                    "prompt_sha256": r.prompt_sha256,
                    "response_text": "ok",
                    "sub_benchmark": r.sub_benchmark,
                }
                for r in batch
            ],
            tokenizer=fast_tok,
        )

    # Attack 4: sub_benchmark="bogus" -> ValueError
    with pytest.raises(ValueError, match="sub_benchmark"):
        run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {
                    "actual_generated_tokens": cap,
                    "item_id": r.item_id,
                    "max_new_tokens": r.max_new_tokens,
                    "prompt_sha256": r.prompt_sha256,
                    "response_text": "ok",
                    "sub_benchmark": "bogus",
                }
                for r in batch
            ],
            tokenizer=fast_tok,
        )

    # Attack 5: Spoofed frozen prompt_sha256 with unchanged prompt -> ValueError
    spoof_bank = copy.deepcopy(eval_bank)
    spoof_bank[0]["prompt_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="prompt_sha256"):
        run_exact_cap_bucketed_generation(
            spoof_bank, _spy_prompt_only_batch_cb, tokenizer=fast_tok
        )
    with pytest.raises(ValueError, match="prompt_sha256"):
        compute_eval_bank_sha256(spoof_bank)


def _assert_sealed_drift(
    directory: Path, freeze: dict[str, Any], shards: Any, live: Any, bank: Any
) -> None:
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(freeze, claim_dir=directory)
    with pytest.raises(SealedEvalAccessViolationError, match="post-reservation"):
        evaluate_gate_2a_decision_consume_once(
            guard, bank, shards, live_weights_digest_fn=live,
            contract=PreJudgeValidationContract(
                freeze_manifest=freeze, gate_id="gate_2a_decision_6"
            ),
        )
    assert guard.authorized_sealed_looks == 1


def test_item1_full_gold_digest_and_real_tokenizer_1024_prompt_check(
    tmp_path: Path,
) -> None:
    """Altering 1 test or 1 IFEval constraint shifts gold digest; >1024 truncates."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    orig_gold_sha = compute_gold_test_payload_sha256(eval_bank)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman = _fixture_freeze(
        tmp_path, eval_bank, mat_2a
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
    )

    # Altering 1 executable test assertion in MBPP-TestList-64 changes gold digest
    mut_code_bank = copy.deepcopy(eval_bank)
    mbpp_item = next(
        r for r in mut_code_bank if r["sub_benchmark"] == "MBPP-TestList-64"
    )
    mbpp_item["executable_tests"][0] = "assert solve_000(1) == 999999"
    assert compute_gold_test_payload_sha256(mut_code_bank) != orig_gold_sha
    _assert_sealed_drift(tmp_path, fman, shards, mat_2a, mut_code_bank)

    # Altering 1 IFEval constraint or kwarg in IFEval-64 changes gold digest
    mut_if_bank = copy.deepcopy(eval_bank)
    ifeval_item = next(r for r in mut_if_bank if r["sub_benchmark"] == "IFEval-64")
    ifeval_item["ifeval_kwargs"][1]["num_words"] = 777
    assert compute_gold_test_payload_sha256(mut_if_bank) != orig_gold_sha
    # Public validation cannot distinguish sealed mutations.
    validate_pre_judge_eval_shards(
        mut_if_bank, shards,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman, gold_test_payload_sha256=orig_gold_sha,
            gate_id="gate_2a_decision_6",
        ),
    )

    # Actual tokenizer prompt length > 1024 truncated (both multi-word AND 1-word BPE!)
    fast_tok = build_offline_synthetic_fast_tokenizer()
    with pytest.raises(ValueError, match="tokenizer"):
        run_exact_cap_bucketed_generation(
            eval_bank, lambda b, c: [], tokenizer=None
        )

    over_1024_single_word_bank = copy.deepcopy(eval_bank)
    # Single whitespace-free 1025-char BPE string: word heuristic=1, BPE=1025!
    single_word_1025 = "a" * (STAGE2_EVAL_PROMPT_TOKEN_BUDGET + 1)
    assert len(single_word_1025.split()) == 1
    assert (
        len(fast_tok.encode(single_word_1025, add_special_tokens=False))
        == STAGE2_EVAL_PROMPT_TOKEN_BUDGET + 1
    )
    over_1024_single_word_bank[0]["prompt"] = single_word_1025
    over_1024_single_word_bank[0]["prompt_sha256"] = hashlib.sha256(
        single_word_1025.encode("utf-8")
    ).hexdigest()
    run = run_exact_cap_bucketed_generation(
        over_1024_single_word_bank, _spy_prompt_only_batch_cb, tokenizer=fast_tok
    )
    assert run["max_observed_prompt_tokens"] == STAGE2_EVAL_PROMPT_TOKEN_BUDGET


def test_item2_cross_shard_arm_weight_binding_and_callback_rejection(
    tmp_path: Path,
) -> None:
    """Swapping arm shards, external grader callbacks, or conflicting digests fail."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    agg_w_sha = compute_freeze_2a_commitment_weights_sha256(
        mat_2a, claim_dir=tmp_path
    )
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256=agg_w_sha,
    )
    fman = _fixture_freeze(
        tmp_path, eval_bank, mat_2a, five_hashes
    )
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
    )
    valid_contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )
    res = validate_pre_judge_eval_shards(
        eval_bank, valid_shards, contract=valid_contract
    )
    assert res["arm_count"] == EXPECTED_6_GATE_2A_ARMS

    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"
    arm_q3 = "anchor:qwen3_8b_origin"

    # 1. Swapping shards of rega_qwen25_7b:hyper_tangent_bf16 & anchor:qwen3_8b_origin
    swapped_arms = copy.deepcopy(valid_shards)
    swapped_arms[arm_ht], swapped_arms[arm_q3] = (
        swapped_arms[arm_q3],
        swapped_arms[arm_ht],
    )
    with pytest.raises(ValueError, match="Outer-arm binding mismatch"):
        validate_pre_judge_eval_shards(
            eval_bank, swapped_arms, contract=valid_contract
        )

    # Even if attacker rewrites arm_id, arm_weights_sha256 still catches the swap!
    for sh in swapped_arms[arm_ht]:
        sh["arm_id"] = arm_ht
    for sh in swapped_arms[arm_q3]:
        sh["arm_id"] = arm_q3
    with pytest.raises(ValueError, match="Arm weights SHA-256 mismatch"):
        validate_pre_judge_eval_shards(
            eval_bank, swapped_arms, contract=valid_contract
        )

    # 2. External coding_grader kwarg is completely rejected by production contract!
    bad_kwargs: dict[str, Any] = {"coding_grader": lambda _i, _r: 1.0}
    with pytest.raises(TypeError, match="coding_grader"):
        PreJudgeValidationContract(
            five_hashes=five_hashes,
            freeze_manifest=fman,
            gold_test_payload_sha256=gold_sha,
            **bad_kwargs,
        )

    # 3. Conflicting per-shard fit_bank_sha256 / gold_test_payload_sha256 / shard_role
    for bad_field, bad_val in (
        ("fit_bank_sha256", "9" * 64),
        ("gold_test_payload_sha256", "8" * 64),
        ("pre_eval_freeze_sha256", "7" * 64),
        ("shard_role", "fit_only_rogue_shard"),
    ):
        bad_sh = copy.deepcopy(valid_shards)
        bad_sh[arm_ht][1][bad_field] = bad_val
        with pytest.raises(ValueError, match=bad_field):
            validate_pre_judge_eval_shards(eval_bank, bad_sh, contract=valid_contract)

    # 4. Misordered shards [shard_1, shard_0] or misordered within-shard items rejected
    rev_shards = copy.deepcopy(valid_shards)
    rev_shards[arm_ht] = list(reversed(rev_shards[arm_ht]))
    with pytest.raises(ValueError, match="Overlapping or misordered shard partition"):
        validate_pre_judge_eval_shards(eval_bank, rev_shards, contract=valid_contract)

    within_rev = copy.deepcopy(valid_shards)
    rows0 = within_rev[arm_ht][0]["rows"]
    rows0[0], rows0[1] = rows0[1], rows0[0]
    with pytest.raises(ValueError, match="Non-monotonic or duplicate within-shard"):
        validate_pre_judge_eval_shards(eval_bank, within_rev, contract=valid_contract)


def test_item2_immutable_receipt_caller_mutation_and_cross_process_flock_lock(
    tmp_path: Path,
) -> None:
    """Caller mutation cannot alter cached retry; durable lock holds across PIDs."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    agg_w_sha = compute_freeze_2a_commitment_weights_sha256(
        mat_2a, claim_dir=tmp_path / "durable_claim_vol"
    )
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256=agg_w_sha,
    )
    fman = _fixture_freeze(
        tmp_path / "durable_claim_vol", eval_bank, mat_2a, five_hashes
    )
    weak_refs = frozenset(
        {
            "anchor:qwen25_7b_origin",
            "rega_qwen25_7b:task_arithmetic",
            "anchor:qwen3_8b_origin",
        }
    )
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
        weak_arms=weak_refs,
    )
    contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )

    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"
    claim_dir = tmp_path / "durable_claim_vol"
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=claim_dir)

    with pytest.raises(SealedEvalAccessViolationError):
        guard.request_split("D_eval_sealed")
    assert guard.authorized_sealed_looks == 0
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=claim_dir)
    first = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        valid_shards,
        contract=contract,
        live_weights_digest_fn=mat_2a,
    )
    assert first["from_idempotent_cache"] is False
    assert first["authorized_sealed_looks"] == 1
    with pytest.raises(SealedEvalAccessViolationError):
        guard.request_split(
            "D_eval_sealed", live_weights_sha256=fman["frozen_weights_sha256"]
        )
    assert guard.authorized_sealed_looks == 1
    orig_score = first["payload"]["arms"][arm_ht]["score"]

    # Astra Attack 2.3: Mutate returned dict in caller memory to 999!
    first["payload"]["arms"][arm_ht]["score"] = 999
    retry = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        valid_shards,
        contract=contract,
        live_weights_digest_fn=mat_2a,
    )
    assert retry["from_idempotent_cache"] is True
    assert retry["authorized_sealed_looks"] == 1
    assert retry["payload"]["arms"][arm_ht]["score"] == pytest.approx(orig_score)

    # Separate Python process on shared claim_dir sees durable state & cannot re-open!
    fman_path = tmp_path / "fman_2a.json"
    shards_path = tmp_path / "shards_2a.json"
    fman_path.write_text(json.dumps(fman), encoding="utf-8")
    shards_path.write_text(json.dumps(valid_shards), encoding="utf-8")
    sub_code = (
        "import json, sys, torch\n"
        "from pathlib import Path\n"
        "from model_zoo.muat_lib.flagship1_stage2_8b_harness import (\n"
        "    STAGE2_GATE_2A_DECISION_ARMS,\n"
        "    PreJudgeValidationContract,\n"
        "    SealedEvalAccessViolationError,\n"
        "    Stage2EvalSplitAccessGuard,\n"
        "    build_stage2_aa_mirror_eval_bank_skeleton,\n"
        "    evaluate_gate_2a_decision_consume_once,\n"
        ")\n"
        f"cdir = Path({str(claim_dir)!r})\n"
        f"fman = json.loads(Path({str(fman_path)!r}).read_text())\n"
        f"shards = json.loads(Path({str(shards_path)!r}).read_text())\n"
        "bank = build_stage2_aa_mirror_eval_bank_skeleton()\n"
        "def mat():\n"
        "    out = {}\n"
        "    for idx, a in enumerate(STAGE2_GATE_2A_DECISION_ARMS):\n"
        "        gen = torch.Generator(device='cpu')\n"
        "        gen.manual_seed(7100 + idx)\n"
        "        out[a] = {\n"
        "            'model.layers.0.self_attn.q_proj.weight': torch.randn(\n"
        "                (8, 8), generator=gen, dtype=torch.bfloat16\n"
        "            ),\n"
        "            'model.layers.0.mlp.down_proj.weight': torch.randn(\n"
        "                (8, 12), generator=gen, dtype=torch.bfloat16\n"
        "            ),\n"
        "        }\n"
        "    return out\n"
        "g = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=cdir)\n"
        "rep = evaluate_gate_2a_decision_consume_once(\n"
        "    g, bank, shards,\n"
        "    contract=PreJudgeValidationContract(\n"
        "        freeze_manifest=fman, gate_id='gate_2a_decision_6'\n"
        "    ),\n"
        "    live_weights_digest_fn=mat,\n"
        ")\n"
        "assert rep['from_idempotent_cache'] is True\n"
        f"sc = rep['payload']['arms'][{arm_ht!r}]['score']\n"
        f"assert abs(sc - {orig_score!r}) < 1e-9\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Cross-process lock failed: {proc.stderr}"

    # Tampering with on-disk Gate-2A receipt bytes fails SHA-256 verification!
    (claim_dir / "gate_2a_decision_6.receipt.json").write_bytes(b'{"tampered":true}')
    guard2 = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=claim_dir)
    with pytest.raises(SealedEvalAccessViolationError, match="SHA-256 tamper"):
        evaluate_gate_2a_decision_consume_once(
            guard2,
            eval_bank,
            valid_shards,
            contract=contract,
            live_weights_digest_fn=mat_2a,
        )


def test_item3_exact_stage1_2d420a4_repeated_panel_vs_within8b_extended_spec() -> None:
    """10/10 dataset repos, 40-char SHAs, BBH 32+32 split, & caps match 2d420a4."""
    expected_2d420a4_panel = [
        (
            "LiveCodeBench-PublicIO-64",
            "livecodebench/code_generation_lite",
            "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
            None,
            "test",
            192,
        ),
        (
            "HumanEval-OfficialCheck-64",
            "evalplus/humanevalplus",
            "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
            None,
            "test",
            192,
        ),
        (
            "MBPP-TestList-64",
            "evalplus/mbppplus",
            "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
            None,
            "test",
            192,
        ),
        (
            "TheoremQA-64",
            "TIGER-Lab/TheoremQA",
            "a340b1782960a712843aae3ed25f1e013cc008a5",
            None,
            "test",
            160,
        ),
        (
            "MATH-500-64",
            "HuggingFaceH4/MATH-500",
            "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
            None,
            "test",
            192,
        ),
        (
            "GSM8K-64",
            "openai/gsm8k",
            "740312add88f781978c0658806c59bc2815b9866",
            "main",
            "test",
            160,
        ),
        (
            "MMLU-Pro-64",
            "TIGER-Lab/MMLU-Pro",
            "b189ec765aa7ed75c8acfea42df31fdae71f97be",
            None,
            "test",
            48,
        ),
        (
            "ARC-Challenge-64",
            "allenai/ai2_arc",
            "210d026faf9955653af8916fad021475a3f00453",
            "ARC-Challenge",
            "test",
            48,
        ),
        (
            "IFEval-64",
            "google/IFEval",
            "966cd89545d6b6acfd7638bc708b98261ca58e84",
            None,
            "train",
            192,
        ),
        (
            "BBH-64",
            "SaylorTwift/bbh",
            "b5306be6f827cfafbb545ff5a51f96916029b0fd",
            ("boolean_expressions", "logical_deduction_three_objects"),
            "test",
            64,
        ),
    ]
    assert len(STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS) == EXPECTED_10_BENCHMARKS
    for actual, exp in zip(
        STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS, expected_2d420a4_panel, strict=True
    ):
        assert (
            actual.benchmark_id,
            actual.hf_dataset_id,
            actual.pinned_revision_sha,
            actual.hf_config,
            actual.hf_split,
            actual.max_new_tokens,
        ) == exp

    assert (
        STAGE1_EXACT_REPEATED_PANEL_SPEC["stage1_reference_commit"]
        == STAGE1B_REFERENCE_COMMIT_SHA
    )
    assert STAGE1_EXACT_REPEATED_PANEL_SPEC["bbh_subtask_split_counts"] == {
        "boolean_expressions": 32,
        "logical_deduction_three_objects": 32,
    }
    assert STAGE1_EXACT_REPEATED_PANEL_SPEC["cross_scale_comparison_permitted"] is False
    assert (
        STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC["cross_scale_comparison_permitted"] is False
    )

    with pytest.raises(ValueError, match="cross_scale_comparison_permitted=False"):
        verify_panel_cross_scale_eligibility(
            STAGE1_EXACT_REPEATED_PANEL_SPEC, for_cross_scale_comparison=True
        )
    with pytest.raises(ValueError, match="cross_scale_comparison_permitted=False"):
        verify_panel_cross_scale_eligibility(
            STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC, for_cross_scale_comparison=True
        )


def test_wave3_strict_hex64_five_hashes_and_consume_once_idempotent_retry(
    tmp_path: Path,
) -> None:
    """Strict 64-hex rejects ''/'z'*16; consume-once enforces live digest + cache."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    assert len(bank_sha) == EXPECTED_64_HEX_LEN

    with pytest.raises(Stage2ContractViolationError):
        compute_eval_bank_sha256([])
    with pytest.raises(Stage2ContractViolationError):
        Stage2EvalSplitAccessGuard("")
    with pytest.raises(Stage2ContractViolationError):
        Stage2EvalSplitAccessGuard("z" * 64)

    role_shas = {
        "D_kl_train": compute_role_bank_sha256(
            [{"item_id": "klt_0", "prompt": "train 0"}], role_name="D_kl_train"
        ),
        "D_kl_val": compute_role_bank_sha256(
            [{"item_id": "klv_0", "prompt": "val 0"}], role_name="D_kl_val"
        ),
        "P_enc": compute_role_bank_sha256(
            [{"item_id": "penc_0", "prompt": "enc 0"}], role_name="P_enc"
        ),
    }
    guard = Stage2EvalSplitAccessGuard(
        bank_sha, role_bank_sha256s=role_shas, claim_dir=tmp_path,
        structural_fixture_only=True,
    )
    with pytest.raises(Stage2ContractViolationError):
        guard.freeze_stage2_weights("z" * 16)

    live_digest = {"sha": "a" * 64}
    guard.freeze_stage2_weights(live_digest["sha"])

    with pytest.raises(SealedEvalAccessViolationError, match="Direct slot"):
        guard.execute_consume_once_with_idempotent_cache(
            lambda: live_digest["sha"], lambda: pytest.fail("legacy admission")
        )
    assert guard.authorized_sealed_looks == 0


def test_wave3_payload_validator_rejects_overcap_neg_missing_and_swapped(
    tmp_path: Path,
) -> None:
    """Gate-2A Wave-3 validator rejects cap>max, neg, non-str, & swapped rows."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    agg_w_sha = compute_freeze_2a_commitment_weights_sha256(
        mat_2a, claim_dir=tmp_path
    )
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256=agg_w_sha,
    )
    fman = _fixture_freeze(
        tmp_path, eval_bank, mat_2a, five_hashes
    )
    contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
    )
    assert len(STAGE2_WAVE3_NAMED_ARM_ROSTER) == EXPECTED_20_WAVE3_ARMS
    res = validate_pre_judge_eval_shards(eval_bank, valid_shards, contract=contract)
    assert res["arm_count"] == EXPECTED_6_GATE_2A_ARMS

    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"
    over_cap = copy.deepcopy(valid_shards)
    over_cap[arm_ht][0]["rows"][0]["actual_generated_tokens"] = 2048
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, over_cap, contract=contract)

    neg_tok = copy.deepcopy(valid_shards)
    neg_tok[arm_ht][0]["rows"][0]["actual_generated_tokens"] = -1
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, neg_tok, contract=contract)

    no_resp = copy.deepcopy(valid_shards)
    no_resp[arm_ht][0]["rows"][0]["response_text"] = None
    with pytest.raises(Stage2ContractViolationError, match="response_text"):
        validate_pre_judge_eval_shards(eval_bank, no_resp, contract=contract)

    bad_bench = copy.deepcopy(valid_shards)
    bad_bench[arm_ht][0]["rows"][0]["sub_benchmark"] = "GSM8K-64"
    with pytest.raises(Stage2ContractViolationError, match="wrong sub_benchmark"):
        validate_pre_judge_eval_shards(eval_bank, bad_bench, contract=contract)

    swapped = copy.deepcopy(valid_shards)
    r0 = swapped[arm_ht][0]["rows"][0]
    r1 = swapped[arm_ht][0]["rows"][1]
    r0["prompt_sha256"], r1["prompt_sha256"] = r1["prompt_sha256"], r0["prompt_sha256"]
    with pytest.raises(Stage2ContractViolationError, match="prompt_sha256 mismatch"):
        validate_pre_judge_eval_shards(eval_bank, swapped, contract=contract)

    extra_arm = dict(valid_shards)
    extra_arm["undeclared_rogue_arm"] = valid_shards[arm_ht]
    with pytest.raises(Stage2ContractViolationError, match="arm roster mismatch"):
        validate_pre_judge_eval_shards(eval_bank, extra_arm, contract=contract)


def test_dataset_provenance_rejects_bad_commit_sha() -> None:
    """Dataset provenance validator rejects non-40-hex dataset commit SHAs."""
    bad_spec = Stage2EvalBenchmarkSpec(
        benchmark_id="BadBench-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=640,
        max_new_tokens=192,
        hf_dataset_id="org/ds",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="not_a_40_hex_sha",
    )
    with pytest.raises(Stage2ContractViolationError, match="40-hex revision SHA"):
        validate_dataset_provenance_bindings((bad_spec,))


def test_cross_scale_repeated_panel_contract_and_text_contamination_firewall() -> None:
    """10/10 Stage-1B repeated-panel contract & n-gram contamination block."""
    spec = serialize_stage2_aa_mirror_spec()
    assert spec["total_items"] == STAGE2_TOTAL_EVAL_ITEMS
    assert spec["num_benchmarks"] == EXPECTED_10_BENCHMARKS
    panel = spec["cross_scale_repeated_panel_contract"]
    assert panel["stage1b_matching_dataset_revisions"] == EXPECTED_10_BENCHMARKS
    assert panel["eval_total_seq_len_budget"] == STAGE2_EVAL_SEQ_LEN_BUDGET
    assert panel["within_8b_extended_panel_cross_scale_permitted"] is False

    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    fw = verify_four_role_probe_firewall(
        {
            "D_eval_sealed": eval_bank,
            "D_kl_train": [{"item_id": "klt_0", "prompt": "kl train probe alpha"}],
            "D_kl_val": [{"item_id": "klv_0", "prompt": "kl val probe beta"}],
            "P_enc": [{"item_id": "penc_0", "prompt": "anchor probe gamma"}],
        }
    )
    assert fw["zero_contamination_verified"] is True

    shared_clause = "compute exact eigenvalue spectrum of symmetric positive matrix"
    with pytest.raises(Stage2ContractViolationError, match="TextContaminationFirewall"):
        TextContaminationFirewall.verify_disjoint(
            {
                "D_eval_sealed": [
                    {
                        "item_id": "eval_x",
                        "prompt": f"Problem 42: please {shared_clause} quickly.",
                    }
                ],
                "D_kl_train": [
                    {
                        "item_id": "train_y",
                        "prompt": f"Warmup exercise: {shared_clause} over R^n.",
                    }
                ],
                "D_kl_val": [
                    {"item_id": "val_z", "prompt": "distinct validation item"}
                ],
                "P_enc": [{"item_id": "enc_w", "prompt": "distinct sensing anchor"}],
            }
        )


def test_exact_cap_bucketed_generation_b16_and_b24() -> None:
    """Exact Stage-1B per-cap bucketing has 0 overages across [48, 64, 160, 192]."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    fast_tok = build_offline_synthetic_fast_tokenizer()

    def gen_fn(
        batch: list[PromptOnlyEvalRequest],
        cap: int,
    ) -> list[dict[str, Any]]:
        return [
            {
                "actual_generated_tokens": cap,
                "item_id": r.item_id,
                "max_new_tokens": r.max_new_tokens,
                "prompt_sha256": r.prompt_sha256,
                "response_text": f"ans_{r.item_id}",
                "sub_benchmark": r.sub_benchmark,
            }
            for r in batch
        ]

    for bsz in (16, 24):
        out = run_exact_cap_bucketed_generation(
            eval_bank, gen_fn, tokenizer=fast_tok, batch_size=bsz
        )
        assert out["overage_count"] == 0
        assert out["total_rows"] == STAGE2_TOTAL_EVAL_ITEMS
        assert out["distinct_cap_buckets"] == [48, 64, 160, 192]


def test_ast_zero_gpu_and_zero_upload_gate_on_live_prep_script() -> None:
    """Live Modal prep driver passes hard AST 0-GPU and 0-HF-upload security gate."""
    prep_script = (
        REPO_ROOT / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    res = verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
        prep_script,
        config=AstSecurityGateConfig(max_cpu_timeout_sec=240),
    )
    assert res["gpu_kwargs_detected"] == 0
    assert res["hf_upload_calls_detected"] == 0
    assert res["modal_volume_mounts_detected"] == 0
    assert res["worst_case_cpu_reservation_usd"] <= MAX_CPU_PREP_SUBCAP_USD
    assert res["zero_gpu_and_zero_upload_verified"] is True


def test_subsecond_red_team_falsifiers_f1_to_f8(tmp_path: Path) -> None:
    """All 8 Red-Team Falsifiers (F1..F8) pass in < 1.0s on CPU."""
    res = run_stage2_8b_red_team_falsifiers(tmp_path / "falsifiers")
    assert res["all_falsifiers_passed"] is True
    assert res["num_falsifiers"] == EXPECTED_8_FALSIFIERS
    assert res["elapsed_sec"] < FALSIFIER_SECONDS_LIMIT
    assert res["subsecond_verified"] is True


def test_v1_3_item1_recomputed_freeze_and_guard_live_weight_binding(
    tmp_path: Path,
) -> None:
    """Astra Item 1.1 & 1.2: recomputed freeze body + guard/live binding fail-closed."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman = _fixture_freeze(
        tmp_path / "c1", eval_bank, mat_2a
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
    )
    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"

    # Attack 1: Mutate manifest weights_sha256 AND shard SHAs to 'd'*64
    # while keeping original pre_eval_freeze_sha256 -> ValueError, 0 looks!
    d_fman = copy.deepcopy(fman)
    d_fman["arms"][arm_ht]["weights_sha256"] = "d" * 64
    d_fman["arms"][arm_ht]["live_weight_sha256"] = "d" * 64
    d_fman["arms"][arm_ht]["frozen_weights_sha256"] = "d" * 64
    d_shards = copy.deepcopy(shards)
    for sh in d_shards[arm_ht]:
        sh["arm_weights_sha256"] = "d" * 64
    guard1 = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman, claim_dir=tmp_path / "c1"
    )
    with pytest.raises(ValueError, match="pre_eval_freeze_sha256"):
        evaluate_gate_2a_decision_consume_once(
            guard1,
            eval_bank,
            d_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=d_fman,
                gold_test_payload_sha256=gold_sha,
                gate_id="gate_2a_decision_6",
            ),
            live_weights_digest_fn=mat_2a,
        )
    assert guard1.authorized_sealed_looks == 0

    # Attack 2: Mutate frozen_weights_sha256 alone (per-arm OR top-level, even
    # after recomputing pre_eval_freeze_sha256!) -> ValueError, 0 looks!
    fw_arm_fman = copy.deepcopy(fman)
    fw_arm_fman["arms"][arm_ht]["frozen_weights_sha256"] = "e" * 64
    recomp_arm_sha = recompute_freeze_manifest_sha256(fw_arm_fman)
    fw_arm_fman["freeze_2a_sha256"] = recomp_arm_sha
    fw_arm_fman["pre_eval_freeze_sha256"] = recomp_arm_sha
    with pytest.raises(ValueError, match="weights_sha256"):
        Stage2EvalSplitAccessGuard.from_freeze_manifest(fw_arm_fman)

    fw_top_fman = copy.deepcopy(fman)
    fw_top_fman["frozen_weights_sha256"] = "e" * 64
    recomp_top_sha = recompute_freeze_manifest_sha256(fw_top_fman)
    fw_top_fman["freeze_2a_sha256"] = recomp_top_sha
    fw_top_fman["pre_eval_freeze_sha256"] = recomp_top_sha
    with pytest.raises(ValueError, match="frozen_weights_sha256"):
        Stage2EvalSplitAccessGuard.from_freeze_manifest(fw_top_fman)

    # Attack 3: Unrelated guard ('0'*64 bank) OR drifted live tensor bytes -> 0 looks!
    valid_contract = PreJudgeValidationContract(
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )
    rogue_guard = Stage2EvalSplitAccessGuard(
        "0" * 64, claim_dir=tmp_path / "rogue_claim", structural_fixture_only=True
    )
    rogue_guard.freeze_stage2_weights("f" * 64)
    with pytest.raises(RuntimeError, match=r"State directory|not bound"):
        evaluate_gate_2a_decision_consume_once(
            rogue_guard,
            eval_bank,
            shards,
            contract=valid_contract,
            live_weights_digest_fn=mat_2a,
        )
    assert rogue_guard.authorized_sealed_looks == 0

    bound_guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman, claim_dir=tmp_path / "c1"
    )
    drifted_tensors = _make_synthetic_arm_tensors_map(STAGE2_GATE_2A_DECISION_ARMS)
    drifted_tensors[arm_ht]["model.layers.0.self_attn.q_proj.weight"] += 1.0
    with pytest.raises(RuntimeError, match="Live materialized weights"):
        evaluate_gate_2a_decision_consume_once(
            bound_guard,
            eval_bank,
            shards,
            contract=valid_contract,
            live_weights_digest_fn=lambda: drifted_tensors,
        )
    assert bound_guard.authorized_sealed_looks == 0


def test_v1_3_item1_pre_open_claim_identity_blocks_stale_cache_on_mutations(
    tmp_path: Path,
) -> None:
    """Astra Item 1.3: changed test, freeze, roster, or response rejects stale cache."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman = _fixture_freeze(
        tmp_path / "shared_claim_dir", eval_bank, mat_2a
    )
    weak_refs = frozenset(
        {
            "anchor:qwen25_7b_origin",
            "rega_qwen25_7b:task_arithmetic",
            "anchor:qwen3_8b_origin",
        }
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
        weak_arms=weak_refs,
    )
    contract = PreJudgeValidationContract(
        freeze_manifest=fman,
        gold_test_payload_sha256=compute_gold_test_payload_sha256(eval_bank),
        gate_id="gate_2a_decision_6",
    )
    claim_dir = tmp_path / "shared_claim_dir"
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=claim_dir)
    first = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        shards,
        contract=contract,
        live_weights_digest_fn=mat_2a,
    )
    assert first["from_idempotent_cache"] is False

    # Attack 4: Change 1 executable test (with regenerated gold + manifest + shards)
    # on a fresh guard in the SAME claim_dir -> RuntimeError (never old cache!)
    bank2 = copy.deepcopy(eval_bank)
    mbpp_row = next(r for r in bank2 if r["sub_benchmark"] == "MBPP-TestList-64")
    mbpp_row["executable_tests"][0] = "assert solve_000(1) == 999999"
    fman2 = _fixture_freeze(
        tmp_path / "second_panel", bank2, mat_2a
    )
    shards2 = build_valid_wave3_arm_shards_fixture(
        bank2,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman2,
        weak_arms=weak_refs,
    )
    guard_fresh_test = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman2, claim_dir=claim_dir
    )
    with pytest.raises(RuntimeError, match="different claim_identity_sha256"):
        evaluate_gate_2a_decision_consume_once(
            guard_fresh_test,
            bank2,
            shards2,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman2,
                gold_test_payload_sha256=compute_gold_test_payload_sha256(bank2),
                gate_id="gate_2a_decision_6",
            ),
            live_weights_digest_fn=mat_2a,
        )

    # Attack 5: Same eval_bank & manifest on fresh guard, but 1 response changed ->
    # RuntimeError (never old cache!); exact identical retry -> cached hit!
    diff_resp_shards = copy.deepcopy(shards)
    diff_resp_shards["rega_qwen25_7b:hyper_tangent_bf16"][0]["rows"][0][
        "response_text"
    ] = "Answer: wrong"
    guard_fresh_resp = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman, claim_dir=claim_dir
    )
    with pytest.raises(RuntimeError, match="different claim_identity_sha256"):
        evaluate_gate_2a_decision_consume_once(
            guard_fresh_resp,
            eval_bank,
            diff_resp_shards,
            contract=contract,
            live_weights_digest_fn=mat_2a,
        )

    guard_exact_retry = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman, claim_dir=claim_dir
    )
    exact_hit = evaluate_gate_2a_decision_consume_once(
        guard_exact_retry,
        eval_bank,
        shards,
        contract=contract,
        live_weights_digest_fn=mat_2a,
    )
    assert exact_hit["from_idempotent_cache"] is True
    assert exact_hit["receipt_sha256"] == first["receipt_sha256"]


def test_v1_3_item2_repeated_panel_row_schedule_and_provenance_attacks() -> None:
    """Astra Item 2: 63/65 split, 1024 caps, bogus repo/SHA, & boolean toggle fail."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    ok = verify_repeated_panel_cross_scale_eligibility(eval_bank)
    assert ok["cross_scale_comparison_permitted"] is False
    assert ok["structural_fixture_only"] is True
    assert ok["rows_verified"] == STAGE2_TOTAL_EVAL_ITEMS

    # 1. 63/65 LiveCodeBench / HumanEval+ split -> ValueError
    split_63_65 = copy.deepcopy(eval_bank)
    split_63_65[63]["sub_benchmark"] = "HumanEval-OfficialCheck-64"
    split_63_65[63]["benchmark_id"] = "HumanEval-OfficialCheck-64"
    split_63_65[63]["hf_dataset_id"] = "evalplus/humanevalplus"
    split_63_65[63]["pinned_revision_sha"] = "d32357cf319e50e9c8d8dab5ea876c72b0fd321b"
    with pytest.raises(ValueError, match="Repeated-panel"):
        verify_repeated_panel_cross_scale_eligibility(split_63_65)

    # 2. Replacing max_new_tokens caps with 1024 -> ValueError
    cap_1024_bank = copy.deepcopy(eval_bank)
    for row in cap_1024_bank:
        row["max_new_tokens"] = 1024
    cap_1024_meta = default_repeated_panel_source_metadata()
    for b_entry in cap_1024_meta["benchmarks"]:
        b_entry["max_new_tokens"] = 1024
    with pytest.raises(ValueError, match="cross-scale comparison forbidden"):
        verify_repeated_panel_cross_scale_eligibility(cap_1024_bank, cap_1024_meta)

    # 3. Bogus repo_id, bogus 40-char revision_sha, or 31/33 BBH subtask drift
    bogus_repo_bank = copy.deepcopy(eval_bank)
    bogus_repo_bank[0]["hf_dataset_id"] = "bogus-org/fake-lcb"
    with pytest.raises(ValueError, match="provenance drift"):
        verify_repeated_panel_cross_scale_eligibility(bogus_repo_bank)

    bogus_rev_bank = copy.deepcopy(eval_bank)
    bogus_rev_bank[0]["pinned_revision_sha"] = "f" * 40
    with pytest.raises(ValueError, match="provenance drift"):
        verify_repeated_panel_cross_scale_eligibility(bogus_rev_bank)

    bad_bbh_bank = copy.deepcopy(eval_bank)
    bad_bbh_bank[-33]["task_subset"] = "logical_deduction_three_objects"
    with pytest.raises(ValueError, match="BBH subtask breakdown breach"):
        verify_repeated_panel_cross_scale_eligibility(bad_bbh_bank)

    # 4. Toggling cross_scale_comparison_permitted = True on extended panel -> fails!
    spoof_ext = copy.deepcopy(STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC)
    spoof_ext["cross_scale_comparison_permitted"] = True
    with pytest.raises(ValueError, match="cross_scale_comparison_permitted=False"):
        verify_panel_cross_scale_eligibility(
            spoof_ext, for_cross_scale_comparison=True
        )
    with pytest.raises(ValueError, match="cross_scale_comparison_permitted=False"):
        verify_panel_cross_scale_eligibility(
            spoof_ext, for_cross_scale_comparison=False
        )


def test_v1_3_item3_production_graders_zero_shortcuts_and_nan_rejection(
    tmp_path: Path,
) -> None:
    """Astra Item 3.1: 'verified_response' & 'x,' score 0.0; non-binary fails."""
    assert not hasattr(PreJudgeValidationContract, "allow_fixture_grader")
    assert not hasattr(PreJudgeValidationContract, "coding_grader")
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman = _fixture_freeze(
        tmp_path / "public", eval_bank, mat_2a
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
    )

    # Spoofed grader_version_sha256 fails closed
    with pytest.raises(
        ValueError, match=r"grader_bundle_sha256|grader_version_sha256"
    ):
        validate_pre_judge_eval_shards(
            eval_bank,
            shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman,
                grader_version_sha256="b" * 64,
                gate_id="gate_2a_decision_6",
            ),
        )

    # Both 'verified_response' and 'x,' MUST score exact 0.0 across all 10 benchmarks!
    for attack_str in ("verified_response", "x,"):
        atk_shards = copy.deepcopy(shards)
        for arm_list in atk_shards.values():
            for sh in arm_list:
                for r in sh["rows"]:
                    r["response_text"] = attack_str
        directory = tmp_path / attack_str
        attack_freeze = _fixture_freeze(directory, eval_bank, mat_2a)
        guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(
            attack_freeze, claim_dir=directory
        )
        rep = evaluate_gate_2a_decision_consume_once(
            guard,
            eval_bank,
            atk_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman,
                gate_id="gate_2a_decision_6",
            ),
            live_weights_digest_fn=mat_2a,
        )
        arm_rec = rep["payload"]["arms"]["rega_qwen25_7b:hyper_tangent_bf16"]
        assert arm_rec["aa_mirror_composite_index"] == 0.0
        assert all(v == 0.0 for v in arm_rec["subbenchmark_scores"].values())

    # Non-binary / NaN / Inf item scores MUST raise ValueError fail-closed!
    for bad_score in (float("nan"), float("inf"), -0.1, 0.5, 0.75, 1.5, 2):
        with pytest.raises(ValueError, match=r"Binary item score|Non-binary item"):
            validate_strict_binary_item_score(bad_score, context="unit_test")


def test_v1_3_item3_equal_4_pillar_0p25_estimator_and_paired_bootstrap(
    tmp_path: Path,
) -> None:
    """Astra Item 3.2: 3/10 coding-only wins score 0.25 (NOT 0.30) + paired CI."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman = _fixture_freeze(
        tmp_path, eval_bank, mat_2a
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman,
        weak_arms=frozenset({"anchor:qwen25_7b_origin"}),
    )
    coding_benches = {
        "LiveCodeBench-PublicIO-64",
        "HumanEval-OfficialCheck-64",
        "MBPP-TestList-64",
    }
    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"
    for sh in shards[arm_ht]:
        for row in sh["rows"]:
            if row["sub_benchmark"] not in coding_benches:
                row["response_text"] = "Answer: wrong,"

    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(fman, claim_dir=tmp_path)
    rep = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        shards,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman,
            gate_id="gate_2a_decision_6",
        ),
        live_weights_digest_fn=mat_2a,
    )
    ht_rec = rep["payload"]["arms"][arm_ht]
    assert ht_rec["pillar_scores"]["coding"] == pytest.approx(1.0)
    assert ht_rec["pillar_scores"]["science_math"] == pytest.approx(0.0)
    assert ht_rec["pillar_scores"]["general_knowledge"] == pytest.approx(0.0)
    assert ht_rec["pillar_scores"]["knowledge_work_if"] == pytest.approx(0.0)
    assert ht_rec["aa_mirror_composite_index"] == pytest.approx(
        EXPECTED_CODING_ONLY_EQUAL_PILLAR_SCORE
    )
    assert ht_rec["unweighted_item_mean"] == pytest.approx(
        EXPECTED_CODING_ONLY_UNWEIGHTED_ITEM_MEAN
    )
    assert len(ht_rec["paired_item_scores"]) == STAGE2_TOTAL_EVAL_ITEMS
    delta_vs_orig = ht_rec["paired_deltas_vs_references"]["anchor:qwen25_7b_origin"]
    assert delta_vs_orig["composite_delta_point"] == pytest.approx(
        EXPECTED_CODING_ONLY_EQUAL_PILLAR_SCORE
    )
    assert delta_vs_orig["composite_delta_95ci"] == pytest.approx([0.25, 0.25])

    direct = compute_aa_mirror_equal_pillar_composite(
        {
            "ARC-Challenge": 0.0,
            "BBH": 0.0,
            "GPQA-Diamond": 0.0,
            "GSM8K": 0.0,
            "HumanEval+": 1.0,
            "IFEval": 0.0,
            "LiveCodeBench": 1.0,
            "MATH-500": 0.0,
            "MBPP+": 1.0,
            "MMLU-Pro": 0.0,
        }
    )
    assert direct["aa_mirror_composite_index"] == pytest.approx(
        EXPECTED_CODING_ONLY_EQUAL_PILLAR_SCORE
    )
    mixed_scores = {
        b.benchmark_id: [float(i % 2) for i in range(64)]
        for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    }
    ref_scores = {
        b.benchmark_id: [float((i % 4) == 0) for i in range(64)]
        for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    }
    boot = compute_hierarchical_aa_mirror_bootstrap(
        mixed_scores,
        config=HierarchicalBootstrapConfig(
            reference_scores_by_subbenchmark=ref_scores
        ),
    )
    assert boot["paired_delta_vs_reference"]["composite_delta_95ci"][0] > 0.0


def test_v1_3_item4_unified_20_arm_roster_and_two_gate_stop_trajectory(
    tmp_path: Path,
) -> None:
    """Astra Item 4: 15+5=20 roster, 6+14 disjoint gates, & STOP blocks Gate 2B."""
    assert len(STAGE2_REGIME_A_QWEN25_7B_ARMS) == EXPECTED_15_REGIME_A_ARMS
    assert len(STAGE2_REGIME_B_UNSEEN_8B_ARMS) == EXPECTED_5_REGIME_B_ARMS
    assert len(STAGE2_WAVE3_NAMED_ARM_ROSTER) == EXPECTED_20_WAVE3_ARMS
    assert len(STAGE2_GATE_2A_DECISION_ARMS) == EXPECTED_6_GATE_2A_ARMS
    assert "rega_qwen25_7b:task_arithmetic" in STAGE2_GATE_2A_DECISION_ARMS
    assert len(STAGE2_GATE_2B_REMAINING_ARMS) == EXPECTED_14_GATE_2B_ARMS
    assert not (set(STAGE2_GATE_2A_DECISION_ARMS) & set(STAGE2_GATE_2B_REMAINING_ARMS))

    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    mat_2b = _make_tensor_materializer(
        STAGE2_GATE_2B_REMAINING_ARMS, seed_base=7200
    )
    fman_2a = _fixture_freeze(
        tmp_path / "two_gate_stop", eval_bank, mat_2a
    )
    stop_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_WAVE3_NAMED_ARM_ROSTER,
        freeze_manifest=fman_2a,
        weak_arms=frozenset({"rega_qwen25_7b:hyper_tangent_bf16"}),
    )
    g2a_shards = {k: stop_shards[k] for k in STAGE2_GATE_2A_DECISION_ARMS}
    g2b_shards = {k: stop_shards[k] for k in STAGE2_GATE_2B_REMAINING_ARMS}
    contract = PreJudgeValidationContract(
        freeze_manifest=fman_2a,
        gate_id="gate_2a_decision_6",
    )
    stop_dir = tmp_path / "two_gate_stop"
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=stop_dir
    )
    g2a_rep = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        g2a_shards,
        contract=contract,
        live_weights_digest_fn=mat_2a,
    )
    assert g2a_rep["payload"]["gate_decision"] == "STOP"
    assert guard.authorized_sealed_looks == 1

    with pytest.raises(
        RuntimeError, match="Gate 2B blocked: Gate 2A decision was STOP"
    ):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            guard,
            eval_bank,
            g2b_shards,
            gate2b_config=Gate2BConditionalConfig(
                gate2a_receipt=g2a_rep,
                contract=contract,
                live_weights_digest_fn=mat_2b,
            ),
        )
    assert guard.authorized_sealed_looks == 1


def test_v1_3_item4_two_gate_proceed_6_plus_14_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    """Astra Item 4: PROCEED grades 6 + 14 -> 20 arms (<=1 look/arm) & blocks drift."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    mat_2b = _make_tensor_materializer(
        STAGE2_GATE_2B_REMAINING_ARMS, seed_base=7200
    )
    for row in eval_bank:
        del row["benchmark_id"]
    public, header = harness_mod.custodian_commit_panel(eval_bank)
    counter: dict[str, int] = {}
    watched = [CountingRowDict(r, counter) for r in eval_bank]
    fman_2a = build_freeze_2a_manifest(
        watched, claim_dir=tmp_path / "two_gate_proceed",
        committed_sealed_digest_header=header, gate2a_weight_materializer_fn=mat_2a,
    )
    assert not counter
    weak_refs = frozenset(
        {
            "anchor:qwen25_7b_origin",
            "rega_qwen25_7b:task_arithmetic",
            "anchor:qwen3_8b_origin",
        }
    )
    g2a_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman_2a,
        weak_arms=weak_refs,
    )
    contract_2a = PreJudgeValidationContract(
        freeze_manifest=fman_2a,
        gate_id="gate_2a_decision_6",
    )
    validate_pre_judge_eval_shards(watched, g2a_shards, contract=contract_2a)
    validate_pre_judge_eval_shards(public, g2a_shards, contract=contract_2a)
    assert not counter
    claim_dir = tmp_path / "two_gate_proceed"
    guard = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=claim_dir, claim_slot="gate2a_claim"
    )
    g2a_rep = evaluate_gate_2a_decision_consume_once(
        guard,
        eval_bank,
        g2a_shards,
        contract=contract_2a,
        live_weights_digest_fn=mat_2a,
    )
    assert g2a_rep["payload"]["gate_decision"] == "PROCEED_TO_GATE_2B"
    assert len(g2a_rep["payload"]["arms"]) == EXPECTED_6_GATE_2A_ARMS

    _assert_no_flat_bypass(guard, eval_bank, fman_2a, mat_2a)
    _reject_untrusted_builder_inputs(claim_dir, fman_2a, g2a_rep)
    assert not g2a_rep["payload"]["cross_scale_comparison_permitted"]

    def materialize(recipes: Any) -> Any:
        assert set(recipes) == set(STAGE2_GATE_2B_REMAINING_ARMS)
        arm = STAGE2_GATE_2B_REMAINING_ARMS[0]
        assert recipes[arm].to_canonical_dict() == fman_2a["all_20_arm_recipes"][arm]
        with pytest.raises(TypeError):
            recipes[arm].hyperparameters["rank"] = 64
        return mat_2b()

    fman_2b = build_freeze_2b_manifest(
        fman_2a,
        gate2a_receipt=g2a_rep,
        gate2b_weight_materializer_fn=materialize,
        claim_dir=claim_dir,
    )
    g2b_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=fman_2b,
        weak_arms=weak_refs,
    )
    contract_2b = PreJudgeValidationContract(
        freeze_manifest=fman_2b,
        gate_id="gate_2b_remaining_14",
    )

    validate_pre_judge_eval_shards(watched, g2b_shards, contract=contract_2b)
    assert not counter
    forged = _swapped_inherited_weights(fman_2b)
    with pytest.raises(SealedEvalAccessViolationError, match="Inherited Gate-2A"):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            guard, watched, g2b_shards,
            gate2b_config=Gate2BConditionalConfig(
                gate2a_receipt=g2a_rep,
                contract=PreJudgeValidationContract(
                    freeze_manifest=forged, gate_id="gate_2b_remaining_14"
                ),
                live_weights_digest_fn=lambda: pytest.fail("child should fail first"),
                freeze_2a_manifest=fman_2a,
            ),
        )
    assert not counter

    # Post-Freeze-2B weight drift before Gate 2B MUST fail closed!
    tampered_2b = _make_synthetic_arm_tensors_map(
        STAGE2_GATE_2B_REMAINING_ARMS, seed_base=7200
    )
    tampered_2b["rega_qwen25_7b:ties_merging"][
        "model.layers.0.self_attn.q_proj.weight"
    ] += 2.0
    with pytest.raises(RuntimeError, match="Live materialized weights"):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            guard,
            eval_bank,
            g2b_shards,
            gate2b_config=Gate2BConditionalConfig(
                gate2a_receipt=g2a_rep,
                contract=contract_2b,
                live_weights_digest_fn=lambda: tampered_2b,
                freeze_2a_manifest=fman_2a,
            ),
        )

    g2b_rep = evaluate_gate_2b_conditional_remaining14_consume_once(
        guard,
        eval_bank,
        g2b_shards,
        gate2b_config=Gate2BConditionalConfig(
            gate2a_receipt=g2a_rep,
            contract=contract_2b,
            live_weights_digest_fn=mat_2b,
            freeze_2a_manifest=fman_2a,
        ),
    )
    _assert_combined_scores(g2b_rep, g2a_rep)


def test_v1_3_item5_chunked_reload_under_64mib_live_resident_peak(
    tmp_path: Path,
) -> None:
    """Astra Item 5: multi-chunk 8.39M-elem reload stays <= 64 MiB extra live bytes."""
    assert UNCHUNKED_3X_FP32_8M_ELEMS_BYTES > MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL
    big_vocab_cfg = SyntheticCausalLMConfig(
        num_hidden_layers=1,
        hidden_size=2048,
        intermediate_size=1024,
        num_attention_heads=16,
        num_key_value_heads=4,
        vocab_size=4096,
        seed=515,
    )
    mdl = build_compact_synthetic_causal_lm("qwen2", big_vocab_cfg).eval()
    assert int(mdl.lm_head.weight.numel()) > RELOAD_STREAM_CHUNK_ELEMS
    for p in mdl.parameters():
        p.data = p.data.to(torch.bfloat16)

    probe_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    res = export_and_verify_standalone_sharded_bf16_checkpoint(
        mdl,
        tmp_path / "chunked_64mib_export",
        test_input_ids=probe_ids,
        config=ShardedExportConfig(
            max_shard_size="20MB",
            require_multi_shard=True,
        ),
    )
    assert (
        res["peak_reload_extra_bytes_above_bf16_model"]
        <= MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL
    )
    assert res["max_weight_abs_diff"] == 0.0

    plan = compute_stage2_8b_vram_and_throughput_plan()
    q3_plan = next(
        p for p in plan["per_model_plans"] if p["repo_id"] == "Qwen/Qwen3-8B"
    )
    assert q3_plan["reload_only_verification_ram_gib"] < QWEN3_8B_PHASE3_CEILING_GIB
    assert (
        q3_plan["peak_streamed_host_ram_gib"]
        < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
    )


def test_v1_3_item6_programmatic_published_modal_pricing_worker_specs() -> None:
    """Astra Item 6: published Modal rates derive $14.4836 + $13.0008 = $27.4844."""
    assert A100_80GB_PUBLISHED_USD_PER_SEC == EXPECTED_PUBLISHED_A100_PER_SEC
    assert L40S_48GB_PUBLISHED_USD_PER_SEC == EXPECTED_PUBLISHED_L40S_PER_SEC
    assert len(STAGE2_FROZEN_WORKER_DECORATOR_SPECS) == EXPECTED_7_WAVES

    g2a_specs = [
        s
        for s in STAGE2_FROZEN_WORKER_DECORATOR_SPECS
        if s.gate_id == "gate_2a_core_atlas_and_repeated_panel"
    ]
    g2b_specs = [
        s
        for s in STAGE2_FROZEN_WORKER_DECORATOR_SPECS
        if s.gate_id == "gate_2b_conditional_remaining14_and_extended_suite"
    ]
    g2a_sum = sum(s.upper_bound_usd for s in g2a_specs)
    g2b_sum = sum(s.upper_bound_usd for s in g2b_specs)
    total_sum = sum(s.upper_bound_usd for s in STAGE2_FROZEN_WORKER_DECORATOR_SPECS)

    plan = compute_stage2_8b_vram_and_throughput_plan()
    budget = plan["budget_proposal_for_max_gate"]
    assert budget["programmatically_derived_from_worker_specs"] is True
    assert budget["current_stage2_gpu_authority_usd"] == 0.0
    g2a_reported = budget["gates"]["gate_2a"]["hard_decorator_reservation_bound_usd"]
    g2b_reported = budget["gates"]["gate_2b"]["hard_decorator_reservation_bound_usd"]
    assert abs(g2a_sum - g2a_reported) <= BUDGET_SUM_ABS_TOL
    assert abs(g2b_sum - g2b_reported) <= BUDGET_SUM_ABS_TOL
    assert (
        abs(
            total_sum
            - budget["combined_gate_2a_plus_2b_hard_reservation_ceiling_usd"]
        )
        <= BUDGET_SUM_ABS_TOL
    )
    assert abs(g2a_sum - GATE_2A_HARD_RESERVATION_CEILING_USD) <= BUDGET_SUM_ABS_TOL
    assert abs(g2b_sum - GATE_2B_HARD_RESERVATION_CEILING_USD) <= BUDGET_SUM_ABS_TOL
    assert (
        abs(total_sum - STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD)
        <= BUDGET_SUM_ABS_TOL
    )
    assert len(STAGE2_GRADER_VERSION_SHA256) == EXPECTED_64_HEX_LEN


MMLU_PRO_FIRST_INDEX = 384
EXPECTED_24GIB_EXPORT_WORKER_MIB = 24576
EXPECTED_EXPORT_LIVE_RATE_USD_PER_HR = 0.380448
EXPECTED_REFRESHED_LEDGER_OBLIGATIONS_USD = 49.249281
EXPECTED_QWEN25_7B_PHASE3_RAM_GIB = 14.7737
EXPECTED_FALCON3_7B_PHASE3_RAM_GIB = 14.4720
EXPECTED_FALCON3_7B_PEAK_RAM_GIB = 15.0189


def _build_mmlu_4choice_panel_and_j_shards(
    base_10_bank: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build valid 4-choice MMLU-Pro-64 synthetic variant of `base_10_bank`."""
    bank_4 = copy.deepcopy(base_10_bank)
    for row in bank_4:
        if row["sub_benchmark"] == "MMLU-Pro-64":
            iid = row["item_id"]
            opts_4 = [f"Option {ch}" for ch in ("A", "B", "C", "D")]
            ch_txt = "\n".join(
                f"({chr(ord('A') + i)}) {t}" for i, t in enumerate(opts_4)
            )
            p_txt = (
                f"Question [MMLU-Pro-64 {iid}]: Select the best option.\n"
                f"{ch_txt}\nAnswer:"
            )
            row["prompt"] = p_txt
            row["prompt_sha256"] = compute_prompt_sha256(p_txt)
            row["rendered_prompt"] = p_txt
            row["rendered_prompt_sha256"] = compute_prompt_sha256(p_txt)
            row["num_choices"] = 4
            row["option_domain"] = ["A", "B", "C", "D"]
            row["options"] = opts_4
            row["gold_target"] = "A"
    return bank_4


def _inject_j_response_on_arms(
    shards_map: dict[str, list[dict[str, Any]]],
    target_arms: Sequence[str],
    target_item_id: str,
    response_text: str,
) -> None:
    """Overwrite `response_text` on `target_item_id` for `target_arms`."""
    for arm_id in target_arms:
        for shard in shards_map[arm_id]:
            for row in shard["rows"]:
                if row["item_id"] == target_item_id:
                    row["response_text"] = response_text


def test_v1_4_witness1_option_layout_mismatches_fail_closed() -> None:
    """Astra Witness 1a: any option/choice/num_choices/domain/gold mismatch fails."""
    bank_10 = build_stage2_aa_mirror_eval_bank_skeleton()
    assert bank_10[MMLU_PRO_FIRST_INDEX]["item_id"] == "MMLU-Pro-64::000"
    assert bank_10[MMLU_PRO_FIRST_INDEX]["gold_target"] == "A"

    bad_nc = copy.deepcopy(bank_10[MMLU_PRO_FIRST_INDEX])
    bad_nc["num_choices"] = 4
    with pytest.raises(Stage2ContractViolationError, match="num_choices"):
        canonicalize_stage2_eval_row(bad_nc, canonical_index=MMLU_PRO_FIRST_INDEX)

    bad_opts = copy.deepcopy(bank_10[MMLU_PRO_FIRST_INDEX])
    bad_opts["options"] = ["o1", "o2", "o3", "o4"]
    with pytest.raises(Stage2ContractViolationError, match=r"len\(options\)"):
        canonicalize_stage2_eval_row(bad_opts, canonical_index=MMLU_PRO_FIRST_INDEX)

    bad_dom = copy.deepcopy(bank_10[MMLU_PRO_FIRST_INDEX])
    bad_dom["option_domain"] = ["A", "B", "C", "D"]
    with pytest.raises(Stage2ContractViolationError, match="option_domain"):
        canonicalize_stage2_eval_row(bad_dom, canonical_index=MMLU_PRO_FIRST_INDEX)

    bank_4 = _build_mmlu_4choice_panel_and_j_shards(bank_10)
    bad_gold = copy.deepcopy(bank_4[MMLU_PRO_FIRST_INDEX])
    bad_gold["gold_target"] = "J"
    with pytest.raises(Stage2ContractViolationError, match="not in option_domain"):
        canonicalize_stage2_eval_row(
            bad_gold,
            canonical_index=MMLU_PRO_FIRST_INDEX,
            include_sealed_grading_fields=True,
        )

    bad_gpqa = copy.deepcopy(bank_4[MMLU_PRO_FIRST_INDEX])
    bad_gpqa["sub_benchmark"] = "GPQA-Diamond-64"
    bad_gpqa["benchmark_id"] = "GPQA-Diamond-64"
    p5 = "Question: pick.\n(A) 1\n(B) 2\n(C) 3\n(D) 4\n(E) 5\nAnswer:"
    bad_gpqa["prompt"] = p5
    bad_gpqa["prompt_sha256"] = compute_prompt_sha256(p5)
    bad_gpqa["num_choices"] = 5
    bad_gpqa["option_domain"] = ["A", "B", "C", "D", "E"]
    bad_gpqa["options"] = ["1", "2", "3", "4", "5"]
    with pytest.raises(Stage2ContractViolationError, match="GPQA"):
        canonicalize_stage2_eval_row(bad_gpqa, canonical_index=MMLU_PRO_FIRST_INDEX)


def test_v1_4_witness1_mmlu_10_vs_4_choice_distinct_digests_and_cache(
    tmp_path: Path,
) -> None:
    """Astra Witness 1b: MMLU-Pro-64::000 'Final answer: J' 10 vs 4 choices isolated."""
    bank_10 = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_4 = _build_mmlu_4choice_panel_and_j_shards(bank_10)
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman_10 = _fixture_freeze(
        tmp_path / "witness1_shared_dir", bank_10, mat_2a
    )
    fman_4 = _fixture_freeze(
        tmp_path / "witness1_dir_4", bank_4, mat_2a
    )

    assert compute_sealed_panel_public_sha256(bank_10) != (
        compute_sealed_panel_public_sha256(bank_4)
    )
    assert compute_sealed_panel_sha256(bank_10) != compute_sealed_panel_sha256(bank_4)
    assert fman_10["freeze_2a_sha256"] != fman_4["freeze_2a_sha256"]

    arms_013 = [STAGE2_GATE_2A_DECISION_ARMS[i] for i in (0, 1, 3)]
    j_resp = "I considered (A). Final answer: J"
    shards_10 = build_valid_wave3_arm_shards_fixture(
        bank_10, arm_names=STAGE2_GATE_2A_DECISION_ARMS, freeze_manifest=fman_10
    )
    _inject_j_response_on_arms(shards_10, arms_013, "MMLU-Pro-64::000", j_resp)

    shards_4 = build_valid_wave3_arm_shards_fixture(
        bank_4, arm_names=STAGE2_GATE_2A_DECISION_ARMS, freeze_manifest=fman_4
    )
    _inject_j_response_on_arms(shards_4, arms_013, "MMLU-Pro-64::000", j_resp)

    shared_dir = tmp_path / "witness1_shared_dir"
    g10 = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_10, claim_dir=shared_dir
    )
    rep_10 = evaluate_gate_2a_decision_consume_once(
        g10,
        bank_10,
        shards_10,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman_10, gate_id="gate_2a_decision_6"
        ),
        live_weights_digest_fn=mat_2a,
    )
    assert rep_10["payload"]["gate_decision"] == "PROCEED_TO_GATE_2B"

    # Retrying 4-choice panel on the SAME directory MUST fail closed (0 stale cache!)
    g4_same = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_4, claim_dir=shared_dir
    )
    with pytest.raises(
        SealedEvalAccessViolationError, match="State directory already locked"
    ):
        evaluate_gate_2a_decision_consume_once(
            g4_same,
            bank_4,
            shards_4,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_4, gate_id="gate_2a_decision_6"
            ),
            live_weights_digest_fn=mat_2a,
        )

    # Fresh directory for 4-choice panel produces STOP with distinct claim digest!
    g4_fresh = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_4, claim_dir=tmp_path / "witness1_dir_4"
    )
    rep_4 = evaluate_gate_2a_decision_consume_once(
        g4_fresh,
        bank_4,
        shards_4,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman_4, gate_id="gate_2a_decision_6"
        ),
        live_weights_digest_fn=mat_2a,
    )
    assert rep_4["payload"]["gate_decision"] == "STOP"
    assert rep_10["claim_identity_sha256"] != rep_4["claim_identity_sha256"]


class CountingRowDict(dict[str, Any]):
    """Astra spy dict counting `__getitem__` and `.get` reads on sealed gold keys."""

    SEALED_SPY_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "coding_harness",
            "correct_letter",
            "executable_tests",
            "gold_target",
            "ground_truth",
            "ifeval_instruction_ids",
            "ifeval_kwargs",
            "target",
            "test_code",
        }
    )

    def __init__(
        self,
        data: dict[str, Any],
        counter: dict[str, int],
    ) -> None:
        super().__init__(data)
        self._counter = counter

    def __getitem__(self, key: str) -> Any:
        if key in self.SEALED_SPY_KEYS:
            self._counter[key] = self._counter.get(key, 0) + 1
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self.SEALED_SPY_KEYS:
            self._counter[key] = self._counter.get(key, 0) + 1
        return super().get(key, default)


def test_v1_4_witness2_spy_dict_zero_gold_reads_before_validation(
    tmp_path: Path,
) -> None:
    """Astra Witness 2c: pre-scoring validation rejections perform 0 gold reads!"""
    assert not hasattr(harness_mod, "build_live_arm_weights_map")
    raw_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    mat_2a = _make_tensor_materializer(STAGE2_GATE_2A_DECISION_ARMS)
    fman_2a = _fixture_freeze(
        tmp_path / "spy_empty_weights", raw_bank, mat_2a
    )
    g2a_shards = build_valid_wave3_arm_shards_fixture(
        raw_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman_2a,
    )
    assert set(compute_and_verify_four_role_module_sha256s().keys()) == set(
        STAGE2_REQUIRED_ROLE_MODULE_KEYS
    )
    public_view, _ = split_eval_panel_public_and_sealed_views(raw_bank)
    assert all(
        "gold_target" not in r and "executable_tests" not in r for r in public_view
    )

    read_counts: dict[str, int] = {}
    spy_bank = [CountingRowDict(dict(r), read_counts) for r in raw_bank]

    # 1. Empty live weight map -> fails closed with 0 gold_target reads & 0 looks!
    g_empty = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=tmp_path / "spy_empty_weights"
    )
    with pytest.raises(SealedEvalAccessViolationError, match="empty"):
        evaluate_gate_2a_decision_consume_once(
            g_empty,
            spy_bank,
            g2a_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
            ),
            live_weights_digest_fn=dict,
        )
    assert sum(read_counts.values()) == 0
    assert g_empty.authorized_sealed_looks == 0

    # 2. Metadata hex-string callback (instead of real tensors) -> 0 gold reads!
    with pytest.raises(SealedEvalAccessViolationError, match="hex/metadata shortcuts"):
        evaluate_gate_2a_decision_consume_once(
            g_empty,
            spy_bank,
            g2a_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
            ),
            live_weights_digest_fn=lambda: dict.fromkeys(
                STAGE2_GATE_2A_DECISION_ARMS, "a" * 64
            ),
        )
    assert sum(read_counts.values()) == 0

    # 3. Tampered role module SHA-256 -> fails closed with 0 gold reads!
    fake_roles: dict[str, Path] = {}
    for idx, rkey in enumerate(STAGE2_REQUIRED_ROLE_MODULE_KEYS):
        rp = tmp_path / f"role_{idx}_{rkey}.py"
        rp.write_text(f"ROLE_ID = {rkey!r}\n", encoding="utf-8")
        fake_roles[rkey] = rp
    with pytest.raises(
        SealedEvalAccessViolationError, match="role module source SHA-256"
    ):
        evaluate_gate_2a_decision_consume_once(
            g_empty,
            spy_bank,
            g2a_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a,
                gate_id="gate_2a_decision_6",
                role_module_paths=fake_roles,
            ),
            live_weights_digest_fn=mat_2a,
        )
    assert sum(read_counts.values()) == 0

    # 4. Response prompt_sha256 mismatch -> fails closed with 0 gold reads!
    bad_resp_shards = copy.deepcopy(g2a_shards)
    bad_resp_shards["rega_qwen25_7b:hyper_tangent_bf16"][0]["rows"][0][
        "prompt_sha256"
    ] = "0" * 64
    with pytest.raises(Stage2ContractViolationError, match="prompt_sha256"):
        evaluate_gate_2a_decision_consume_once(
            g_empty,
            spy_bank,
            bad_resp_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
            ),
            live_weights_digest_fn=mat_2a,
        )
    assert sum(read_counts.values()) == 0
    assert g_empty.authorized_sealed_looks == 0


def test_v1_4_witness2_stop_locks_all_guards_slots_and_safetensors_materialization(
    tmp_path: Path,
) -> None:
    """Astra Witness 2a/2b: STOP permanently blocks 20-arm, 14-arm, & 6-arm retries."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    ckpt_root = tmp_path / "arm_ckpts_2a"
    for idx, arm_id in enumerate(STAGE2_GATE_2A_DECISION_ARMS):
        arm_dir = ckpt_root / arm_id.replace(":", "__")
        arm_dir.mkdir(parents=True, exist_ok=True)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(6300 + idx)
        t_dict = {
            "w": torch.randn((8, 8), generator=gen, dtype=torch.bfloat16)
        }
        save_safetensors_file(t_dict, str(arm_dir / "model.safetensors"))
        res_st = compute_real_materialized_arm_weight_sha256(arm_dir, arm_id=arm_id)
        assert len(res_st["live_weight_sha256"]) == EXPECTED_64_HEX_LEN

    def _mat_2a_paths() -> dict[str, Path]:
        return {
            arm_id: ckpt_root / arm_id.replace(":", "__")
            for arm_id in STAGE2_GATE_2A_DECISION_ARMS
        }

    mat_2b = _make_tensor_materializer(STAGE2_GATE_2B_REMAINING_ARMS, seed_base=6400)
    fman_2a = _fixture_freeze(
        tmp_path / "stop_locked_study_dir", eval_bank, _mat_2a_paths
    )
    all_stop_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_WAVE3_NAMED_ARM_ROSTER,
        freeze_manifest=fman_2a,
        weak_arms=frozenset({"rega_qwen25_7b:hyper_tangent_bf16"}),
    )
    g2a_shards = {k: all_stop_shards[k] for k in STAGE2_GATE_2A_DECISION_ARMS}
    g2b_shards = {k: all_stop_shards[k] for k in STAGE2_GATE_2B_REMAINING_ARMS}

    stop_dir = tmp_path / "stop_locked_study_dir"
    g1 = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=stop_dir, claim_slot="gate2a_claim"
    )
    stop_rep = evaluate_gate_2a_decision_consume_once(
        g1,
        eval_bank,
        g2a_shards,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
        ),
        live_weights_digest_fn=_mat_2a_paths,
    )
    assert stop_rep["payload"]["gate_decision"] == "STOP"

    # Spy on post-STOP attempts: 0 gold_target reads across EVERY entrypoint/guard!
    post_stop_reads: dict[str, int] = {}
    spy_bank = [CountingRowDict(dict(r), post_stop_reads) for r in eval_bank]

    # (a) Flat 20-arm evaluate_sealed_wave3_arms_consume_once on same guard -> refused!
    with pytest.raises(SealedEvalAccessViolationError):
        evaluate_sealed_wave3_arms_consume_once(
            g1,
            spy_bank,
            all_stop_shards,
            contract=PreJudgeValidationContract(freeze_manifest=fman_2a),
            live_weights_digest_fn=_mat_2a_paths,
        )

    # (b) Fresh guard on SAME directory with different claim_slot & gate_2b -> refused!
    g_fresh = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=stop_dir, claim_slot="different_slot_bypass"
    )
    with pytest.raises(
        SealedEvalAccessViolationError, match=r"Gate 2B blocked|Direct Gate-2B"
    ):
        evaluate_sealed_wave3_arms_consume_once(
            g_fresh,
            spy_bank,
            g2b_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a, gate_id="gate_2b_remaining_14"
            ),
            live_weights_digest_fn=mat_2b,
        )
    with pytest.raises(
        SealedEvalAccessViolationError,
        match="Gate 2B blocked: Gate 2A decision was STOP",
    ):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            g_fresh,
            spy_bank,
            g2b_shards,
            gate2b_config=Gate2BConditionalConfig(
                gate2a_receipt=stop_rep,
                contract=PreJudgeValidationContract(
                    freeze_manifest=fman_2a, gate_id="gate_2b_remaining_14"
                ),
                live_weights_digest_fn=mat_2b,
            ),
        )
    with pytest.raises(
        SealedEvalAccessViolationError, match="Gate 2A re-grading refused"
    ):
        evaluate_gate_2a_decision_consume_once(
            g_fresh,
            spy_bank,
            g2a_shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
            ),
            live_weights_digest_fn=_mat_2a_paths,
        )
    assert sum(post_stop_reads.values()) == 0

    # Also verify post-PROCEED Gate-2B recipe tamper is rejected fail-closed!
    proc_dir = tmp_path / "proceed_recipe_check"
    fman_2a = _fixture_freeze(proc_dir, eval_bank, _mat_2a_paths, study="normal")
    g_proc = Stage2EvalSplitAccessGuard.from_freeze_manifest(
        fman_2a, claim_dir=proc_dir
    )
    proc_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman_2a,
        weak_arms=frozenset(
            {
                "anchor:qwen25_7b_origin",
                "rega_qwen25_7b:task_arithmetic",
                "anchor:qwen3_8b_origin",
            }
        ),
    )
    proc_rep = evaluate_gate_2a_decision_consume_once(
        g_proc,
        eval_bank,
        proc_shards,
        contract=PreJudgeValidationContract(
            freeze_manifest=fman_2a, gate_id="gate_2a_decision_6"
        ),
        live_weights_digest_fn=_mat_2a_paths,
    )
    _assert_stop_from_fresh_process(stop_dir, proc_rep)
    tampered_recipes = copy.deepcopy(STAGE2_CANONICAL_20_ARM_RECIPES)
    tampered_recipes["rega_qwen25_7b:ties_merging"]["recipe_sha256"] = "9" * 64
    with pytest.raises(SealedEvalAccessViolationError, match="recipe/hyperparameter"):
        build_freeze_2b_manifest(
            fman_2a,
            gate2a_receipt=proc_rep,
            gate2b_weight_materializer_fn=lambda _recipes: mat_2b(),
            claim_dir=proc_dir,
            config=Freeze2BBuildConfig(gate2b_arm_recipes=tampered_recipes),
        )


BBH_HALF_SPLIT = 32
MMLU_DEFAULT_10_CHOICES = 10
ARC_DEFAULT_4_CHOICES = 4


def _build_synthetic_stage1_640_bundle() -> list[dict[str, Any]]:
    """Construct a full 640-row synthetic Stage-1 (`2d420a4`) `eval_items_640` list."""
    rows: list[dict[str, Any]] = []
    for bench in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS:
        bid = bench.benchmark_id
        for idx in range(64):
            if bid == "LiveCodeBench-PublicIO-64":
                rows.append(
                    {
                        "coding_harness": {
                            "io_cases": [{"input": "3\n", "output": "7\n"}],
                            "sub_benchmark": bid,
                        },
                        "item_id": f"{bid}:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "prompt": f"Read int x and print 2*x+1 (LCB {idx}).",
                        "sub_benchmark": bid,
                    }
                )
            elif bid == "HumanEval-OfficialCheck-64":
                prefix = "def solve(x: int) -> int:\n"
                rows.append(
                    {
                        "coding_harness": {
                            "sub_benchmark": bid,
                            "test_code": (
                                "def check(candidate):\n"
                                "    assert candidate(3) == 7\n"
                                "check(solve)\n"
                            ),
                        },
                        "item_id": f"{bid}:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "prefix_code": prefix,
                        "prompt": (
                            f"Complete the following Python function #{idx}:\n\n"
                            f"{prefix}    \"\"\"Return 2*x + 1.\"\"\"\n"
                        ),
                        "sub_benchmark": bid,
                    }
                )
            elif bid == "MBPP-TestList-64":
                rows.append(
                    {
                        "coding_harness": {
                            "sub_benchmark": bid,
                            "test_code": "assert solve(3) == 7",
                        },
                        "item_id": f"{bid}:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "prompt": f"Write `def solve(x):` returning 2*x+1 (#{idx}).",
                        "sub_benchmark": bid,
                    }
                )
            elif bid in {"TheoremQA-64", "MATH-500-64", "GSM8K-64"}:
                rows.append(
                    {
                        "ground_truth": "42",
                        "item_id": f"{bid}:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "prompt": f"Compute 6 * 7 ({bid} #{idx}). Put in \\boxed{{}}.",
                        "sub_benchmark": bid,
                    }
                )
            elif bid in {"MMLU-Pro-64", "ARC-Challenge-64"}:
                n_ch = (
                    MMLU_DEFAULT_10_CHOICES
                    if bid == "MMLU-Pro-64"
                    else ARC_DEFAULT_4_CHOICES
                )
                ch_lines = "\n".join(
                    f"({chr(ord('A') + c)}) Choice {c}" for c in range(n_ch)
                )
                rows.append(
                    {
                        "correct_letter": "A",
                        "item_id": f"{bid}:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "num_choices": n_ch,
                        "prompt": f"Question ({bid} #{idx}):\n{ch_lines}\nAnswer:",
                        "sub_benchmark": bid,
                    }
                )
            elif bid == "IFEval-64":
                rows.append(
                    {
                        "instruction_id_list": ["punctuation:no_comma"],
                        "item_id": f"{bid}:{idx}",
                        "kwargs_list": [{}],
                        "max_new_tokens": bench.max_new_tokens,
                        "prompt": f"Reply without using any comma ({idx}).",
                        "sub_benchmark": bid,
                    }
                )
            else:
                subset = (
                    "boolean_expressions"
                    if idx < BBH_HALF_SPLIT
                    else "logical_deduction_three_objects"
                )
                rows.append(
                    {
                        "item_id": f"BBH-64:{idx}",
                        "max_new_tokens": bench.max_new_tokens,
                        "prompt": f"BBH ({subset} #{idx}): True or False?",
                        "sub_benchmark": "BBH-64",
                        "target": "True" if idx < BBH_HALF_SPLIT else "(A)",
                        "task_subset": subset,
                    }
                )
    return rows


def test_v1_4_witness3_stage1_adapter_test_code_and_per_item_subprocess_isolation() -> (
    None
):
    """Astra Witness 3: Stage-1 640 adapter, test_code/prefix, & per-item isolation."""
    s1_rows = _build_synthetic_stage1_640_bundle()
    adapted = adapt_stage1_eval_bundle_to_stage2_panel(s1_rows)
    assert len(adapted["rows"]) == STAGE2_TOTAL_EVAL_ITEMS
    assert (
        adapted["cross_scale_eligibility"]["rows_verified"] == STAGE2_TOTAL_EVAL_ITEMS
    )
    pinned_ids_sha = adapted["ordered_640_item_ids_sha256"]
    assert pinned_ids_sha == compute_ordered_640_item_ids_sha256(adapted["rows"])
    pinned_pub_sha = adapted["sealed_panel_public_sha256"]
    pinned_sealed_sha = adapted["sealed_panel_sha256"]

    # Instruct chat-template tokenizer policy check (`enable_thinking=False` fallback)
    class _InstructChatTok:
        chat_template = "{{ messages[0]['content'] }}"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            _ = (tokenize, add_generation_prompt)
            return f"<|user|>{messages[0]['content']}<|assistant|>"

    adapted_chat = adapt_stage1_eval_bundle_to_stage2_panel(
        s1_rows, tokenizer=_InstructChatTok()
    )
    assert adapted_chat["sealed_panel_public_sha256"] == pinned_pub_sha

    # 1. Swapping first two LCB rows OR substituting rehashed HumanEval prompt FAILS!
    swapped_lcb = copy.deepcopy(s1_rows)
    swapped_lcb[0], swapped_lcb[1] = swapped_lcb[1], swapped_lcb[0]
    with pytest.raises(
        Stage2ContractViolationError, match="Ordered 640-ID list digest mismatch"
    ):
        adapt_stage1_eval_bundle_to_stage2_panel(
            swapped_lcb, expected_ordered_640_ids_sha256=pinned_ids_sha
        )

    rehashed_he = copy.deepcopy(s1_rows)
    rehashed_he[64]["prompt"] = (
        "Complete REHASHED HumanEval #0:\n\ndef solve(x: int) -> int:\n    pass\n"
    )
    with pytest.raises(
        Stage2ContractViolationError,
        match="Ordered 640-row public panel digest mismatch",
    ):
        adapt_stage1_eval_bundle_to_stage2_panel(
            rehashed_he,
            expected_ordered_640_ids_sha256=pinned_ids_sha,
            expected_panel_public_sha256=pinned_pub_sha,
            expected_sealed_panel_sha256=pinned_sealed_sha,
        )

    # 2. Empty I/O cases, empty test_code, uncalled def check, or unknown schema FAILS!
    for bad_payload in (
        {"sub_benchmark": "MBPP-TestList-64", "io_cases": []},
        {"sub_benchmark": "MBPP-TestList-64", "test_code": ""},
        {"sub_benchmark": "MBPP-TestList-64", "test_code": "x = 1"},
        {
            "sub_benchmark": "HumanEval-OfficialCheck-64",
            "test_code": "def check(c):\n    assert c(3) == 7\n",
        },
        {"sub_benchmark": "MBPP-TestList-64", "unknown_field": 123},
    ):
        with pytest.raises(ValueError):
            parse_and_validate_canonical_coding_test_payload(
                bad_payload, sub_benchmark="MBPP-TestList-64", item_id="bad_0"
            )

    # 3. 'pass' & 'def solve(x): return 5' score 0.0 on BOTH test_code & assertions,
    # while valid full-def and prefix_code body completions score 1.0 on BOTH!
    he_item = adapted["rows"][64]
    mbpp_test_code_item = adapted["rows"][128]
    mbpp_assertions_item = {
        **copy.deepcopy(mbpp_test_code_item),
        "executable_tests": ["assert solve(3) == 7"],
    }
    for item_schema in (he_item, mbpp_test_code_item, mbpp_assertions_item):
        for wrong_code in ("pass", "def solve(x):\n    return 5\n"):
            assert (
                grade_coding_submission_isolated_subprocess(
                    item_schema, {"response_text": wrong_code}
                )
                == 0.0
            )
        assert (
            grade_coding_submission_isolated_subprocess(
                item_schema,
                {"response_text": "def solve(x: int) -> int:\n    return 2 * x + 1\n"},
            )
            == 1.0
        )
    assert (
        grade_coding_submission_isolated_subprocess(
            he_item, {"response_text": "    return 2 * x + 1\n"}
        )
        == 1.0
    )
    assert "return 2 * x + 1" in assemble_candidate_code_with_prefix(
        "return 2 * x + 1", prefix_code="def solve(x):\n"
    )

    # 4. Per-item subprocess isolation: noisy stdout / fake JSON / crash in item 0
    # NEVER corrupts neighboring independent correct item 1!
    noisy_item_0 = copy.deepcopy(mbpp_test_code_item)
    noisy_item_0["item_id"] = "MBPP-TestList-64:noisy_0"
    clean_item_1 = copy.deepcopy(mbpp_test_code_item)
    clean_item_1["item_id"] = "MBPP-TestList-64:clean_1"
    clean_item_1["coding_harness"] = {
        "sub_benchmark": "MBPP-TestList-64",
        "test_code": "assert solve_clean(4) == 11",
    }
    clean_item_1.pop("executable_tests", None)

    noisy_code = (
        "import sys\n"
        'print(\'{"ok": true, "results": {"corrupted": 0}}\')\n'
        "sys.stdout.write('NOISE_ON_STDOUT\\n')\n"
        "def solve(x):\n"
        "    print('inner noise')\n"
        "    raise RuntimeError('item 0 crash')\n"
    )
    clean_code = "def solve_clean(x):\n    return 2 * x + 3\n"
    assert (
        grade_coding_submission_isolated_subprocess(
            noisy_item_0, {"response_text": noisy_code}
        )
        == 0.0
    )
    assert (
        grade_coding_submission_isolated_subprocess(
            clean_item_1, {"response_text": clean_code}
        )
        == 1.0
    )


def test_v1_4_witness4_frozen_binary_grader_bundle_and_nonbinary_rejection() -> None:
    """Astra Witness 4: 0 external grader callbacks; strict binary {0, 1} scores."""
    assert STAGE2_GRADER_BUNDLE_SHA256 == STAGE2_GRADER_VERSION_SHA256
    assert len(STAGE2_GRADER_BUNDLE_SHA256) == EXPECTED_64_HEX_LEN

    for prod_target in (
        PreJudgeValidationContract,
        Gate2BConditionalConfig,
        validate_pre_judge_eval_shards,
        evaluate_sealed_wave3_arms_consume_once,
        evaluate_gate_2a_decision_consume_once,
        evaluate_gate_2b_conditional_remaining14_consume_once,
    ):
        sig_params = set(inspect.signature(prod_target).parameters.keys())
        assert "coding_grader" not in sig_params
        assert "code_grader_fn" not in sig_params
        assert "grader_fn" not in sig_params

    assert validate_strict_binary_item_score(0, context="t") == 0.0
    assert validate_strict_binary_item_score(1, context="t") == 1.0
    assert validate_strict_binary_item_score(False, context="t") == 0.0
    assert validate_strict_binary_item_score(True, context="t") == 1.0
    for non_binary in (0.5, 0.75, -1, 2, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError):
            validate_strict_binary_item_score(non_binary, context="t")

    bad_boot_scores = {
        b.benchmark_id: [0.75 for _ in range(64)]
        for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    }
    with pytest.raises(ValueError, match="Non-binary item grader score"):
        compute_hierarchical_aa_mirror_bootstrap(bad_boot_scores)


def test_v1_4_witness5_24gib_export_worker_fp32_rotary_and_ledger_numbers(
    tmp_path: Path,
) -> None:
    """Astra Witness 5: 24 GiB export worker, FP32 rotary kept, & $49.249281 ledger."""
    assert STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB == EXPECTED_24GIB_EXPORT_WORKER_MIB
    assert (
        abs(
            STAGE2_CPU_JUDGE_EXPORT_PUBLISHED_RATE_USD_PER_HR
            - EXPECTED_EXPORT_LIVE_RATE_USD_PER_HR
        )
        <= BUDGET_SUM_ABS_TOL
    )
    assert (
        STAGE2_CPU_JUDGE_EXPORT_PUBLISHED_RATE_USD_PER_HR <= CPU_JUDGE_4CPU_USD_PER_HR
    )
    assert (
        abs(
            PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD
            - EXPECTED_REFRESHED_LEDGER_OBLIGATIONS_USD
        )
        <= BUDGET_SUM_ABS_TOL
    )

    plan = compute_stage2_8b_vram_and_throughput_plan()
    wspecs = plan["worker_decorator_specs"]
    assert (
        wspecs["gate_2a_cpu_judge_export"]["memory_mib"]
        == EXPECTED_24GIB_EXPORT_WORKER_MIB
    )
    assert (
        wspecs["gate_2b_cpu_judge_export"]["memory_mib"]
        == EXPECTED_24GIB_EXPORT_WORKER_MIB
    )
    budget = plan["budget_proposal_for_max_gate"]
    assert budget["current_effective_obligations_usd"] == pytest.approx(
        EXPECTED_REFRESHED_LEDGER_OBLIGATIONS_USD
    )
    assert (
        budget["gates"]["gate_2a"]["hard_decorator_reservation_bound_usd"]
        == GATE_2A_HARD_RESERVATION_CEILING_USD
    )
    assert (
        budget["gates"]["gate_2b"]["hard_decorator_reservation_bound_usd"]
        == GATE_2B_HARD_RESERVATION_CEILING_USD
    )
    assert (
        budget["combined_gate_2a_plus_2b_hard_reservation_ceiling_usd"]
        == STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD
    )

    by_repo = {p["repo_id"]: p for p in plan["per_model_plans"]}
    assert by_repo["Qwen/Qwen2.5-7B"]["reload_only_verification_ram_gib"] == (
        EXPECTED_QWEN25_7B_PHASE3_RAM_GIB
    )
    assert by_repo["tiiuae/Falcon3-7B-Base"]["reload_only_verification_ram_gib"] == (
        EXPECTED_FALCON3_7B_PHASE3_RAM_GIB
    )
    assert by_repo["tiiuae/Falcon3-7B-Base"]["peak_streamed_host_ram_gib"] == (
        EXPECTED_FALCON3_7B_PEAK_RAM_GIB
    )

    # Verify FP32 rotary buffers preserved, and whole-model .to(bfloat16) rotary
    # downcast is caught and rejected fail-closed!
    mdl = build_compact_synthetic_causal_lm(
        "qwen3",
        SyntheticCausalLMConfig(
            num_hidden_layers=2, hidden_size=32, intermediate_size=64, seed=77
        ),
    ).eval()
    rot_ok = verify_rotary_buffers_preserved_fp32(mdl)
    assert rot_ok["fp32_rotary_buffer_count"] >= 1

    downcast_mdl = copy.deepcopy(mdl).to(dtype=torch.bfloat16)
    for bname, buf in downcast_mdl.named_buffers():
        if "inv_freq" in bname:
            buf.data = buf.data.to(dtype=torch.bfloat16)
    with pytest.raises(Stage2ContractViolationError, match="Rotary FP32 buffer"):
        verify_rotary_buffers_preserved_fp32(downcast_mdl)
    with pytest.raises(Stage2ContractViolationError, match="Rotary FP32 buffer"):
        export_and_verify_standalone_sharded_bf16_checkpoint(
            downcast_mdl,
            tmp_path / "bad_rotary_bf16",
            test_input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
            config=ShardedExportConfig(require_multi_shard=False),
        )


def test_v1_4_witness6_stage1_ifeval_parity_bn_fa_ar_and_empty_no_comma() -> None:
    """Mid-Turn Urgent Addition: 100% Stage-1 (`2d420a4`) IFEval parity (`1.0.9`)."""
    dep_fp = verify_ifeval_runtime_dependency_fingerprint()
    assert dep_fp["langdetect_runtime_version"] == "1.0.9"

    # 1. Bengali "বাংলা" -> "bn" passes (1.0), "hi" fails (0.0)
    bn_txt = "বাংলা"
    assert (
        evaluate_ifeval_constraints(
            bn_txt, ["language:response_language"], [{"language": "bn"}]
        )["prompt_level_strict_passed"]
        is True
    )
    assert (
        evaluate_ifeval_constraints(
            bn_txt, ["language:response_language"], [{"language": "hi"}]
        )["prompt_level_strict_passed"]
        is False
    )

    # 2. Persian "پ" -> "fa" passes (1.0), "ar" fails (0.0);
    # Arabic without [پچژگ] ("مرحبا") -> "ar" passes, "fa" fails!
    assert (
        evaluate_ifeval_constraints(
            "پ", ["language:response_language"], [{"language": "fa"}]
        )["prompt_level_strict_passed"]
        is True
    )
    assert (
        evaluate_ifeval_constraints(
            "پ", ["language:response_language"], [{"language": "ar"}]
        )["prompt_level_strict_passed"]
        is False
    )
    assert (
        evaluate_ifeval_constraints(
            "مرحبا", ["language:response_language"], [{"language": "ar"}]
        )["prompt_level_strict_passed"]
        is True
    )
    assert (
        evaluate_ifeval_constraints(
            "مرحبا", ["language:response_language"], [{"language": "fa"}]
        )["prompt_level_strict_passed"]
        is False
    )

    # 3. Empty response "" under punctuation:no_comma -> passes (1.0), "," -> fails!
    assert (
        evaluate_ifeval_constraints("", ["punctuation:no_comma"], [{}])[
            "prompt_level_strict_passed"
        ]
        is True
    )
    assert (
        evaluate_ifeval_constraints("a, b", ["punctuation:no_comma"], [{}])[
            "prompt_level_strict_passed"
        ]
        is False
    )

    # End-to-end binary scorer check via grade_non_coding_eval_item
    bn_row = {
        "ifeval_instruction_ids": ["language:response_language"],
        "ifeval_kwargs": [{"language": "bn"}],
        "item_id": "IFEval-64:bn",
        "max_new_tokens": 192,
        "prompt": "Answer in Bengali.",
        "sub_benchmark": "IFEval-64",
    }
    fa_row = {
        "ifeval_instruction_ids": ["language:response_language"],
        "ifeval_kwargs": [{"language": "fa"}],
        "item_id": "IFEval-64:fa",
        "max_new_tokens": 192,
        "prompt": "Answer in Persian.",
        "sub_benchmark": "IFEval-64",
    }
    nc_row = {
        "ifeval_instruction_ids": ["punctuation:no_comma"],
        "ifeval_kwargs": [{}],
        "item_id": "IFEval-64:no_comma",
        "max_new_tokens": 192,
        "prompt": "Reply with no comma.",
        "sub_benchmark": "IFEval-64",
    }
    assert grade_non_coding_eval_item(bn_row, {"response_text": bn_txt}) == 1.0
    assert grade_non_coding_eval_item(fa_row, {"response_text": "پ"}) == 1.0
    assert grade_non_coding_eval_item(nc_row, {"response_text": ""}) == 1.0
    assert grade_non_coding_eval_item(nc_row, {"response_text": "x,"}) == 0.0


def _assert_combined_scores(g2b_rep: Any, g2a_rep: Any) -> None:
    g2b_payload = g2b_rep["payload"]
    assert g2b_payload["gate_2a_receipt_sha256"] == g2a_rep["receipt_sha256"]
    assert set(g2b_payload["per_arm_render_bindings"]) == set(
        STAGE2_WAVE3_NAMED_ARM_ROSTER
    )
    for arm, original in g2a_rep["payload"]["arms"].items():
        assert g2b_payload["arms"][arm] == original
    assert g2b_payload["combined_arm_count"] == EXPECTED_20_WAVE3_ARMS
    assert (
        g2b_payload["analysis_conditioning"]
        == "conditional_two_gate_same_panel_post_gate2a_proceed"
    )
    assert g2b_payload["max_sealed_looks_per_arm"] == 1
    assert set(g2b_payload["arms"].keys()) == set(STAGE2_WAVE3_NAMED_ARM_ROSTER)


def _assert_no_flat_bypass(
    guard: Stage2EvalSplitAccessGuard, eval_bank: Any, fman_2a: Any, mat_2a: Any
) -> None:
    # Flat 20-arm bypass MUST raise SealedEvalAccessViolationError!
    all_20_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_WAVE3_NAMED_ARM_ROSTER,
        freeze_manifest=fman_2a,
    )
    with pytest.raises(
        RuntimeError, match="Flat 20-arm sealed evaluation is forbidden"
    ):
        evaluate_sealed_wave3_arms_consume_once(
            guard,
            eval_bank,
            all_20_shards,
            contract=PreJudgeValidationContract(freeze_manifest=fman_2a),
            live_weights_digest_fn=mat_2a,
        )

def _assert_stop_from_fresh_process(directory: Path, foreign: dict[str, Any]) -> None:
    program = """
import json, sys
from pathlib import Path
from model_zoo.muat_lib import flagship1_stage2_8b_harness as h

directory = Path(sys.argv[1])
parent = json.loads((directory / 'freeze_2a.json').read_text())
receipt = json.load(sys.stdin)
assert receipt['payload']['study_id'] != parent['study_id']
def forbidden(recipes):
    raise AssertionError("materializer ran after STOP")
try:
    h.build_freeze_2b_manifest(
        parent, claim_dir=directory, gate2a_receipt=receipt,
        gate2b_weight_materializer_fn=forbidden,
    )
except h.SealedEvalAccessViolationError as exc:
    assert 'STOP' in str(exc)
else:
    raise AssertionError("STOP was bypassed")
"""
    subprocess.run(
        [sys.executable, "-c", program, str(directory)],
        input=json.dumps(foreign), text=True, cwd=REPO_ROOT, check=True,
    )


def _reject_untrusted_builder_inputs(
    directory: Path, parent: dict[str, Any], receipt: dict[str, Any]
) -> None:
    def rejected(claim: Path | None, recipes: Any = None) -> None:
        with pytest.raises(SealedEvalAccessViolationError):
            build_freeze_2b_manifest(
                parent, claim_dir=claim, gate2a_receipt=receipt,
                gate2b_weight_materializer_fn=lambda _: pytest.fail("admitted builder"),
                config=Freeze2BBuildConfig(gate2b_arm_recipes=recipes),
            )

    rejected(None)
    with pytest.raises(SealedEvalAccessViolationError, match="already committed"):
        compute_freeze_2a_commitment_weights_sha256(
            lambda: pytest.fail("post-freeze builder ran"), claim_dir=directory
        )
    recipes = copy.deepcopy(parent["all_20_arm_recipes"])
    recipes[STAGE2_GATE_2B_REMAINING_ARMS[0]]["seed"] += 1
    rejected(directory, recipes)
    for name in ("freeze_2a.json", "gate_2a_decision_6.receipt.json"):
        file = directory / name
        parked = file.rename(directory / "parked")
        try:
            rejected(directory)
        finally:
            parked.rename(file)


def _swapped_inherited_weights(freeze: dict[str, Any]) -> dict[str, Any]:
    forged = json.loads(json.dumps(freeze))
    first, second = STAGE2_GATE_2A_DECISION_ARMS[:2]
    for table in ("arms", "gate_2a_materialized_arms"):
        left, right = forged[table][first], forged[table][second]
        for key in ("weights_sha256", "live_weight_sha256", "frozen_weights_sha256"):
            left[key], right[key] = right[key], left[key]
    forged["frozen_weights_sha256"] = harness_mod.compute_aggregate_arms_weights_sha256(
        forged["arms"]
    )
    digest = recompute_freeze_manifest_sha256(forged)
    forged["freeze_2b_sha256"] = forged["pre_eval_freeze_sha256"] = digest
    return forged


def test_v1_5_requires_durable_parent_and_typed_recipe(tmp_path: Path) -> None:
    public, header = harness_mod.custodian_commit_panel(
        build_stage2_aa_mirror_eval_bank_skeleton()
    )
    with pytest.raises(SealedEvalAccessViolationError, match="claim_dir"):
        Stage2EvalSplitAccessGuard(header.public_sha256)
    recipes = copy.deepcopy(STAGE2_CANONICAL_20_ARM_RECIPES)
    recipes[STAGE2_GATE_2B_REMAINING_ARMS[0]]["seed"] += 1
    with pytest.raises(SealedEvalAccessViolationError, match="recipe"):
        build_freeze_2a_manifest(
            public, committed_sealed_digest_header=header, claim_dir=tmp_path,
            gate2a_weight_materializer_fn=lambda: pytest.fail("bad recipe admitted"),
            config=harness_mod.Freeze2ABuildConfig(arm_recipes=recipes),
        )


def test_v1_5_two_shard_live_checkpoint(tmp_path: Path) -> None:
    model = build_compact_synthetic_causal_lm(
        "qwen2", SyntheticCausalLMConfig(num_hidden_layers=1)
    )
    directory = tmp_path / "export"
    result = export_and_verify_standalone_sharded_bf16_checkpoint(
        model, directory,
        tokenizer=build_offline_synthetic_fast_tokenizer(vocab_size=128),
        config=ShardedExportConfig(max_shard_size="24KB"),
    )
    assert result["shard_count"] == MIN_SHARDS_FOR_MULTI
    desc = result["indexed_checkpoint"]
    arm = STAGE2_GATE_2A_DECISION_ARMS[0]
    sources = _make_synthetic_arm_tensors_map()
    sources[arm] = desc
    frozen = _fixture_freeze(
        tmp_path / "claims", build_stage2_aa_mirror_eval_bank_skeleton(),
        lambda: sources,
    )
    live = harness_mod.IndexedCheckpointDescriptor.from_dict(
        frozen["arms"][arm]["indexed_checkpoint"]
    )
    verified = compute_real_materialized_arm_weight_sha256(live, arm_id=arm)
    assert verified["live_weight_sha256"] == frozen["arms"][arm]["weights_sha256"]
    names = ("model.safetensors.index.json", *live.expected_shard_sha256_by_filename)
    for name in names:
        path = directory / name
        original = path.read_bytes()
        drift = bytearray(original)
        if name.endswith(".json"):
            drift[drift.index(b" ")] = ord("\t")
        else:
            drift[-1] ^= 1
        path.write_bytes(drift)
        with pytest.raises(Stage2ContractViolationError, match="tamper"):
            compute_real_materialized_arm_weight_sha256(live, arm_id=arm)
        path.write_bytes(original)


def test_v1_5_external_pins_and_trailing_choices() -> None:
    rows = build_stage2_aa_mirror_eval_bank_skeleton()
    report = verify_repeated_panel_cross_scale_eligibility(rows)
    pins = {
        **default_repeated_panel_source_metadata(),
        "expected_stage1_ordered_item_ids_sha256": report[
            "ordered_640_item_ids_sha256"
        ],
        "expected_stage1_public_rows_sha256": report["sealed_panel_public_sha256"],
        "expected_stage1_token_cap_schedule_sha256": report["panel_schedule_sha256"],
    }
    pinned = verify_repeated_panel_cross_scale_eligibility(rows, pins)
    assert pinned["structural_fixture_only"]
    rows[0], rows[1] = rows[1], rows[0]
    assert not verify_repeated_panel_cross_scale_eligibility(rows)[
        "cross_scale_comparison_permitted"
    ]
    with pytest.raises(Stage2ContractViolationError, match="pin mismatch"):
        verify_repeated_panel_cross_scale_eligibility(rows, pins)
    arc = next(row for row in rows if row["sub_benchmark"] == "ARC-Challenge-64")
    arc["prompt"] = (
        "(A) means area.\nQuestion...\n(A) opt1\n(B) opt2\n(C) opt3\n(D) opt4"
    )
    arc["prompt_sha256"] = compute_prompt_sha256(arc["prompt"])
    assert canonicalize_stage2_eval_row(arc)["option_domain"] == list("ABCD")


def test_v1_5_rendered_inputs_and_prompt_accounting() -> None:
    class ChatTokenizer:
        chat_template = "fixture"

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            assert kwargs["enable_thinking"] is False
            return "chat: " + messages[0]["content"]

        def encode(self, value: str) -> list[int]:
            return list(value.encode())

    row = build_stage2_aa_mirror_eval_bank_skeleton()[0]
    row["prompt"] = "x" * 1020
    row["prompt_sha256"] = compute_prompt_sha256(row["prompt"])
    rendered = ("chat: " + row["prompt"]).encode()
    expected = tuple(rendered[:STAGE2_EVAL_PROMPT_TOKEN_BUDGET])

    def generate(batch: list[PromptOnlyEvalRequest], cap: int) -> list[dict[str, Any]]:
        assert batch[0].input_ids == expected
        return _spy_prompt_only_batch_cb(batch, cap)

    result = run_exact_cap_bucketed_generation(
        [row], generate, tokenizer=ChatTokenizer()
    )
    assert result["max_observed_prompt_tokens"] == STAGE2_EVAL_PROMPT_TOKEN_BUDGET
    assert result["outputs"][0]["rendered_input_ids_sha256"] == hashlib.sha256(
        json.dumps(expected, separators=(",", ":")).encode()
    ).hexdigest()


def test_v1_5_stage1_coding_parity() -> None:
    bundle = _build_synthetic_stage1_640_bundle()
    rows = adapt_stage1_eval_bundle_to_stage2_panel(bundle)["rows"]
    for idx, response, expected in (
        (64, "return 2*x+1", 0.0),
        (128, "```python\ndef solve(x): return 2*x+1\n```\n```python\npass\n```", 1.0),
        (0, "import sys\nprint(2*int(sys.stdin.buffer.readline())+1)", 1.0),
    ):
        assert grade_coding_submission_isolated_subprocess(
            rows[idx], {"response_text": response}
        ) == expected


@pytest.mark.parametrize("value", ["1e500", "9" * 600, "nan", "inf", "-inf", ""])
def test_v1_5_math_rejects_invalid_literals(value: str) -> None:
    assert not harness_mod.grade_science_math_response(value, value)
    assert not harness_mod.grade_science_math_response(value, "42")
    assert not harness_mod.grade_science_math_response("####\n42", "42")


def test_v1_5_output_head_slab_parity_and_bound() -> None:
    rows = harness_mod.HEAD_EDIT_SLAB_ROWS
    weight = torch.randn(rows * 2 + 1, 64).bfloat16()
    left = torch.randn(len(weight), 4).bfloat16()
    right = torch.randn(4, 64).bfloat16()
    expected = weight + (left.float() @ right.float()).bfloat16()
    peak = harness_mod._edit_weight_in_slabs(weight, left, right)
    assert torch.equal(weight, expected)
    assert peak == rows * 64 * 10 + (rows + 64) * 4 * 4
    bound = rows * 4096 * 10 + (rows + 4096) * 32 * 4
    assert 15.2564 + bound / 1024**3 < STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB


def test_v1_6_h1_assertion_mode_main_block_and_devnull_input_fail() -> None:
    """H1: Stage-1 file-runner executes `__main__` blocks & uses `DEVNULL` stdin."""
    bundle = _build_synthetic_stage1_640_bundle()
    rows = adapt_stage1_eval_bundle_to_stage2_panel(bundle)["rows"]
    he_item = rows[64]
    mbpp_item = rows[128]
    main_assert_fail = (
        "def solve(x: int) -> int:\n"
        "    return 2 * x + 1\n"
        'if __name__ == "__main__":\n'
        "    assert False\n"
    )
    main_input_eof = (
        "def solve(x: int) -> int:\n"
        "    return 2 * x + 1\n"
        'if __name__ == "__main__":\n'
        "    input()\n"
    )
    for item in (he_item, mbpp_item):
        assert (
            grade_coding_submission_isolated_subprocess(
                item, {"response_text": main_assert_fail}
            )
            == 0.0
        )
        assert (
            grade_coding_submission_isolated_subprocess(
                item, {"response_text": main_input_eof}
            )
            == 0.0
        )


def test_v1_6_h1_lcb_future_annotations_asyncio_and_network_audit_block() -> None:
    """H1: `from __future__` + `asyncio` pass while outbound sockets fail closed."""
    bundle = _build_synthetic_stage1_640_bundle()
    lcb_item = adapt_stage1_eval_bundle_to_stage2_panel(bundle)["rows"][0]
    future_asyncio_code = (
        "from __future__ import annotations\n"
        "import asyncio\n"
        "import sys\n"
        "async def _compute(n: int) -> int:\n"
        "    return 2 * n + 1\n"
        "val = int(sys.stdin.readline().strip())\n"
        "print(asyncio.run(_compute(val)))\n"
    )
    assert (
        grade_coding_submission_isolated_subprocess(
            lcb_item, {"response_text": future_asyncio_code}
        )
        == 1.0
    )
    net_escape_code = (
        "import socket\n"
        "import sys\n"
        'socket.create_connection(("1.1.1.1", 80), timeout=0.2)\n'
        "print(2 * int(sys.stdin.readline().strip()) + 1)\n"
    )
    assert (
        grade_coding_submission_isolated_subprocess(
            lcb_item, {"response_text": net_escape_code}
        )
        == 0.0
    )


def test_v1_6_h1_rlimit_as_768mib_rejects_oversized_allocation() -> None:
    """H1: POSIX `RLIMIT_AS=768 MiB` rejects `900 MiB` allocation (`rc != 0`)."""
    bundle = _build_synthetic_stage1_640_bundle()
    mbpp_item = adapt_stage1_eval_bundle_to_stage2_panel(bundle)["rows"][128]
    oom_candidate = (
        "def solve(x: int) -> int:\n"
        "    _blob = bytearray(900 * 1024 * 1024)\n"
        "    return 2 * x + 1 + len(_blob) * 0\n"
    )
    res = harness_mod.execute_python_code_sandboxed(
        oom_candidate, "assert solve(3) == 7"
    )
    assert not res["passed"]
    assert res["returncode"] != 0
    assert (
        grade_coding_submission_isolated_subprocess(
            mbpp_item, {"response_text": oom_candidate}
        )
        == 0.0
    )


def test_v1_6_a3_gate_admission_verifies_rendered_input_ids_sha_and_cap(
    tmp_path: Path,
) -> None:
    """A3: Gate admission verifies optional `rendered_input_ids` SHA-256 & `<=1024`."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    tok = build_offline_synthetic_fast_tokenizer()
    freeze_2a = _fixture_freeze(
        tmp_path / "a3_claims",
        eval_bank,
        _make_synthetic_arm_tensors_map,
    )
    contract_2a = PreJudgeValidationContract(
        freeze_manifest=freeze_2a,
        gold_test_payload_sha256=freeze_2a["gold_test_payload_sha256"],
        gate_id="gate_2a_decision_6",
    )
    shards = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=freeze_2a,
        tokenizer=tok,
    )
    first_arm = STAGE2_GATE_2A_DECISION_ARMS[0]
    first_row = shards[first_arm][0]["rows"][0]
    valid_ids = harness_mod.encode_prompt_token_ids(eval_bank[0]["prompt"], tok)
    assert len(valid_ids) <= STAGE2_EVAL_PROMPT_TOKEN_BUDGET
    first_row["rendered_input_ids"] = list(valid_ids)
    first_row["rendered_input_ids_sha256"] = hashlib.sha256(
        json.dumps(valid_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    admitted = validate_pre_judge_eval_shards(
        eval_bank, shards, contract=contract_2a
    )
    assert admitted["arm_count"] == len(STAGE2_GATE_2A_DECISION_ARMS)

    bad_sha_shards = copy.deepcopy(shards)
    bad_sha_shards[first_arm][0]["rows"][0]["rendered_input_ids"] = [
        *valid_ids[:-1],
        valid_ids[-1] + 1,
    ]
    with pytest.raises(Stage2ContractViolationError, match="SHA-256 mismatch"):
        validate_pre_judge_eval_shards(
            eval_bank, bad_sha_shards, contract=contract_2a
        )

    over_cap_shards = copy.deepcopy(shards)
    oversized_ids = [1] * (STAGE2_EVAL_PROMPT_TOKEN_BUDGET + 1)
    over_cap_shards[first_arm][0]["rows"][0]["rendered_input_ids"] = oversized_ids
    over_cap_shards[first_arm][0]["rows"][0]["rendered_input_ids_sha256"] = (
        hashlib.sha256(
            json.dumps(oversized_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    with pytest.raises(Stage2ContractViolationError, match="length"):
        validate_pre_judge_eval_shards(
            eval_bank, over_cap_shards, contract=contract_2a
        )


_GSM_WITNESS = 330
_RACE_WORKERS = 3
_PROCEED_WEAK = frozenset({
    "anchor:qwen25_7b_origin",
    "rega_qwen25_7b:task_arithmetic",
    "anchor:qwen3_8b_origin",
})


class _AtomicDict:
    """Independent callers share only the linearizable Dict operations."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data: dict[str, Any] = {}

    def get(self, key: str) -> Any:
        with self.lock:
            return self.data.get(key)

    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        with self.lock:
            if key in self.data:
                return False
            self.data[key] = value
            return True


def _sha_doc(doc: Any) -> str:
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class _ProductionStudy:
    """Synthetic data, real freeze, admission, weight checks and binary graders."""

    def __init__(self, root: Path, *, distributed: bool = False) -> None:
        self.directory = root / "A"
        self.other = root / "B"
        rows = build_stage2_aa_mirror_eval_bank_skeleton()
        for row in rows:
            row["structural_fixture_only"] = False
        assert rows[_GSM_WITNESS]["sub_benchmark"] == "GSM8K-64"
        rows[_GSM_WITNESS]["gold_target"] = "42"
        self.public, self.header = harness_mod.custodian_commit_panel(rows)
        self.reads: dict[str, int] = {}
        self.rows = [CountingRowDict(row, self.reads) for row in rows]
        self.pins = {
            "expected_stage1_ordered_item_ids_sha256": (
                compute_ordered_640_item_ids_sha256(self.public)
            ),
            "expected_stage1_public_rows_sha256": self.header.public_sha256,
            "expected_stage1_token_cap_schedule_sha256": (
                harness_mod.compute_panel_schedule_sha256(self.public)
            ),
            "expected_stage1_sealed_panel_sha256": self.header.sealed_sha256,
        }
        self.fit_role_rows = {
            role: [{"item_id": role, "prompt": role}]
            for role in ("P_enc", "D_kl_train", "D_kl_val")
        }
        self.banks = {
            role: compute_role_bank_sha256(rows_r, role_name=role)
            for role, rows_r in self.fit_role_rows.items()
        }
        self.tokenizer = copy.deepcopy(build_offline_synthetic_fast_tokenizer())
        self.tokenizer.truncation_side = "left"
        self.tables = harness_mod.build_trusted_arm_render_contracts_from_public_panel(
            self.public, dict.fromkeys(STAGE2_WAVE3_NAMED_ARM_ROSTER, self.tokenizer)
        )
        self.kv = _AtomicDict()
        self.backend: Any = (
            harness_mod.NonExpiringAtomicKVCustodianBackend(self.kv)
            if distributed
            else harness_mod.SQLiteTransactionalCustodianBackend(root / "trust.db")
        )
        self.authority = self.provision(self.banks)
        self.config = harness_mod.Freeze2ABuildConfig(
            stage1_metadata={
                **default_repeated_panel_source_metadata(), **self.pins,
                "structural_fixture_only": False,
            },
            trusted_arm_render_contracts=self.tables,
        )
        self.materialize = _make_tensor_materializer()
        self.child_calls = 0

    def provision(
        self,
        banks: dict[str, str],
        *,
        fit_receipt_metadata: dict[str, str] | None = None,
    ) -> harness_mod.Stage2TrustedCustodian:
        cert = harness_mod.mint_trusted_fit_bank_firewall_certificate(
            self.fit_role_rows,
            self.public,
            sealed_header=self.header,
            stage1_pins=self.pins,
            fit_receipt_metadata=fit_receipt_metadata,
        )
        return harness_mod.Stage2TrustedCustodian(
            self.backend,
            stage1_reference_pins=self.pins,
            fit_receipt_bank_sha256s=banks,
            fit_receipt_sha256=cert.fit_receipt_sha256,
            trusted_render_contracts_sha256=_sha_doc(self.tables),
            fit_receipt_metadata=fit_receipt_metadata,
            fit_bank_firewall_certificate=cert,
        )

    def freeze(self, *, proceed: bool = False) -> None:
        self.parent = build_freeze_2a_manifest(
            self.public, claim_dir=self.directory, custodian=self.authority,
            committed_sealed_digest_header=self.header, config=self.config,
            gate2a_weight_materializer_fn=self.materialize,
        )
        assert self.parent["structural_fixture_only"] is False
        self.guard = self.new_guard()
        self.contract = harness_mod.Stage2EvaluationContract(
            freeze_manifest=self.parent, stage1_reference_pins=self.pins,
            gold_test_payload_sha256=self.header.sealed_sha256,
        )
        self.shards = build_valid_wave3_arm_shards_fixture(
            self.public, freeze_manifest=self.parent, tokenizer=self.tokenizer,
            weak_arms=_PROCEED_WEAK if proceed else frozenset(),
        )
        assert not self.reads

    def new_guard(self) -> Stage2EvalSplitAccessGuard:
        return Stage2EvalSplitAccessGuard.from_freeze_manifest(
            self.parent, claim_dir=self.directory, custodian=self.authority,
            role_bank_sha256s=self.banks,
        )

    def score(self) -> dict[str, Any]:
        return evaluate_gate_2a_decision_consume_once(
            self.guard, self.rows, self.shards, contract=self.contract,
            live_weights_digest_fn=self.materialize,
        )

    def child(self, receipt: dict[str, Any]) -> dict[str, Any]:
        def materialize(_recipes: Any) -> Any:
            self.child_calls += 1
            return _make_synthetic_arm_tensors_map(STAGE2_GATE_2B_REMAINING_ARMS)

        return build_freeze_2b_manifest(
            self.parent, gate2a_receipt=receipt, claim_dir=self.guard.claim_dir,
            custodian=self.authority, gate2b_weight_materializer_fn=materialize,
        )

    def state(self) -> str:
        return self.backend.read(self.config.study_id)["state"]


def test_v1_7_custody_stop(tmp_path: Path) -> None:
    study = _ProductionStudy(tmp_path)
    study.freeze()
    receipt = study.score()
    assert receipt["payload"]["gate_decision"] == "STOP"
    assert study.state() == "DECIDED_2A_STOP"
    assert study.reads
    reads = study.reads.copy()
    with pytest.raises(SealedEvalAccessViolationError):
        study.score()
    study.shards = build_valid_wave3_arm_shards_fixture(
        study.public, freeze_manifest=study.parent, tokenizer=study.tokenizer,
        weak_arms=_PROCEED_WEAK,
    )
    for directory in (study.directory, study.other):
        study.guard.claim_dir = directory
        with pytest.raises(SealedEvalAccessViolationError):
            study.score()
        with pytest.raises(SealedEvalAccessViolationError):
            study.child(receipt)
        with pytest.raises(SealedEvalAccessViolationError):
            evaluate_gate_2b_conditional_remaining14_consume_once(
                study.guard, study.rows, {},
                gate2b_config=Gate2BConditionalConfig(
                    gate2a_receipt=receipt, contract=study.contract,
                    live_weights_digest_fn=lambda: pytest.fail("STOP bypass"),
                ),
            )
    for study_id in (study.config.study_id, "other-study"):
        with pytest.raises(SealedEvalAccessViolationError):
            build_freeze_2a_manifest(
                study.public, claim_dir=study.other, custodian=study.authority,
                config=replace(study.config, study_id=study_id),
                committed_sealed_digest_header=study.header,
                gate2a_weight_materializer_fn=lambda: pytest.fail("second freeze"),
            )
    assert study.child_calls == 0
    assert study.reads == reads


@pytest.mark.parametrize("distributed", [False, True], ids=["sqlite", "atomic_kv"])
def test_v1_7_custody_race(tmp_path: Path, distributed: bool) -> None:
    study = _ProductionStudy(tmp_path, distributed=distributed)
    study.freeze()
    barrier = threading.Barrier(_RACE_WORKERS, timeout=30)

    def materialize() -> Any:
        # All contenders have passed preflight before the first CAS.
        barrier.wait()
        return study.materialize()

    def worker(_index: int) -> bool:
        guard = study.new_guard()
        try:
            result = evaluate_gate_2a_decision_consume_once(
                guard, study.rows, study.shards, contract=study.contract,
                live_weights_digest_fn=materialize,
            )
        except SealedEvalAccessViolationError:
            return False
        assert not result["from_idempotent_cache"]
        return True

    with ThreadPoolExecutor(max_workers=_RACE_WORKERS) as pool:
        assert sum(pool.map(worker, range(_RACE_WORKERS))) == 1
    assert study.state() == "DECIDED_2A_STOP"


def test_v1_7_custody_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _ProductionStudy(tmp_path)
    study.freeze()

    def crash(_rows: Any) -> str:
        assert study.state() == "CLAIM_2A_IN_FLIGHT"
        record = study.backend.read(study.config.study_id)
        assert record["retry_state"] == "TERMINAL_ABORT"
        assert record["submission_bundle_sha256"] == _sha_doc(study.shards)
        raise InterruptedError("after claim")

    monkeypatch.setattr(harness_mod, "compute_sealed_panel_sha256", crash)
    with pytest.raises(InterruptedError, match="after claim"):
        study.score()
    assert study.state() == "TERMINAL_ABORT"
    for directory in (study.directory, study.other):
        study.guard.claim_dir = directory
        with pytest.raises(SealedEvalAccessViolationError):
            study.score()
    assert not study.reads


def test_v1_7_gold_header_and_live_content(tmp_path: Path) -> None:
    study = _ProductionStudy(tmp_path)
    changed = [dict(row) for row in study.rows]
    changed[_GSM_WITNESS]["gold_target"] = "951723"
    public, header = harness_mod.custodian_commit_panel(changed)
    assert public == study.public
    assert header.sealed_sha256 != study.header.sealed_sha256
    with pytest.raises(Stage2ContractViolationError, match="header"):
        build_freeze_2a_manifest(
            public, claim_dir=study.directory, custodian=study.authority,
            committed_sealed_digest_header=header, config=study.config,
            gate2a_weight_materializer_fn=lambda: pytest.fail("untrusted header"),
        )
    study.freeze()
    valid = study.contract
    study.contract = replace(valid, gold_test_payload_sha256=None)
    with pytest.raises(Stage2ContractViolationError):
        study.score()
    pins = study.pins.copy()
    del pins["expected_stage1_sealed_panel_sha256"]
    study.contract = replace(valid, stage1_reference_pins=pins)
    with pytest.raises(Stage2ContractViolationError):
        study.score()
    assert not study.reads
    assert study.state() == "REGISTERED"
    study.contract = valid
    study.rows[_GSM_WITNESS]["gold_target"] = "951723"
    with pytest.raises(SealedEvalAccessViolationError, match="post-reservation"):
        study.score()
    assert study.state() == "TERMINAL_ABORT"
    reads = study.reads.copy()
    with pytest.raises(SealedEvalAccessViolationError):
        study.score()
    assert reads and study.reads == reads


def test_v1_7_fit_receipt_banks(tmp_path: Path) -> None:
    study = _ProductionStudy(tmp_path)
    study.freeze()
    periodic_1 = "ab" * 32
    periodic_2 = ("abc" * 22)[:64]
    periodic_3 = "0123456789abcdef" * 4
    for bad in (
        {},
        {"P_enc": "1" * 64, "D_kl_train": "2" * 64, "D_kl_val": "3" * 64},
        {**study.banks, "P_enc": periodic_1},
        {**study.banks, "D_kl_train": periodic_2},
        {**study.banks, "D_kl_val": periodic_3},
        {**study.banks, "P_enc": study.header.sealed_sha256},
        {**study.banks, "P_enc": study.banks["D_kl_val"]},
    ):
        with pytest.raises(Stage2ContractViolationError):
            study.provision(bad)
        with pytest.raises(Stage2ContractViolationError):
            Stage2EvalSplitAccessGuard.from_freeze_manifest(
                study.parent, claim_dir=study.directory,
                custodian=study.authority, role_bank_sha256s=bad,
            )
    valid_meta = {
        "fit_run_id": "stage2-fit-run-001",
        "trunk_digest": _sha_doc("stage2-trunk-v1"),
        **study.banks,
    }
    meta_custodian = study.provision(study.banks, fit_receipt_metadata=valid_meta)
    assert meta_custodian.fit_receipt_metadata is not None
    assert meta_custodian.fit_receipt_metadata["fit_run_id"] == "stage2-fit-run-001"
    for bad_meta in (
        {**valid_meta, "fit_run_id": "   "},
        {**valid_meta, "trunk_digest": periodic_3},
        {**valid_meta, "P_enc": _sha_doc("wrong-p-enc")},
    ):
        with pytest.raises(Stage2ContractViolationError):
            study.provision(study.banks, fit_receipt_metadata=bad_meta)
    with pytest.raises(SealedEvalAccessViolationError):
        Stage2EvalSplitAccessGuard.from_freeze_manifest(
            study.parent, claim_dir=study.directory, role_bank_sha256s=study.banks
        )
    with pytest.raises(SealedEvalAccessViolationError, match="inside"):
        Stage2EvalSplitAccessGuard(
            study.header.public_sha256, claim_dir=tmp_path,
            custodian=study.authority, role_bank_sha256s=study.banks,
        )
    forged = copy.deepcopy(study.parent)
    forged["disjointness_audit"]["four_way_disjoint"] = False
    with pytest.raises(Stage2ContractViolationError, match="disjointness"):
        harness_mod.verify_canonical_freeze_manifest(forged)
    study.guard.role_bank_sha256s.clear()
    with pytest.raises(SealedEvalAccessViolationError):
        study.score()
    assert not study.reads
    assert study.state() == "REGISTERED"


def _attack_render(shards: dict[str, Any], *, hash_only: bool) -> dict[str, Any]:
    attack = copy.deepcopy(shards)
    arm = next(iter(attack))
    for shard in attack[arm]:
        for row in shard["rows"]:
            row["rendered_input_ids_sha256"] = _sha_doc([0])
            if not hash_only:
                row["tokenizer_sha256"] = _sha_doc("untrusted")
                row["rendered_input_ids"] = [0]
    return attack


def _assert_custodian_id_chain(
    study: _ProductionStudy,
    child: dict[str, Any],
    receipt: dict[str, Any],
    child_receipt: dict[str, Any],
) -> None:
    cid = study.authority.custodian_id
    assert study.parent["custodian_id"] == cid
    assert child["custodian_id"] == cid
    assert receipt["payload"]["custodian_id"] == cid
    assert child_receipt["payload"]["custodian_id"] == cid
    for fname in (
        harness_mod.GATE_2A_RECEIPT_FILENAME,
        harness_mod.GATE_2B_RECEIPT_FILENAME,
    ):
        disk_doc = json.loads((study.directory / fname).read_text(encoding="utf-8"))
        assert disk_doc["custodian_id"] == cid


def test_v1_7_render_and_chain(tmp_path: Path) -> None:
    study = _ProductionStudy(tmp_path, distributed=True)
    study.freeze(proceed=True)
    valid = study.shards
    for hash_only in (False, True):
        study.shards = _attack_render(valid, hash_only=hash_only)
        with pytest.raises(Stage2ContractViolationError, match="mismatch"):
            study.score()
        assert study.state() == "REGISTERED"
        assert not study.reads
    study.shards = copy.deepcopy(valid)
    first = next(iter(study.shards.values()))
    for shard in first:
        for row in shard["rows"]:
            row["tokenizer_sha256"] = _sha_doc("another tokenizer")
    with pytest.raises(Stage2ContractViolationError, match="tokenizer_sha256"):
        study.score()
    assert not study.reads
    study.shards = valid
    receipt = study.score()
    assert receipt["payload"]["cross_scale_comparison_permitted"] is True
    assert study.state() == "DECIDED_2A_PROCEED"
    study.reads.clear()
    assert study.score()["from_idempotent_cache"]
    study.shards = _attack_render(valid, hash_only=True)
    with pytest.raises(SealedEvalAccessViolationError, match="submission"):
        study.score()
    child = study.child(receipt)
    assert child["trusted_arm_render_contracts"] == study.tables
    shards = build_valid_wave3_arm_shards_fixture(
        study.public, arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=child, tokenizer=study.tokenizer,
    )
    config = Gate2BConditionalConfig(
        gate2a_receipt=receipt, freeze_2a_manifest=study.parent,
        contract=replace(
            study.contract, freeze_manifest=child, gate_id="gate_2b_remaining_14"
        ),
        live_weights_digest_fn=_make_tensor_materializer(STAGE2_GATE_2B_REMAINING_ARMS),
    )

    def score_child(bundle: dict[str, Any]) -> dict[str, Any]:
        return evaluate_gate_2b_conditional_remaining14_consume_once(
            study.guard, study.rows, bundle, gate2b_config=config
        )

    for hash_only in (False, True):
        with pytest.raises(Stage2ContractViolationError, match="mismatch"):
            score_child(_attack_render(shards, hash_only=hash_only))
        assert study.state() == "REGISTERED_2B"
        assert not study.reads
    child_receipt = score_child(shards)
    assert not child_receipt["from_idempotent_cache"]
    assert study.state() == "COMPLETED_2B"
    _assert_custodian_id_chain(study, child, receipt, child_receipt)
    study.reads.clear()
    assert score_child(shards)["from_idempotent_cache"]
    path = study.directory / harness_mod.GATE_2B_RECEIPT_FILENAME
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SealedEvalAccessViolationError, match="tamper"):
        score_child(shards)
    assert not study.reads


def test_v1_7_custody_child_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _ProductionStudy(tmp_path, distributed=True)
    study.freeze(proceed=True)
    receipt = study.score()
    child = study.child(receipt)
    study.reads.clear()
    shards = build_valid_wave3_arm_shards_fixture(
        study.public, arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=child, tokenizer=study.tokenizer,
    )
    config = Gate2BConditionalConfig(
        gate2a_receipt=receipt,
        contract=replace(
            study.contract, freeze_manifest=child, gate_id="gate_2b_remaining_14"
        ),
        live_weights_digest_fn=_make_tensor_materializer(STAGE2_GATE_2B_REMAINING_ARMS),
    )

    def crash(_rows: Any) -> str:
        assert study.state() == "CLAIM_2B_IN_FLIGHT"
        raise InterruptedError("after second claim")

    monkeypatch.setattr(harness_mod, "compute_sealed_panel_sha256", crash)
    with pytest.raises(InterruptedError, match="after second claim"):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            study.guard, study.rows, shards, gate2b_config=config
        )
    assert study.state() == "TERMINAL_ABORT"
    for directory in (study.directory, study.other):
        study.guard.claim_dir = directory
        with pytest.raises(SealedEvalAccessViolationError):
            evaluate_gate_2b_conditional_remaining14_consume_once(
                study.guard, study.rows, shards, gate2b_config=config
            )
        with pytest.raises(SealedEvalAccessViolationError):
            study.child(receipt)
    assert study.child_calls == 1
    assert not study.reads


def test_v1_7_h1_non_expiring_kv_rejects_modal_dict_and_eviction(
    tmp_path: Path,
) -> None:
    assert (
        harness_mod.AtomicKVPutIfAbsentBackend
        is harness_mod.NonExpiringAtomicKVCustodianBackend
    )

    class _FakeModalDict(_AtomicDict):
        pass

    _FakeModalDict.__module__ = "modal.dict"
    with pytest.raises(SealedEvalAccessViolationError, match="7-day key expiry"):
        harness_mod.NonExpiringAtomicKVCustodianBackend(_FakeModalDict())

    class _TTLFlagStore(_AtomicDict):
        allows_ttl_expiry: ClassVar[bool] = True

    with pytest.raises(SealedEvalAccessViolationError, match="7-day key expiry"):
        harness_mod.NonExpiringAtomicKVCustodianBackend(_TTLFlagStore())

    study = _ProductionStudy(tmp_path, distributed=True)
    study.freeze()
    receipt = study.score()
    assert receipt["payload"]["gate_decision"] == "STOP"
    assert study.state() == "DECIDED_2A_STOP"

    panel_key = "panel:" + study.header.sealed_sha256
    freeze_key = "freeze:" + study.parent["freeze_2a_sha256"]
    next_keys = sorted(k for k in study.kv.data if k.startswith("next:"))
    assert next_keys

    for evicted_key in (panel_key, freeze_key, next_keys[-1]):
        saved = study.kv.data.pop(evicted_key)
        with pytest.raises(SealedEvalAccessViolationError, match="eviction"):
            build_freeze_2a_manifest(
                study.public, claim_dir=study.other, custodian=study.authority,
                config=replace(study.config, study_id="evicted-retry-study"),
                committed_sealed_digest_header=study.header,
                gate2a_weight_materializer_fn=lambda: pytest.fail("eviction bypass"),
            )
        study.kv.data[evicted_key] = saved

    study.kv.data.clear()
    with pytest.raises(SealedEvalAccessViolationError, match="eviction"):
        build_freeze_2a_manifest(
            study.public, claim_dir=study.other, custodian=study.authority,
            config=replace(study.config, study_id="wiped-retry-study"),
            committed_sealed_digest_header=study.header,
            gate2a_weight_materializer_fn=lambda: pytest.fail("wipe bypass"),
        )


@pytest.mark.parametrize("distributed", [False, True], ids=["sqlite", "atomic_kv"])
def test_v1_7_h2_reclaimable_pre_gold_build_rollback(
    tmp_path: Path, distributed: bool
) -> None:
    study = _ProductionStudy(tmp_path, distributed=distributed)
    attempts_2a = 0

    def flaky_2a() -> Any:
        nonlocal attempts_2a
        attempts_2a += 1
        if attempts_2a == 1:
            raise RuntimeError("Transient Hub 503")
        return study.materialize()

    with pytest.raises(RuntimeError, match="Transient Hub 503"):
        build_freeze_2a_manifest(
            study.public, claim_dir=study.directory, custodian=study.authority,
            committed_sealed_digest_header=study.header, config=study.config,
            gate2a_weight_materializer_fn=flaky_2a,
        )
    assert study.state() == "BUILD_2A_ROLLED_BACK"
    assert not (study.directory / "freeze_2a.json").exists()
    assert not study.reads

    with pytest.raises(SealedEvalAccessViolationError):
        build_freeze_2a_manifest(
            study.public, claim_dir=study.other, custodian=study.authority,
            committed_sealed_digest_header=study.header, config=study.config,
            gate2a_weight_materializer_fn=study.materialize,
        )

    study.parent = build_freeze_2a_manifest(
        study.public, claim_dir=study.directory, custodian=study.authority,
        committed_sealed_digest_header=study.header, config=study.config,
        gate2a_weight_materializer_fn=flaky_2a,
    )
    assert study.state() == "REGISTERED"
    study.guard = study.new_guard()
    study.contract = harness_mod.Stage2EvaluationContract(
        freeze_manifest=study.parent, stage1_reference_pins=study.pins,
        gold_test_payload_sha256=study.header.sealed_sha256,
    )
    study.shards = build_valid_wave3_arm_shards_fixture(
        study.public, freeze_manifest=study.parent, tokenizer=study.tokenizer,
        weak_arms=_PROCEED_WEAK,
    )
    receipt = study.score()
    assert receipt["payload"]["gate_decision"] == "PROCEED_TO_GATE_2B"
    assert study.state() == "DECIDED_2A_PROCEED"

    attempts_2b = 0

    def flaky_2b(_recipes: Any) -> Any:
        nonlocal attempts_2b
        attempts_2b += 1
        if attempts_2b == 1:
            raise RuntimeError("Transient Hub 503")
        return _make_synthetic_arm_tensors_map(STAGE2_GATE_2B_REMAINING_ARMS)

    with pytest.raises(RuntimeError, match="Transient Hub 503"):
        build_freeze_2b_manifest(
            study.parent, gate2a_receipt=receipt, claim_dir=study.directory,
            custodian=study.authority, gate2b_weight_materializer_fn=flaky_2b,
        )
    assert study.state() == "DECIDED_2A_PROCEED"
    assert not (study.directory / "freeze_2b.json").exists()

    child = build_freeze_2b_manifest(
        study.parent, gate2a_receipt=receipt, claim_dir=study.directory,
        custodian=study.authority, gate2b_weight_materializer_fn=flaky_2b,
    )
    assert study.state() == "REGISTERED_2B"
    shards_2b = build_valid_wave3_arm_shards_fixture(
        study.public, arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=child, tokenizer=study.tokenizer,
    )
    cfg_2b = Gate2BConditionalConfig(
        gate2a_receipt=receipt, freeze_2a_manifest=study.parent,
        contract=replace(
            study.contract, freeze_manifest=child, gate_id="gate_2b_remaining_14"
        ),
        live_weights_digest_fn=_make_tensor_materializer(STAGE2_GATE_2B_REMAINING_ARMS),
    )
    res_2b = evaluate_gate_2b_conditional_remaining14_consume_once(
        study.guard, study.rows, shards_2b, gate2b_config=cfg_2b
    )
    assert not res_2b["from_idempotent_cache"]
    assert study.state() == "COMPLETED_2B"


def test_v1_7_a1_custodian_id_and_a4_sqlite_error_wrapping(tmp_path: Path) -> None:
    db_path = tmp_path / "custodian.db"
    backend_a = harness_mod.SQLiteTransactionalCustodianBackend(db_path)
    backend_reopened = harness_mod.SQLiteTransactionalCustodianBackend(db_path)
    assert backend_reopened.custodian_id == backend_a.custodian_id
    with pytest.raises(SealedEvalAccessViolationError, match="Custodian ID mismatch"):
        harness_mod.SQLiteTransactionalCustodianBackend(
            db_path, custodian_id=_sha_doc("other-custodian-id")
        )
    study = _ProductionStudy(tmp_path / "study_run")
    study.freeze()
    other_backend = harness_mod.SQLiteTransactionalCustodianBackend(
        tmp_path / "other_trust.db"
    )
    study.backend = other_backend
    other_authority = study.provision(study.banks)
    assert other_authority.custodian_id != study.authority.custodian_id
    with pytest.raises(SealedEvalAccessViolationError):
        Stage2EvalSplitAccessGuard.from_freeze_manifest(
            study.parent, claim_dir=study.directory,
            custodian=other_authority, role_bank_sha256s=study.banks,
        )
    db_path.write_bytes(b"not a valid sqlite database payload!")
    with pytest.raises(SealedEvalAccessViolationError, match="Custodian SQLite error"):
        backend_a.read("any-study")


_V1_8_GATE_2A_PAIR_COUNT = 5
_V1_8_FULL_20_PAIR_COUNT = 27
_V1_8_GATE_2B_ARM_COUNT = 14
_V1_8_DISTINCT_ROLE_COUNT = 5


def _override_gsm_witness_response(
    shards: dict[str, list[dict[str, Any]]],
    *,
    item_id: str,
    response_text: str,
) -> dict[str, list[dict[str, Any]]]:
    mutated = copy.deepcopy(shards)
    for arm_shards in mutated.values():
        for shard in arm_shards:
            for row in shard["rows"]:
                if row["item_id"] == item_id:
                    row["response_text"] = response_text
    return mutated


def _install_transient_toctou_mutator(
    monkeypatch: pytest.MonkeyPatch,
    live_rows: list[dict[str, Any]],
    witness_item_id: str,
    events: dict[str, int],
) -> None:
    orig_verify = harness_mod._verify_sealed_panel_gold_after_look_reserved
    orig_grade = harness_mod.grade_non_coding_eval_item

    def wrapped_verify(
        guard: Any,
        expected_eval_bank: Any,
        verified: Any,
        state_doc: Any,
    ) -> Any:
        snapshot = orig_verify(guard, expected_eval_bank, verified, state_doc)
        live_rows[_GSM_WITNESS]["gold_target"] = "951723"
        events["mutated"] += 1
        return snapshot

    def wrapped_grade(frozen_item: Any, submitted_row: Any) -> float:
        score = orig_grade(frozen_item, submitted_row)
        if frozen_item.get("item_id") == witness_item_id and events["restored"] == 0:
            live_rows[_GSM_WITNESS]["gold_target"] = "42"
            events["restored"] += 1
        return score

    monkeypatch.setattr(
        harness_mod, "_verify_sealed_panel_gold_after_look_reserved", wrapped_verify
    )
    monkeypatch.setattr(harness_mod, "grade_non_coding_eval_item", wrapped_grade)


def _count_paired_deltas(arms_scores: Mapping[str, Mapping[str, Any]]) -> int:
    return sum(
        len(rec["paired_deltas_vs_references"]) for rec in arms_scores.values()
    )


def _extract_item_score(
    arm_rec: Mapping[str, Any], item_id: str
) -> float:
    for entry in arm_rec["paired_item_scores"]:
        if entry["item_id"] == item_id:
            return float(entry["score"])
    raise AssertionError(f"Missing item_id {item_id!r} in paired_item_scores")


def test_v1_8_toctou_snapshot_gate2a_and_presnap_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _ProductionStudy(tmp_path / "g2a", distributed=True)
    study.freeze()
    live_rows = [dict(row) for row in study.rows]
    witness_id = str(live_rows[_GSM_WITNESS]["item_id"])
    weak_astra = frozenset(
        {"anchor:qwen3_8b_origin", "rega_qwen25_7b:task_arithmetic"}
    )
    raw_shards = build_valid_wave3_arm_shards_fixture(
        study.public,
        freeze_manifest=study.parent,
        tokenizer=study.tokenizer,
        weak_arms=weak_astra,
    )
    study.shards = _override_gsm_witness_response(
        raw_shards, item_id=witness_id, response_text="#### 42"
    )
    events = {"mutated": 0, "restored": 0}
    _install_transient_toctou_mutator(monkeypatch, live_rows, witness_id, events)

    receipt = evaluate_gate_2a_decision_consume_once(
        study.guard,
        live_rows,
        study.shards,
        contract=study.contract,
        live_weights_digest_fn=study.materialize,
    )
    assert events["mutated"] == 1
    assert events["restored"] == 1
    assert receipt["payload"]["gate_decision"] == "STOP"
    assert study.state() == "DECIDED_2A_STOP"
    witness_scores = [
        _extract_item_score(rec, witness_id)
        for rec in receipt["payload"]["arms"].values()
    ]
    assert witness_scores == [1.0] * len(STAGE2_GATE_2A_DECISION_ARMS)

    study_abort = _ProductionStudy(tmp_path / "presnap", distributed=False)
    study_abort.freeze()
    bad_rows = [dict(row) for row in study_abort.rows]
    bad_rows[_GSM_WITNESS]["gold_target"] = "951723"
    with pytest.raises(SealedEvalAccessViolationError, match="post-reservation"):
        evaluate_gate_2a_decision_consume_once(
            study_abort.guard,
            bad_rows,
            study_abort.shards,
            contract=study_abort.contract,
            live_weights_digest_fn=study_abort.materialize,
        )
    assert study_abort.state() == "TERMINAL_ABORT"
    bad_rows[_GSM_WITNESS]["gold_target"] = "42"
    with pytest.raises(SealedEvalAccessViolationError):
        evaluate_gate_2a_decision_consume_once(
            study_abort.guard,
            bad_rows,
            study_abort.shards,
            contract=study_abort.contract,
            live_weights_digest_fn=study_abort.materialize,
        )


def test_v1_8_toctou_snapshot_gate2b_uniform_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _ProductionStudy(tmp_path / "g2b", distributed=True)
    study.freeze(proceed=True)
    receipt_2a = study.score()
    assert receipt_2a["payload"]["gate_decision"] == "PROCEED_TO_GATE_2B"
    child = study.child(receipt_2a)
    live_rows_2b = [dict(row) for row in study.rows]
    witness_id = str(live_rows_2b[_GSM_WITNESS]["item_id"])
    raw_2b = build_valid_wave3_arm_shards_fixture(
        study.public,
        arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=child,
        tokenizer=study.tokenizer,
    )
    shards_2b = _override_gsm_witness_response(
        raw_2b, item_id=witness_id, response_text="#### 42"
    )
    events = {"mutated": 0, "restored": 0}
    _install_transient_toctou_mutator(monkeypatch, live_rows_2b, witness_id, events)

    cfg_2b = Gate2BConditionalConfig(
        gate2a_receipt=receipt_2a,
        freeze_2a_manifest=study.parent,
        contract=replace(
            study.contract, freeze_manifest=child, gate_id="gate_2b_remaining_14"
        ),
        live_weights_digest_fn=_make_tensor_materializer(
            STAGE2_GATE_2B_REMAINING_ARMS
        ),
    )
    receipt_2b = evaluate_gate_2b_conditional_remaining14_consume_once(
        study.guard, live_rows_2b, shards_2b, gate2b_config=cfg_2b
    )
    assert events["mutated"] == 1
    assert events["restored"] == 1
    assert study.state() == "COMPLETED_2B"
    g2b_scores = [
        _extract_item_score(receipt_2b["payload"]["arms"][arm], witness_id)
        for arm in STAGE2_GATE_2B_REMAINING_ARMS
    ]
    assert g2b_scores == [1.0] * _V1_8_GATE_2B_ARM_COUNT


def test_v1_8_paired_comparison_contract_rejects_omissions_at_freeze_and_gate2a(
    tmp_path: Path,
) -> None:
    study = _ProductionStudy(tmp_path, distributed=True)
    bad_maps: tuple[dict[str, tuple[str, ...]], ...] = (
        {},
        {
            k: v
            for k, v in harness_mod.STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM.items()
            if k != "rega_qwen25_7b:hyper_tangent_bf16"
        },
        {
            **harness_mod.STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM,
            "rega_qwen25_7b:hyper_tangent_bf16": (),
        },
    )
    freeze_calls = 0

    def fail_mat() -> Any:
        nonlocal freeze_calls
        freeze_calls += 1
        return study.materialize()

    for bad_map in bad_maps:
        with pytest.raises(Stage2ContractViolationError, match="canonical"):
            build_freeze_2a_manifest(
                study.public,
                claim_dir=study.directory,
                custodian=study.authority,
                committed_sealed_digest_header=study.header,
                config=replace(study.config, paired_reference_by_arm=bad_map),
                gate2a_weight_materializer_fn=fail_mat,
            )
    assert freeze_calls == 0
    assert study.backend.read_if_exists(study.config.study_id) is None
    assert not study.reads

    study.freeze(proceed=True)
    forged_parent = copy.deepcopy(study.parent)
    forged_parent["roster_contract_sha256"] = (
        harness_mod.compute_roster_contract_sha256({})
    )
    new_sha = harness_mod.recompute_freeze_manifest_sha256(forged_parent)
    forged_parent["freeze_2a_sha256"] = new_sha
    forged_parent["pre_eval_freeze_sha256"] = new_sha
    with pytest.raises(Stage2ContractViolationError, match="roster_contract_sha256"):
        harness_mod.verify_canonical_freeze_manifest(forged_parent)

    live_calls = 0

    def counted_live() -> Any:
        nonlocal live_calls
        live_calls += 1
        return study.materialize()

    for bad_map in bad_maps:
        with pytest.raises(Stage2ContractViolationError, match="canonical"):
            evaluate_gate_2a_decision_consume_once(
                study.guard,
                study.rows,
                study.shards,
                contract=replace(study.contract, paired_reference_by_arm=bad_map),
                live_weights_digest_fn=counted_live,
            )
    assert live_calls == 0
    assert study.state() == "REGISTERED"
    assert not study.reads


def test_v1_8_paired_comparison_contract_enforces_5_and_27_counts_through_gate2b(
    tmp_path: Path,
) -> None:
    study = _ProductionStudy(tmp_path, distributed=True)
    study.freeze(proceed=True)
    receipt_2a = study.score()
    assert receipt_2a["payload"]["gate_decision"] == "PROCEED_TO_GATE_2B"
    assert (
        receipt_2a["payload"]["roster_contract_sha256"]
        == harness_mod.STAGE2_ROSTER_CONTRACT_SHA256
    )
    assert _count_paired_deltas(receipt_2a["payload"]["arms"]) == (
        _V1_8_GATE_2A_PAIR_COUNT
    )

    dropped_2a = copy.deepcopy(receipt_2a["payload"]["arms"])
    dropped_2a["rega_qwen25_7b:hyper_tangent_bf16"][
        "paired_deltas_vs_references"
    ].clear()
    with pytest.raises(Stage2ContractViolationError, match="paired_deltas"):
        harness_mod._verify_canonical_paired_delta_completeness(
            dropped_2a, gate_phase="gate_2a"
        )

    child = study.child(receipt_2a)
    shards_2b = build_valid_wave3_arm_shards_fixture(
        study.public,
        arm_names=STAGE2_GATE_2B_REMAINING_ARMS,
        freeze_manifest=child,
        tokenizer=study.tokenizer,
    )
    g2b_live_calls = 0

    def counted_g2b() -> Any:
        nonlocal g2b_live_calls
        g2b_live_calls += 1
        return _make_synthetic_arm_tensors_map(STAGE2_GATE_2B_REMAINING_ARMS)

    bad_cfg_2b = Gate2BConditionalConfig(
        gate2a_receipt=receipt_2a,
        freeze_2a_manifest=study.parent,
        contract=replace(
            study.contract,
            freeze_manifest=child,
            gate_id="gate_2b_remaining_14",
            paired_reference_by_arm={},
        ),
        live_weights_digest_fn=counted_g2b,
    )
    with pytest.raises(Stage2ContractViolationError, match="canonical"):
        evaluate_gate_2b_conditional_remaining14_consume_once(
            study.guard, study.rows, shards_2b, gate2b_config=bad_cfg_2b
        )
    assert g2b_live_calls == 0
    assert study.state() == "REGISTERED_2B"

    valid_cfg_2b = replace(
        bad_cfg_2b,
        contract=replace(
            study.contract, freeze_manifest=child, gate_id="gate_2b_remaining_14"
        ),
    )
    receipt_2b = evaluate_gate_2b_conditional_remaining14_consume_once(
        study.guard, study.rows, shards_2b, gate2b_config=valid_cfg_2b
    )
    assert study.state() == "COMPLETED_2B"
    assert receipt_2b["payload"]["cross_scale_comparison_permitted"] is True
    assert _count_paired_deltas(receipt_2b["payload"]["arms"]) == (
        _V1_8_FULL_20_PAIR_COUNT
    )
    dropped_2b = copy.deepcopy(receipt_2b["payload"]["arms"])
    dropped_2b["rega_qwen25_7b:dare_ties"]["paired_deltas_vs_references"].clear()
    with pytest.raises(Stage2ContractViolationError, match="paired_deltas"):
        harness_mod._verify_canonical_paired_delta_completeness(
            dropped_2b, gate_phase="gate_2b"
        )


def test_v1_8_firewall_certificate_blocks_overlap_and_self_attestation(
    tmp_path: Path,
) -> None:
    study = _ProductionStudy(tmp_path)
    shared_row = {
        "item_id": "overlap_shared_000",
        "prompt": "shared fit prompt across p_enc and d_kl_train banks",
    }
    overlap_roles = {
        "P_enc": [
            shared_row,
            {"item_id": "penc_unique_001", "prompt": "unique penc sensing row"},
        ],
        "D_kl_train": [
            dict(shared_row),
            {"item_id": "klt_unique_001", "prompt": "unique d_kl_train fit row"},
        ],
        "D_kl_val": [
            {"item_id": "klv_unique_001", "prompt": "unique d_kl_val holdout row"},
        ],
    }
    overlap_banks = {
        role: compute_role_bank_sha256(rows_r, role_name=role)
        for role, rows_r in overlap_roles.items()
    }
    all_five = {
        **overlap_banks,
        "D_eval_public": study.header.public_sha256,
        "D_eval_sealed": study.header.sealed_sha256,
    }
    assert len(set(all_five.values())) == _V1_8_DISTINCT_ROLE_COUNT

    with pytest.raises(Stage2ContractViolationError, match="TextContaminationFirewall"):
        harness_mod.mint_trusted_fit_bank_firewall_certificate(
            overlap_roles,
            study.public,
            sealed_header=study.header,
            stage1_pins=study.pins,
        )

    self_attested_audit = {
        "role_bank_sha256s": all_five,
        "four_way_disjoint": True,
    }
    with pytest.raises(
        Stage2ContractViolationError, match="TrustedFitBankFirewallCertificate"
    ):
        harness_mod.Stage2TrustedCustodian(
            study.backend,
            stage1_reference_pins=study.pins,
            fit_receipt_bank_sha256s=overlap_banks,
            fit_receipt_sha256=_sha_doc(self_attested_audit),
            trusted_render_contracts_sha256=_sha_doc(study.tables),
        )
    with pytest.raises(
        Stage2ContractViolationError, match="TrustedFitBankFirewallCertificate"
    ):
        harness_mod.Stage2TrustedCustodian(
            study.backend,
            stage1_reference_pins=study.pins,
            fit_receipt_bank_sha256s=overlap_banks,
            fit_receipt_sha256=_sha_doc(self_attested_audit),
            trusted_render_contracts_sha256=_sha_doc(study.tables),
            fit_bank_firewall_certificate=self_attested_audit,
        )
    with pytest.raises(
        Stage2ContractViolationError, match="mint_trusted_fit_bank_firewall_certificate"
    ):
        harness_mod.TrustedFitBankFirewallCertificate(
            fit_receipt_bank_sha256s=overlap_banks,
            role_bank_sha256s=all_five,
            counts_by_role={
                "P_enc": 2,
                "D_kl_train": 2,
                "D_kl_val": 1,
                "D_eval_sealed": 640,
            },
            firewall_proof_sha256=_sha_doc("spoofed"),
            fit_receipt_sha256=_sha_doc(self_attested_audit),
            stage1_reference_pins=study.pins,
        )

    clean_cert = harness_mod.mint_trusted_fit_bank_firewall_certificate(
        study.fit_role_rows,
        study.public,
        sealed_header=study.header,
        stage1_pins=study.pins,
    )
    assert not study.reads
    with pytest.raises(Stage2ContractViolationError, match="mismatch"):
        harness_mod.Stage2TrustedCustodian(
            study.backend,
            stage1_reference_pins=study.pins,
            fit_receipt_bank_sha256s=overlap_banks,
            fit_receipt_sha256=clean_cert.fit_receipt_sha256,
            trusted_render_contracts_sha256=_sha_doc(study.tables),
            fit_bank_firewall_certificate=clean_cert,
        )
    study.freeze()
    assert study.parent["firewall_proof_sha256"] == clean_cert.firewall_proof_sha256
    assert not study.reads
