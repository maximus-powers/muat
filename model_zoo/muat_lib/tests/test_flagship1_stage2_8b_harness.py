"""Unit tests for Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness & Eval Prep (v1.2)."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
    DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES,
    DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES,
    FLAGSHIP_8B_ARCH_SPECS,
    GATE_2A_HARD_RESERVATION_CEILING_USD,
    GATE_2B_HARD_RESERVATION_CEILING_USD,
    PEAK_CONCURRENT_FP64_MERGE_MATRICES,
    PEAK_CONCURRENT_FULL_BF16_MODELS,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_SHA256,
    PRE_STAGE2_TOTAL_BASELINE_USD,
    PROJECT_ABSOLUTE_CEILING_USD,
    PROMPT_ONLY_WHITELIST_KEYS,
    RELOAD_LOGIT_ABS_TOL,
    STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS,
    STAGE1_EXACT_REPEATED_PANEL_SPEC,
    STAGE1B_REFERENCE_COMMIT_SHA,
    STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD,
    STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
    STAGE2_EVAL_SEQ_LEN_BUDGET,
    STAGE2_FP64_MAX_SINGLE_MATRIX_MIB,
    STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB,
    STAGE2_PEAK_VRAM_CEILING_GIB,
    STAGE2_TOTAL_EVAL_ITEMS,
    STAGE2_WAVE3_NAMED_ARM_ROSTER,
    STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC,
    AstSecurityGateConfig,
    BalancedSvdStreamConfig,
    CapturedSourceExportReference,
    FourArmMergeConfig,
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
    apply_balanced_lowrank_edit_with_lm_head,
    benchmark_int8_four_arms_across_delta_regimes,
    build_arch_spec_from_model_record,
    build_compact_synthetic_causal_lm,
    build_default_wave3_freeze_manifest,
    build_offline_synthetic_fast_tokenizer,
    build_stage2_aa_mirror_eval_bank_skeleton,
    build_stage2_lineage_components_and_lofo_folds,
    build_valid_wave3_arm_shards_fixture,
    compare_int8_unmerged_adapter_vs_fixed_scale_merged,
    compute_eval_bank_sha256,
    compute_gold_test_payload_sha256,
    compute_role_bank_sha256,
    compute_single_matrix_fp64_mib,
    compute_stage2_8b_vram_and_throughput_plan,
    default_deterministic_coding_grader,
    encode_stage2_8b_matrix_descriptors,
    evaluate_sealed_wave3_arms_consume_once,
    export_and_verify_standalone_sharded_bf16_checkpoint,
    measure_live_cpu_tensor_storage_bytes,
    parse_safetensors_header_json,
    quantize_per_channel_symmetric_int8,
    reconcile_model_safetensors_headers,
    resolve_explicit_head_dim,
    run_exact_cap_bucketed_generation,
    run_stage2_8b_red_team_falsifiers,
    serialize_stage2_aa_mirror_spec,
    stream_four_arm_merges_to_disk,
    stream_fp64_balanced_svd_factors,
    validate_dataset_provenance_bindings,
    validate_pre_judge_eval_shards,
    validate_sharded_safetensors_index,
    verify_exported_sharded_bf16_reload,
    verify_four_role_probe_firewall,
    verify_panel_cross_scale_eligibility,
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
EXPECTED_20_WAVE3_ARMS = 20
EXPECTED_10_BENCHMARKS = 10
EXPECTED_64_HEX_LEN = 64
EXPECTED_8_FALSIFIERS = 8
EXPECTED_23_PROBE_TOKENS = 23
EXPECTED_22_SHORTENED_TOKENS = 22
EXPECTED_CUMULATIVE_WORST_CASE_USD = 82.25
EXPECTED_REMAINING_BUFFER_USD = 17.75
TIGHT_SHARED_BUDGET_BYTES = 512
MAX_CPU_PREP_SUBCAP_USD = 0.40
MIN_DISTINCT_EDIT_SHIFT = 1e-3
MIN_SHARDS_FOR_MULTI = 2
PEAK_HOST_MULTIPLIER_LIMIT = 2.0
ZERO_DUAL_MODEL_RELOAD_FACTOR = 1.5
BETWEEN_MODELS_RESIDUAL_FACTOR = 0.25


def test_historical_v1_and_v1_1_artifacts_sha256_immutability() -> None:
    """Historical v1.0 AND v1.1 manifests and CPU receipts remain 100% untouched."""
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    expected_files = {
        "flagship1_stage2_8b_cpu_receipt_v1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_stage2_8b_manifest_v1_1.json": (
            PINNED_HISTORICAL_MANIFEST_V1_1_SHA256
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
            model_plan["phase3_streamed_reload_verify_gib"]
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
    """All 8 flagship specs fit <=38 GiB VRAM, <18 GiB RAM, & <=$82.25/$100 cap."""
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


def test_item1_full_gold_digest_and_real_tokenizer_1024_prompt_check() -> None:
    """Altering 1 test or 1 IFEval constraint shifts gold digest; >1024 fails."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    orig_gold_sha = compute_gold_test_payload_sha256(eval_bank)
    fman = build_default_wave3_freeze_manifest(eval_bank)
    shards = build_valid_wave3_arm_shards_fixture(eval_bank, freeze_manifest=fman)

    # Altering 1 executable test assertion in MBPP-TestList-64 changes gold digest
    mut_code_bank = copy.deepcopy(eval_bank)
    mbpp_item = next(
        r for r in mut_code_bank if r["sub_benchmark"] == "MBPP-TestList-64"
    )
    mbpp_item["executable_tests"][0] = "assert solve_000(1) == 999999"
    assert compute_gold_test_payload_sha256(mut_code_bank) != orig_gold_sha
    with pytest.raises(ValueError, match="gold_test_payload_sha256"):
        validate_pre_judge_eval_shards(
            mut_code_bank,
            shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman,
                gold_test_payload_sha256=orig_gold_sha,
                coding_grader=default_deterministic_coding_grader,
            ),
        )

    # Altering 1 IFEval constraint or kwarg in IFEval-64 changes gold digest
    mut_if_bank = copy.deepcopy(eval_bank)
    ifeval_item = next(r for r in mut_if_bank if r["sub_benchmark"] == "IFEval-64")
    ifeval_item["ifeval_kwargs"][1]["num_words"] = 777
    assert compute_gold_test_payload_sha256(mut_if_bank) != orig_gold_sha
    with pytest.raises(ValueError, match="gold_test_payload_sha256"):
        validate_pre_judge_eval_shards(
            mut_if_bank,
            shards,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman,
                gold_test_payload_sha256=orig_gold_sha,
                coding_grader=default_deterministic_coding_grader,
            ),
        )

    # Actual tokenizer prompt length > 1024 rejected (both multi-word AND 1-word BPE!)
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
    with pytest.raises(ValueError, match="Prompt token length breach"):
        run_exact_cap_bucketed_generation(
            over_1024_single_word_bank, lambda b, c: [], tokenizer=fast_tok
        )


def test_item2_cross_shard_arm_weight_binding_and_mandatory_coding_grader() -> None:
    """Swapping arm shards, missing grader, or conflicting digests fail closed."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256="4" * 64,
    )
    fman = build_default_wave3_freeze_manifest(eval_bank, five_hashes=five_hashes)
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank, freeze_manifest=fman
    )
    valid_contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        coding_grader=default_deterministic_coding_grader,
    )
    res = validate_pre_judge_eval_shards(
        eval_bank, valid_shards, contract=valid_contract
    )
    assert res["arm_count"] == EXPECTED_20_WAVE3_ARMS

    # 1. Swapping shards of hyper_tangent_bf16 & anchor_qwen3_8b_base -> ValueError
    swapped_arms = copy.deepcopy(valid_shards)
    (
        swapped_arms["hyper_tangent_bf16"],
        swapped_arms["anchor_qwen3_8b_base"],
    ) = (
        swapped_arms["anchor_qwen3_8b_base"],
        swapped_arms["hyper_tangent_bf16"],
    )
    with pytest.raises(ValueError, match="Outer-arm binding mismatch"):
        validate_pre_judge_eval_shards(
            eval_bank, swapped_arms, contract=valid_contract
        )

    # Even if attacker rewrites arm_id, arm_weights_sha256 still catches the swap!
    for sh in swapped_arms["hyper_tangent_bf16"]:
        sh["arm_id"] = "hyper_tangent_bf16"
    for sh in swapped_arms["anchor_qwen3_8b_base"]:
        sh["arm_id"] = "anchor_qwen3_8b_base"
    with pytest.raises(ValueError, match="Arm weights SHA-256 mismatch"):
        validate_pre_judge_eval_shards(
            eval_bank, swapped_arms, contract=valid_contract
        )

    # 2. Missing coding_grader=None raises ValueError BEFORE consuming a sealed look!
    guard = Stage2EvalSplitAccessGuard(bank_sha)
    guard.freeze_stage2_weights("4" * 64)
    no_grader_contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        coding_grader=None,
    )
    with pytest.raises(ValueError, match="coding_grader"):
        evaluate_sealed_wave3_arms_consume_once(
            guard,
            eval_bank,
            valid_shards,
            contract=no_grader_contract,
            live_weights_digest_fn=lambda: "4" * 64,
        )
    assert guard.authorized_sealed_looks == 0

    # 3. Conflicting per-shard fit_bank_sha256 / gold_test_payload_sha256 / shard_role
    for bad_field, bad_val in (
        ("fit_bank_sha256", "9" * 64),
        ("gold_test_payload_sha256", "8" * 64),
        ("pre_eval_freeze_sha256", "7" * 64),
        ("shard_role", "fit_only_rogue_shard"),
    ):
        bad_sh = copy.deepcopy(valid_shards)
        bad_sh["hyper_tangent_bf16"][1][bad_field] = bad_val
        with pytest.raises(ValueError, match=bad_field):
            validate_pre_judge_eval_shards(eval_bank, bad_sh, contract=valid_contract)

    # 4. Misordered shards [shard_1, shard_0] or misordered within-shard items rejected
    rev_shards = copy.deepcopy(valid_shards)
    rev_shards["hyper_tangent_bf16"] = list(reversed(rev_shards["hyper_tangent_bf16"]))
    with pytest.raises(ValueError, match="Overlapping or misordered shard partition"):
        validate_pre_judge_eval_shards(eval_bank, rev_shards, contract=valid_contract)

    within_rev = copy.deepcopy(valid_shards)
    rows0 = within_rev["hyper_tangent_bf16"][0]["rows"]
    rows0[0], rows0[1] = rows0[1], rows0[0]
    with pytest.raises(ValueError, match="Non-monotonic or duplicate within-shard"):
        validate_pre_judge_eval_shards(eval_bank, within_rev, contract=valid_contract)


def test_item2_immutable_receipt_caller_mutation_and_cross_process_o_excl_lock(
    tmp_path: Path,
) -> None:
    """Caller dict mutation cannot alter cached retry; O_EXCL lock holds across PIDs."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256="a" * 64,
    )
    fman = build_default_wave3_freeze_manifest(eval_bank, five_hashes=five_hashes)
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank, freeze_manifest=fman
    )
    contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        coding_grader=default_deterministic_coding_grader,
    )

    claim_dir = tmp_path / "durable_claim_vol"
    guard = Stage2EvalSplitAccessGuard(bank_sha, claim_dir=claim_dir)
    guard.freeze_stage2_weights("a" * 64)

    first = evaluate_sealed_wave3_arms_consume_once(
        guard,
        eval_bank,
        valid_shards,
        contract=contract,
        live_weights_digest_fn=lambda: "a" * 64,
    )
    assert first["from_idempotent_cache"] is False
    assert first["authorized_sealed_looks"] == 1
    orig_score = first["payload"]["arms"]["hyper_tangent_bf16"]["score"]

    # Astra Attack 2.3: Mutate returned dict in caller memory to 999!
    first["payload"]["arms"]["hyper_tangent_bf16"]["score"] = 999
    retry = evaluate_sealed_wave3_arms_consume_once(
        guard,
        eval_bank,
        valid_shards,
        contract=contract,
        live_weights_digest_fn=lambda: "a" * 64,
    )
    assert retry["from_idempotent_cache"] is True
    assert retry["authorized_sealed_looks"] == 1
    assert retry["payload"]["arms"]["hyper_tangent_bf16"]["score"] == pytest.approx(
        orig_score
    )

    # Separate Python process on shared claim_dir CANNOT take a second fresh look!
    sub_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from model_zoo.muat_lib.flagship1_stage2_8b_harness import (\n"
        "    SealedEvalAccessViolationError,\n"
        "    Stage2EvalSplitAccessGuard,\n"
        ")\n"
        f"cdir = Path({str(claim_dir)!r})\n"
        f"g = Stage2EvalSplitAccessGuard({bank_sha!r}, claim_dir=cdir)\n"
        "g.freeze_stage2_weights('a' * 64)\n"
        "try:\n"
        "    g.request_split('D_eval_sealed', live_weights_sha256='a' * 64)\n"
        "    sys.exit(2)\n"
        "except SealedEvalAccessViolationError:\n"
        "    pass\n"
        "rep = g.execute_consume_once_with_idempotent_cache(\n"
        "    lambda: 'a' * 64,\n"
        "    lambda: {'arms': {'hyper_tangent_bf16': {'score': -1}}},\n"
        ")\n"
        "assert rep['from_idempotent_cache'] is True\n"
        "sc = rep['payload']['arms']['hyper_tangent_bf16']['score']\n"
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

    # Tampering with on-disk receipt bytes fails SHA-256 verification!
    assert guard.cached_receipt_path is not None
    guard.cached_receipt_path.write_bytes(b'{"tampered":true}')
    guard2 = Stage2EvalSplitAccessGuard(bank_sha, claim_dir=claim_dir)
    guard2.freeze_stage2_weights("a" * 64)
    with pytest.raises(SealedEvalAccessViolationError, match="SHA-256 tamper"):
        guard2.execute_consume_once_with_idempotent_cache(
            lambda: "a" * 64, lambda: {"ok": True}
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
    assert STAGE1_EXACT_REPEATED_PANEL_SPEC["cross_scale_comparison_permitted"] is True
    assert (
        STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC["cross_scale_comparison_permitted"] is False
    )

    verify_panel_cross_scale_eligibility(
        STAGE1_EXACT_REPEATED_PANEL_SPEC, for_cross_scale_comparison=True
    )
    with pytest.raises(ValueError, match="cross_scale_comparison_permitted=False"):
        verify_panel_cross_scale_eligibility(
            STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC, for_cross_scale_comparison=True
        )


def test_wave3_strict_hex64_five_hashes_and_consume_once_idempotent_retry() -> None:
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
    guard = Stage2EvalSplitAccessGuard(bank_sha, role_bank_sha256s=role_shas)
    with pytest.raises(Stage2ContractViolationError):
        guard.freeze_stage2_weights("z" * 16)

    live_digest = {"sha": "a" * 64}
    guard.freeze_stage2_weights(live_digest["sha"])

    first = guard.execute_consume_once_with_idempotent_cache(
        lambda: live_digest["sha"],
        lambda: {"score": 0.75},
    )
    assert first["from_idempotent_cache"] is False
    assert first["authorized_sealed_looks"] == 1

    retry = guard.execute_consume_once_with_idempotent_cache(
        lambda: live_digest["sha"],
        lambda: {"score": 0.99},
    )
    assert retry["from_idempotent_cache"] is True
    assert retry["authorized_sealed_looks"] == 1
    assert retry["cached_idempotent_retries"] == 1
    assert retry["payload"]["score"] == pytest.approx(0.75)

    live_digest["sha"] = "b" * 64
    with pytest.raises(SealedEvalAccessViolationError, match="Live weight digest"):
        guard.execute_consume_once_with_idempotent_cache(
            lambda: live_digest["sha"],
            lambda: {"score": 0.0},
        )


def test_wave3_payload_validator_rejects_overcap_neg_missing_and_swapped() -> None:
    """Full 20-arm Wave-3 validator rejects cap>max, neg, non-str, & swapped rows."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gold_sha = compute_gold_test_payload_sha256(eval_bank)
    five_hashes = Stage2FiveHashProvenance(
        p_enc_bank_sha256="1" * 64,
        d_kl_train_bank_sha256="2" * 64,
        d_kl_val_bank_sha256="3" * 64,
        d_eval_sealed_bank_sha256=bank_sha,
        frozen_weights_sha256="4" * 64,
    )
    fman = build_default_wave3_freeze_manifest(eval_bank, five_hashes=five_hashes)
    contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=fman,
        gold_test_payload_sha256=gold_sha,
        coding_grader=default_deterministic_coding_grader,
    )
    valid_shards = build_valid_wave3_arm_shards_fixture(
        eval_bank, freeze_manifest=fman
    )
    assert len(STAGE2_WAVE3_NAMED_ARM_ROSTER) == EXPECTED_20_WAVE3_ARMS
    res = validate_pre_judge_eval_shards(eval_bank, valid_shards, contract=contract)
    assert res["arm_count"] == EXPECTED_20_WAVE3_ARMS

    over_cap = copy.deepcopy(valid_shards)
    over_cap["hyper_tangent_bf16"][0]["rows"][0]["actual_generated_tokens"] = 2048
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, over_cap, contract=contract)

    neg_tok = copy.deepcopy(valid_shards)
    neg_tok["hyper_tangent_bf16"][0]["rows"][0]["actual_generated_tokens"] = -1
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, neg_tok, contract=contract)

    no_resp = copy.deepcopy(valid_shards)
    no_resp["hyper_tangent_bf16"][0]["rows"][0]["response_text"] = None
    with pytest.raises(Stage2ContractViolationError, match="response_text"):
        validate_pre_judge_eval_shards(eval_bank, no_resp, contract=contract)

    bad_bench = copy.deepcopy(valid_shards)
    bad_bench["hyper_tangent_bf16"][0]["rows"][0]["sub_benchmark"] = "GSM8K-64"
    with pytest.raises(Stage2ContractViolationError, match="wrong sub_benchmark"):
        validate_pre_judge_eval_shards(eval_bank, bad_bench, contract=contract)

    swapped = copy.deepcopy(valid_shards)
    r0 = swapped["hyper_tangent_bf16"][0]["rows"][0]
    r1 = swapped["hyper_tangent_bf16"][0]["rows"][1]
    r0["prompt_sha256"], r1["prompt_sha256"] = r1["prompt_sha256"], r0["prompt_sha256"]
    with pytest.raises(Stage2ContractViolationError, match="prompt_sha256 mismatch"):
        validate_pre_judge_eval_shards(eval_bank, swapped, contract=contract)

    extra_arm = dict(valid_shards)
    extra_arm["undeclared_rogue_arm"] = valid_shards["hyper_tangent_bf16"]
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
    assert res["elapsed_sec"] < 1.0
    assert res["subsecond_verified"] is True
