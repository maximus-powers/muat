"""Unit tests for Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness & Eval Prep (v1.1)."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
    FLAGSHIP_8B_ARCH_SPECS,
    PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256,
    PINNED_HISTORICAL_MANIFEST_V1_SHA256,
    RELOAD_LOGIT_ABS_TOL,
    STAGE2_EVAL_SEQ_LEN_BUDGET,
    STAGE2_FP64_MAX_SINGLE_MATRIX_MIB,
    STAGE2_PEAK_VRAM_CEILING_GIB,
    STAGE2_TOTAL_EVAL_ITEMS,
    STAGE2_WAVE3_NAMED_ARM_ROSTER,
    FourArmMergeConfig,
    PreJudgeValidationContract,
    ScratchScopeConfig,
    SealedEvalAccessViolationError,
    ShardedConvertedTrunkScratchScope,
    ShardedExportConfig,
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
    encode_stage2_8b_matrix_descriptors,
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
    verify_four_role_probe_firewall,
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
EXPECTED_4_WAVES = 4
EXPECTED_20_WAVE3_ARMS = 20
EXPECTED_10_BENCHMARKS = 10
EXPECTED_64_HEX_LEN = 64
EXPECTED_8_FALSIFIERS = 8
MAX_CPU_PREP_SUBCAP_USD = 0.40
MIN_DISTINCT_EDIT_SHIFT = 1e-3
MIN_SHARDS_FOR_MULTI = 2
PEAK_HOST_MULTIPLIER_LIMIT = 2.0


def test_historical_v1_artifacts_sha256_immutability() -> None:
    """Historical v1.0 manifest and CPU receipt remain 100% byte-for-byte unchanged."""
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    man_v1 = m6_dir / "flagship1_stage2_8b_manifest_v1.json"
    rec_v1 = m6_dir / "flagship1_stage2_8b_cpu_receipt_v1.json"
    assert man_v1.exists()
    assert rec_v1.exists()
    assert (
        hashlib.sha256(man_v1.read_bytes()).hexdigest()
        == PINNED_HISTORICAL_MANIFEST_V1_SHA256
    )
    assert (
        hashlib.sha256(rec_v1.read_bytes()).hexdigest()
        == PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256
    )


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


def test_all_59_manifest_models_explicit_head_dim_and_vram_under_38gib() -> None:
    """All 59 census models (including Qwen3-4B & OLMo2) pass descriptors & <=38 GiB."""
    man_v1 = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "flagship1_stage2_8b_manifest_v1.json"
    )
    raw_models = json.loads(man_v1.read_text(encoding="utf-8"))[
        "full_weight_3b_8b_models"
    ]
    assert len(raw_models) == EXPECTED_59_MODELS

    specs: list[Stage2ArchSpec] = []
    total_descriptors = 0
    for rec in raw_models:
        aug = dict(rec)
        if aug["repo_id"].startswith("Qwen/Qwen3-4B"):
            aug["head_dim"] = EXPECTED_QWEN3_4B_HEAD_DIM
        sp = build_arch_spec_from_model_record(aug)
        specs.append(sp)
        d_res = encode_stage2_8b_matrix_descriptors(sp)
        assert d_res["zero_saturation_verified"] is True
        total_descriptors += int(d_res["descriptor_count"])

    assert total_descriptors == EXPECTED_12936_CANONICAL_MATRICES
    vram_plan = compute_stage2_8b_vram_and_throughput_plan(specs)
    assert vram_plan["models_evaluated_count"] == EXPECTED_59_MODELS
    assert vram_plan["worst_case_peak_vram_gib"] <= STAGE2_PEAK_VRAM_CEILING_GIB
    assert "olmo2" in vram_plan["per_family_peak_vram_gib"]
    olmo_peak = vram_plan["per_family_peak_vram_gib"]["olmo2"]["peak_vram_gib"]
    assert olmo_peak <= STAGE2_PEAK_VRAM_CEILING_GIB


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


def test_streamed_writer_rejects_nan_tensor(tmp_path: Path) -> None:
    """StreamedSafetensorsShardWriter rejects non-finite NaN tensors fail-closed."""
    writer = StreamedSafetensorsShardWriter(
        tmp_path / "nan_sink", max_shard_bytes=4096
    )
    bad = torch.ones((8, 8), dtype=torch.bfloat16)
    bad[0, 0] = float("nan")
    with pytest.raises(Stage2ContractViolationError, match="Non-finite"):
        writer.add_tensor("model.layers.0.self_attn.q_proj.weight", bad)


def test_single_model_streaming_and_disk_sinks_peak_live_tensor_footprint(
    tmp_path: Path,
) -> None:
    """1-model-at-a-time conversion & 4-arm disk streaming prevent multi-trunk RAM."""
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
        # Peak across 3 sequential conversions stays < 2x single model (never 3x!)
        assert (
            peak_conversion_delta["bytes"]
            < PEAK_HOST_MULTIPLIER_LIMIT * single_model_bytes
        )
        # All 3 nn.Modules were freed immediately after shard flush!
        assert after_conversion_delta < single_model_bytes

        svd_res = stream_fp64_balanced_svd_factors(
            sc_b,
            sc_s1,
            rank=16,
            output_dir=tmp_path / "svd_out",
            max_shard_bytes=131072,
        )
        assert svd_res["streamed_to_disk"] is True
        assert len(svd_res["factors"]) == 0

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
            disk_merges["peak_combined_writer_buffer_bytes"]
            < PEAK_HOST_MULTIPLIER_LIMIT * single_model_bytes
        )
        assert peak_after_merge_delta < single_model_bytes


def test_a100_and_h100_vram_seq2048_and_dual_budget_bounds() -> None:
    """All 8 flagship specs (incl. OLMo2 @ seq_len=2048) fit <= 38 GiB."""
    plan = compute_stage2_8b_vram_and_throughput_plan()
    assert plan["config"]["eval_seq_len"] == STAGE2_EVAL_SEQ_LEN_BUDGET
    assert plan["worst_case_peak_vram_gib"] <= STAGE2_PEAK_VRAM_CEILING_GIB
    assert len(plan["per_model_plans"]) == EXPECTED_8_SPECS
    assert "olmo2" in plan["per_family_peak_vram_gib"]

    proposal = plan["budget_proposal_for_max_gate"]
    assert proposal["current_stage2_gpu_authority_usd"] == 0.0
    assert (
        proposal["a100_80gb_hard_worst_case_decorator_reservation_bound_usd"]
        > proposal["a100_80gb_projected_metered_cost_usd"]
    )
    assert (
        proposal["h100_80gb_hard_worst_case_decorator_reservation_bound_usd"]
        > proposal["h100_80gb_projected_metered_cost_usd"]
    )
    assert len(proposal["waves"]) == EXPECTED_4_WAVES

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
    assert (
        regimes["high_norm_saturation_stress_test"]["regime_label"]
        == "high_norm_saturation_stress_test"
    )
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
def test_edited_standalone_sharded_bf16_and_offline_tokenizer_reload_parity(
    tmp_path: Path,
    model_type: str,
) -> None:
    """Edited (W_0 + B_bal @ A_bal) sharded BF16 + offline tokenizer reload parity."""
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

    reloaded = AutoModelForCausalLM.from_pretrained(
        exp_dir, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
    ).eval()
    with torch.no_grad():
        rel_logits = reloaded(input_ids=probe_ids).logits.to(torch.float32)
    shift_vs_w0 = float((rel_logits - unedited_logits).abs().max().item())
    assert shift_vs_w0 > MIN_DISTINCT_EDIT_SHIFT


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

    # Mutated live weights on retry MUST fail closed!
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
    contract = PreJudgeValidationContract(
        five_hashes=five_hashes,
        gold_test_payload_sha256=gold_sha,
    )
    valid_shards = build_valid_wave3_arm_shards_fixture(eval_bank)
    assert len(STAGE2_WAVE3_NAMED_ARM_ROSTER) == EXPECTED_20_WAVE3_ARMS
    res = validate_pre_judge_eval_shards(eval_bank, valid_shards, contract=contract)
    assert res["arm_count"] == EXPECTED_20_WAVE3_ARMS

    # 1. Over-cap 2048 > declared_cap rejected
    over_cap = build_valid_wave3_arm_shards_fixture(eval_bank)
    over_cap["hyper_tangent_bf16"][0]["rows"][0]["actual_generated_tokens"] = 2048
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, over_cap, contract=contract)

    # 2. Negative token count rejected
    neg_tok = build_valid_wave3_arm_shards_fixture(eval_bank)
    neg_tok["hyper_tangent_bf16"][0]["rows"][0]["actual_generated_tokens"] = -1
    with pytest.raises(Stage2ContractViolationError, match="token cap breach"):
        validate_pre_judge_eval_shards(eval_bank, neg_tok, contract=contract)

    # 3. Missing / non-str response_text rejected
    no_resp = build_valid_wave3_arm_shards_fixture(eval_bank)
    no_resp["hyper_tangent_bf16"][0]["rows"][0]["response_text"] = None
    with pytest.raises(Stage2ContractViolationError, match="response_text"):
        validate_pre_judge_eval_shards(eval_bank, no_resp, contract=contract)

    # 4. Wrong sub_benchmark label rejected
    bad_bench = build_valid_wave3_arm_shards_fixture(eval_bank)
    bad_bench["hyper_tangent_bf16"][0]["rows"][0]["sub_benchmark"] = "GSM8K-64"
    with pytest.raises(Stage2ContractViolationError, match="wrong sub_benchmark"):
        validate_pre_judge_eval_shards(eval_bank, bad_bench, contract=contract)

    # 5. Reversed/swapped (item_id, prompt_sha256) responses rejected
    swapped = build_valid_wave3_arm_shards_fixture(eval_bank)
    r0 = swapped["hyper_tangent_bf16"][0]["rows"][0]
    r1 = swapped["hyper_tangent_bf16"][0]["rows"][1]
    r0["prompt_sha256"], r1["prompt_sha256"] = r1["prompt_sha256"], r0["prompt_sha256"]
    with pytest.raises(Stage2ContractViolationError, match="prompt_sha256 mismatch"):
        validate_pre_judge_eval_shards(eval_bank, swapped, contract=contract)

    # 6. Extra undeclared arm or missing arm rejected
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
        max_new_tokens=512,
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

    # 8-word n-gram substring leak into D_kl_train is caught by firewall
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
    """Exact per-cap bucketing has 0 overages across [256, 512, 768, 1024]."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()

    def gen_fn(batch: list[Mapping[str, Any]], cap: int) -> list[dict[str, Any]]:
        return [
            {
                "actual_generated_tokens": cap,
                "item_id": str(r["item_id"]),
                "prompt_sha256": str(r["prompt_sha256"]),
                "response_text": f"ans_{r['item_id']}",
            }
            for r in batch
        ]

    for bsz in (16, 24):
        out = run_exact_cap_bucketed_generation(eval_bank, gen_fn, batch_size=bsz)
        assert out["overage_count"] == 0
        assert out["total_rows"] == STAGE2_TOTAL_EVAL_ITEMS
        assert out["distinct_cap_buckets"] == [256, 512, 768, 1024]


def test_ast_zero_gpu_and_zero_upload_gate_on_live_prep_script() -> None:
    """Live Modal prep driver passes hard AST 0-GPU and 0-HF-upload security gate."""
    prep_script = (
        REPO_ROOT / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    res = verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(prep_script)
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
