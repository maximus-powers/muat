"""Unit tests for Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness & Eval Prep."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
    FLAGSHIP_8B_ARCH_SPECS,
    STAGE2_FP64_MAX_SINGLE_MATRIX_MIB,
    STAGE2_TOTAL_EVAL_ITEMS,
    SealedEvalAccessViolationError,
    ShardedConvertedTrunkScratchScope,
    Stage2ArchSpec,
    Stage2ContractViolationError,
    Stage2EvalSplitAccessGuard,
    build_compact_synthetic_causal_lm,
    build_stage2_aa_mirror_eval_bank_skeleton,
    build_stage2_lineage_components_and_lofo_folds,
    compare_int8_unmerged_adapter_vs_fixed_scale_merged,
    compute_eval_bank_sha256,
    compute_single_matrix_fp64_mib,
    compute_stage2_8b_vram_and_throughput_plan,
    encode_stage2_8b_matrix_descriptors,
    export_and_verify_standalone_sharded_bf16_checkpoint,
    quantize_per_channel_symmetric_int8,
    run_exact_cap_bucketed_generation,
    run_stage2_8b_red_team_falsifiers,
    serialize_stage2_aa_mirror_spec,
    stream_four_arm_merges,
    stream_fp64_balanced_svd_factors,
    validate_pre_judge_eval_shards,
    verify_four_role_probe_firewall,
    verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload,
    verify_zero_cross_fold_lineage_edges,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_union_find_lineage_components_and_zero_cross_fold_leakage() -> None:
    """Lineage-linked ancestors & fine-tunes stay in one LOFO fold with 0 leaks."""
    models = [
        {
            "repo_id": "Qwen/Qwen2.5-7B",
            "model_type": "qwen2",
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "base_model_ancestors": [],
        },
        {
            "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "model_type": "qwen2",
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "base_model_ancestors": ["Qwen/Qwen2.5-7B"],
        },
        {
            "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            "model_type": "qwen2",
            "family_group": "qwen2_5",
            "lineage_root": "Qwen/Qwen2.5-7B",
            "base_model_ancestors": ["Qwen/Qwen2.5-Math-7B"],
        },
        {
            "repo_id": "Qwen/Qwen3-8B",
            "model_type": "qwen3",
            "family_group": "qwen3",
            "lineage_root": "Qwen/Qwen3-8B-Base",
            "base_model_ancestors": ["Qwen/Qwen3-8B-Base"],
        },
        {
            "repo_id": "Qwen/Qwen3-8B-Base",
            "model_type": "qwen3",
            "family_group": "qwen3",
            "lineage_root": "Qwen/Qwen3-8B-Base",
            "base_model_ancestors": [],
        },
        {
            "repo_id": "allenai/OLMo-2-1124-7B",
            "model_type": "olmo2",
            "family_group": "olmo2",
            "lineage_root": "allenai/OLMo-2-1124-7B",
            "base_model_ancestors": [],
        },
        {
            "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
            "model_type": "olmo2",
            "family_group": "olmo2",
            "lineage_root": "allenai/OLMo-2-1124-7B",
            "base_model_ancestors": ["allenai/OLMo-2-1124-7B"],
        },
    ]
    res = build_stage2_lineage_components_and_lofo_folds(models)
    assert res["num_components"] == 3
    assert res["num_lofo_folds"] == 3
    assert res["leakage_audit"]["cross_fold_edge_count"] == 0
    assert res["leakage_audit"]["split_component_count"] == 0
    assert res["leakage_audit"]["zero_cross_fold_leakage_verified"] is True
    folds = res["fold_assignments"]
    assert (
        folds["Qwen/Qwen2.5-7B"]
        == folds["Qwen/Qwen2.5-Coder-7B-Instruct"]
        == folds["deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"]
    )
    assert folds["Qwen/Qwen3-8B"] == folds["Qwen/Qwen3-8B-Base"]
    assert folds["Qwen/Qwen3-8B"] != folds["Qwen/Qwen2.5-7B"]


def test_cross_fold_lineage_leakage_fails_closed() -> None:
    """Splitting a parent-child pair across LOFO folds raises fail-closed."""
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
    ("model_type", "num_layers", "expected_trunk_count", "expected_qk_norm_count"),
    [
        ("qwen3", 36, 252, 72),
        ("qwen2", 28, 196, 0),
        ("llama", 32, 224, 0),
    ],
)
def test_sharded_converted_trunk_exact_8b_layer_counts(
    tmp_path: Path,
    model_type: str,
    num_layers: int,
    expected_trunk_count: int,
    expected_qk_norm_count: int,
) -> None:
    """Multi-shard trunk streamer matches 252/196/224 projections + cleanup."""
    model = build_compact_synthetic_causal_lm(
        model_type,
        num_hidden_layers=num_layers,
        hidden_size=16,
        intermediate_size=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        seed=7,
    )
    qk_norm_keys = [
        k
        for k in model.state_dict()
        if k.endswith(".self_attn.q_norm.weight")
        or k.endswith(".self_attn.k_norm.weight")
    ]
    assert len(qk_norm_keys) == expected_qk_norm_count

    scratch_dir = tmp_path / f"scratch_{model_type}"
    with ShardedConvertedTrunkScratchScope(
        model,
        scratch_dir,
        num_hidden_layers=num_layers,
        max_shard_bytes=32768,
        scope_label=model_type,
    ) as scope:
        meta = scope.validate_weight_map()
        assert meta["canonical_trunk_count"] == expected_trunk_count
        assert meta["shard_count"] >= 2
        assert meta["verified_1to1_bijection"] is True
        streamed_keys = [k for k, _ in scope.stream_trunk_matrices()]
        assert len(streamed_keys) == expected_trunk_count

    assert not scratch_dir.exists()


def test_sharded_converted_trunk_fails_closed_on_drift_and_cleans_on_exc(
    tmp_path: Path,
) -> None:
    """Missing key, shape drift, and exception cleanup all enforce strict invariants."""
    m_base = build_compact_synthetic_causal_lm(
        "qwen2", num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=11
    )
    m_wide = build_compact_synthetic_causal_lm(
        "qwen2", num_hidden_layers=4, hidden_size=16, intermediate_size=32, seed=12
    )
    d_base = tmp_path / "base"
    d_wide = tmp_path / "wide"
    with (
        ShardedConvertedTrunkScratchScope(
            m_base, d_base, num_hidden_layers=4, max_shard_bytes=8192
        ) as sc_base,
        ShardedConvertedTrunkScratchScope(
            m_wide, d_wide, num_hidden_layers=4, max_shard_bytes=8192
        ) as sc_wide,
    ):
        with pytest.raises(Stage2ContractViolationError, match="Shape drift"):
            sc_wide.validate_weight_map(expected_shapes=sc_base.shapes_map)

        doc = json.loads(sc_base.index_path.read_text(encoding="utf-8"))
        k0 = next(iter(doc["weight_map"]))
        del doc["weight_map"][k0]
        sc_base.index_path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(Stage2ContractViolationError, match="bijection breach"):
            sc_base.validate_weight_map()

    assert not d_base.exists()
    assert not d_wide.exists()

    d_exc = tmp_path / "exc_dir"
    with (
        pytest.raises(RuntimeError, match="boom"),
        ShardedConvertedTrunkScratchScope(
            m_base, d_exc, num_hidden_layers=4, max_shard_bytes=8192
        ),
    ):
        raise RuntimeError("boom")
    assert not d_exc.exists()


def test_stream_fp64_balanced_svd_and_four_arm_merges(tmp_path: Path) -> None:
    """FP64 balanced SVD and all 4 merge arms run cleanly 1 matrix at a time."""
    assert compute_single_matrix_fp64_mib(18944, 4096) == (
        STAGE2_FP64_MAX_SINGLE_MATRIX_MIB
    )
    m_base = build_compact_synthetic_causal_lm(
        "qwen3", num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=100
    )
    m_s1 = build_compact_synthetic_causal_lm(
        "qwen3", num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=101
    )
    m_s2 = build_compact_synthetic_causal_lm(
        "qwen3", num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=102
    )

    with (
        ShardedConvertedTrunkScratchScope(
            m_base, tmp_path / "b", num_hidden_layers=4, max_shard_bytes=8192,
            max_active_scopes=3,
        ) as sc_b,
        ShardedConvertedTrunkScratchScope(
            m_s1, tmp_path / "s1", num_hidden_layers=4, max_shard_bytes=8192,
            max_active_scopes=3,
        ) as sc_s1,
        ShardedConvertedTrunkScratchScope(
            m_s2, tmp_path / "s2", num_hidden_layers=4, max_shard_bytes=8192,
            max_active_scopes=3,
        ) as sc_s2,
    ):
        svd_res = stream_fp64_balanced_svd_factors(sc_b, sc_s1, rank=16)
        assert svd_res["matrices_processed"] == 28
        assert svd_res["max_rel_recon_err"] < 0.02

        merged = stream_four_arm_merges(sc_b, [sc_s1, sc_s2], rank=8)
        assert set(merged.keys()) == {
            "task_arithmetic",
            "ties",
            "dare_ties",
            "naive_factor_avg",
        }
        for arm_dict in merged.values():
            assert len(arm_dict) == 28
            for t in arm_dict.values():
                assert t.dtype == torch.bfloat16
                assert torch.isfinite(t.to(torch.float32)).all()


def test_a100_and_h100_vram_microbatch_and_budget_planner() -> None:
    """All 3 flagship 7B-8B architectures fit <= 48 GiB with >30 GiB headroom."""
    plan = compute_stage2_8b_vram_and_throughput_plan()
    assert plan["worst_case_peak_vram_gib"] <= 48.0
    assert plan["worst_case_headroom_gib"] > 30.0
    assert plan["worst_case_logit_slab_gib"] <= 2.40
    assert plan["envelope_18944x4096_fp64_mib"] == 592.0
    assert len(plan["per_model_plans"]) == 3
    proposal = plan["budget_proposal_for_max_gate"]
    assert proposal["a100_80gb_gpu_rate_usd_per_hr"] == 2.50
    assert proposal["h100_80gb_gpu_rate_usd_per_hr"] == 3.95
    assert proposal["a100_80gb_projected_total_usd"] > 0.0
    assert proposal["h100_80gb_projected_total_usd"] > 0.0
    assert len(proposal["waves"]) == 4

    with pytest.raises(Stage2ContractViolationError, match="logit slab"):
        compute_stage2_8b_vram_and_throughput_plan(
            sensing_micro_batch_size=16, sensing_seq_len=1024
        )


def test_per_channel_symmetric_int8_unmerged_adapter_vs_fixed_scale_merged() -> None:
    """INT8 quantization bounds hold and unmerged INT8+BF16 beats fixed-scale merge."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)
    w_base = torch.randn((48, 48), generator=gen) * 0.04
    w_q, scales = quantize_per_channel_symmetric_int8(w_base)
    assert w_q.dtype == torch.int8
    assert int(w_q.abs().max().item()) <= 127
    assert (scales > 0).all()

    b_bal = torch.randn((48, 4), generator=gen) * 0.35
    a_bal = torch.randn((4, 48), generator=gen) * 0.35
    x_probe = torch.randn((12, 48), generator=gen)
    cmp_res = compare_int8_unmerged_adapter_vs_fixed_scale_merged(
        w_base, b_bal, a_bal, x_probe
    )
    assert cmp_res["unmerged_beats_fixed_scale_merged"] is True
    assert cmp_res["clipped_fraction_in_fixed_scale_merge"] > 0.05


def test_hyper_tangent_8b_descriptors_zero_saturation() -> None:
    """Zero saturation across Qwen3-8B (252), Qwen2.5-7B (196), Llama-3.1-8B (224)."""
    expected_counts = {"Qwen3-8B": 252, "Qwen2.5-7B": 196, "Llama-3.1-8B": 224}
    for sp in FLAGSHIP_8B_ARCH_SPECS:
        res = encode_stage2_8b_matrix_descriptors(sp)
        assert res["descriptor_count"] == expected_counts[sp.name]
        assert res["saturated_count"] == 0
        assert res["zero_saturation_verified"] is True

    # Falcon3-7B upper envelope d_ff = 23040 also passes with 0 saturation
    falcon_spec = Stage2ArchSpec(
        name="Falcon3-7B",
        repo_id="tiiuae/Falcon3-7B-Base",
        model_type="llama",
        family_group="falcon3",
        unique_params=7_455_550_464,
        num_hidden_layers=28,
        hidden_size=3072,
        intermediate_size=23040,
        num_attention_heads=12,
        num_key_value_heads=4,
        vocab_size=131072,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
    )
    assert encode_stage2_8b_matrix_descriptors(falcon_spec)["saturated_count"] == 0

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
def test_standalone_sharded_bf16_export_and_reload_parity(
    tmp_path: Path,
    model_type: str,
) -> None:
    """Sharded BF16 export + chunked SHA-256 + AutoModel reload has exact parity."""
    model = build_compact_synthetic_causal_lm(
        model_type,
        num_hidden_layers=6,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        seed=303,
    )
    test_ids = torch.tensor([[1, 5, 17, 42, 99]], dtype=torch.long)
    res = export_and_verify_standalone_sharded_bf16_checkpoint(
        model,
        tmp_path / f"export_{model_type}",
        max_shard_size="50KB",
        chunk_bytes=64 * 1024 * 1024,
        test_input_ids=test_ids,
        require_multi_shard=True,
    )
    assert res["shard_count"] >= 2
    assert res["has_sharded_index"] is True
    assert res["max_weight_abs_diff"] == 0.0
    assert res["max_logit_abs_diff"] <= 1e-5
    assert res["reload_parity_verified"] is True


def test_locked_640_aa_mirror_spec_4role_firewall_and_sealed_guard() -> None:
    """640-item 4-pillar AA-Mirror spec, 4-role firewall, and 1-shot sealed lock."""
    spec = serialize_stage2_aa_mirror_spec()
    assert spec["total_items"] == STAGE2_TOTAL_EVAL_ITEMS == 640
    assert spec["num_benchmarks"] == 10
    assert sum(spec["pillar_weights"].values()) == pytest.approx(1.0)

    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    assert len(eval_bank) == 640
    bank_sha = compute_eval_bank_sha256(eval_bank)
    assert len(bank_sha) == 64

    fw = verify_four_role_probe_firewall(
        {
            "P_enc": [{"item_id": "penc_0", "prompt": "anchor probe 0"}],
            "D_kl_train": [{"item_id": "klt_0", "prompt": "kl train probe 0"}],
            "D_kl_val": [{"item_id": "klv_0", "prompt": "kl val probe 0"}],
            "D_eval_sealed": eval_bank,
        }
    )
    assert fw["zero_contamination_verified"] is True

    guard = Stage2EvalSplitAccessGuard(bank_sha)
    assert guard.request_split("P_enc")["authorized"] is True
    with pytest.raises(SealedEvalAccessViolationError):
        guard.request_split("D_eval_sealed")
    guard.freeze_stage2_weights("a" * 64)
    first_read = guard.request_split("D_eval_sealed")
    assert first_read["authorized"] is True
    with pytest.raises(SealedEvalAccessViolationError):
        guard.request_split("D_eval_sealed")


def test_exact_cap_bucketed_generation_and_pre_judge_validator() -> None:
    """Exact per-cap bucketing has 0 overages & pre-judge enforces 640 bijection."""
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)

    def gen_fn(batch: list[Mapping[str, Any]], cap: int) -> list[dict[str, Any]]:
        return [
            {"generated_tokens": cap, "output_text": f"ans_{r['item_id']}"}
            for r in batch
        ]

    for bsz in (16, 24):
        out = run_exact_cap_bucketed_generation(eval_bank, gen_fn, batch_size=bsz)
        assert out["overage_count"] == 0
        assert out["total_rows"] == 640
        assert out["distinct_cap_buckets"] == [256, 512, 768, 1024]

    shard_a = {"eval_bank_sha256": bank_sha, "rows": eval_bank[:320]}
    shard_b = {"eval_bank_sha256": bank_sha, "rows": eval_bank[320:]}
    val = validate_pre_judge_eval_shards(
        eval_bank,
        {
            "base_reference": [shard_a, shard_b],
            "specialist_reference": [shard_a, shard_b],
            "candidate_arm": [shard_a, shard_b],
        },
    )
    assert val["total_items_verified"] == 640
    assert val["zero_silent_reference_omissions"] is True

    # Missing specialist_reference fails closed
    with pytest.raises(Stage2ContractViolationError, match="omitted"):
        validate_pre_judge_eval_shards(
            eval_bank,
            {
                "base_reference": [shard_a, shard_b],
                "candidate_arm": [shard_a, shard_b],
            },
        )


def test_ast_zero_gpu_and_zero_upload_gate_on_live_prep_script() -> None:
    """Live Modal prep driver passes hard AST 0-GPU and 0-HF-upload security gate."""
    prep_script = (
        REPO_ROOT / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    res = verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(prep_script)
    assert res["gpu_kwargs_detected"] == 0
    assert res["hf_upload_calls_detected"] == 0
    assert res["modal_volume_mounts_detected"] == 0
    assert res["worst_case_cpu_reservation_usd"] <= 0.25
    assert res["zero_gpu_and_zero_upload_verified"] is True


def test_subsecond_red_team_falsifiers_f1_to_f8(tmp_path: Path) -> None:
    """All 8 Red-Team Falsifiers (F1..F8) pass in < 1.0s on CPU."""
    res = run_stage2_8b_red_team_falsifiers(tmp_path / "falsifiers")
    assert res["all_falsifiers_passed"] is True
    assert res["num_falsifiers"] == 8
    assert res["elapsed_sec"] < 1.0
    assert res["subsecond_verified"] is True
