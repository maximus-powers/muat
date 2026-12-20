"""Unit and invariant tests for BehavioralHypernetworkSystem, gauge invariance, and standalone export."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from src.hypernetwork import (
    BehavioralHypernetworkSystem,
    _compute_gauge_invariant_layer_stats,
    export_standalone_checkpoint,
    load_standalone_hypernetwork,
)
from src.probe_atlas import build_stratified_probe_atlas
from src.pure_emission_verifier import (
    assert_cold_emitted_model_purity,
    closed_form_parallelogram_add,
    closed_form_secant_extrapolate,
    verify_capacity_law,
)
from src.subject_zoo import apply_orthogonal_residual_gauge


def _mini_scaled_like_config() -> dict[str, Any]:
    return {
        "regime": "scaled_unit_test",
        "probe_count": 1024,
        "top_k_log_odds": 64,
        "num_latent_slots": 128,
        "slot_dim": 32,
        "total_latent_floats": 4096,
        "num_entity_slots": 64,
        "use_full_rank_base_carrier": True,
        "num_circuit_subspaces": 4,
        "subspace_rank": 32,
        "kv_subspace_rank": 16,
        "vocab_subspace_rank": 16,
        "circuit_ctrl_dim": 12,
        "dynamic_emission_rank": 48,
        "kv_dynamic_emission_rank": 32,
        "vocab_dynamic_emission_rank": 32,
        "entity_associative_channels_per_slot": 2,
        "entity_associative_layers": [2, 3],
        "early_terminal_rank": 16,
        "spectral_energy_coverage": 0.992,
        "radial_trust_multiplier": 1.35,
        "internal_anchor_batch": 2,
        "internal_anchor_seq_len": 6,
        "supported_depths": [2, 4],
        "target_subject_layers": 4,
        "target_subject_hidden_size": 64,
        "target_subject_intermediate_size": 128,
        "target_subject_heads": 4,
        "target_subject_kv_heads": 2,
        "target_subject_vocab_size": 256,
        "seed": 42,
    }


def test_scaled_production_config_satisfies_law_1_floor() -> None:
    """Verify production scaled_hypernetwork.json satisfies |phi| >= 250M and |phi| >= |W|."""
    cfg = json.loads((STUDY_ROOT / "configs" / "scaled_hypernetwork.json").read_text())
    with torch.device("meta"):
        sys_meta = BehavioralHypernetworkSystem(cfg)
        meta = sys_meta.metadata()
    audit = verify_capacity_law(meta, require_scaled=True)
    assert audit["satisfies_scaled_law_1"] is True
    assert int(meta["hypernet_param_count"]) >= 385_133_069
    assert int(meta["hypernet_param_count"]) >= int(meta["subject_param_count"])


def test_stratum_isolation_and_calibrated_trust_envelope() -> None:
    """Verify pure single-stratum circuit slot isolation and R_0 trust envelope behavior."""
    cfg = _mini_scaled_like_config()
    system = BehavioralHypernetworkSystem(cfg)
    system.train(False)

    probes = build_stratified_probe_atlas(max_probes=1024, num_slots=128)
    math_probe_ids = [i for i, p in enumerate(probes) if p.stratum == "arithmetic_math"]
    code_probe_ids = [i for i, p in enumerate(probes) if p.stratum == "python_code"]

    s0 = torch.zeros(1024, 64)
    s_math = s0.clone()
    s_math[math_probe_ids, 0] = 6.0
    s_code = s0.clone()
    s_code[code_probe_ids, 1] = 6.0

    with torch.inference_mode():
        z0 = system.encode_probes(s0)
        zm = system.encode_probes(s_math)
        zc = system.encode_probes(s_code)
        dm = (zm[64:] - z0[64:]).norm(dim=-1)
        dc = (zc[64:] - z0[64:]).norm(dim=-1)
        # Math probe perturbations and Code probe perturbations occupy strictly disjoint slot blocks!
        assert float((dm * dc).sum().item()) == 0.0
        # Non-entity probe changes never leak into entity slots 0..63!
        assert float((zm[:64] - z0[:64]).abs().max().item()) == 0.0

        # Trust envelope preserves exact gain=1 inside R_0 and caps norm <= 1.35 * R_0 outside R_0
        system.get_buffer("ctrl_trust_radius").fill_(2.0)
        inside = torch.tensor([1.2, -0.8] + [0.0] * 10)
        assert torch.allclose(system.apply_calibrated_trust_envelope(inside), inside)
        far_outside = torch.tensor([20.0] + [0.0] * 11)
        capped = system.apply_calibrated_trust_envelope(far_outside)
        assert 2.0 < float(capped.norm().item()) <= 2.7001


def test_gauge_invariant_layer_stats_under_swiglu_permutation_and_rescaling() -> None:
    """Verify prefix layer summary is invariant to BlockGauge channel permutations and rescalings."""
    torch.manual_seed(7)
    raw_state = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(32, 64),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(32, 64),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(64, 64),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64),
        "model.layers.0.mlp.up_proj.weight": torch.randn(128, 64),
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 128),
    }
    gauged = apply_orthogonal_residual_gauge(raw_state, seed=99)

    def _strip(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k.replace("model.layers.0.", ""): v for k, v in d.items()}

    s1 = _compute_gauge_invariant_layer_stats(_strip(raw_state))
    s2 = _compute_gauge_invariant_layer_stats(_strip(gauged))
    assert torch.allclose(s1[1], s2[1], rtol=1e-4, atol=1e-4)
    assert torch.allclose(s1[2], s2[2], rtol=1e-4, atol=1e-4)


def test_standalone_export_reload_multi_depth_and_zero_anchor_invariants(
    tmp_path: Path,
) -> None:
    """Verify cold standalone export/reload, multi-depth dial, and entity slot isolation."""
    cfg = _mini_scaled_like_config()
    torch.manual_seed(11)
    system = BehavioralHypernetworkSystem(cfg)
    system.train(False)

    s_base = torch.randn(1024, 64)
    with torch.inference_mode():
        z_base = system.encode_probes(s_base)
        system.get_buffer("base_latent_origin").copy_(z_base)

    tok_src = tmp_path / "tok_src"
    tok_src.mkdir()
    (tok_src / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    exp_dir = tmp_path / "exported_ckpt"
    export_standalone_checkpoint(system, tok_src, exp_dir)

    with torch.inference_mode():
        bridge = load_standalone_hypernetwork(exp_dir, device=torch.device("cpu"))
        z_b = bridge.encode_probes(s_base)

        m_d2 = bridge.emit_llama_model(z_b, active_depth=2)
        m_d4 = bridge.emit_llama_model(z_b, active_depth=4)
        n2 = assert_cold_emitted_model_purity(m_d2)
        n4 = assert_cold_emitted_model_purity(m_d4)
        assert n4 > n2 > 0

        z_ent_only = z_b.clone()
        z_ent_only[:16] += 0.8
        m_ent = bridge.emit_llama_model(z_ent_only, active_depth=4)
        p_base = dict(m_d4.named_parameters())
        p_ent = dict(m_ent.named_parameters())
        assert torch.allclose(
            p_base["model.layers.0.mlp.down_proj.weight"].float(),
            p_ent["model.layers.0.mlp.down_proj.weight"].float(),
        )

        z_skill = z_b.clone()
        z_skill[64:] += 0.4
        z_sum, _ = closed_form_parallelogram_add(z_b, z_ent_only, z_skill, "unit_sum")
        assert torch.allclose(z_sum[:16], z_ent_only[:16])
        assert torch.allclose(z_sum[64:], z_skill[64:])

        z_sec, _ = closed_form_secant_extrapolate(z_b, z_skill, 1.50, "unit_secant")
        assert z_sec.shape == (128, 32)
