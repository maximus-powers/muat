from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from weight_decoding.basisbank_hypernetwork import (
    BasisBankConfig,
    BasisBankHypernetwork,
    apply_zero_dc_wire_tomographic_lexical_init,
    evaluate_emitted_llama_state_dict_logits,
    fit_tomographic_lexical_svd,
    verify_basisbank_emission_parity,
)


def test_basisbank_config_compression_ratio_from_json() -> None:
    cfg_raw = json.loads(
        (Path(__file__).parents[1] / "configs/basisbank_hypernetwork.json").read_text()
    )
    small_cfg = BasisBankConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        lexical_rank=8,
        num_templates=4,
        template_subrank=4,
        coord_dim=8,
        controller_dim=16,
        rope_theta=float(cfg_raw["rope_theta"]),
        init_seed=1234,
    )
    assert small_cfg.head_dim == 8
    assert small_cfg.total_spectral_modes == 16
    llama_dict = small_cfg.llama_config_dict()
    assert llama_dict["architectures"] == ["LlamaForCausalLM"]
    assert llama_dict["tie_word_embeddings"] is False


def test_zero_dc_wire_tomographic_svd_and_standalone_emission_parity() -> None:
    cfg = BasisBankConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        lexical_rank=12,
        num_templates=4,
        template_subrank=4,
        coord_dim=6,
        controller_dim=16,
        init_seed=20261219,
    )
    gen = torch.Generator(device="cpu").manual_seed(77)
    true_prior = torch.linspace(-1.5, 1.5, cfg.vocab_size, dtype=torch.float32)
    low_rank_factors = torch.randn((cfg.vocab_size, 5), generator=gen)
    probe_batches = [
        true_prior.unsqueeze(0)
        + torch.randn((96, 5), generator=gen) @ low_rank_factors.T
        + 0.02 * torch.randn((96, cfg.vocab_size), generator=gen)
        for _ in range(3)
    ]

    tomo = fit_tomographic_lexical_svd(
        probe_batches, lexical_rank=cfg.lexical_rank, sketch_oversampling=8, seed=99
    )
    assert tomo.probe_positions == 288
    assert tomo.whitened_basis.shape == (cfg.vocab_size, cfg.lexical_rank - 1)
    assert tomo.unigram_mean_prior.shape == (cfg.vocab_size,)

    centered_prior = true_prior - true_prior.mean()
    prior_cos = float(
        torch.nn.functional.cosine_similarity(
            tomo.unigram_mean_prior.unsqueeze(0), centered_prior.unsqueeze(0)
        ).item()
    )
    assert prior_cos > 0.995
    orth_dot = torch.abs(tomo.unigram_mean_prior @ tomo.whitened_basis).max().item()
    assert orth_dot < 1e-4

    hyper = BasisBankHypernetwork(cfg)
    applied = apply_zero_dc_wire_tomographic_lexical_init(hyper, tomo)
    assert applied.input_dc_row_frobenius == 0.0
    assert hyper.lexical_bank.vocab_freq_scale.requires_grad is False
    assert hyper.lexical_bank.freq_dir.requires_grad is False

    # Changing the DC unigram column of u_vocab must not alter input token embeddings
    z_coord = torch.randn(cfg.coord_dim, generator=gen)
    input_ids = torch.tensor([[1, 7, 19, 42, 63, 5]], dtype=torch.long)
    emb_before, out_before = hyper.lexical_bank.emit_embeddings(z_coord)
    with torch.no_grad():
        hyper.lexical_bank.u_vocab[:, cfg.lexical_rank - 1].mul_(2.5)
    emb_after, out_after = hyper.lexical_bank.emit_embeddings(z_coord)
    torch.testing.assert_close(emb_before, emb_after, atol=0.0, rtol=0.0)
    assert not torch.allclose(out_before, out_after)

    report_a = verify_basisbank_emission_parity(
        hyper, z_coord, input_ids, atol=1e-4, min_cosine=0.999999
    )
    assert report_a.parity_verified is True
    assert report_a.max_abs_logit_diff < 1e-4
    assert report_a.logit_cosine == pytest.approx(1.0, abs=1e-6)
    assert report_a.compression_ratio > 1.0

    # Deterministic re-instantiation produces identical SHA-256 digests
    hyper_b = BasisBankHypernetwork(cfg)
    apply_zero_dc_wire_tomographic_lexical_init(hyper_b, tomo)
    with torch.no_grad():
        hyper_b.lexical_bank.u_vocab[:, cfg.lexical_rank - 1].mul_(2.5)
    report_b = verify_basisbank_emission_parity(hyper_b, z_coord, input_ids)
    assert report_a.hypernetwork_sha256 == report_b.hypernetwork_sha256
    assert report_a.state_dict_sha256 == report_b.state_dict_sha256

    # Distinct behavioral coordinates z produce distinct emitted circuit matrices
    with torch.no_grad():
        hyper._alpha_z_proj["q_proj"].weight.fill_(0.25)
    sd_z1 = hyper.emit_llama_state_dict(z_coord)
    sd_z2 = hyper.emit_llama_state_dict(-z_coord)
    logits_z1 = evaluate_emitted_llama_state_dict_logits(sd_z1, cfg, input_ids)
    logits_z2 = evaluate_emitted_llama_state_dict_logits(sd_z2, cfg, input_ids)
    assert not torch.allclose(
        sd_z1["model.layers.0.self_attn.q_proj.weight"],
        sd_z2["model.layers.0.self_attn.q_proj.weight"],
    )
    assert not torch.allclose(logits_z1, logits_z2)
