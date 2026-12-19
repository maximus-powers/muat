from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.ssm_to_transformer_compiler import (
    calibrate_phase_preserving_soft_teacher_kl,
    decompose_ssm_layer_deltas,
    diagnose_rectangular_singular_spectrum,
    extract_selective_ssm_qk_svd,
    fit_covariance_bayesian_projection,
    fit_long_horizon_rope_fourier_bias,
    synthesize_ssm_rotary_attention_kernels,
)


def _apply_half_split_rope(vec: Tensor, pos: int, rope_theta: float) -> Tensor:
    head_dim = int(vec.numel())
    half = head_dim // 2
    plane_idx = torch.arange(0, head_dim, 2, dtype=torch.float64)
    freqs = 1.0 / (rope_theta ** (plane_idx / float(head_dim)))
    angles = float(pos) * freqs
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    v = vec.double()
    x1 = v[:half]
    x2 = v[half:]
    return torch.cat((x1 * cos_a - x2 * sin_a, x2 * cos_a + x1 * sin_a), dim=0)


def test_one_to_one_layer_delta_decomposition() -> None:
    gen = torch.Generator(device="cpu").manual_seed(101)
    h0 = torch.randn((8, 16, 24), generator=gen, dtype=torch.float64)
    d0 = 0.25 * torch.randn((8, 16, 24), generator=gen, dtype=torch.float64)
    d1 = 0.25 * torch.randn((8, 16, 24), generator=gen, dtype=torch.float64)
    ssm_states = (h0, h0 + d0, h0 + d0 + d1)

    student_states = (h0, h0 + 0.95 * d0, h0 + d0 + 0.95 * d1)
    decomp = decompose_ssm_layer_deltas(
        ssm_states, student_trajectory=student_states, blocks_per_layer=1
    )
    assert decomp.is_one_to_one is True
    assert decomp.student_layer_count == 2
    assert len(decomp.target_deltas) == 2
    torch.testing.assert_close(decomp.target_deltas[0], d0)
    assert all(score > 0.98 for score in decomp.delta_r2_scores)
    assert all(cos > 0.99 for cos in decomp.state_cosines)


def test_long_horizon_1024_rope_fourier_and_ssm_kernel_synthesis() -> None:
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/ssm_to_transformer_compiler.json"
        ).read_text()
    )
    max_lag = int(config["max_fit_lag"])
    head_dim = int(config["head_dim"])
    n_pos_pairs = int(config["n_pos_pairs"])
    rope_theta = float(config["rope_theta"])
    assert max_lag == 1024

    lags = torch.arange(max_lag, dtype=torch.float64)
    tgt_decay = (-0.015 * (lags - 1.0).clamp_min(0.0)).clamp_min(-9.0)
    tgt_decay[0] = -7.5
    bq_dec, bk_dec = fit_long_horizon_rope_fourier_bias(
        tgt_decay,
        head_dim=head_dim,
        n_pos_pairs=n_pos_pairs,
        rope_theta=rope_theta,
        ridge=float(config["fourier_ridge"]),
    )
    for delta in (0, 1, 10, 50, 200, 500, 900):
        s_600 = float(
            (
                _apply_half_split_rope(bq_dec, 950, rope_theta)
                * _apply_half_split_rope(bk_dec, 950 - delta, rope_theta)
            ).sum()
        ) / math.sqrt(head_dim)
        s_ref = float(
            (
                _apply_half_split_rope(bq_dec, 910, rope_theta)
                * _apply_half_split_rope(bk_dec, 910 - delta, rope_theta)
            ).sum()
        ) / math.sqrt(head_dim)
        assert s_600 == pytest.approx(s_ref, abs=1e-12)

    q_dec = _apply_half_split_rope(bq_dec, 700, rope_theta)
    dec_0 = float(
        (q_dec * _apply_half_split_rope(bk_dec, 700, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    dec_10 = float(
        (q_dec * _apply_half_split_rope(bk_dec, 690, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    dec_200 = float(
        (q_dec * _apply_half_split_rope(bk_dec, 500, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    dec_500 = float(
        (q_dec * _apply_half_split_rope(bk_dec, 200, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    assert dec_10 > dec_0 + 1.0
    assert dec_10 > dec_200 + 2.0
    assert dec_200 > dec_500 + 4.0

    tgt_shift = torch.full((max_lag,), -7.5, dtype=torch.float64)
    tgt_shift[1] = 7.5
    w_fit = torch.ones(max_lag, dtype=torch.float64)
    w_fit[0] = 256.0
    w_fit[1] = 320.0
    bq, bk = fit_long_horizon_rope_fourier_bias(
        tgt_shift,
        lag_weights=w_fit,
        head_dim=head_dim,
        n_pos_pairs=n_pos_pairs,
        rope_theta=rope_theta,
        ridge=float(config["fourier_ridge"]),
    )

    # Verify shift-invariant relative inner product across positions t = 600 vs lags 0, 1, 5.
    q_t = _apply_half_split_rope(bq, 600, rope_theta)
    score_lag1 = float(
        (q_t * _apply_half_split_rope(bk, 599, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    score_lag0 = float(
        (q_t * _apply_half_split_rope(bk, 600, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    score_lag5 = float(
        (q_t * _apply_half_split_rope(bk, 595, rope_theta)).sum()
    ) / math.sqrt(head_dim)
    assert score_lag1 > score_lag0 + 3.0
    assert score_lag1 > score_lag5 + 3.0

    gen = torch.Generator(device="cpu").manual_seed(202)
    d_model, d_inner, dt_rank, state_n = 128, 256, 8, 16
    a_log = torch.randn((d_inner, state_n), generator=gen, dtype=torch.float64) * 0.2
    dt_bias = torch.full((d_inner,), -2.0, dtype=torch.float64)
    in_proj_x = (
        torch.randn((d_inner, d_model), generator=gen, dtype=torch.float64) * 0.1
    )
    conv1d_w = torch.randn((d_inner, 1, 4), generator=gen, dtype=torch.float64) * 0.25
    x_proj_w = (
        torch.randn(
            (dt_rank + 2 * state_n, d_inner), generator=gen, dtype=torch.float64
        )
        * 0.1
    )
    ind_q = torch.randn((24, d_model), generator=gen, dtype=torch.float64) * 0.05
    ind_k = torch.randn((24, d_model), generator=gen, dtype=torch.float64) * 0.05

    q_fac, k_fac, svals = extract_selective_ssm_qk_svd(
        in_proj_x,
        conv1d_w,
        x_proj_w,
        dt_rank=dt_rank,
        ssm_state_size=state_n,
        content_pairs=12,
    )
    assert q_fac.shape == (24, d_model)
    assert k_fac.shape == (24, d_model)
    assert int(svals.numel()) == 24

    kernel = synthesize_ssm_rotary_attention_kernels(
        a_log,
        dt_bias,
        in_proj_x,
        conv1d_w,
        x_proj_w,
        dt_rank=dt_rank,
        ssm_state_size=state_n,
        num_heads=8,
        head_dim=head_dim,
        n_pos_pairs=n_pos_pairs,
        num_shift_heads=int(config["num_shift_heads"]),
        max_fit_lag=max_lag,
        rope_theta=rope_theta,
        induction_q_factors=ind_q,
        induction_k_factors=ind_k,
    )
    assert kernel.q_weight.shape == (8 * head_dim, d_model)
    assert kernel.q_bias.shape == (8 * head_dim,)
    assert len(kernel.head_roles) == 8
    assert kernel.head_roles[0] == "conv_shift_lag1"
    assert any(role.startswith("ssm_decay_") for role in kernel.head_roles)
    assert any(
        role.startswith("calibrated_rope_induction_") for role in kernel.head_roles
    )


def test_bayesian_projection_spectrum_unverifiable_and_phase_preserving_kl() -> None:
    gen = torch.Generator(device="cpu").manual_seed(303)
    n_samples, d_in, d_out = 192, 20, 16
    x = torch.randn((n_samples, d_in), generator=gen, dtype=torch.float64)
    w_prior = torch.randn((d_out, d_in), generator=gen, dtype=torch.float64)
    w_true = w_prior + 0.08 * torch.randn(
        (d_out, d_in), generator=gen, dtype=torch.float64
    )
    b_true = 0.1 * torch.randn((d_out,), generator=gen, dtype=torch.float64)
    y = (x @ w_true.T) + b_true.unsqueeze(0)

    fit = fit_covariance_bayesian_projection(x, y, rel_ridge=0.05, prior_weight=w_prior)
    assert fit.weight.shape == (d_out, d_in)
    assert fit.bias.shape == (d_out,)
    assert fit.explained_variance_r2 > 0.995
    assert fit.prior_distance_frobenius < float(torch.linalg.norm(w_true))

    # Rectangular singular-value diagnostics: exact Stiefel embedding -> nuclear similarity 1.0.
    q_raw = torch.randn((28, 28), generator=gen, dtype=torch.float64)
    u_q, _, vh_q = torch.linalg.svd(q_raw, full_matrices=False)
    stiefel = (u_q @ vh_q)[:, :d_out]
    iso_cand = y @ stiefel.T
    spec = diagnose_rectangular_singular_spectrum(iso_cand, y)
    assert spec.status == "OK"
    assert spec.candidate_shape == (n_samples, 28)
    assert spec.reference_shape == (n_samples, d_out)
    assert spec.uncentered_nuclear_similarity == pytest.approx(1.0, abs=1e-11)
    assert spec.centered_nuclear_similarity == pytest.approx(1.0, abs=1e-11)
    assert spec.uncentered_singular_values is not None
    assert len(spec.uncentered_singular_values) == d_out

    for bad_a, bad_b in (
        (None, y),
        (y[:10], y),
        (torch.zeros_like(iso_cand), y),
        (torch.ones_like(iso_cand), y),
        (torch.full_like(iso_cand, float("nan")), y),
    ):
        bad_spec = diagnose_rectangular_singular_spectrum(bad_a, bad_b)
        assert bad_spec.status == "UNVERIFIABLE"
        assert bad_spec.uncentered_nuclear_similarity is None

    # Phase-preserving soft-teacher KL calibration must improve loss with 0.0 RoPE bias drift.
    n_tok, d_model, d_inter, vocab = 64, 16, 32, 40
    z_attn = torch.randn((n_tok, d_model), generator=gen, dtype=torch.float32)
    h_base = torch.randn((n_tok, d_model), generator=gen, dtype=torch.float32)
    z_mlp = torch.randn((n_tok, d_inter), generator=gen, dtype=torch.float32)
    lm_head = torch.randn((vocab, d_model), generator=gen, dtype=torch.float32) * 0.3
    t_logits = torch.randn((n_tok, 8), generator=gen, dtype=torch.float32) * 2.0
    t_idx = torch.stack(
        [torch.randperm(vocab, generator=gen)[:8] for _ in range(n_tok)]
    )
    tgt_tok = t_idx[:, 0].contiguous()

    o_w = torch.randn((d_model, d_model), generator=gen, dtype=torch.float32) * 0.05
    down_w = torch.randn((d_model, d_inter), generator=gen, dtype=torch.float32) * 0.05
    norm_w = torch.ones((d_model,), dtype=torch.float32)
    q_bias = torch.randn((d_model,), generator=gen, dtype=torch.float32)
    k_bias = torch.randn((d_model,), generator=gen, dtype=torch.float32)

    cal = calibrate_phase_preserving_soft_teacher_kl(
        z_attn,
        h_base,
        z_mlp,
        lm_head,
        t_logits,
        t_idx,
        tgt_tok,
        o_w,
        down_w,
        norm_w,
        q_bias,
        k_bias,
        steps=10,
        lr=2e-2,
    )
    assert cal.final_objective < cal.initial_objective
    assert cal.max_rotary_bias_drift == 0.0
    torch.testing.assert_close(cal.q_bias, q_bias)
    torch.testing.assert_close(cal.k_bias, k_bias)
