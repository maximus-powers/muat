from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.nonlinear_silu_seams import (
    fit_linear_procrustes_seam,
    fit_nonlinear_silu_seam,
    synthesize_bigram_rope_copy_head,
    synthesize_bigram_rope_shift_heads,
)


def _apply_half_split_rope(x: Tensor, theta: float) -> Tensor:
    """Apply half-split 2D RoPE to [seq_len, n_heads, head_dim]."""
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    planes = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = theta ** (-2.0 * planes / float(head_dim))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float64).unsqueeze(1)
    angles = (pos * inv_freq.unsqueeze(0)).unsqueeze(1)
    c, s = angles.cos(), angles.sin()
    first, second = x[..., :half], x[..., half:]
    return torch.cat((first * c - second * s, first * s + second * c), dim=-1)


def _run_rope_gqa(
    states: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    head_dim: int,
    theta: float,
) -> Tensor:
    seq_len = states.shape[0]
    n_q = wq.shape[0] // head_dim
    n_kv = wk.shape[0] // head_dim
    rep = n_q // n_kv
    q = _apply_half_split_rope((states @ wq.T).view(seq_len, n_q, head_dim), theta)
    k = _apply_half_split_rope((states @ wk.T).view(seq_len, n_kv, head_dim), theta)
    v = (states @ wv.T).view(seq_len, n_kv, head_dim)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.transpose(0, 1).repeat_interleave(rep, 0),
        v.transpose(0, 1).repeat_interleave(rep, 0),
        is_causal=True,
    )
    return out.transpose(0, 1).reshape(seq_len, n_q * head_dim) @ wo.T


def test_nonlinear_silu_seam_beats_linear_seam_and_preserves_bus() -> None:
    config = json.loads(
        (Path(__file__).parents[1] / "configs/nonlinear_silu_seams.json").read_text()
    )
    assert "silu_cholesky_als" in config["seam_modes"]
    gen = torch.Generator(device="cpu").manual_seed(202)
    n_samples, d_sem, d_total = 96, 16, 20

    x = torch.randn((n_samples, d_total), generator=gen, dtype=torch.float64)
    x[:, d_sem:] = 7.5  # Protected carrier/bus channels

    w1 = torch.randn((32, d_sem), generator=gen, dtype=torch.float64) * 0.6
    w2 = torch.randn((32, d_sem), generator=gen, dtype=torch.float64) * 0.6
    w3 = torch.randn((d_sem, 32), generator=gen, dtype=torch.float64) * 0.5
    nonlinear_warp = (F.silu(x[:, :d_sem] @ w1.T) * (x[:, :d_sem] @ w2.T)) @ w3.T

    y = x.clone()
    y[:, :d_sem] = x[:, :d_sem] + nonlinear_warp

    _, linear_err = fit_linear_procrustes_seam(x[:, :d_sem], y[:, :d_sem])
    seam = fit_nonlinear_silu_seam(
        x,
        y,
        hidden_dim=128,
        active_cols=d_sem,
        ridge=1e-3,
        als_iters=3,
        als_up_ridge=10.0,
        seed=9,
    )
    assert seam.cholesky_rel_error < 0.6 * linear_err
    assert seam.als_rel_error <= seam.cholesky_rel_error
    torch.testing.assert_close(
        seam.updated_states[:, d_sem:], x[:, d_sem:], atol=0.0, rtol=0.0
    )
    assert float(seam.down_weight[d_sem:].abs().max()) == 0.0


def test_bigram_2d_rope_shift_and_copy_induction_and_drift_bounds() -> None:
    # Verify exact analytical rotary drift figures documented in module docstrings.
    omega_20_50k = 50000.0 ** (-2.0 * 20.0 / 64.0)
    assert math.cos(511.0 * omega_20_50k) == pytest.approx(0.8304, abs=1e-4)
    drift_16_100k = 100.0 * (100000.0 ** (-2.0 * 16.0 / 64.0))
    assert drift_16_100k == pytest.approx(0.3162, abs=1e-4)

    # Sequence: [X, A, B, C, Y, A_prime, B, D, Z, A, B]
    # Bigram (A, B) at end must copy C rather than unigram distractor D!
    gen = torch.Generator(device="cpu").manual_seed(303)
    lex_dim = 8
    vocab_vecs = F.normalize(
        torch.randn((8, lex_dim), generator=gen, dtype=torch.float64), dim=-1
    )
    tok_x, tok_a, tok_b, tok_c, tok_y, tok_ap, tok_d, tok_z = range(8)
    seq_ids = [
        tok_x,
        tok_a,
        tok_b,
        tok_c,
        tok_y,
        tok_ap,
        tok_b,
        tok_d,
        tok_z,
        tok_a,
        tok_b,
    ]

    d_model, n_heads, n_kv, head_dim = 36, 4, 2, 64
    lex_sl = slice(0, 8)
    l1_sl = slice(8, 16)
    l2_sl = slice(16, 24)
    copy_sl = slice(24, 32)
    carrier_col = 35
    theta = 50000.0

    states = torch.zeros((len(seq_ids), d_model), dtype=torch.float64)
    for pos, tid in enumerate(seq_ids):
        states[pos, lex_sl] = vocab_vecs[tid]
    states[:, carrier_col] = 1.0

    wq1, wk1, wv1, wo1 = synthesize_bigram_rope_shift_heads(
        d_model,
        n_heads,
        n_kv,
        head_dim,
        carrier_col=carrier_col,
        lexical_slice=lex_sl,
        lag1_out_slice=l1_sl,
        lag2_out_slice=l2_sl,
        rope_theta=theta,
        active_planes=6,
        sharpness=24.0,
    )
    states = states + _run_rope_gqa(states, wq1, wk1, wv1, wo1, head_dim, theta)

    # Verify lag-1 and lag-2 shift accuracy at final position (t=10: curr=B, lag1=A).
    cos_l1 = float(F.cosine_similarity(states[-1, l1_sl], vocab_vecs[tok_a], dim=0))
    cos_l2 = float(F.cosine_similarity(states[-1, l2_sl], vocab_vecs[tok_z], dim=0))
    assert cos_l1 > 0.95
    assert cos_l2 > 0.95

    wq2, wk2, wv2, wo2 = synthesize_bigram_rope_copy_head(
        d_model,
        n_heads,
        n_kv,
        head_dim,
        current_lex_slice=lex_sl,
        lag1_lex_slice=l1_sl,
        lag2_lex_slice=l2_sl,
        copy_out_slice=copy_sl,
        low_freq_start_plane=20,
        b_weight=0.70,
        a_weight=0.30,
        qk_gain=18.0,
    )
    states = states + _run_rope_gqa(states, wq2, wk2, wv2, wo2, head_dim, theta)
    copied = states[-1, copy_sl]

    sim_target_c = float(F.cosine_similarity(copied, vocab_vecs[tok_c], dim=0))
    sim_distractor_d = float(F.cosine_similarity(copied, vocab_vecs[tok_d], dim=0))
    assert sim_target_c > 0.85
    assert sim_target_c > sim_distractor_d + 0.45
