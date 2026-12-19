"""Analytical RoPE Fourier SSM decay kernels, conv1d lag shifts, and 2-stage induction Q/K."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def compute_induction_subspaces(
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    norm_f_weight: torch.Tensor,
    rank: int = 24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build token-identity basis V_tok [d, rank] and min-logit-interference carrier U_null [d, rank]."""
    with torch.no_grad():
        emb = embed_weight.detach().cpu().to(torch.float64)
        centered = emb - emb.mean(dim=0, keepdim=True)
        _, _, vt_emb = torch.linalg.svd(centered[::4], full_matrices=False)
        v_tok = vt_emb[:rank].T.contiguous()  # [d, rank]

        # Choose carrier U_null from lowest-energy right singular subspace of (lm_head * norm_f)
        # orthogonalized against v_tok, minimizing direct logit interference at final norm/lm_head.
        scaled_head = (
            lm_head_weight.detach().cpu().to(torch.float64)[::4]
            * norm_f_weight.detach().cpu().to(torch.float64).unsqueeze(0)
        )
        _, _, vt_head = torch.linalg.svd(scaled_head, full_matrices=False)
        u_cand = vt_head[-rank * 2 :].T.contiguous()  # [d, 2*rank]
        # Project out v_tok and take QR
        u_orth = u_cand - v_tok @ (v_tok.T @ u_cand)
        q_u, _ = torch.linalg.qr(u_orth)
        u_null = q_u[:, :rank].contiguous()
        return v_tok, u_null


def fit_rope_relative_bias(
    target_logits: torch.Tensor,
    weights: torch.Tensor,
    head_dim: int = 64,
    n_pos_pairs: int = 20,
    rope_theta: float = 10000.0,
    ridge: float = 1.5e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve Fourier ridge on fast RoPE pairs [0, n_pos_pairs) for shift-invariant relative logits."""
    half = head_dim // 2
    max_lag = int(target_logits.numel())
    lags = torch.arange(max_lag, dtype=torch.float64)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    )
    freqs = inv_freq[:n_pos_pairs]

    angles = lags[:, None] * freqs[None, :]
    phi = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)

    w_sqrt = weights.to(torch.float64).clamp(min=1e-6).sqrt()
    phi_w = phi * w_sqrt[:, None]
    tgt_w = target_logits.to(torch.float64) * w_sqrt

    gram = phi_w.T @ phi_w + ridge * torch.eye(2 * n_pos_pairs, dtype=torch.float64)
    coef = torch.linalg.solve(gram, phi_w.T @ tgt_w)

    c_j = coef[:n_pos_pairs] * math.sqrt(head_dim)
    s_j = coef[n_pos_pairs:] * math.sqrt(head_dim)

    bq = torch.zeros(head_dim, dtype=torch.float64)
    bk = torch.zeros(head_dim, dtype=torch.float64)
    for j in range(n_pos_pairs):
        mag = (c_j[j].pow(2) + s_j[j].pow(2)).pow(0.25) + 1e-6
        bk[j] = mag
        bq[j] = c_j[j] / mag
        bq[j + half] = -s_j[j] / mag
    return bq, bk


def extract_mamba_decay_quantiles(
    mixer: Any,
    num_decay_heads: int,
) -> list[float]:
    """Extract intrinsic discrete-time SSM decay rates softplus(dt_bias) * exp(A_log) across channels."""
    with torch.no_grad():
        a_mag = torch.exp(mixer.A_log.detach().cpu().to(torch.float64))
        dt = F.softplus(mixer.dt_proj.bias.detach().cpu().to(torch.float64))
        rates = (dt[:, None] * a_mag).reshape(-1)
        rates = rates.clamp(min=0.006, max=1.20)
        qs = torch.linspace(0.08, 0.92, steps=max(1, num_decay_heads), dtype=torch.float64)
        vals = torch.quantile(rates, qs).tolist()
        return [float(v) for v in vals]


def extract_mamba_selective_qk_factors(
    mixer: Any,
    content_pairs: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVD of Mamba's selective C_t^T B_s bilinear interaction mapped back to residual input u_t."""
    with torch.no_grad():
        d_inner = mixer.in_proj.weight.shape[0] // 2
        d_model = mixer.in_proj.weight.shape[1]
        w_in_x = mixer.in_proj.weight[:d_inner].detach().cpu().to(torch.float64)
        w_conv_gain = mixer.conv1d.weight.detach().cpu().to(torch.float64).squeeze(1).sum(dim=-1)
        eff_x = (0.6 * w_conv_gain)[:, None] * w_in_x

        dt_rank = int(mixer.time_step_rank)
        state_n = int(mixer.ssm_state_size)
        x_proj_w = mixer.x_proj.weight.detach().cpu().to(torch.float64)
        w_b = x_proj_w[dt_rank : dt_rank + state_n] @ eff_x
        w_c = x_proj_w[dt_rank + state_n : dt_rank + 2 * state_n] @ eff_x

        m_cb = w_c.T @ w_b
        u, s, vt = torch.linalg.svd(m_cb, full_matrices=False)
        max_r = min(2 * content_pairs, int(s.numel()))
        s_norm = (s[:max_r] / (s[0].clamp(min=1e-8))).sqrt()

        q_fac = torch.zeros((2 * content_pairs, d_model), dtype=torch.float64)
        k_fac = torch.zeros((2 * content_pairs, d_model), dtype=torch.float64)
        q_fac[:max_r] = s_norm[:, None] * u[:, :max_r].T
        k_fac[:max_r] = s_norm[:, None] * vt[:max_r, :]
        return q_fac, k_fac, s[:max_r]


def build_layer_qk_parameters(
    mixer: Any,
    layer_idx: int,
    num_student_layers: int,
    num_heads: int,
    head_dim: int,
    d_model: int,
    mode: str = "round1",
    q_ind_proj: torch.Tensor | None = None,
    k_ind_proj: torch.Tensor | None = None,
    rope_theta: float = 10000.0,
    max_fit_lag: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Synthesize (W_Q, b_Q, W_K, b_K) for all heads in a compiled Transformer layer."""
    assert head_dim == 64
    half = head_dim // 2
    n_pos_pairs = 20
    n_content_pairs = half - n_pos_pairs  # 12 pairs -> 24 content dims

    wq = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
    wk = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
    bq = torch.zeros((num_heads * head_dim,), dtype=torch.float64)
    bk = torch.zeros((num_heads * head_dim,), dtype=torch.float64)

    q_sel, k_sel, _ = extract_mamba_selective_qk_factors(mixer, content_pairs=n_content_pairs)

    is_final_induction_layer = (
        mode == "round2"
        and layer_idx == num_student_layers - 1
        and q_ind_proj is not None
        and k_ind_proj is not None
        and num_heads >= 8
    )
    n_ind_heads = 2 if is_final_induction_layer else 0
    n_shift_heads = 3
    n_decay_heads = num_heads - n_shift_heads - n_ind_heads
    decay_rates = extract_mamba_decay_quantiles(mixer, n_decay_heads)

    lags = torch.arange(max_fit_lag, dtype=torch.float64)
    head_roles: list[str] = []

    for h in range(num_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        w_fit = torch.ones(max_fit_lag, dtype=torch.float64)
        w_fit[0] = 8.0
        w_fit[1:8] = 4.0
        w_fit[8:32] = 2.0

        if h < n_shift_heads:
            lag_k = h + 1
            tgt = torch.full((max_fit_lag,), -7.5, dtype=torch.float64)
            tgt[lag_k] = 7.5
            w_fit[lag_k] = 14.0
            b_qh, b_kh = fit_rope_relative_bias(
                tgt, w_fit, head_dim=head_dim, n_pos_pairs=n_pos_pairs, rope_theta=rope_theta
            )
            bq[sl] = b_qh
            bk[sl] = b_kh
            head_roles.append(f"conv_shift_lag{lag_k}")

        elif h < n_shift_heads + n_decay_heads:
            d_idx = h - n_shift_heads
            lam = decay_rates[d_idx]
            tgt = -lam * (lags - 1.0).clamp(min=0.0)
            tgt = tgt.clamp(min=-9.0)
            tgt[0] = -7.5
            b_qh, b_kh = fit_rope_relative_bias(
                tgt, w_fit, head_dim=head_dim, n_pos_pairs=n_pos_pairs, rope_theta=rope_theta
            )
            bq[sl] = b_qh
            bk[sl] = b_kh

            sel_gain = 0.45 if mode == "round1" else 0.55
            perm = [(d_idx * 3 + r) % (2 * n_content_pairs) for r in range(2 * n_content_pairs)]
            qh_c = sel_gain * q_sel[perm]
            kh_c = sel_gain * k_sel[perm]

            wq_h = torch.zeros((head_dim, d_model), dtype=torch.float64)
            wk_h = torch.zeros((head_dim, d_model), dtype=torch.float64)
            wq_h[n_pos_pairs:half] = qh_c[:n_content_pairs]
            wq_h[half + n_pos_pairs : head_dim] = qh_c[n_content_pairs:]
            wk_h[n_pos_pairs:half] = kh_c[:n_content_pairs]
            wk_h[half + n_pos_pairs : head_dim] = kh_c[n_content_pairs:]
            wq[sl] = wq_h
            wk[sl] = wk_h
            head_roles.append(f"ssm_decay_{lam:.4f}")

        else:
            # Data-calibrated Slow-RoPE Induction Heads in final layer (Round 2)
            ind_slot = h - (n_shift_heads + n_decay_heads)
            tgt = torch.zeros(max_fit_lag, dtype=torch.float64)
            tgt[0] = -11.0  # block self-attention
            tgt[1] = -3.0   # damp immediate adjacent self-echo
            if ind_slot == 0:
                # Medium-horizon induction (lags 2..96)
                tgt[2:] = (-0.012 * (lags[2:] - 2.0)).clamp(min=-3.0)
                sharp = 4.2
            else:
                # Long-horizon uniform induction (lags 2..255)
                tgt[2:] = 0.0
                sharp = 5.2

            b_qh, b_kh = fit_rope_relative_bias(
                tgt, w_fit, head_dim=head_dim, n_pos_pairs=n_pos_pairs, rope_theta=rope_theta
            )
            bq[sl] = b_qh
            bk[sl] = b_kh

            assert q_ind_proj is not None and k_ind_proj is not None
            r_use = min(2 * n_content_pairs, q_ind_proj.shape[0])
            half_r = r_use // 2

            wq_h = torch.zeros((head_dim, d_model), dtype=torch.float64)
            wk_h = torch.zeros((head_dim, d_model), dtype=torch.float64)
            wq_h[n_pos_pairs : n_pos_pairs + half_r] = sharp * q_ind_proj[:half_r]
            wq_h[half + n_pos_pairs : half + n_pos_pairs + half_r] = (
                sharp * q_ind_proj[half_r : 2 * half_r]
            )
            wk_h[n_pos_pairs : n_pos_pairs + half_r] = sharp * k_ind_proj[:half_r]
            wk_h[half + n_pos_pairs : half + n_pos_pairs + half_r] = (
                sharp * k_ind_proj[half_r : 2 * half_r]
            )
            wq[sl] = wq_h
            wk[sl] = wk_h
            head_roles.append(f"calibrated_rope_induction_{ind_slot}")

    return wq, bq, wk, bk, head_roles
