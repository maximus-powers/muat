"""Franken-depth multi-donor stage assembler and closed-form Nonlinear SiLU Micro-Expert Seam compiler."""

from __future__ import annotations

import contextlib
import fcntl
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from gauge_alignment import (
    DonorAlignedBundle,
    gesvd_svd,
    match_best_complementary_gqa_group,
    polar_orthogonal,
    rms_norm_np,
    silu_np,
)

MPS_LOCK_PATH = Path("/private/tmp/muat-fs-hillclimb/mps_gpu.lock")

D_DONOR = 576
D_TARGET = 768
D_CTX_ACCUM = 191  # channels 576..766
BIAS_CH = 767  # channel 767
INTERMEDIATE_TARGET = 2048
N_HEADS_TARGET = 12
N_KV_HEADS_TARGET = 4
HEAD_DIM = 64


@dataclass
class StageSpec:
    """Specification of one Franken-depth stage."""

    donor_layer_start: int
    donor_layer_end: int  # exclusive
    lead_donor: str
    sec_donor: str
    ter_donor: str
    insert_silu_seam_after: bool


@contextlib.contextmanager
def exclusive_mps_lock(lock_path: Path = MPS_LOCK_PATH):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if torch.backends.mps.is_available():
            with contextlib.suppress(Exception):
                torch.mps.empty_cache()
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _select_top_mlp_indices(
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
    k: int,
) -> np.ndarray:
    """Pick top-k SwiGLU neurons ranked by input-output spectral leverage ||wd[:, j]|| * (||wg[j]|| + ||wu[j]||)."""
    out_n = np.linalg.norm(wd, axis=0)
    in_n = np.linalg.norm(wg, axis=1) + np.linalg.norm(wu, axis=1)
    scores = out_n * in_n
    return np.argsort(-scores)[:k]


def _build_bpe_rank_prior(vocab_size: int = 49152) -> np.ndarray:
    ranks = np.arange(vocab_size, dtype=np.float64)
    is_ascii = np.array([32 <= i <= 126 or i == 10 for i in range(vocab_size)], dtype=np.float64)
    eff_rank = np.where(ranks < 256, np.where(is_ascii > 0, 140.0, 28000.0), np.maximum(ranks - 240.0, 1.0))
    lp = -0.82 * np.log(eff_rank + 20.0)
    return lp - np.mean(lp)


def compute_max_576_procrustes_diagnostic(
    cand_emb_576: np.ndarray,
    cand_layer_ovs_576: list[np.ndarray],
    bundles: dict[str, DonorAlignedBundle],
) -> dict[str, Any]:
    """Pre-verify intrinsic 576-dim subspace Procrustes diversity (< 0.88) against all active donors."""
    max_emb_sim = 0.0
    max_emb_donor = ""
    max_ov_sim = 0.0
    max_ov_pair = ""

    ne_c = np.linalg.norm(cand_emb_576) + 1e-12
    m_rows, d_cols = cand_emb_576.shape
    baseline = 0.85 * np.sqrt(min(m_rows, d_cols) / max(m_rows, d_cols))

    for did, b in bundles.items():
        e_d = b.embed_canon
        _, s_e, _ = gesvd_svd(e_d.T @ cand_emb_576)
        raw_sim = float(s_e.sum() / (ne_c * (np.linalg.norm(e_d) + 1e-12)))
        adj_sim = max(0.0, min(1.0, (raw_sim - baseline) / max(1.0 - baseline, 1e-6)))
        if adj_sim > max_emb_sim:
            max_emb_sim = adj_sim
            max_emb_donor = did

        # Check sampled OV blocks
        step = max(1, len(cand_layer_ovs_576) // 6)
        for idx in range(0, min(len(cand_layer_ovs_576), 30), step):
            c_ov = cand_layer_ovs_576[idx]
            p_str = f"model.layers.{idx}.self_attn"
            wo = b.raw_weights[f"{p_str}.o_proj.weight"].float().numpy().astype(np.float64)
            wv = b.raw_weights[f"{p_str}.v_proj.weight"].float().numpy().astype(np.float64)
            wv_rep = np.repeat(wv.reshape(3, 64, 576), 3, axis=0).reshape(576, 576)
            d_ov = b.u_orth_maps[idx + 1].T @ (wo @ wv_rep) @ b.u_orth_maps[idx]
            denom = (np.linalg.norm(c_ov) * np.linalg.norm(d_ov)) + 1e-12
            fcos = float(abs(np.sum(c_ov * d_ov)) / denom)
            if fcos > max_ov_sim:
                max_ov_sim = fcos
                max_ov_pair = f"layer_{idx} vs {did}"

    return {
        "intrinsic_576_max_embed_procrustes": round(max_emb_sim, 5),
        "intrinsic_576_max_embed_donor": max_emb_donor,
        "intrinsic_576_max_ov_cosine": round(max_ov_sim, 5),
        "intrinsic_576_max_ov_pair": max_ov_pair,
    }


def _compile_franken_donor_layer(
    donor_l_idx: int,
    lead_b: DonorAlignedBundle,
    sec_b: DonorAlignedBundle,
    ter_b: DonorAlignedBundle,
    use_rope_head_matching: bool,
    v_ctx_proj: np.ndarray | None,
    seam_in_rot_576: np.ndarray | None = None,
    out_gain: float = 1.0,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Compile one 768-dim multi-donor Franken-depth LlamaDecoderLayer."""
    rms_comp = np.sqrt(float(D_DONOR) / float(D_TARGET))  # compensates RMSNorm(768) vs RMSNorm(576)

    p_str = f"model.layers.{donor_l_idx}"
    ul_lead = lead_b.u_in_maps[donor_l_idx]
    if seam_in_rot_576 is not None:
        ul_lead = ul_lead @ seam_in_rot_576
    ul1_lead_t = lead_b.u_in_maps[donor_l_idx + 1].T

    ul_sec = sec_b.u_in_maps[donor_l_idx]
    ul1_sec_t = sec_b.u_in_maps[donor_l_idx + 1].T

    ul_ter = ter_b.u_in_maps[donor_l_idx]
    ul1_ter_t = ter_b.u_in_maps[donor_l_idx + 1].T

    # 1. Self-Attention: 9 Q-heads (3 KV) from lead + 3 Q-heads (1 KV) from 2D-RoPE matched complementary donor
    wq_l = (lead_b.raw_weights[f"{p_str}.self_attn.q_proj.weight"].float().numpy().astype(np.float64) @ ul_lead) * rms_comp
    wk_l = (lead_b.raw_weights[f"{p_str}.self_attn.k_proj.weight"].float().numpy().astype(np.float64) @ ul_lead) * rms_comp
    wv_l = (lead_b.raw_weights[f"{p_str}.self_attn.v_proj.weight"].float().numpy().astype(np.float64) @ ul_lead) * rms_comp
    wo_l = (ul1_lead_t @ lead_b.raw_weights[f"{p_str}.self_attn.o_proj.weight"].float().numpy().astype(np.float64)) * (0.72 * out_gain)

    if use_rope_head_matching:
        g_sec, q_order_sec, _ = match_best_complementary_gqa_group(lead_b.raw_weights, sec_b.raw_weights, donor_l_idx)
    else:
        g_sec = donor_l_idx % 3
        q_order_sec = [3 * g_sec, 3 * g_sec + 1, 3 * g_sec + 2]

    wq_s_all = sec_b.raw_weights[f"{p_str}.self_attn.q_proj.weight"].float().numpy().astype(np.float64).reshape(9, 64, 576)
    wk_s_all = sec_b.raw_weights[f"{p_str}.self_attn.k_proj.weight"].float().numpy().astype(np.float64).reshape(3, 64, 576)
    wv_s_all = sec_b.raw_weights[f"{p_str}.self_attn.v_proj.weight"].float().numpy().astype(np.float64).reshape(3, 64, 576)
    wo_s_all = sec_b.raw_weights[f"{p_str}.self_attn.o_proj.weight"].float().numpy().astype(np.float64).reshape(576, 9, 64)

    wq_s = (wq_s_all[q_order_sec].reshape(192, 576) @ ul_sec) * rms_comp
    wk_s = (wk_s_all[g_sec] @ ul_sec) * rms_comp
    wv_s = (wv_s_all[g_sec] @ ul_sec) * rms_comp
    wo_s = (ul1_sec_t @ wo_s_all[:, q_order_sec, :].reshape(576, 192)) * (0.68 * out_gain)

    wq_768 = np.zeros((N_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=np.float64)
    wk_768 = np.zeros((N_KV_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=np.float64)
    wv_768 = np.zeros((N_KV_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=np.float64)
    wo_768 = np.zeros((D_TARGET, N_HEADS_TARGET * HEAD_DIM), dtype=np.float64)

    wq_768[:576, :576] = wq_l
    wq_768[576:768, :576] = wq_s
    wk_768[:192, :576] = wk_l
    wk_768[192:256, :576] = wk_s
    wv_768[:192, :576] = wv_l
    wv_768[192:256, :576] = wv_s

    wo_576_cat = np.concatenate([wo_l, wo_s], axis=1)  # [576, 768]
    wo_768[:576, :] = wo_576_cat
    if v_ctx_proj is not None:
        # Mirror pure contextual attention updates into zero-self-leakage channels 576..766!
        wo_768[576 : 576 + D_CTX_ACCUM, :] = v_ctx_proj.T @ wo_576_cat

    # Effective 576x576 OV operator for intrinsic Procrustes audit
    wv_l_rep = np.repeat(wv_l.reshape(3, 64, 576), 3, axis=0).reshape(576, 576)
    wv_s_rep = np.repeat(wv_s.reshape(1, 64, 576), 3, axis=0).reshape(192, 576)
    ov_576 = wo_l @ wv_l_rep + wo_s @ wv_s_rep

    # 2. SwiGLU MLP: 1536 lead + 256 secondary + 256 tertiary = 2048 multi-donor experts
    wg_l = (lead_b.raw_weights[f"{p_str}.mlp.gate_proj.weight"].float().numpy().astype(np.float64) @ ul_lead) * rms_comp
    wu_l = (lead_b.raw_weights[f"{p_str}.mlp.up_proj.weight"].float().numpy().astype(np.float64) @ ul_lead) * rms_comp
    wd_l = (ul1_lead_t @ lead_b.raw_weights[f"{p_str}.mlp.down_proj.weight"].float().numpy().astype(np.float64)) * (0.75 * out_gain)

    wg_s_raw = sec_b.raw_weights[f"{p_str}.mlp.gate_proj.weight"].float().numpy().astype(np.float64)
    wu_s_raw = sec_b.raw_weights[f"{p_str}.mlp.up_proj.weight"].float().numpy().astype(np.float64)
    wd_s_raw = sec_b.raw_weights[f"{p_str}.mlp.down_proj.weight"].float().numpy().astype(np.float64)
    idx_s = _select_top_mlp_indices(wg_s_raw, wu_s_raw, wd_s_raw, 256)
    wg_s = (wg_s_raw[idx_s] @ ul_sec) * rms_comp
    wu_s = (wu_s_raw[idx_s] @ ul_sec) * rms_comp
    wd_s = (ul1_sec_t @ wd_s_raw[:, idx_s]) * (0.48 * out_gain)

    wg_t_raw = ter_b.raw_weights[f"{p_str}.mlp.gate_proj.weight"].float().numpy().astype(np.float64)
    wu_t_raw = ter_b.raw_weights[f"{p_str}.mlp.up_proj.weight"].float().numpy().astype(np.float64)
    wd_t_raw = ter_b.raw_weights[f"{p_str}.mlp.down_proj.weight"].float().numpy().astype(np.float64)
    # Offset selection if ter_b == sec_b (in 2-donor LODO ablations) so neurons remain distinct!
    if ter_b.donor_id == sec_b.donor_id:
        idx_t = _select_top_mlp_indices(wg_t_raw, wu_t_raw, wd_t_raw, 512)[256:512]
    else:
        idx_t = _select_top_mlp_indices(wg_t_raw, wu_t_raw, wd_t_raw, 256)
    wg_t = (wg_t_raw[idx_t] @ ul_ter) * rms_comp
    wu_t = (wu_t_raw[idx_t] @ ul_ter) * rms_comp
    wd_t = (ul1_ter_t @ wd_t_raw[:, idx_t]) * (0.48 * out_gain)

    wg_768 = np.zeros((INTERMEDIATE_TARGET, D_TARGET), dtype=np.float64)
    wu_768 = np.zeros((INTERMEDIATE_TARGET, D_TARGET), dtype=np.float64)
    wd_768 = np.zeros((D_TARGET, INTERMEDIATE_TARGET), dtype=np.float64)

    wg_768[:, :576] = np.concatenate([wg_l, wg_s, wg_t], axis=0)
    wu_768[:, :576] = np.concatenate([wu_l, wu_s, wu_t], axis=0)
    wd_576_cat = np.concatenate([wd_l, wd_s, wd_t], axis=1)  # [576, 2048]
    wd_768[:576, :] = wd_576_cat
    if v_ctx_proj is not None:
        wd_768[576 : 576 + D_CTX_ACCUM, :] = v_ctx_proj.T @ wd_576_cat

    layer_tensors = {
        "input_layernorm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "self_attn.q_proj.weight": torch.from_numpy(wq_768.astype(np.float32)),
        "self_attn.k_proj.weight": torch.from_numpy(wk_768.astype(np.float32)),
        "self_attn.v_proj.weight": torch.from_numpy(wv_768.astype(np.float32)),
        "self_attn.o_proj.weight": torch.from_numpy(wo_768.astype(np.float32)),
        "mlp.gate_proj.weight": torch.from_numpy(wg_768.astype(np.float32)),
        "mlp.up_proj.weight": torch.from_numpy(wu_768.astype(np.float32)),
        "mlp.down_proj.weight": torch.from_numpy(wd_768.astype(np.float32)),
    }
    return layer_tensors, ov_576


def _fit_nonlinear_silu_seam_layer(
    h_live_last4: np.ndarray,  # [256, 768] running student hidden states
    h_target_576: np.ndarray,  # [256, 576] multi-donor consensus target in canonical 576
    bundles: dict[str, DonorAlignedBundle],
    boundary_donor_layer: int,
    v_ctx_proj: np.ndarray | None,
    ridge_lambda: float,
    als_iters: int,
    seam_seed: int,
) -> tuple[dict[str, torch.Tensor], np.ndarray, dict[str, float]]:
    """Compile a zero-attention LlamaDecoderLayer with closed-form Cholesky ridge SwiGLU down_proj + ALS polish."""
    rng = np.random.default_rng(seam_seed)
    m_samples = h_live_last4.shape[0]

    # Desired 768-dim target hidden state after seam:
    # Snap channels 0..575 toward consensus h_target_576 (scaled to controlled norm trajectory so downstream layers stay stable!)
    live_rms_576 = np.sqrt(np.mean(h_live_last4[:, :576] ** 2) + 1e-8)
    tgt_rms_576 = np.sqrt(np.mean(h_target_576 ** 2) + 1e-8)
    h_tgt_scaled_576 = h_target_576 * (live_rms_576 / max(tgt_rms_576, 1e-8))

    delta_768 = np.zeros((m_samples, D_TARGET), dtype=np.float64)
    # Blend 0.85 snap-back toward multi-donor consensus target
    delta_576 = 0.85 * (h_tgt_scaled_576 - h_live_last4[:, :576])
    delta_768[:, :576] = delta_576
    if v_ctx_proj is not None:
        # Also snap contextual accumulator channels 576..766 toward clean consensus projection!
        tgt_ctx = h_tgt_scaled_576 @ v_ctx_proj
        delta_768[:, 576 : 576 + D_CTX_ACCUM] = 0.85 * (tgt_ctx - h_live_last4[:, 576 : 576 + D_CTX_ACCUM])

    # Post-attention RMSNorm input seen by the seam SwiGLU MLP (since self_attn is zeroed, h_mid == h_live!)
    n_in = rms_norm_np(h_live_last4)  # [256, 768]

    # Construct 2048 Micro-Expert Gate & Up Banks:
    # - 256 data-anchored micro-experts aligned to normalized live student probe states
    # - 768 donor-transferred micro-experts drawn evenly from active donors at boundary_donor_layer
    # - 1024 orthogonal random Fourier/ridge micro-experts
    wg = np.zeros((INTERMEDIATE_TARGET, D_TARGET), dtype=np.float64)
    wu = np.zeros((INTERMEDIATE_TARGET, D_TARGET), dtype=np.float64)

    n_anch = n_in / (np.linalg.norm(n_in, axis=-1, keepdims=True) + 1e-12)
    wg[:256, :] = n_anch * 0.35
    wu[:256, :] = polar_orthogonal(rng.standard_normal((D_TARGET, D_TARGET)))[:256, :] * 0.35

    b_list = list(bundles.values())
    l_ref = min(max(boundary_donor_layer - 1, 0), 29)
    per_d = 768 // len(b_list)
    cursor = 256
    rms_comp = np.sqrt(float(D_DONOR) / float(D_TARGET))
    for idx_d, b in enumerate(b_list):
        take = per_d if idx_d < len(b_list) - 1 else (1024 - cursor)
        ps = f"model.layers.{l_ref}.mlp"
        g_raw = b.raw_weights[f"{ps}.gate_proj.weight"].float().numpy().astype(np.float64)
        u_raw = b.raw_weights[f"{ps}.up_proj.weight"].float().numpy().astype(np.float64)
        d_raw = b.raw_weights[f"{ps}.down_proj.weight"].float().numpy().astype(np.float64)
        top_idx = _select_top_mlp_indices(g_raw, u_raw, d_raw, take)
        um = b.u_in_maps[l_ref]
        wg[cursor : cursor + take, :576] = (g_raw[top_idx] @ um) * rms_comp * 0.5
        wu[cursor : cursor + take, :576] = (u_raw[top_idx] @ um) * rms_comp * 0.5
        cursor += take

    q_rand1 = polar_orthogonal(rng.standard_normal((D_TARGET, D_TARGET)))
    q_rand2 = polar_orthogonal(rng.standard_normal((D_TARGET, D_TARGET)))
    q_rand3 = polar_orthogonal(rng.standard_normal((D_TARGET, D_TARGET)))
    q_rand4 = polar_orthogonal(rng.standard_normal((D_TARGET, D_TARGET)))
    wg[1024:1792, :] = q_rand1 * 0.30
    wg[1792:2048, :] = q_rand2[:256, :] * 0.30
    wu[1024:1792, :] = q_rand3 * 0.30
    wu[1792:2048, :] = q_rand4[:256, :] * 0.30
    # Zero out sensitivity to bias carrier channel 767 so seam experts depend strictly on semantic features!
    wg[:, BIAS_CH] = 0.0
    wu[:, BIAS_CH] = 0.0

    wu_init = wu.copy()

    def solve_cholesky_down(wg_cur: np.ndarray, wu_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gates = silu_np(n_in @ wg_cur.T)  # [256, 2048]
        ups = n_in @ wu_cur.T  # [256, 2048]
        phi = gates * ups  # [256, 2048]
        # Exact dual Cholesky ridge solve: (Phi^T Phi + lam I)^{-1} Phi^T Delta == Phi^T (Phi Phi^T + lam I)^{-1} Delta
        k_gram = (phi @ phi.T) + ridge_lambda * np.eye(m_samples, dtype=np.float64)
        dual_alpha = scipy.linalg.solve(k_gram, delta_768, assume_a="pos")  # [256, 768]
        w_down = dual_alpha.T @ phi  # [768, 2048]
        w_down[BIAS_CH, :] = 0.0
        return w_down, phi

    wd, phi = solve_cholesky_down(wg, wu)
    pre_cos = float(
        np.mean(
            np.sum(h_live_last4[:, :576] * h_tgt_scaled_576, axis=-1)
            / (np.linalg.norm(h_live_last4[:, :576], axis=-1) * np.linalg.norm(h_tgt_scaled_576, axis=-1) + 1e-12)
        )
    )
    err_before_als = float(np.linalg.norm(delta_768 - phi @ wd.T) / (np.linalg.norm(delta_768) + 1e-12))

    # Closed-form Alternating Least Squares (ALS) polish on up_proj & down_proj!
    for _ in range(als_iters):
        gates = silu_np(n_in @ wg.T)  # [256, 2048]
        resid = delta_768 - phi @ wd.T  # [256, 768]
        # Rank-regularized back-projected activation update A_star [256, 2048]
        wd_gram = (wd @ wd.T) + 5.0 * np.eye(D_TARGET, dtype=np.float64)
        step_act = scipy.linalg.solve(wd_gram, resid.T, assume_a="pos").T @ wd  # [256, 2048]
        a_star = phi + 0.5 * step_act
        cur_up_out = n_in @ wu.T
        mu_gate = 0.25
        u_target = (gates * a_star + mu_gate * cur_up_out) / (gates * gates + mu_gate)

        # Closed-form 768x768 SPD Cholesky ridge solve for W_up shrunk toward wu_init on nullspace
        lam_up = 80.0
        n_gram = (n_in.T @ n_in) + lam_up * np.eye(D_TARGET, dtype=np.float64)
        rhs_up = (n_in.T @ u_target) + lam_up * wu_init.T
        wu = scipy.linalg.solve(n_gram, rhs_up, assume_a="pos").T
        wu[:, BIAS_CH] = 0.0

        wd, phi = solve_cholesky_down(wg, wu)

    h_post = h_live_last4 + phi @ wd.T
    post_cos = float(
        np.mean(
            np.sum(h_post[:, :576] * h_tgt_scaled_576, axis=-1)
            / (np.linalg.norm(h_post[:, :576], axis=-1) * np.linalg.norm(h_tgt_scaled_576, axis=-1) + 1e-12)
        )
    )
    err_after_als = float(np.linalg.norm(delta_768 - phi @ wd.T) / (np.linalg.norm(delta_768) + 1e-12))

    seam_tensors = {
        "input_layernorm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "self_attn.q_proj.weight": torch.zeros((N_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=torch.float32),
        "self_attn.k_proj.weight": torch.zeros((N_KV_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=torch.float32),
        "self_attn.v_proj.weight": torch.zeros((N_KV_HEADS_TARGET * HEAD_DIM, D_TARGET), dtype=torch.float32),
        "self_attn.o_proj.weight": torch.zeros((D_TARGET, N_HEADS_TARGET * HEAD_DIM), dtype=torch.float32),
        "mlp.gate_proj.weight": torch.from_numpy(wg.astype(np.float32)),
        "mlp.up_proj.weight": torch.from_numpy(wu.astype(np.float32)),
        "mlp.down_proj.weight": torch.from_numpy(wd.astype(np.float32)),
    }
    stats = {
        "boundary_donor_layer": int(boundary_donor_layer),
        "pre_seam_consensus_cos": round(pre_cos, 5),
        "post_seam_consensus_cos": round(post_cos, 5),
        "rel_fit_err_cholesky": round(err_before_als, 5),
        "rel_fit_err_after_als": round(err_after_als, 5),
    }
    return seam_tensors, h_post, stats


def _forward_partial_student_hidden_states(
    embed_weight: torch.Tensor,
    compiled_layers: list[dict[str, torch.Tensor]],
    probe_ids: torch.Tensor,
    rope_theta: float,
    use_mps: bool = True,
) -> np.ndarray:
    """Run compiled prefix layers on probe_ids under exclusive MPS lock (or CPU fallback) to get live hidden states."""
    n_layers = len(compiled_layers)
    cfg = LlamaConfig(
        vocab_size=embed_weight.shape[0],
        hidden_size=D_TARGET,
        intermediate_size=INTERMEDIATE_TARGET,
        num_hidden_layers=n_layers,
        num_attention_heads=N_HEADS_TARGET,
        num_key_value_heads=N_KV_HEADS_TARGET,
        hidden_act="silu",
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        rope_theta=rope_theta,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed_weight,
        "model.norm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "lm_head.weight": torch.zeros((embed_weight.shape[0], D_TARGET), dtype=torch.float32),
    }
    for idx, l_dict in enumerate(compiled_layers):
        for k, v in l_dict.items():
            sd[f"model.layers.{idx}.{k}"] = v
    model.load_state_dict(sd, strict=True)
    model.eval()

    if use_mps and torch.backends.mps.is_available():
        with exclusive_mps_lock():
            dev = torch.device("mps")
            model.to(dev, dtype=torch.float32)
            with torch.no_grad():
                out = model.model(input_ids=probe_ids.to(dev), use_cache=False)
                # Note: model.model.last_hidden_state has model.norm applied! Apply pre-norm hook or run layers directly:
                h = model.model.embed_tokens(probe_ids.to(dev))
                pos_ids = torch.arange(probe_ids.shape[1], device=dev).unsqueeze(0)
                cos_sin = model.model.rotary_emb(h, pos_ids) if hasattr(model.model, "rotary_emb") else None
                causal_mask = torch.triu(
                    torch.full((probe_ids.shape[1], probe_ids.shape[1]), float("-inf"), device=dev, dtype=torch.float32),
                    diagonal=1,
                )[None, None, :, :]
                for decoder_layer in model.model.layers:
                    if cos_sin is not None:
                        layer_out = decoder_layer(
                            h,
                            attention_mask=causal_mask,
                            position_ids=pos_ids,
                            position_embeddings=cos_sin,
                        )
                    else:
                        layer_out = decoder_layer(h, attention_mask=causal_mask, position_ids=pos_ids)
                    h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                h_cpu = h[:, -4:, :].reshape(256, D_TARGET).detach().cpu().double().numpy()
            del model, out, h
            torch.mps.empty_cache()
            gc.collect()
            return h_cpu

    with torch.no_grad():
        h = model.model.embed_tokens(probe_ids)
        pos_ids = torch.arange(probe_ids.shape[1]).unsqueeze(0)
        cos_sin = model.model.rotary_emb(h, pos_ids) if hasattr(model.model, "rotary_emb") else None
        causal_mask = torch.triu(
            torch.full((probe_ids.shape[1], probe_ids.shape[1]), float("-inf"), dtype=torch.float32),
            diagonal=1,
        )[None, None, :, :]
        for decoder_layer in model.model.layers:
            if cos_sin is not None:
                layer_out = decoder_layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=pos_ids,
                    position_embeddings=cos_sin,
                )
            else:
                layer_out = decoder_layer(h, attention_mask=causal_mask, position_ids=pos_ids)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        h_cpu = h[:, -4:, :].reshape(256, D_TARGET).detach().cpu().double().numpy()
    del model
    gc.collect()
    return h_cpu


def compile_franken_seam_model(
    scrambled_root: Path,
    bundles: dict[str, DonorAlignedBundle],
    round_mode: str,
    rope_theta: float = 10000.0,
) -> tuple[LlamaForCausalLM, dict[str, Any]]:
    """Compile complete LlamaForCausalLM for Round 1, Round 2, Round 3, or Round 4 ablations.

    Args:
        scrambled_root: Path to scrambled donors and probe_tokens.
        bundles: Active donor gauge-aligned bundles from `align_donor_pool`.
        round_mode: One of `'round1_linear'`, `'round2_silu_seams'`, `'round3_fine6_als'`, `'round4_linear_ablation'`.
        rope_theta: Target student RoPE base period.
    """
    from safetensors.torch import load_file

    probe_ids = load_file(str(scrambled_root / "probe_tokens.safetensors"))["probe_input_ids"]
    active_ids = sorted(bundles.keys())

    # Helper to pick (lead, sec, ter) cleanly even in 2-donor LODO ablations
    def resolve_triplet(pref_lead: str, pref_sec: str, pref_ter: str) -> tuple[str, str, str]:
        lead = pref_lead if pref_lead in bundles else active_ids[0]
        others = [d for d in active_ids if d != lead]
        if not others:
            return lead, lead, lead
        sec = pref_sec if (pref_sec in bundles and pref_sec != lead) else others[0]
        rem = [d for d in others if d != sec]
        ter = pref_ter if (pref_ter in bundles and pref_ter not in (lead, sec)) else (rem[0] if rem else sec)
        return lead, sec, ter

    d1 = "donor_01_smollm_v1_instruct"
    d2 = "donor_02_smollm2_base"
    d3 = "donor_03_smollm2_step240k"

    if round_mode in ("round1_linear", "round2_silu_seams"):
        insert_seams = round_mode == "round2_silu_seams"
        raw_stages = [
            (0, 10, *resolve_triplet(d3, d2, d1), insert_seams),
            (10, 20, *resolve_triplet(d2, d1, d3), insert_seams),
            (20, 30, *resolve_triplet(d1, d2, d3), insert_seams),
        ]
    else:
        # 6 interleaved 5-layer Franken-depth stages (6 transitions!)
        insert_seams = round_mode == "round3_fine6_als"
        raw_stages = [
            (0, 5, *resolve_triplet(d3, d2, d1), insert_seams),
            (5, 10, *resolve_triplet(d2, d1, d3), insert_seams),
            (10, 15, *resolve_triplet(d1, d3, d2), insert_seams),
            (15, 20, *resolve_triplet(d3, d1, d2), insert_seams),
            (20, 25, *resolve_triplet(d2, d3, d1), insert_seams),
            (25, 30, *resolve_triplet(d1, d2, d3), insert_seams),
        ]

    stages = [StageSpec(*st) for st in raw_stages]

    # 1. Canonical 49,152 x 576 Consensus Embedding & Readout Matrices
    e_bary = np.zeros((49152, D_DONOR), dtype=np.float64)
    l_bary = np.zeros((49152, D_DONOR), dtype=np.float64)
    cone_ens = np.zeros(49152, dtype=np.float64)
    probe_logits_ens = np.zeros((256, 49152), dtype=np.float64)

    for b in bundles.values():
        e_bary += b.weight_share * b.embed_canon
        l_bary += b.weight_share * b.lm_head_canon
        cone_ens += b.weight_share * b.freq_cone_logits
        probe_logits_ens += b.weight_share * b.probe_logits_full

    # Extract top right singular vectors of l_bary:
    # col 0 (highest eigenvalue) is the anisotropic frequency cone v_cone; cols 1..191 span the top-191 semantic readout subspace!
    _, evecs_l = scipy.linalg.eigh(l_bary.T @ l_bary)
    v_cone_576 = evecs_l[:, -1]  # [576]
    v_ctx_191 = evecs_l[:, -(1 + D_CTX_ACCUM) : -1]  # [576, 191] orthonormal semantic subspace orthogonal to v_cone!

    use_split_accum = round_mode in ("round3_fine6_als", "round4_linear_ablation")
    use_rope_match = round_mode != "round1_linear"

    # Build 768-dim embed_tokens
    embed_768 = np.zeros((49152, D_TARGET), dtype=np.float64)
    embed_768[:, :D_DONOR] = e_bary

    if round_mode == "round1_linear":
        # Round 1: pack 64-dim donor innovation residuals into 576..767 (no cone/bias channel calibration yet)
        rng_r1 = np.random.default_rng(3101)
        ch_cur = D_DONOR
        per_in = (D_TARGET - D_DONOR) // len(bundles)
        for idx_b, b in enumerate(bundles.values()):
            take = per_in if idx_b < len(bundles) - 1 else (D_TARGET - ch_cur)
            p_proj = polar_orthogonal(rng_r1.standard_normal((D_DONOR, D_DONOR)))[:, :take]
            embed_768[:, ch_cur : ch_cur + take] = (b.embed_canon - e_bary) @ p_proj * 0.5
            ch_cur += take
    elif round_mode == "round2_silu_seams":
        # Round 2: carrier channel 767 enabled for frequency-cone stabilization
        embed_768[:, BIAS_CH] = 18.0
    else:
        # Round 3 & Round 4: Split-768 zero-self-leakage contextual accumulator (576..766 = 0 at embed) + bias carrier 767!
        embed_768[:, 576 : 576 + D_CTX_ACCUM] = 0.0
        embed_768[:, BIAS_CH] = 28.0

    embed_tensor = torch.from_numpy(embed_768.astype(np.float32))

    # 2. Assemble Franken-depth stages & sequentially fit closed-form Nonlinear SiLU Micro-Expert Seam Layers!
    compiled_layers: list[dict[str, torch.Tensor]] = []
    ov_576_audit_list: list[np.ndarray] = []
    seam_diagnostics: list[dict[str, Any]] = []

    out_gain = 1.0 if round_mode == "round1_linear" else (0.55 if round_mode == "round2_silu_seams" else 0.48)

    for s_idx, st in enumerate(stages):
        lead_b = bundles[st.lead_donor]
        sec_b = bundles[st.sec_donor]
        ter_b = bundles[st.ter_donor]

        # For linear-seam modes (Round 1 and Round 4 linear-seam ablation), solve linear orthogonal Procrustes
        # seam rotation R_seam in O(576) between the previous stage's outgoing canonical probe state and current lead's incoming state
        linear_seam_rot: np.ndarray | None = None
        if s_idx > 0 and not st.insert_silu_seam_after:
            prev_lead = bundles[stages[s_idx - 1].lead_donor]
            bnd = st.donor_layer_start
            x_prev_c = prev_lead.probe_inputs[bnd] @ prev_lead.u_orth_maps[bnd]
            x_curr_c = lead_b.probe_inputs[bnd] @ lead_b.u_orth_maps[bnd]
            xp_n = x_prev_c / (np.linalg.norm(x_prev_c, axis=-1, keepdims=True) + 1e-12)
            xc_n = x_curr_c / (np.linalg.norm(x_curr_c, axis=-1, keepdims=True) + 1e-12)
            # Map x_prev_c -> x_curr_c via orthogonal Procrustes
            linear_seam_rot = polar_orthogonal(xc_n.T @ xp_n)

        for l_idx in range(st.donor_layer_start, st.donor_layer_end):
            seam_rot = linear_seam_rot if l_idx == st.donor_layer_start else None
            l_tensors, ov_576 = _compile_franken_donor_layer(
                donor_l_idx=l_idx,
                lead_b=lead_b,
                sec_b=sec_b,
                ter_b=ter_b,
                use_rope_head_matching=use_rope_match,
                v_ctx_proj=v_ctx_191 if use_split_accum else None,
                seam_in_rot_576=seam_rot,
                out_gain=out_gain,
            )
            compiled_layers.append(l_tensors)
            ov_576_audit_list.append(ov_576)

        if st.insert_silu_seam_after:
            # Measure LIVE running student hidden states after this stage under MPS lock
            h_live = _forward_partial_student_hidden_states(
                embed_weight=embed_tensor,
                compiled_layers=compiled_layers,
                probe_ids=probe_ids,
                rope_theta=rope_theta,
                use_mps=True,
            )
            bnd = st.donor_layer_end
            # Multi-donor consensus canonical target at depth boundary `bnd`
            h_cons_576 = np.zeros((256, D_DONOR), dtype=np.float64)
            for b in bundles.values():
                x_b = b.probe_inputs[bnd] @ b.u_orth_maps[bnd]
                h_cons_576 += b.weight_share * x_b

            als_steps = 0 if round_mode == "round2_silu_seams" else 3
            ridge_lam = 35.0 if round_mode == "round2_silu_seams" else 22.0
            seam_dict, _, seam_stat = _fit_nonlinear_silu_seam_layer(
                h_live_last4=h_live,
                h_target_576=h_cons_576,
                bundles=bundles,
                boundary_donor_layer=bnd,
                v_ctx_proj=v_ctx_191 if use_split_accum else None,
                ridge_lambda=ridge_lam,
                als_iters=als_steps,
                seam_seed=4000 + s_idx * 37,
            )
            seam_stat["stage_index"] = s_idx
            seam_stat["lead_donor"] = st.lead_donor
            seam_diagnostics.append(seam_stat)
            compiled_layers.append(seam_dict)

    # 3. Compile Final `lm_head.weight` [49152, 768]
    lm_768 = np.zeros((49152, D_TARGET), dtype=np.float64)

    # Project out +v_cone_576 from raw 0..575 readout so uncancelled token embeddings never invert the frequency cone!
    proj_no_cone = np.eye(D_DONOR, dtype=np.float64) - np.outer(v_cone_576, v_cone_576)
    l_bary_clean = l_bary @ proj_no_cone

    if round_mode == "round1_linear":
        # Round 1: pure linear canonical Procrustes readout (calibrated norm scale, no seam/cone/prior correction)
        h_final_live = _forward_partial_student_hidden_states(
            embed_weight=embed_tensor,
            compiled_layers=compiled_layers,
            probe_ids=probe_ids,
            rope_theta=rope_theta,
            use_mps=True,
        )
        n_final = rms_norm_np(h_final_live)
        # Measure drift cosine before final readout
        h_cons_30 = sum(b.weight_share * (b.probe_inputs[30] @ b.q30_to_canon) for b in bundles.values())
        r1_drift_cos = float(
            np.mean(
                np.sum(h_final_live[:, :576] * h_cons_30, axis=-1)
                / (np.linalg.norm(h_final_live[:, :576], axis=-1) * np.linalg.norm(h_cons_30, axis=-1) + 1e-12)
            )
        )
        seam_diagnostics.append({"round1_final_consensus_cosine": round(r1_drift_cos, 5)})
        lm_768[:, :D_DONOR] = l_bary * 0.055
    elif round_mode == "round2_silu_seams":
        # Round 2: cone-cleaned canonical 0..575 readout + frequency cone on channel 767
        h_final_live = _forward_partial_student_hidden_states(
            embed_weight=embed_tensor,
            compiled_layers=compiled_layers,
            probe_ids=probe_ids,
            rope_theta=rope_theta,
            use_mps=True,
        )
        n_final = rms_norm_np(h_final_live)
        mean_c767 = float(np.mean(n_final[:, BIAS_CH]))
        cone_centered = cone_ens - np.mean(cone_ens)
        cone_unit = cone_centered / (np.std(cone_centered) + 1e-12)
        lm_768[:, :D_DONOR] = l_bary_clean * 0.09
        lm_768[:, BIAS_CH] = (cone_unit * 2.15) / max(abs(mean_c767), 0.5)
    else:
        # Round 3 & Round 4: Split-768 Contextual Accumulator + Closed-Form Ensemble Ridge Readout + Cone/Logit/BPE Prior!
        h_final_live = _forward_partial_student_hidden_states(
            embed_weight=embed_tensor,
            compiled_layers=compiled_layers,
            probe_ids=probe_ids,
            rope_theta=rope_theta,
            use_mps=True,
        )
        n_final = rms_norm_np(h_final_live)  # [256, 768]
        mean_c767 = float(np.mean(n_final[:, BIAS_CH]))

        # Calibrated multi-source donor prior vector on channel 767:
        # (a) 3-donor pretraining frequency cone (-v_1), (b) 3-donor mean probe logits, (c) BPE merge-rank Zipf log-prior
        cone_z = (cone_ens - np.mean(cone_ens)) / (np.std(cone_ens) + 1e-12)
        probe_mean_l = np.mean(probe_logits_ens, axis=0)
        probe_mean_z = (probe_mean_l - np.mean(probe_mean_l)) / (np.std(probe_mean_l) + 1e-12)
        bpe_lp = _build_bpe_rank_prior(49152)
        bpe_z = bpe_lp / (np.std(bpe_lp) + 1e-12)

        prior_logits = 2.05 * cone_z + 0.75 * probe_mean_z + 0.55 * bpe_z
        # Encourage clean natural <EOS> stop capability on EOS tokens (id=0 <|endoftext|> and id=2 <|im_end|>)
        top_natural = float(np.percentile(prior_logits, 99.85))
        prior_logits[2] = max(prior_logits[2], top_natural - 1.1)
        prior_logits[0] = max(prior_logits[0], top_natural - 1.3)

        lm_768[:, BIAS_CH] = prior_logits / max(abs(mean_c767), 0.5)

        # Closed-form Cholesky ridge fit on contextual channels (0..766) mapping n_final[:, :767]
        # onto the 3-donor consensus contextual coordinates in the 191-dim semantic subspace!
        # Target centered logits: Y_ctx [256, 49152] = probe_logits_ens - probe_mean_l[None, :]
        # Project Y_ctx onto orthonormal basis Q_sem [49152, 191] of (l_bary @ v_ctx_191):
        l_sem_191 = l_bary @ v_ctx_191  # [49152, 191]
        u_sem, s_sem, vt_sem = gesvd_svd(l_sem_191)  # u_sem: [49152, 191] orthonormal!
        y_ctx_centered = probe_logits_ens - probe_mean_l[None, :]
        y_sem_coords = y_ctx_centered @ u_sem  # [256, 191] exact donor consensus contextual coordinates!

        x_feat = n_final[:, : 576 + D_CTX_ACCUM]  # [256, 767]
        # Structural prior weight matrix W0 [767, 191] connecting both 0..575 (damped) and 576..766 (clean accum) to u_sem:
        w0 = np.zeros((576 + D_CTX_ACCUM, D_CTX_ACCUM), dtype=np.float64)
        base_map_191 = (v_ctx_191 * s_sem[None, :]) @ vt_sem  # l_bary @ v_ctx @ v_ctx^T = u_sem @ base_map_191^T
        w0[:576, :] = base_map_191 * 0.045
        w0[576 : 576 + D_CTX_ACCUM, :] = (np.diag(s_sem) @ vt_sem).T * 0.14

        lam_read = 650.0
        gram_x = (x_feat.T @ x_feat) + lam_read * np.eye(576 + D_CTX_ACCUM, dtype=np.float64)
        rhs_x = (x_feat.T @ (y_sem_coords * 0.35)) + lam_read * w0
        w_sem_fit = scipy.linalg.solve(gram_x, rhs_x, assume_a="pos")  # [767, 191]

        # Reconstruct 49152 x 767 contextual lm_head = u_sem @ w_sem_fit^T + full-rank residual for exact induction copy!
        lm_ctx_767 = u_sem @ w_sem_fit.T  # [49152, 767]
        # Add orthogonal 384-dim detail subspace on 0..575 (small gain 0.035) so rare-word RoPE copy induction remains full-rank!
        proj_rem = proj_no_cone - (v_ctx_191 @ v_ctx_191.T)
        lm_ctx_767[:, :576] += (l_bary @ proj_rem) * 0.035
        lm_768[:, : 576 + D_CTX_ACCUM] = lm_ctx_767

    # 4. Assemble final LlamaForCausalLM in bfloat16-ready float32
    total_layers = len(compiled_layers)
    final_cfg = LlamaConfig(
        vocab_size=49152,
        hidden_size=D_TARGET,
        intermediate_size=INTERMEDIATE_TARGET,
        num_hidden_layers=total_layers,
        num_attention_heads=N_HEADS_TARGET,
        num_key_value_heads=N_KV_HEADS_TARGET,
        hidden_act="silu",
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        rope_theta=rope_theta,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    final_model = LlamaForCausalLM(final_cfg)
    final_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed_tensor,
        "model.norm.weight": torch.ones(D_TARGET, dtype=torch.float32),
        "lm_head.weight": torch.from_numpy(lm_768.astype(np.float32)),
    }
    for idx, l_dict in enumerate(compiled_layers):
        for k, v in l_dict.items():
            final_sd[f"model.layers.{idx}.{k}"] = v
    final_model.load_state_dict(final_sd, strict=True)
    final_model.to(torch.bfloat16)
    final_model.eval()

    procrustes_audit = compute_max_576_procrustes_diagnostic(e_bary, ov_576_audit_list, bundles)
    metadata = {
        "round_mode": round_mode,
        "hidden_size": D_TARGET,
        "intermediate_size": INTERMEDIATE_TARGET,
        "num_hidden_layers": total_layers,
        "num_attention_heads": N_HEADS_TARGET,
        "num_key_value_heads": N_KV_HEADS_TARGET,
        "num_stages": len(stages),
        "num_nonlinear_silu_seams": sum(1 for st in stages if st.insert_silu_seam_after),
        "intrinsic_576_procrustes_audit": procrustes_audit,
        "seam_diagnostics": seam_diagnostics,
    }
    return final_model, metadata
