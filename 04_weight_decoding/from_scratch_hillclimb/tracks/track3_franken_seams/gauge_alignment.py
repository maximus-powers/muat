"""Gauge recovery, shared-vocabulary Procrustes canonicalization, and 2D RoPE GQA head matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import scipy.linalg
import scipy.optimize
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

DONOR_SPECS: list[tuple[str, float]] = [
    ("donor_01_smollm_v1_instruct", 10000.0),
    ("donor_02_smollm2_base", 100000.0),
    ("donor_03_smollm2_step240k", 10000.0),
]


@dataclass
class DonorAlignedBundle:
    """Gauge-aligned donor parameters and canonical probe trajectories."""

    donor_id: str
    rope_theta: float
    weight_share: float
    raw_weights: dict[str, torch.Tensor]
    probe_inputs: list[np.ndarray]  # length 31, each [256, 576] in scrambled gauge
    u_in_maps: list[np.ndarray]  # length 31, each [576_scr, 576_canon] mapping Q_{m,l} -> canonical 576
    u_orth_maps: list[np.ndarray]  # length 31, each [576_scr, 576_canon] exact orthogonal maps
    q30_to_canon: np.ndarray  # [576_scr_L30, 576_canon] exact full-rank tied-embedding map
    embed_canon: np.ndarray  # [49152, 576]
    lm_head_canon: np.ndarray  # [49152, 576]
    freq_cone_logits: np.ndarray  # [49152] exact pretraining frequency cone (-v_1)
    probe_logits_full: np.ndarray  # [256, 49152] exact gauge-invariant unscrambled probe logits


def gesvd_svd(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Safe float64 SVD via LAPACK DGESVD avoiding Apple Accelerate DGESDD instability."""
    return scipy.linalg.svd(mat, full_matrices=False, lapack_driver="gesvd")


def polar_orthogonal(mat: np.ndarray) -> np.ndarray:
    """Exact orthogonal polar factor U @ Vt in O(d)."""
    u, _, vt = gesvd_svd(mat)
    return u @ vt


def rms_norm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _rms_norm_t(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    seqlen = q.shape[2]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim)))
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float64), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
    cos_v = emb.cos()
    sin_v = emb.sin()
    return q * cos_v + _rotate_half(q) * sin_v, k * cos_v + _rotate_half(k) * sin_v


def forward_scrambled_attention(
    h_seq: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    rope_theta: float,
) -> torch.Tensor:
    """Exact float64 GQA causal self-attention forward pass in donor scrambled gauge."""
    bsz, seqlen, _ = h_seq.shape
    nh = _rms_norm_t(h_seq)
    q = (nh @ wq.T).view(bsz, seqlen, 9, 64).transpose(1, 2)
    k = (nh @ wk.T).view(bsz, seqlen, 3, 64).transpose(1, 2)
    v = (nh @ wv.T).view(bsz, seqlen, 3, 64).transpose(1, 2)
    qr, kr = _apply_rope(q, k, rope_theta)
    cmask = torch.triu(torch.full((seqlen, seqlen), float("-inf"), dtype=torch.float64), diagonal=1)
    scores = (qr @ kr.repeat_interleave(3, dim=1).transpose(-2, -1)) / 8.0 + cmask
    attn_w = torch.softmax(scores, dim=-1)
    ctx = (attn_w @ v.repeat_interleave(3, dim=1)).transpose(1, 2).contiguous().view(bsz, seqlen, 576)
    return ctx @ wo.T


def match_best_complementary_gqa_group(
    lead_sd: dict[str, torch.Tensor],
    comp_sd: dict[str, torch.Tensor],
    layer_idx: int,
) -> tuple[int, list[int], float]:
    """Select the complementary donor GQA KV-group (and 2D-RoPE Q-head ordering) maximizing spectral diversity & RoPE coherence.

    Uses gauge-invariant QK^T 64x64 blocks (W_q[h] @ W_k[g]^T cancels O(576) residual gauge identically)
    to score 2D RoPE (i, i+32) rotational plane concentration and pick the highest-energy complementary group
    least redundant with the lead donor's groups.
    """
    p = f"model.layers.{layer_idx}.self_attn"
    wq_l = lead_sd[f"{p}.q_proj.weight"].float().numpy().astype(np.float64).reshape(9, 64, 576)
    wk_l = lead_sd[f"{p}.k_proj.weight"].float().numpy().astype(np.float64).reshape(3, 64, 576)
    wq_c = comp_sd[f"{p}.q_proj.weight"].float().numpy().astype(np.float64).reshape(9, 64, 576)
    wk_c = comp_sd[f"{p}.k_proj.weight"].float().numpy().astype(np.float64).reshape(3, 64, 576)
    wv_c = comp_sd[f"{p}.v_proj.weight"].float().numpy().astype(np.float64).reshape(3, 64, 576)
    wo_c = comp_sd[f"{p}.o_proj.weight"].float().numpy().astype(np.float64).reshape(576, 9, 64)

    lead_blocks = [
        [wq_l[3 * gl + r] @ wk_l[gl].T for r in range(3)]
        for gl in range(3)
    ]

    best_group = 0
    best_q_order = [0, 1, 2]
    best_score = -1e18

    for gc in range(3):
        comp_blocks = [wq_c[3 * gc + r] @ wk_c[gc].T for r in range(3)]
        # Measure 2D RoPE (i, i+32) plane energy + OV circuit energy
        rope_plane_e = 0.0
        total_qk_e = 0.0
        for blk in comp_blocks:
            total_qk_e += float(np.sum(blk * blk))
            for i in range(32):
                sub = blk[[i, i + 32]][:, [i, i + 32]]
                rope_plane_e += float(np.sum(sub * sub))
        rope_conc = np.sqrt(rope_plane_e / max(total_qk_e, 1e-12))

        ov_energy = sum(
            float(np.linalg.norm(wo_c[:, 3 * gc + r, :] @ wv_c[gc]))
            for r in range(3)
        )

        # Find closest lead group and align sub-head ordering via Hungarian assignment on 64x64 RoPE blocks
        max_sim_to_lead = 0.0
        best_perm_for_gc = [0, 1, 2]
        for gl in range(3):
            sim_mat = np.zeros((3, 3), dtype=np.float64)
            for rc in range(3):
                bc = comp_blocks[rc]
                nc = np.linalg.norm(bc) + 1e-12
                for rl in range(3):
                    bl = lead_blocks[gl][rl]
                    nl = np.linalg.norm(bl) + 1e-12
                    sim_mat[rc, rl] = np.sum(bc * bl) / (nc * nl)
            ri, ci = scipy.optimize.linear_sum_assignment(-np.abs(sim_mat))
            mean_sim = float(np.mean(np.abs(sim_mat[ri, ci])))
            if mean_sim > max_sim_to_lead:
                max_sim_to_lead = mean_sim
                order = [0, 0, 0]
                for r_src, r_dst in zip(ri.tolist(), ci.tolist()):
                    order[r_dst] = 3 * gc + r_src
                best_perm_for_gc = order

        # Reward strong 2D RoPE concentration + strong OV circuit + non-redundancy (1 - max_sim_to_lead)
        score = rope_conc * np.log1p(ov_energy) * (1.15 - 0.5 * max_sim_to_lead)
        if score > best_score:
            best_score = score
            best_group = gc
            best_q_order = best_perm_for_gc

    return best_group, best_q_order, float(best_score)


def _compute_freq_cone_and_probe_logits(
    l_np: np.ndarray,
    x30_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact gauge-invariant unscrambled probe logits and pretraining frequency cone (-v_1)."""
    nx30 = rms_norm_np(x30_np)
    probe_logits = nx30 @ l_np.T  # [256, 49152], exact because Q_30 cancels!

    # Top right eigenvector of L^T L is the anisotropic representation cone v_1
    _, evecs = scipy.linalg.eigh(l_np.T @ l_np)
    v1 = evecs[:, -1]
    cone_raw = l_np @ v1
    # Orient toward high-frequency natural tokens (same orientation as mean probe logits on punctuation/articles)
    if float(np.corrcoef(cone_raw, probe_logits.mean(axis=0))[0, 1]) < 0.0:
        v1 = -v1
        cone_raw = -cone_raw
    return cone_raw, probe_logits


def align_donor_pool(
    scrambled_root: Path,
    donor_weights: dict[str, float],
    mode: str = "unrolled_rope_wiener",
    wiener_tau_rel: float = 0.045,
    nullspace_floor: float = 0.08,
) -> dict[str, DonorAlignedBundle]:
    """Align all active scrambled donors into a shared 576-dim canonical embedding gauge.

    Args:
        scrambled_root: Path to `/private/tmp/muat-fs-hillclimb/scrambled_donors`.
        donor_weights: Mapping from donor_id to non-negative weight share.
        mode: `'linear_procrustes'` (Round 1) or `'unrolled_rope_wiener'` (Rounds 2-4).
        wiener_tau_rel: Relative singular-value threshold for Wiener nullspace damping.
        nullspace_floor: Residual weight on 4,096-token vocabulary Logit-Lens completion.
    """
    probe_ids = load_file(str(scrambled_root / "probe_tokens.safetensors"))["probe_input_ids"]

    # Reference canonical 576-dim space: donor_02 Layer-0 gauge rotated by a deterministic orthogonal seed
    # MIXING all active donors' embeddings so the canonical basis itself is never aligned to a single raw donor!
    raw_ws: dict[str, dict[str, torch.Tensor]] = {}
    raw_ps: dict[str, dict[str, torch.Tensor]] = {}
    embs_scr: dict[str, np.ndarray] = {}
    lms_scr: dict[str, np.ndarray] = {}

    active_specs = [(did, theta) for did, theta in DONOR_SPECS if donor_weights.get(did, 0.0) > 0.0]
    for did, _ in active_specs:
        raw_ws[did] = load_file(str(scrambled_root / did / "model.safetensors"))
        raw_ps[did] = load_file(str(scrambled_root / did / "neutral_probe_interface.safetensors"))
        embs_scr[did] = raw_ws[did]["model.embed_tokens.weight"].float().numpy().astype(np.float64)
        lms_scr[did] = raw_ws[did]["lm_head.weight"].float().numpy().astype(np.float64)

    # Build shared-vocabulary Procrustes canonical embedding template across active donors
    anchor_id = active_specs[0][0]
    rng = np.random.default_rng(20261219)
    q_canon_twist = polar_orthogonal(rng.standard_normal((576, 576)))
    e_ref = (embs_scr[anchor_id] / (np.linalg.norm(embs_scr[anchor_id]) / np.sqrt(49152.0))) @ q_canon_twist

    r_emb_to_canon: dict[str, np.ndarray] = {}
    for _ in range(2):
        bary = np.zeros_like(e_ref)
        for did, _ in active_specs:
            w_share = float(donor_weights[did])
            e_m = embs_scr[did]
            e_m_n = e_m / (np.linalg.norm(e_m, axis=-1, keepdims=True) + 1e-12)
            ref_n = e_ref / (np.linalg.norm(e_ref, axis=-1, keepdims=True) + 1e-12)
            # e_m @ R_m ~ e_ref  =>  R_m = polar(e_m^T @ e_ref)
            r_m = polar_orthogonal(e_m_n.T @ ref_n)
            r_emb_to_canon[did] = r_m
            bary += w_share * (e_m @ r_m)
        e_ref = bary

    v_sub = np.arange(0, 49152, 12)
    bundles: dict[str, DonorAlignedBundle] = {}

    for did, theta in active_specs:
        w_sd = raw_ws[did]
        p_sd = raw_ps[did]
        e_np = embs_scr[did]
        l_np = lms_scr[did]
        r0_canon = r_emb_to_canon[did]  # maps Q_{m,0} -> canonical 576

        # Exact full-rank 576 tied-embedding bridge: E_scr @ M_0_30 = L_scr => M_0_30 = Q_0 diag(gamma) Q_30^T
        m_0_30 = scipy.linalg.solve(e_np.T @ e_np, e_np.T @ l_np, assume_a="pos")
        q0_q30t = polar_orthogonal(m_0_30)
        q30_to_canon = q0_q30t.T @ r0_canon  # maps Q_{m,30} -> Q_{m,0} -> canonical 576!

        xs = [p_sd[f"layer_{l:02d}_in"].float().numpy().astype(np.float64) for l in range(31)]
        cone_logits, probe_logits = _compute_freq_cone_and_probe_logits(l_np, xs[30])

        u_orth: list[np.ndarray] = [r0_canon]
        u_in: list[np.ndarray] = [r0_canon]

        if mode == "linear_procrustes":
            # Round 1: pure consecutive linear orthogonal Procrustes X_l -> X_{l+1} without sublayer unrolling or damping
            for l in range(30):
                xl_n = xs[l] / (np.linalg.norm(xs[l], axis=-1, keepdims=True) + 1e-12)
                xl1_n = xs[l + 1] / (np.linalg.norm(xs[l + 1], axis=-1, keepdims=True) + 1e-12)
                # xs[l+1] @ T_back ~ xs[l] => T_back = polar(xs[l+1]^T @ xs[l]) maps Q_{l+1} -> Q_l
                t_ql1_to_ql = polar_orthogonal(xl1_n.T @ xl_n)
                u_next = t_ql1_to_ql @ u_orth[l]
                u_orth.append(u_next)
                u_in.append(u_next)
        else:
            # Rounds 2-4: sequential 24-token SelfAttn + SwiGLU unrolling + 4,096-vocab Logit-Lens completion + Wiener shrinkage
            h_seq_canon = torch.from_numpy(e_np @ r0_canon)[probe_ids].clone()
            h_voc_canon = (e_np[v_sub] @ r0_canon).copy()
            l_voc_canon = (l_np[v_sub] @ q30_to_canon).copy()

            for l in range(30):
                ps = f"model.layers.{l}"
                wq = w_sd[f"{ps}.self_attn.q_proj.weight"].to(torch.float64)
                wk = w_sd[f"{ps}.self_attn.k_proj.weight"].to(torch.float64)
                wv = w_sd[f"{ps}.self_attn.v_proj.weight"].to(torch.float64)
                wo = w_sd[f"{ps}.self_attn.o_proj.weight"].to(torch.float64)
                wg = w_sd[f"{ps}.mlp.gate_proj.weight"].to(torch.float64)
                wu = w_sd[f"{ps}.mlp.up_proj.weight"].to(torch.float64)
                wd = w_sd[f"{ps}.mlp.down_proj.weight"].to(torch.float64)

                xl_t = torch.from_numpy(xs[l])
                xl1_t = torch.from_numpy(xs[l + 1])

                # Rotate 24-token sequence into scrambled gauge Q_l and teacher-force last 4 probe positions
                h_seq_ql = h_seq_canon @ torch.from_numpy(u_orth[l].T)
                h_seq_ql[:, -4:, :] = xl_t.view(64, 4, 576)

                attn_full = forward_scrambled_attention(h_seq_ql, wq, wk, wv, wo, theta)
                attn_last4 = attn_full[:, -4:, :].reshape(256, 576)

                # 4,096-vocab MLP response in Q_{l+1}
                h_voc_ql = h_voc_canon @ u_orth[l].T
                nv = rms_norm_np(h_voc_ql)
                wg_np, wu_np, wd_np = wg.numpy(), wu.numpy(), wd.numpy()
                mlp_voc_ql1 = (silu_np(nv @ wg_np.T) * (nv @ wu_np.T)) @ wd_np.T

                nm0 = _rms_norm_t(xl_t)
                mlp_p = (F.silu(nm0 @ wg.T) * (nm0 @ wu.T)) @ wd.T
                tl_probe = np.eye(576, dtype=np.float64)
                u_s = np.eye(576, dtype=np.float64)
                s_s = np.ones(576, dtype=np.float64)
                vt_s = np.eye(576, dtype=np.float64)

                for it in range(3):
                    tgt = (xl1_t - attn_last4 - mlp_p).numpy()
                    xl_np = xs[l]
                    xl_n = xl_np / (np.linalg.norm(xl_np, axis=-1, keepdims=True) + 1e-12)
                    tg_n = tgt / (np.linalg.norm(tgt, axis=-1, keepdims=True) + 1e-12)
                    cov_p = (tg_n.T @ xl_n) / 256.0 + (tgt.T @ xl_np) / (
                        np.linalg.norm(tgt) * np.linalg.norm(xl_np) + 1e-12
                    )
                    if it == 2:
                        mv_n = mlp_voc_ql1 / (np.linalg.norm(mlp_voc_ql1, axis=-1, keepdims=True) + 1e-12)
                        hv_n = h_voc_ql / (np.linalg.norm(h_voc_ql, axis=-1, keepdims=True) + 1e-12)
                        lv_ql = l_voc_canon @ u_orth[l].T
                        lv_n = lv_ql / (np.linalg.norm(lv_ql, axis=-1, keepdims=True) + 1e-12)
                        c_mh = (mv_n.T @ hv_n) / float(len(v_sub))
                        c_ml = (mv_n.T @ lv_n) / float(len(v_sub))
                        sh = float(np.sign(np.sum(tl_probe * c_mh)) or 1.0)
                        sl = float(np.sign(np.sum(tl_probe * c_ml)) or 1.0)
                        cov_tot = cov_p + 0.025 * (sh * c_mh + sl * c_ml)
                        u_s, s_s, vt_s = gesvd_svd(cov_tot)
                        tl_orth = u_s @ vt_s
                    else:
                        u_s, s_s, vt_s = gesvd_svd(cov_p)
                        tl_probe = u_s @ vt_s
                        tl_orth = tl_probe

                    h_mid = xl_t + attn_last4 @ torch.from_numpy(tl_orth)
                    nm = _rms_norm_t(h_mid)
                    mlp_p = (F.silu(nm @ wg.T) * (nm @ wu.T)) @ wd.T

                # tl_orth maps Q_l -> Q_{l+1} as row-transpose: xl @ tl_orth.T ~ xl1 => xl1 @ tl_orth ~ xl
                u_next_orth = tl_orth @ u_orth[l]  # maps Q_{l+1} -> canonical 576
                u_orth.append(u_next_orth)

                tau = wiener_tau_rel * s_s[0]
                w_sh = nullspace_floor + (1.0 - nullspace_floor) * (s_s ** 2) / (s_s ** 2 + tau ** 2 + 1e-30)
                tl_damped = (u_s * w_sh[None, :]) @ vt_s
                u_in.append(tl_damped @ u_orth[l])

                with torch.no_grad():
                    h_mid_f = h_seq_ql + attn_full @ torch.from_numpy(tl_orth)
                    nm_f = _rms_norm_t(h_mid_f)
                    mlp_f = (F.silu(nm_f @ wg.T) * (nm_f @ wu.T)) @ wd.T
                    h_seq_canon = (h_mid_f @ torch.from_numpy(tl_orth.T) + mlp_f) @ torch.from_numpy(u_next_orth)
                h_voc_canon = h_voc_canon + 0.2 * (mlp_voc_ql1 @ u_next_orth)

        bundles[did] = DonorAlignedBundle(
            donor_id=did,
            rope_theta=theta,
            weight_share=float(donor_weights[did]),
            raw_weights=w_sd,
            probe_inputs=xs,
            u_in_maps=u_in,
            u_orth_maps=u_orth,
            q30_to_canon=q30_to_canon,
            embed_canon=e_np @ r0_canon,
            lm_head_canon=l_np @ q30_to_canon,
            freq_cone_logits=cone_logits,
            probe_logits_full=probe_logits,
        )

    return bundles
