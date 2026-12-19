#!/usr/bin/env python3
"""Round 2 Compiler: Full-depth K=30 closed-loop Progressive Behavioral-Residual Block Booster with O(576) gauge recovery and 2D RoPE rotary-pair linear assignment."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

HILLCLIMB_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HILLCLIMB_DIR))

from tools.probe_interface import (  # noqa: E402
    RUNTIME_ROOT,
    SCRAMBLED_ROOT,
    list_scrambled_donors,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)
from tracks.track1_block_booster.src.compile_round1 import (  # noqa: E402
    EVAL_SLOT_DIR,
    compute_subspace_procrustes_diagnostic,
    orth_proj,
    solve_cholesky_ridge,
    verify_lock_integrity,
)
from tracks.track1_block_booster.src.recover_all_donors_gauges import GAUGE_CACHE_DIR  # noqa: E402
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_fast_mps_gauge import build_diverse_disjoint_corpus  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import mps_lock  # noqa: E402


def rms_norm_f64(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)


def clean_eval_slot_top_level(slot_dir: Path) -> None:
    slot_dir.mkdir(parents=True, exist_ok=True)
    for p in slot_dir.iterdir():
        if p.is_file():
            p.unlink()


def solve_rope_pair_assignment(donor_theta: float, student_theta: float, max_pos: int = 192) -> tuple[np.ndarray, float]:
    """Use scipy.optimize.linear_sum_assignment to match 32 2D RoPE rotary frequency pairs between donor_theta and student_theta."""
    j = np.arange(32, dtype=np.float64)
    w_don = 1.0 / (donor_theta ** (2.0 * j / 64.0))  # [32]
    w_stu = 1.0 / (student_theta ** (2.0 * j / 64.0))  # [32]
    dt = np.arange(1, max_pos + 1, dtype=np.float64)  # [max_pos]
    # Weight short/medium induction distances more strongly (1 / sqrt(dt))
    pos_w = 1.0 / np.sqrt(dt)
    pos_w = pos_w / pos_w.sum()

    # Phase chordal distance |exp(i w_d dt) - exp(i w_s dt)|^2 = 2 - 2 cos((w_d - w_s) dt)
    diff_w = w_don[:, None, None] - w_stu[None, :, None]  # [32, 32, 1]
    cost = np.sum(pos_w[None, None, :] * (2.0 - 2.0 * np.cos(diff_w * dt[None, None, :])), axis=-1)  # [32, 32]
    row_ind, col_ind = linear_sum_assignment(cost)
    # col_ind[j] = student rotary slot assigned to donor rotary pair j!
    # Build permutation of 64 head dims: student slot s receives donor pair donor_for_stu[s]
    donor_for_stu = np.zeros(32, dtype=np.int64)
    for r, c in zip(row_ind, col_ind):
        donor_for_stu[c] = r
    perm64 = np.concatenate([donor_for_stu, donor_for_stu + 32])
    mean_cost = float(cost[row_ind, col_ind].mean())
    return perm64, mean_cost


def permute_qk_rope_rows(w_qk: torch.Tensor, perm64: np.ndarray) -> torch.Tensor:
    """Apply 2D RoPE rotary-pair assignment perm64 inside every 64-dim head of q_proj or k_proj."""
    n_heads = w_qk.shape[0] // 64
    d_in = w_qk.shape[1]
    idx = torch.from_numpy(perm64).to(dtype=torch.long)
    return w_qk.view(n_heads, 64, d_in)[:, idx, :].reshape(n_heads * 64, d_in)


def load_cached_gauges(did: str) -> list[torch.Tensor]:
    npz_path = GAUGE_CACHE_DIR / f"{did}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing recovered gauge cache: {npz_path}")
    data = np.load(npz_path)
    return [torch.from_numpy(data[f"M_{l:02d}"]).to(torch.float64) for l in range(31)]


def unscrambled_donor_rollout(
    did: str,
    sd: dict[str, torch.Tensor],
    m_gauges: list[torch.Tensor],
    seq_ids: torch.Tensor,  # [B, T]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run unscrambled donor in its canonical Q_{m,0} residual stream (with middle-layer energy normalization) under short MPS lock."""
    theta = 100000.0 if "smollm2_base" in did else 10000.0
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Pre-transform weights into donor's unified Q_{m,0} gauge on CPU float32
    emb_q0 = sd["model.embed_tokens.weight"].to(torch.float64)
    # Normalize donor residual scale by embedding Frobenius norm so early high-LR donor_03 does not dominate!
    scale_c = 1000.0 / float(emb_q0.norm().item())
    emb_scaled = (emb_q0 * scale_c).to(torch.float32)

    wq_l, wk_l, wv_l, wo_l, wg_l, wu_l, wd_l = [], [], [], [], [], [], []
    for l in range(30):
        p = f"model.layers.{l}"
        ml_in = m_gauges[l]
        ml_out = m_gauges[l + 1]
        wq_l.append((sd[f"{p}.self_attn.q_proj.weight"].to(torch.float64) @ ml_in).to(torch.float32))
        wk_l.append((sd[f"{p}.self_attn.k_proj.weight"].to(torch.float64) @ ml_in).to(torch.float32))
        wv_l.append((sd[f"{p}.self_attn.v_proj.weight"].to(torch.float64) @ ml_in).to(torch.float32))
        wo_l.append(((ml_out.T @ sd[f"{p}.self_attn.o_proj.weight"].to(torch.float64)) * scale_c).to(torch.float32))
        wg_l.append((sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64) @ ml_in).to(torch.float32))
        wu_l.append((sd[f"{p}.mlp.up_proj.weight"].to(torch.float64) @ ml_in).to(torch.float32))
        wd_l.append(((ml_out.T @ sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)) * scale_c).to(torch.float32))

    pre_attn_states: list[torch.Tensor] = []
    mid_states: list[torch.Tensor] = []

    with mps_lock():
        ids_d = seq_ids.to(device)
        h = emb_scaled.to(device)[ids_d]  # [B, T, 576]
        B, T, _ = h.shape
        inv_f = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
        fr = torch.outer(torch.arange(T, dtype=torch.float32, device=device), inv_f)
        cs = torch.cat([fr.cos(), fr.cos()], dim=-1)[None, None, :, :]
        sn = torch.cat([fr.sin(), fr.sin()], dim=-1)[None, None, :, :]
        mk = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)[None, None, :, :]

        with torch.no_grad():
            for l in range(30):
                pre_attn_states.append(h.detach().cpu().to(torch.float64))
                hn = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                wq = wq_l[l].to(device)
                wk = wk_l[l].to(device)
                wv = wv_l[l].to(device)
                wo = wo_l[l].to(device)
                q = (hn @ wq.T).view(B, T, 9, 64).transpose(1, 2)
                k = (hn @ wk.T).view(B, T, 3, 64).transpose(1, 2)
                v = (hn @ wv.T).view(B, T, 3, 64).transpose(1, 2)
                qr = q * cs + rotate_half(q) * sn
                kr = (k * cs + rotate_half(k) * sn).repeat_interleave(3, dim=1)
                vr = v.repeat_interleave(3, dim=1)
                sc = (qr @ kr.transpose(-2, -1)) * (1.0 / 8.0)
                sc = sc.masked_fill(mk, -1e9)
                aw = torch.softmax(sc, dim=-1)
                h = h + (aw @ vr).transpose(1, 2).reshape(B, T, 576) @ wo.T
                mid_states.append(h.detach().cpu().to(torch.float64))

                hmn = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                wg = wg_l[l].to(device)
                wu = wu_l[l].to(device)
                wd = wd_l[l].to(device)
                h = h + (F.silu(hmn @ wg.T) * (hmn @ wu.T)) @ wd.T

            pre_attn_states.append(h.detach().cpu().to(torch.float64))  # index 30 = final pre-norm state!

    return pre_attn_states, mid_states


def compile_round2(
    output_dir: Path,
    donor_weights_list: list[float] | None = None,
    student_theta: float = 21544.3469,  # 10^(4.3333): geometric consensus of 10k, 100k, 10k!
    n_mlp_per_donor: int = 896,         # 3 * 896 = 2688 intermediate_size
    ridge_in: float = 0.015,
    ridge_out: float = 0.04,
    boost_blend: float = 0.65,
) -> dict[str, Any]:
    t0 = time.monotonic()
    verify_lock_integrity()

    donors = [d["donor_id"] for d in list_scrambled_donors()]
    weights = donor_weights_list or [0.34, 0.33, 0.33]
    donor_weight_map = {d: w for d, w in zip(donors, weights)}

    sds = {d: load_donor_weights(d) for d in donors}
    gauges = {d: load_cached_gauges(d) for d in donors}
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))

    # Canonical expanded residual width d_target = 756 (27 heads = 3*9, 9 kv_heads = 3*3, head_dim = 64)
    d_target = 756
    innov_dim = 60
    innov_scale = 0.68

    # Unscrambled donor embeddings E_m (scaled to norm 1000) and unembeddings L_m^{(Q_{m,0})} = L_m_scr @ M_{m,30}
    e_q0 = {}
    l_q0 = {}
    scale_c_map = {}
    for d in donors:
        em = sds[d]["model.embed_tokens.weight"].to(torch.float64)
        sc = 1000.0 / float(em.norm().item())
        scale_c_map[d] = sc
        e_q0[d] = em * sc
        lm = sds[d]["lm_head.weight"].to(torch.float64) @ gauges[d][30]
        l_q0[d] = lm

    e_normed = {d: e_q0[d] / float(e_q0[d].norm().item()) for d in donors}
    l_normed = {d: l_q0[d] / float(l_q0[d].norm().item()) for d in donors}

    # Build 3-donor SVD-whitened consensus + 3x60 lineage innovation subspaces (keeping Procrustes < 0.88 strictly!)
    cat_l = torch.cat([math.sqrt(max(w, 1e-6)) * l_normed[d] for d, w in zip(donors, weights)], dim=1)
    u_l, s_l, _ = torch.linalg.svd(cat_l, full_matrices=False)
    l_cons = u_l[:, :576] * (s_l[:576].pow(0.78)).unsqueeze(0)

    r_align: dict[str, torch.Tensor] = {}
    for _ in range(4):
        for d in donors:
            # Jointly align BOTH L_m^{(Q_0)} and E_m^{(Q_0)} into canonical 576 consensus!
            r_align[d] = orth_proj(l_cons.T @ l_normed[d])
        l_avg = sum(w * (l_normed[d] @ r_align[d].T) for d, w in zip(donors, weights))
        ul_a, sl_a, vtl_a = torch.linalg.svd(l_avg, full_matrices=False)
        l_cons = (ul_a * sl_a.pow(0.78).unsqueeze(0)) @ vtl_a

    e_avg = sum(w * (e_normed[d] @ r_align[d].T) for d, w in zip(donors, weights))
    ue_a, se_a, vte_a = torch.linalg.svd(e_avg, full_matrices=False)
    e_cons = (ue_a * se_a.pow(0.78).unsqueeze(0)) @ vte_a

    avg_e_frob = 1000.0
    avg_l_frob = sum(w * float(l_q0[d].norm().item()) for d, w in zip(donors, weights))
    e_shared = e_cons * (avg_e_frob / float(e_cons.norm().item()))
    l_shared = l_cons * (avg_l_frob / float(l_cons.norm().item()))

    e_innov, l_innov = [], []
    map_q0_to_can: dict[str, torch.Tensor] = {}  # [756, 576] mapping donor's Q_{m,0} residual stream into 756 canonical space!
    for idx, (d, w) in enumerate(zip(donors, weights)):
        res_l = (l_normed[d] @ r_align[d].T) - l_avg
        res_e = (e_normed[d] @ r_align[d].T) - e_avg
        _, _, vt_res = torch.linalg.svd(torch.cat([res_l, res_e], dim=0), full_matrices=False)
        vk = vt_res[:innov_dim].T  # [576, 60]
        e_in_d = res_e @ vk
        l_in_d = res_l @ vk
        e_in_d = e_in_d * (innov_scale * avg_e_frob / (float(e_in_d.norm().item()) + 1e-12) * math.sqrt(max(w, 1e-6)))
        l_in_d = l_in_d * (innov_scale * avg_l_frob / (float(l_in_d.norm().item()) + 1e-12) * math.sqrt(max(w, 1e-6)))
        e_innov.append(e_in_d)
        l_innov.append(l_in_d)

        m_to_can = torch.zeros(d_target, 576, dtype=torch.float64)
        m_to_can[:576, :] = r_align[d]
        m_to_can[576 + idx * innov_dim : 576 + (idx + 1) * innov_dim, :] = innov_scale * math.sqrt(max(w, 1e-6)) * (vk.T @ r_align[d])
        map_q0_to_can[d] = m_to_can

    emb_student = torch.cat([e_shared, *e_innov], dim=1)  # [49152, 756]
    emb_proc_sims = {
        d: round(compute_subspace_procrustes_diagnostic(emb_student, sds[d]["model.embed_tokens.weight"]), 5)
        for d in donors
    }
    print("Round 2 embed generalized Procrustes sims (< 0.88):", emb_proc_sims)
    assert max(emb_proc_sims.values()) < 0.88, f"Embed Procrustes >= 0.88: {emb_proc_sims}"

    # Solve 2D RoPE rotary-pair linear_sum_assignment for each donor against student_theta!
    rope_perms: dict[str, np.ndarray] = {}
    rope_costs: dict[str, float] = {}
    for d in donors:
        d_theta = 100000.0 if "smollm2_base" in d else 10000.0
        perm64, mcost = solve_rope_pair_assignment(d_theta, student_theta, max_pos=192)
        rope_perms[d] = perm64
        rope_costs[d] = round(mcost, 6)
    print(f"2D RoPE rotary-pair assignment costs (student_theta={student_theta:.1f}):", rope_costs)

    # Record unscrambled donor trajectories on 64 diverse disjoint conditioning sequences x 96 tokens = 6,144 tokens (8x full rank 756!)
    all_cond = build_diverse_disjoint_corpus(tok, seq_len=96)
    torch.manual_seed(2026)
    perm_idx = torch.randperm(all_cond.shape[0])
    fit_seqs = all_cond[perm_idx[:64]]   # [64, 96] = 6,144 tokens
    val_seqs = all_cond[perm_idx[64:80]] # [16, 96] = 1,536 held-out conditioning tokens

    donor_pre: dict[str, list[torch.Tensor]] = {}
    donor_mid: dict[str, list[torch.Tensor]] = {}
    for d in donors:
        pre_l, mid_l = unscrambled_donor_rollout(d, sds[d], gauges[d], fit_seqs)
        donor_pre[d] = pre_l
        donor_mid[d] = mid_l
    print(f"Recorded 30-layer unscrambled rollouts on {fit_seqs.numel()} disjoint tokens.")

    # Build canonical 756-D target trajectory C_pre[l] and C_mid[l] across all 6,144 tokens!
    c_pre = [
        sum(w * (donor_pre[d][l] @ map_q0_to_can[d].T) for d, w in zip(donors, weights))
        for l in range(31)
    ]
    c_mid = [
        sum(w * (donor_mid[d][l] @ map_q0_to_can[d].T) for d, w in zip(donors, weights))
        for l in range(30)
    ]

    inter_size = 3 * n_mlp_per_donor
    cfg = LlamaConfig(
        vocab_size=49152,
        hidden_size=d_target,
        intermediate_size=inter_size,
        num_hidden_layers=30,
        num_attention_heads=27,
        num_key_value_heads=9,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=student_theta,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    student = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    student.model.embed_tokens.weight.data.copy_(emb_student.to(torch.float32))

    # Precompute student RoPE tables on fit_seqs [64, 96]
    B, T = fit_seqs.shape
    inv_f_stu = 1.0 / (student_theta ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
    fr_stu = torch.outer(torch.arange(T, dtype=torch.float64), inv_f_stu)
    cs_stu = torch.cat([fr_stu.cos(), fr_stu.cos()], dim=-1)[None, None, :, :]
    sn_stu = torch.cat([fr_stu.sin(), fr_stu.sin()], dim=-1)[None, None, :, :]
    mk_stu = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)[None, None, :, :]

    # Closed-loop 30-layer sequential boosting on student's LIVE running hidden states S_live [64, 96, 756]!
    s_live = emb_student[fit_seqs]  # [64, 96, 756]
    N_tok = B * T  # 6,144

    for l in range(30):
        s_norm_seq = rms_norm_f64(s_live)
        s_norm_flat = s_norm_seq.reshape(N_tok, d_target)

        wq_blocks, wk_blocks, wv_blocks, wo_prior_blocks, head_cat_blocks = [], [], [], [], []
        p_in_attn_map: dict[str, torch.Tensor] = {}

        for d, w in zip(donors, weights):
            # Solve full-rank 6,144-token Cholesky ridge read-in: rms_norm(S_l) -> rms_norm(H_{m, l})!
            h_don_n = rms_norm_f64(donor_pre[d][l]).reshape(N_tok, 576)
            if l == 0:
                p_in_m = solve_cholesky_ridge(emb_student, e_q0[d], rel_lambda=1e-4)
                # Calibrate exact post-RMSNorm gain
                g_scale = float(h_don_n.norm().item() / ((s_norm_flat @ p_in_m.T).norm().item() + 1e-12))
                p_in_m = p_in_m * g_scale
            else:
                p_in_m = solve_cholesky_ridge(s_norm_flat, h_don_n, rel_lambda=ridge_in)
            p_in_attn_map[d] = p_in_m  # [576, 756]

            p = f"model.layers.{l}"
            ml_in = gauges[d][l]
            ml_out = gauges[d][l + 1]
            sc_c = scale_c_map[d]

            # Unscrambled donor Q/K/V mapped from student canonical 756 space + 2D RoPE pair assignment!
            wq_q0 = sds[d][f"{p}.self_attn.q_proj.weight"].to(torch.float64) @ ml_in
            wk_q0 = sds[d][f"{p}.self_attn.k_proj.weight"].to(torch.float64) @ ml_in
            wv_q0 = sds[d][f"{p}.self_attn.v_proj.weight"].to(torch.float64) @ ml_in
            wo_q0 = (ml_out.T @ sds[d][f"{p}.self_attn.o_proj.weight"].to(torch.float64)) * sc_c

            wq_stu = permute_qk_rope_rows(wq_q0, rope_perms[d]) @ p_in_m  # [576, 756]
            wk_stu = permute_qk_rope_rows(wk_q0, rope_perms[d]) @ p_in_m  # [192, 756]
            wv_stu = wv_q0 @ p_in_m                                       # [192, 756]
            wq_blocks.append(wq_stu)
            wk_blocks.append(wk_stu)
            wv_blocks.append(wv_stu)

            # Live attention head output under student's unified RoPE
            qm = (s_norm_seq @ wq_stu.T).view(B, T, 9, 64).transpose(1, 2)
            km = (s_norm_seq @ wk_stu.T).view(B, T, 3, 64).transpose(1, 2)
            vm = (s_norm_seq @ wv_stu.T).view(B, T, 3, 64).transpose(1, 2)
            qmr = qm * cs_stu + rotate_half(qm) * sn_stu
            kmr = (km * cs_stu + rotate_half(km) * sn_stu).repeat_interleave(3, dim=1)
            vmr = vm.repeat_interleave(3, dim=1)
            sc = (qmr @ kmr.transpose(-2, -1)) * (1.0 / 8.0)
            sc = sc.masked_fill(mk_stu, -1e9)
            aw = torch.softmax(sc, dim=-1)
            hm_cat = (aw @ vmr).transpose(1, 2).reshape(N_tok, 576)
            head_cat_blocks.append(hm_cat)

            wo_prior_blocks.append(w * (map_q0_to_can[d] @ wo_q0))  # [756, 576]

        wq_all = torch.cat(wq_blocks, dim=0)            # [1728, 756]
        wk_all = torch.cat(wk_blocks, dim=0)            # [576, 756]
        wv_all = torch.cat(wv_blocks, dim=0)            # [576, 756]
        wo_prior = torch.cat(wo_prior_blocks, dim=1)    # [756, 1728]
        heads_all = torch.cat(head_cat_blocks, dim=1)   # [6144, 1728]

        # Closed-loop residual boost on o_proj around wo_prior toward c_mid[l]!
        target_attn_dx = c_mid[l].reshape(N_tok, d_target) - s_live.reshape(N_tok, d_target)
        rem_attn = target_attn_dx - (heads_all @ wo_prior.T)
        wo_corr = solve_cholesky_ridge(heads_all, rem_attn, rel_lambda=ridge_out)
        wo_all = wo_prior + boost_blend * wo_corr

        s_mid = s_live + (heads_all @ wo_all.T).view(B, T, d_target)
        s_mid_norm_seq = rms_norm_f64(s_mid)
        s_mid_norm_flat = s_mid_norm_seq.reshape(N_tok, d_target)

        # Now MLP sub-block on student's LIVE post-attention state S_{l, mid}!
        wg_blocks, wu_blocks, wd_prior_blocks, mlp_act_blocks = [], [], [], []
        for d, w in zip(donors, weights):
            h_mid_don_n = rms_norm_f64(donor_mid[d][l]).reshape(N_tok, 576)
            p_in_mlp = solve_cholesky_ridge(s_mid_norm_flat, h_mid_don_n, rel_lambda=ridge_in)

            p = f"model.layers.{l}"
            ml_in = gauges[d][l]
            ml_out = gauges[d][l + 1]
            sc_c = scale_c_map[d]

            wg_q0 = sds[d][f"{p}.mlp.gate_proj.weight"].to(torch.float64) @ ml_in
            wu_q0 = sds[d][f"{p}.mlp.up_proj.weight"].to(torch.float64) @ ml_in
            wd_q0 = (ml_out.T @ sds[d][f"{p}.mlp.down_proj.weight"].to(torch.float64)) * sc_c

            # Select top n_mlp_per_donor active neurons by empirical post-SwiGLU output contribution energy on conditioning tokens!
            act_full = F.silu(h_mid_don_n @ wg_q0.T) * (h_mid_don_n @ wu_q0.T)  # [6144, 1536]
            emp_energy = act_full.pow(2).mean(dim=0).sqrt() * wd_q0.norm(dim=0)
            top_n = torch.topk(emp_energy, k=n_mlp_per_donor).indices

            # Compensate output scale slightly for pruned tail energy (1536 -> n_mlp_per_donor)
            kept_ratio = float(emp_energy[top_n].sum().item() / (emp_energy.sum().item() + 1e-12))
            prune_comp = min(1.35, 1.0 / max(kept_ratio, 0.5))

            wg_stu = wg_q0[top_n] @ p_in_mlp
            wu_stu = wu_q0[top_n] @ p_in_mlp
            wg_blocks.append(wg_stu)
            wu_blocks.append(wu_stu)

            act_stu = F.silu(s_mid_norm_flat @ wg_stu.T) * (s_mid_norm_flat @ wu_stu.T)
            mlp_act_blocks.append(act_stu)
            wd_prior_blocks.append((w * prune_comp) * (map_q0_to_can[d] @ wd_q0[:, top_n]))

        wg_all = torch.cat(wg_blocks, dim=0)            # [inter_size, 756]
        wu_all = torch.cat(wu_blocks, dim=0)            # [inter_size, 756]
        wd_prior = torch.cat(wd_prior_blocks, dim=1)    # [756, inter_size]
        mlp_acts_all = torch.cat(mlp_act_blocks, dim=1) # [6144, inter_size]

        # Closed-loop residual boost on down_proj around wd_prior toward c_pre[l+1]!
        target_mlp_dx = c_pre[l + 1].reshape(N_tok, d_target) - s_mid.reshape(N_tok, d_target)
        rem_mlp = target_mlp_dx - (mlp_acts_all @ wd_prior.T)
        wd_corr = solve_cholesky_ridge(mlp_acts_all, rem_mlp, rel_lambda=ridge_out)
        wd_all = wd_prior + boost_blend * wd_corr

        s_live = s_mid + (mlp_acts_all @ wd_all.T).view(B, T, d_target)

        lyr = student.model.layers[l]
        lyr.input_layernorm.weight.data.fill_(1.0)
        lyr.post_attention_layernorm.weight.data.fill_(1.0)
        lyr.self_attn.q_proj.weight.data.copy_(wq_all.to(torch.float32))
        lyr.self_attn.k_proj.weight.data.copy_(wk_all.to(torch.float32))
        lyr.self_attn.v_proj.weight.data.copy_(wv_all.to(torch.float32))
        lyr.self_attn.o_proj.weight.data.copy_(wo_all.to(torch.float32))
        lyr.mlp.gate_proj.weight.data.copy_(wg_all.to(torch.float32))
        lyr.mlp.up_proj.weight.data.copy_(wu_all.to(torch.float32))
        lyr.mlp.down_proj.weight.data.copy_(wd_all.to(torch.float32))

        if l in (0, 4, 14, 29):
            rel_track = float(((s_live - c_pre[l + 1]).norm() / (c_pre[l + 1].norm() + 1e-12)).item())
            print(f"  Boosted layer {l:02d}/30: closed-loop canonical trajectory rel_err = {rel_track:.4f}")

    # Step 4: Exact closed-form final readout alignment from rms_norm(S_30) -> 3-donor ensemble logits!
    # Look! Each donor m's final logit operator on rms_norm(H_{m, 30}) is L_m^{(Q_0)}!
    # Solve full-rank 6,144-token Cholesky ridge P_{30->m} [576, 756] mapping rms_norm(S_30) -> rms_norm(H_{m, 30}),
    # then L_student = sum_m w_m * (L_m^{(Q_0)} @ P_{30->m})!
    # Notice: rms_norm(S_30) @ L_student.T = sum_m w_m * (rms_norm(S_30) @ P_{30->m}.T) @ L_m^{(Q_0)}.T
    # ~= sum_m w_m * (rms_norm(H_{m, 30}) @ L_m^{(Q_0)}.T) == EXACT 3-DONOR LOGIT ENSEMBLE!!
    s30_norm_flat = rms_norm_f64(s_live).reshape(N_tok, d_target)
    lmh_ensemble = torch.zeros(49152, d_target, dtype=torch.float64)
    for d, w in zip(donors, weights):
        if w <= 0.0:
            continue
        h30_don_n = rms_norm_f64(donor_pre[d][30]).reshape(N_tok, 576)
        p_30_m = solve_cholesky_ridge(s30_norm_flat, h30_don_n, rel_lambda=ridge_in)  # [576, 756]
        lmh_ensemble = lmh_ensemble + w * (l_q0[d] @ p_30_m)

    student.lm_head.weight.data.copy_(lmh_ensemble.to(torch.float32))
    student.model.norm.weight.data.fill_(1.0)
    student.eval()

    # Calibrate 1D scalar temperature tau on held-out conditioning slice val_seqs [16, 96]
    with mps_lock():
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        student.to(dev)
        with torch.no_grad():
            v_logits = student(val_seqs.to(dev)).logits[:, :-1, :].detach().cpu().to(torch.float64)
        student.to("cpu")

    v_tgt = val_seqs[:, 1:].reshape(-1)
    best_tau = 1.0
    best_val_nll = 1e9
    for tau in [0.6, 0.75, 0.85, 0.92, 0.96, 1.0, 1.04, 1.08, 1.15, 1.25]:
        nll = float(F.cross_entropy((v_logits * tau).reshape(-1, 49152), v_tgt).item())
        if nll < best_val_nll:
            best_val_nll = nll
            best_tau = tau
    student.model.norm.weight.data.fill_(float(best_tau))
    print(f"Round 2 optimal tau={best_tau} -> held-out cond PPL = {math.exp(best_val_nll):.2f} (NLL={best_val_nll:.4f})")

    # Check local SANITY_TEXTS PPL & sample greedy completions!
    with torch.no_grad():
        s_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)
        s_loss = float(F.cross_entropy(student(s_ids).logits[0, :-1], s_ids[0, 1:]).item())
        sanity_ppl = math.exp(min(s_loss, 20.0))
        print(f"Round 2 HELD-OUT SANITY PPL = {sanity_ppl:.2f} (NLL={s_loss:.4f})")
        for pr in [
            "Water freezes at zero degrees Celsius and",
            "def add_numbers(a: int, b: int) -> int:\n",
        ]:
            pids = tok(pr, return_tensors="pt")["input_ids"]
            gen = student.generate(pids, max_new_tokens=28, do_sample=False, pad_token_id=0)
            print("  SAMPLE:", repr(pr), "->", repr(tok.decode(gen[0, pids.shape[1]:], skip_special_tokens=True)))

    clean_eval_slot_top_level(output_dir)
    student.to(torch.bfloat16).save_pretrained(str(output_dir), safe_serialization=True)
    tok.save_pretrained(str(output_dir))

    provenance = {
        "track_id": "track1_block_booster",
        "round": 2,
        "synthesis_method": "k30_closed_loop_progressive_block_booster_with_o576_gauge_recovery_and_2d_rope_linear_assignment",
        "donor_weights": donor_weight_map,
        "post_compile_gradient_steps": 0,
        "d_target": d_target,
        "intermediate_size": inter_size,
        "num_boosted_blocks": 30,
        "student_rope_theta": student_theta,
        "rope_pair_assignment_costs": rope_costs,
        "diagnostic_embed_procrustes": emb_proc_sims,
        "heldout_conditioning_ppl": round(math.exp(best_val_nll), 4),
        "heldout_sanity_ppl": round(sanity_ppl, 4),
        "compile_wall_clock_sec": round(time.monotonic() - t0, 3),
    }
    (output_dir / "compile_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved Round 2 checkpoint to {output_dir} in {provenance['compile_wall_clock_sec']}s")
    return provenance


if __name__ == "__main__":
    compile_round2(EVAL_SLOT_DIR)
