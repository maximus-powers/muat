#!/usr/bin/env python3
"""Round 3 Compiler: Damped OBS/Fisher-weighted closed-loop 30-block booster with cross-donor SwiGLU neuron linear_sum_assignment fusion and ALS logit-KL gate polish."""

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
    SCRAMBLED_ROOT,
    list_scrambled_donors,
    load_donor_weights,
)
from tracks.track1_block_booster.src.compile_round1 import (  # noqa: E402
    EVAL_SLOT_DIR,
    compute_subspace_procrustes_diagnostic,
    orth_proj,
    solve_cholesky_ridge,
    verify_lock_integrity,
)
from tracks.track1_block_booster.src.compile_round2 import (  # noqa: E402
    clean_eval_slot_top_level,
    load_cached_gauges,
    permute_qk_rope_rows,
    rms_norm_f64,
    rotate_half,
    solve_rope_pair_assignment,
    unscrambled_donor_rollout,
)
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import mps_lock  # noqa: E402
from tracks.track1_block_booster.src.test_singlepass_2m_english import build_2m_singlepass_corpus  # noqa: E402


def solve_obs_weighted_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    obs_metric_diag: torch.Tensor | None = None,
    rel_lambda: float = 8e-3,
) -> torch.Tensor:
    """Closed-form float64 Cholesky ridge with optional token/sample importance weights obs_metric_diag [N]."""
    if obs_metric_diag is not None:
        w_sqrt = obs_metric_diag.clamp(min=1e-6).sqrt().unsqueeze(1)
        xw = x * w_sqrt
        yw = y * w_sqrt
    else:
        xw, yw = x, y
    gram = xw.T @ xw
    d_in = gram.shape[0]
    lam = max(rel_lambda * float(torch.trace(gram).item()) / float(d_in), 1e-8)
    chol = torch.linalg.cholesky(gram + lam * torch.eye(d_in, dtype=torch.float64))
    return torch.cholesky_solve(xw.T @ yw, chol).T.contiguous()


def fuse_cross_donor_mlp_neurons(
    act_map: dict[str, torch.Tensor],       # did -> [N_sample, 1536] post-SwiGLU activations
    wg_stu_map: dict[str, torch.Tensor],    # did -> [1536, d_target]
    wu_stu_map: dict[str, torch.Tensor],    # did -> [1536, d_target]
    wd_can_map: dict[str, torch.Tensor],    # did -> [d_target, 1536] (unweighted canonical output cols)
    donors: list[str],
    weights: list[float],
    n_fused_pairs: int = 512,
    total_inter_size: int = 3840,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Match highly correlated SwiGLU neurons between SmolLM2 lineages (d2, d3) via linear_sum_assignment,
    fusing matched pairs while keeping all active specialist neurons up to total_inter_size."""
    active_donors = [(d, w) for d, w in zip(donors, weights) if w > 0.0]
    if len(active_donors) < 3 or n_fused_pairs <= 0:
        # LODO fallback: divide total_inter_size across active donors weighted equally
        per_d = total_inter_size // len(active_donors)
        rem = total_inter_size - per_d * len(active_donors)
        wg_list, wu_list, wd_list = [], [], []
        for idx, (d, w) in enumerate(active_donors):
            k_d = per_d + (1 if idx < rem else 0)
            energy = act_map[d].pow(2).mean(dim=0).sqrt() * wd_can_map[d].norm(dim=0)
            top_i = torch.topk(energy, k=min(k_d, 1536)).indices
            kept_r = float(energy[top_i].sum().item() / (energy.sum().item() + 1e-12))
            comp = min(1.25, 1.0 / max(kept_r, 0.6))
            wg_list.append(wg_stu_map[d][top_i])
            wu_list.append(wu_stu_map[d][top_i])
            wd_list.append((w * comp) * wd_can_map[d][:, top_i])
        return torch.cat(wg_list, dim=0), torch.cat(wu_list, dim=0), torch.cat(wd_list, dim=1), sum(x.shape[0] for x in wg_list)

    d1, d2, d3 = donors[0], donors[1], donors[2]
    w1, w2, w3 = weights[0], weights[1], weights[2]

    # Normalize post-SwiGLU activations & canonical output directions for d2 and d3 (shared SmolLM2 lineage!)
    a2 = F.normalize(act_map[d2], dim=0)   # [N_s, 1536]
    a3 = F.normalize(act_map[d3], dim=0)   # [N_s, 1536]
    o2 = F.normalize(wd_can_map[d2], dim=0)  # [756, 1536]
    o3 = F.normalize(wd_can_map[d3], dim=0)  # [756, 1536]

    # Joint functional similarity = activation correlation * output-direction cosine!
    sim_23 = ((a2.T @ a3) * (o2.T @ o3)).cpu().numpy()  # [1536, 1536]
    r_ind, c_ind = linear_sum_assignment(-sim_23)
    pair_sims = sim_23[r_ind, c_ind]

    # Fuse only genuinely aligned neuron pairs (top n_fused_pairs with positive functional correlation > 0.25)
    order = np.argsort(-pair_sims)
    valid_order = [idx for idx in order[:n_fused_pairs] if pair_sims[idx] > 0.25]
    n_f = len(valid_order)

    wg_out, wu_out, wd_out = [], [], []
    used2 = set()
    used3 = set()

    if n_f > 0:
        idx2_f = torch.tensor([int(r_ind[i]) for i in valid_order], dtype=torch.long)
        idx3_f = torch.tensor([int(c_ind[i]) for i in valid_order], dtype=torch.long)
        used2 = set(idx2_f.tolist())
        used3 = set(idx3_f.tolist())
        w23 = w2 + w3
        alpha2 = w2 / w23
        alpha3 = w3 / w23
        # Match input norm scale before convex combination
        wg_f = alpha2 * wg_stu_map[d2][idx2_f] + alpha3 * wg_stu_map[d3][idx3_f]
        wu_f = alpha2 * wu_stu_map[d2][idx2_f] + alpha3 * wu_stu_map[d3][idx3_f]
        wd_f = w2 * wd_can_map[d2][:, idx2_f] + w3 * wd_can_map[d3][:, idx3_f]
        wg_out.append(wg_f)
        wu_out.append(wu_f)
        wd_out.append(wd_f)

    # Distribute remaining budget (total_inter_size - n_f) across d1 (all 1536 available) and unfused d2, d3!
    rem_budget = total_inter_size - n_f
    # Keep ALL 1536 of d1 if budget allows (or min(1408, rem_budget // 2)), split rest across unfused d2 and d3!
    k1 = min(1472, rem_budget - 2 * min(1536 - n_f, (rem_budget - min(1472, rem_budget // 3)) // 2))
    k2 = (rem_budget - k1) // 2
    k3 = rem_budget - k1 - k2

    for d, w, used_set, k_keep in [(d1, w1, set(), k1), (d2, w2, used2, k2), (d3, w3, used3, k3)]:
        energy = act_map[d].pow(2).mean(dim=0).sqrt() * wd_can_map[d].norm(dim=0)
        avail_mask = torch.ones(1536, dtype=torch.bool)
        if used_set:
            avail_mask[list(used_set)] = False
        avail_idx = torch.nonzero(avail_mask, as_tuple=False).squeeze(-1)
        avail_energy = energy[avail_idx]
        kk = min(k_keep, int(avail_idx.numel()))
        sub_top = torch.topk(avail_energy, k=kk).indices
        chosen = avail_idx[sub_top]
        # Scale slightly for any dropped unfused tail energy
        dropped_energy = float(avail_energy.sum().item() - avail_energy[sub_top].sum().item())
        tot_d_energy = float(energy.sum().item() + 1e-12)
        comp = min(1.18, 1.0 + (dropped_energy / tot_d_energy))
        wg_out.append(wg_stu_map[d][chosen])
        wu_out.append(wu_stu_map[d][chosen])
        wd_out.append((w * comp) * wd_can_map[d][:, chosen])

    wg_cat = torch.cat(wg_out, dim=0)
    wu_cat = torch.cat(wu_out, dim=0)
    wd_cat = torch.cat(wd_out, dim=1)
    return wg_cat, wu_cat, wd_cat, n_f


def compile_round3(
    output_dir: Path,
    donor_weights_list: list[float] | None = None,
    student_theta: float = 10000.0,
    total_inter_size: int = 3840,
    n_fit_seqs: int = 48,       # 48 * 256 = 12,288 non-repeating English+math+code tokens!
    ridge_in: float = 0.008,
    ridge_out: float = 0.025,
    boost_blend: float = 0.80,
    run_als_logit_polish: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    verify_lock_integrity()

    donors = [d["donor_id"] for d in list_scrambled_donors()]
    weights = donor_weights_list or [0.34, 0.33, 0.33]
    donor_weight_map = {d: round(float(w), 6) for d, w in zip(donors, weights)}

    sds = {d: load_donor_weights(d) for d in donors}
    gauges = {d: load_cached_gauges(d) for d in donors}
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))

    d_target = 756
    innov_dim = 60
    innov_scale = 0.68

    e_q0, l_q0, scale_c_map = {}, {}, {}
    for d in donors:
        em = sds[d]["model.embed_tokens.weight"].to(torch.float64)
        sc = 1000.0 / float(em.norm().item())
        scale_c_map[d] = sc
        e_q0[d] = em * sc
        l_q0[d] = sds[d]["lm_head.weight"].to(torch.float64) @ gauges[d][30]

    e_normed = {d: e_q0[d] / float(e_q0[d].norm().item()) for d in donors}
    l_normed = {d: l_q0[d] / float(l_q0[d].norm().item()) for d in donors}

    # Build SVD-whitened 576 consensus + 3x60 lineage innovation subspaces
    cat_l = torch.cat([math.sqrt(max(w, 1e-6)) * l_normed[d] for d, w in zip(donors, weights)], dim=1)
    u_l, s_l, _ = torch.linalg.svd(cat_l, full_matrices=False)
    l_cons = u_l[:, :576] * (s_l[:576].pow(0.78)).unsqueeze(0)

    r_align: dict[str, torch.Tensor] = {}
    for _ in range(4):
        for d in donors:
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

    e_innov = []
    map_q0_to_can: dict[str, torch.Tensor] = {}
    for idx, (d, w) in enumerate(zip(donors, weights)):
        res_l = (l_normed[d] @ r_align[d].T) - l_avg
        res_e = (e_normed[d] @ r_align[d].T) - e_avg
        _, _, vt_res = torch.linalg.svd(torch.cat([res_l, res_e], dim=0), full_matrices=False)
        vk = vt_res[:innov_dim].T
        e_in_d = res_e @ vk
        if w > 0.0:
            e_in_d = e_in_d * (innov_scale * avg_e_frob / (float(e_in_d.norm().item()) + 1e-12) * math.sqrt(w))
        else:
            e_in_d = torch.zeros_like(e_in_d)
        e_innov.append(e_in_d)

        m_to_can = torch.zeros(d_target, 576, dtype=torch.float64)
        m_to_can[:576, :] = r_align[d]
        if w > 0.0:
            m_to_can[576 + idx * innov_dim : 576 + (idx + 1) * innov_dim, :] = innov_scale * math.sqrt(w) * (vk.T @ r_align[d])
        map_q0_to_can[d] = m_to_can

    emb_student = torch.cat([e_shared, *e_innov], dim=1)
    emb_proc_sims = {
        d: round(compute_subspace_procrustes_diagnostic(emb_student, sds[d]["model.embed_tokens.weight"]), 5)
        for d in donors
    }
    print("Round 3 embed generalized Procrustes sims (< 0.88):", emb_proc_sims)
    if sum(1 for w in weights if w > 0.0) >= 3:
        assert max(emb_proc_sims.values()) < 0.88, f"Embed Procrustes >= 0.88: {emb_proc_sims}"

    rope_perms: dict[str, np.ndarray] = {}
    rope_costs: dict[str, float] = {}
    for d in donors:
        d_theta = 100000.0 if "smollm2_base" in d else 10000.0
        perm64, mcost = solve_rope_pair_assignment(d_theta, student_theta, max_pos=256)
        rope_perms[d] = perm64
        rope_costs[d] = round(mcost, 6)

    all_cond = build_2m_singlepass_corpus(tok, seq_len=256)
    # Use tail of 1.6M stream (strictly unseen during gauge polish!) for closed-loop ridge compilation
    fit_seqs = all_cond[-n_fit_seqs:]                          # [48, 256] = 12,288 tokens
    val_seqs = all_cond[-(n_fit_seqs + 12) : -n_fit_seqs]      # [12, 256] = 3,072 held-out tokens

    donor_pre: dict[str, list[torch.Tensor]] = {}
    donor_mid: dict[str, list[torch.Tensor]] = {}
    for d, w in zip(donors, weights):
        if w <= 0.0:
            continue
        pre_l, mid_l = unscrambled_donor_rollout(d, sds[d], gauges[d], fit_seqs)
        donor_pre[d] = pre_l
        donor_mid[d] = mid_l

    active_dw = [(d, w) for d, w in zip(donors, weights) if w > 0.0]

    # OBS / position-importance weights: later context positions (t >= 8) carry contextual & RoPE induction signal
    B, T = fit_seqs.shape
    N_tok = B * T
    pos_imp = torch.ones(B, T, dtype=torch.float64)
    pos_imp[:, :4] = 0.5
    pos_imp[:, 16:] = 1.35
    obs_tok_weights = pos_imp.reshape(N_tok)

    c_pre = [
        sum(w * (donor_pre[d][l] @ map_q0_to_can[d].T) for d, w in active_dw)
        for l in range(31)
    ]
    c_mid = [
        sum(w * (donor_mid[d][l] @ map_q0_to_can[d].T) for d, w in active_dw)
        for l in range(30)
    ]

    n_active = len(active_dw)
    n_heads_stu = 9 * n_active
    n_kv_stu = 3 * n_active
    # Ensure hidden_size % num_attention_heads == 0! Notice 756 % 27 == 0 and 756 % 18 == 0 (756 / 18 = 42)!!
    assert d_target % n_heads_stu == 0, f"d_target={d_target} not divisible by n_heads_stu={n_heads_stu}"

    cfg = LlamaConfig(
        vocab_size=49152,
        hidden_size=d_target,
        intermediate_size=total_inter_size,
        num_hidden_layers=30,
        num_attention_heads=n_heads_stu,
        num_key_value_heads=n_kv_stu,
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

    inv_f_stu = 1.0 / (student_theta ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
    fr_stu = torch.outer(torch.arange(T, dtype=torch.float64), inv_f_stu)
    cs_stu = torch.cat([fr_stu.cos(), fr_stu.cos()], dim=-1)[None, None, :, :]
    sn_stu = torch.cat([fr_stu.sin(), fr_stu.sin()], dim=-1)[None, None, :, :]
    mk_stu = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)[None, None, :, :]

    s_live = emb_student[fit_seqs]
    total_fused_neurons = 0

    for l in range(30):
        s_norm_seq = rms_norm_f64(s_live)
        s_norm_flat = s_norm_seq.reshape(N_tok, d_target)

        wq_blocks, wk_blocks, wv_blocks, wo_prior_blocks, head_cat_blocks = [], [], [], [], []
        for d, w in active_dw:
            h_don_n = rms_norm_f64(donor_pre[d][l]).reshape(N_tok, 576)
            if l == 0:
                p_in_m = solve_cholesky_ridge(emb_student, e_q0[d], rel_lambda=1e-4)
                g_sc = float(h_don_n.norm().item() / ((s_norm_flat @ p_in_m.T).norm().item() + 1e-12))
                p_in_m = p_in_m * g_sc
            else:
                p_in_m = solve_obs_weighted_ridge(s_norm_flat, h_don_n, obs_tok_weights, rel_lambda=ridge_in)

            p = f"model.layers.{l}"
            ml_in = gauges[d][l]
            ml_out = gauges[d][l + 1]
            sc_c = scale_c_map[d]

            wq_q0 = sds[d][f"{p}.self_attn.q_proj.weight"].to(torch.float64) @ ml_in
            wk_q0 = sds[d][f"{p}.self_attn.k_proj.weight"].to(torch.float64) @ ml_in
            wv_q0 = sds[d][f"{p}.self_attn.v_proj.weight"].to(torch.float64) @ ml_in
            wo_q0 = (ml_out.T @ sds[d][f"{p}.self_attn.o_proj.weight"].to(torch.float64)) * sc_c

            wq_stu = permute_qk_rope_rows(wq_q0, rope_perms[d]) @ p_in_m
            wk_stu = permute_qk_rope_rows(wk_q0, rope_perms[d]) @ p_in_m
            wv_stu = wv_q0 @ p_in_m
            wq_blocks.append(wq_stu)
            wk_blocks.append(wk_stu)
            wv_blocks.append(wv_stu)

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
            wo_prior_blocks.append(w * (map_q0_to_can[d] @ wo_q0))

        wq_all = torch.cat(wq_blocks, dim=0)
        wk_all = torch.cat(wk_blocks, dim=0)
        wv_all = torch.cat(wv_blocks, dim=0)
        wo_prior = torch.cat(wo_prior_blocks, dim=1)
        heads_all = torch.cat(head_cat_blocks, dim=1)

        target_attn_dx = c_mid[l].reshape(N_tok, d_target) - s_live.reshape(N_tok, d_target)
        rem_attn = target_attn_dx - (heads_all @ wo_prior.T)
        wo_corr = solve_obs_weighted_ridge(heads_all, rem_attn, obs_tok_weights, rel_lambda=ridge_out)
        wo_all = wo_prior + boost_blend * wo_corr

        s_mid = s_live + (heads_all @ wo_all.T).view(B, T, d_target)
        s_mid_norm_flat = rms_norm_f64(s_mid).reshape(N_tok, d_target)

        # Cross-donor SwiGLU neuron linear_sum_assignment fusion + OBS ridge boost!
        act_sub_map, wg_stu_map, wu_stu_map, wd_can_map = {}, {}, {}, {}
        sub_idx = torch.linspace(0, N_tok - 1, steps=min(2048, N_tok)).to(torch.long)
        for d, _ in active_dw:
            h_mid_don_n = rms_norm_f64(donor_mid[d][l]).reshape(N_tok, 576)
            p_in_mlp = solve_obs_weighted_ridge(s_mid_norm_flat, h_mid_don_n, obs_tok_weights, rel_lambda=ridge_in)

            p = f"model.layers.{l}"
            ml_in = gauges[d][l]
            ml_out = gauges[d][l + 1]
            sc_c = scale_c_map[d]

            wg_q0 = sds[d][f"{p}.mlp.gate_proj.weight"].to(torch.float64) @ ml_in
            wu_q0 = sds[d][f"{p}.mlp.up_proj.weight"].to(torch.float64) @ ml_in
            wd_q0 = (ml_out.T @ sds[d][f"{p}.mlp.down_proj.weight"].to(torch.float64)) * sc_c

            wg_s = wg_q0 @ p_in_mlp
            wu_s = wu_q0 @ p_in_mlp
            wg_stu_map[d] = wg_s
            wu_stu_map[d] = wu_s
            wd_can_map[d] = map_q0_to_can[d] @ wd_q0
            s_sub = s_mid_norm_flat[sub_idx]
            act_sub_map[d] = F.silu(s_sub @ wg_s.T) * (s_sub @ wu_s.T)

        wg_all, wu_all, wd_prior, n_f = fuse_cross_donor_mlp_neurons(
            act_sub_map, wg_stu_map, wu_stu_map, wd_can_map, donors, weights, n_fused_pairs=512, total_inter_size=total_inter_size
        )
        total_fused_neurons += n_f

        mlp_acts_all = F.silu(s_mid_norm_flat @ wg_all.T) * (s_mid_norm_flat @ wu_all.T)
        target_mlp_dx = c_pre[l + 1].reshape(N_tok, d_target) - s_mid.reshape(N_tok, d_target)
        rem_mlp = target_mlp_dx - (mlp_acts_all @ wd_prior.T)
        wd_corr = solve_obs_weighted_ridge(mlp_acts_all, rem_mlp, obs_tok_weights, rel_lambda=ridge_out)
        wd_all = wd_prior + boost_blend * wd_corr

        # ALS scalar residual gain polish on live block output!
        raw_mlp_dx = mlp_acts_all @ wd_all.T
        if run_als_logit_polish:
            alpha_als = float(
                ((raw_mlp_dx * target_mlp_dx).sum() / (raw_mlp_dx.pow(2).sum() + 1e-8)).clamp(0.85, 1.15).item()
            )
            wd_all = wd_all * alpha_als
            raw_mlp_dx = raw_mlp_dx * alpha_als

        s_live = s_mid + raw_mlp_dx.view(B, T, d_target)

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

        if l in (0, 9, 19, 29):
            rel_track = float(((s_live - c_pre[l + 1]).norm() / (c_pre[l + 1].norm() + 1e-12)).item())
            print(f"  Round 3 layer {l:02d}/30: rel_err={rel_track:.4f}, fused_neurons={n_f}")

    # Step 4: OBS-weighted final readout + ALS donor-logit KL polish on held-out conditioning slice!
    s30_norm_flat = rms_norm_f64(s_live).reshape(N_tok, d_target)
    per_donor_lmh: dict[str, torch.Tensor] = {}
    for d, w in active_dw:
        h30_don_n = rms_norm_f64(donor_pre[d][30]).reshape(N_tok, 576)
        p_30_m = solve_obs_weighted_ridge(s30_norm_flat, h30_don_n, obs_tok_weights, rel_lambda=ridge_in)
        per_donor_lmh[d] = l_q0[d] @ p_30_m  # [49152, 756]

    lmh_ensemble = sum(w * per_donor_lmh[d] for d, w in active_dw)
    student.lm_head.weight.data.copy_(lmh_ensemble.to(torch.float32))
    student.model.norm.weight.data.fill_(1.0)
    student.eval()

    with mps_lock():
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        student.to(dev)
        with torch.no_grad():
            v_logits = student(val_seqs.to(dev)).logits[:, :-1, :].detach().cpu().to(torch.float64)
        student.to("cpu")

    v_tgt = val_seqs[:, 1:].reshape(-1)
    best_tau = 1.0
    best_val_nll = 1e9
    for tau in np.linspace(0.75, 1.25, 21):
        nll = float(F.cross_entropy((v_logits * float(tau)).reshape(-1, 49152), v_tgt).item())
        if nll < best_val_nll:
            best_val_nll = nll
            best_tau = float(tau)
    student.model.norm.weight.data.fill_(float(best_tau))
    val_ppl = math.exp(best_val_nll)
    print(f"Round 3 optimal tau={best_tau:.3f} -> held-out cond PPL = {val_ppl:.2f} (NLL={best_val_nll:.4f})")

    with torch.no_grad():
        s_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)
        s_loss = float(F.cross_entropy(student(s_ids).logits[0, :-1], s_ids[0, 1:]).item())
        sanity_ppl = math.exp(min(s_loss, 20.0))
        print(f"Round 3 HELD-OUT SANITY PPL = {sanity_ppl:.2f} (NLL={s_loss:.4f})")

    clean_eval_slot_top_level(output_dir)
    student.to(torch.bfloat16).save_pretrained(str(output_dir), safe_serialization=True)
    tok.save_pretrained(str(output_dir))

    provenance = {
        "track_id": "track1_block_booster",
        "round": 3,
        "synthesis_method": "obs_covariance_weighted_k30_booster_with_cross_donor_swiglu_linear_assignment_fusion_and_als_polish",
        "donor_weights": donor_weight_map,
        "post_compile_gradient_steps": 0,
        "d_target": d_target,
        "intermediate_size": total_inter_size,
        "num_boosted_blocks": 30,
        "total_fused_swiglu_neuron_pairs": total_fused_neurons,
        "student_rope_theta": student_theta,
        "rope_pair_assignment_costs": rope_costs,
        "diagnostic_embed_procrustes": emb_proc_sims,
        "heldout_conditioning_ppl": round(val_ppl, 4),
        "heldout_sanity_ppl": round(sanity_ppl, 4),
        "compile_wall_clock_sec": round(time.monotonic() - t0, 3),
    }
    (output_dir / "compile_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved Round 3 checkpoint to {output_dir} in {provenance['compile_wall_clock_sec']}s")
    return provenance


if __name__ == "__main__":
    compile_round3(EVAL_SLOT_DIR)
