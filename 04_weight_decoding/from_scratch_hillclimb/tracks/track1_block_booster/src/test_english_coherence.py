#!/usr/bin/env python3
"""Test natural English/code coherence and PPL on tiny self-written sanity strings (100% disjoint from verifier data) under different gauge-recovery methods."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HILLCLIMB_DIR))

from tools.probe_interface import (  # noqa: E402
    SCRAMBLED_ROOT,
    list_scrambled_donors,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)

SANITY_TEXTS = [
    "Gravity pulls objects toward the center of the planet and keeps the atmosphere in place.",
    "Photosynthesis allows green plants to convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    "def compute_average(values: list[float]) -> float:\n    if not values:\n        return 0.0\n    return sum(values) / len(values)\n",
    "If a notebook costs 4 dollars and a pen costs 2 dollars, buying 5 notebooks and 3 pens costs 26 dollars.",
]


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)


def forward_unscrambled_single_donor(
    input_ids: torch.Tensor,
    sd: dict[str, torch.Tensor],
    p_in_list: list[torch.Tensor],   # length 30: maps canonical [D_c] -> donor layer l input [576] (so x_donor = x_can @ p_in_list[l].T)
    p_out_list: list[torch.Tensor],  # length 30: maps donor layer l output [576] -> canonical [D_c] (so dx_can = dx_donor @ p_out_list[l].T)
    emb_can: torch.Tensor,           # [V, D_c]
    lmh_can: torch.Tensor,           # [V, D_c]
    theta: float,
    damping: float = 1.0,
) -> torch.Tensor:
    # input_ids: [B, T]
    h = emb_can[input_ids]  # [B, T, D_c]
    B, T, _ = h.shape
    inv_freq = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
    pos = torch.arange(T, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)[None, None, :, :]

    for l in range(30):
        p = f"model.layers.{l}"
        wq = sd[f"{p}.self_attn.q_proj.weight"].to(torch.float64) @ p_in_list[l]
        wk = sd[f"{p}.self_attn.k_proj.weight"].to(torch.float64) @ p_in_list[l]
        wv = sd[f"{p}.self_attn.v_proj.weight"].to(torch.float64) @ p_in_list[l]
        wo = p_out_list[l] @ sd[f"{p}.self_attn.o_proj.weight"].to(torch.float64)

        wg = sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64) @ p_in_list[l]
        wu = sd[f"{p}.mlp.up_proj.weight"].to(torch.float64) @ p_in_list[l]
        wd = p_out_list[l] @ sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)

        hn = rms_norm(h)
        q = (hn @ wq.T).view(B, T, 9, 64).transpose(1, 2)
        k = (hn @ wk.T).view(B, T, 3, 64).transpose(1, 2)
        v = (hn @ wv.T).view(B, T, 3, 64).transpose(1, 2)
        qr = q * cos + rotate_half(q) * sin
        kr = (k * cos + rotate_half(k) * sin).repeat_interleave(3, dim=1)
        vr = v.repeat_interleave(3, dim=1)
        sc = (qr @ kr.transpose(-2, -1)) / 8.0
        sc = sc.masked_fill(mask, float("-inf"))
        aw = torch.softmax(sc, dim=-1)
        attn_dx = (aw @ vr).transpose(1, 2).reshape(B, T, -1) @ wo.T
        h = h + damping * attn_dx

        hmn = rms_norm(h)
        mlp_dx = (F.silu(hmn @ wg.T) * (hmn @ wu.T)) @ wd.T
        h = h + damping * mlp_dx

    return rms_norm(h) @ lmh_can.T


def eval_sanity_ppl(logits_fn, tok) -> float:
    text = "\n\n".join(SANITY_TEXTS)
    ids = torch.tensor(tok.encode(text, add_special_tokens=False), dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        logits = logits_fn(ids)[0, :-1]
        loss = F.cross_entropy(logits, ids[0, 1:])
    return math.exp(min(float(loss.item()), 25.0))


def main() -> None:
    did = "donor_02_smollm2_base"
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / did))
    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    theta = 100000.0

    emb = sd["model.embed_tokens.weight"].to(torch.float64)  # in Q_0
    lmh = sd["lm_head.weight"].to(torch.float64)            # in Q_30

    # Align lmh into Q_0 using full-rank 49,152-row Procrustes!
    u30, _, vt30 = torch.linalg.svd(emb.T @ lmh, full_matrices=False)
    q30_to_0 = u30 @ vt30  # lmh @ q30_to_0.T is in Q_0!
    lmh_in_0 = lmh @ q30_to_0.T

    # Check K=0 (just embed -> rms_norm -> lm_head_in_0, zero layers!)
    ppl_k0 = eval_sanity_ppl(
        lambda ids: rms_norm(emb[ids]) @ lmh_in_0.T,
        tok,
    )
    print(f"K=0 (embed -> lm_head only, aligned Q0<->Q30) sanity PPL = {ppl_k0:.2f}")

    # Now test Method A: align each layer l's probe activations H_l (256 x 576) to H_30_in_Q0 (or sequential chain!)
    # Wait: look! H_30_in_Q0 = pif['layer_30_in'] @ q30_to_0.T is EXACTLY KNOWN IN GAUGE Q_0!!
    # AND H_00_in_Q0 = pif['layer_00_in'] is ALSO EXACTLY KNOWN IN GAUGE Q_0!!
    # WAIT A SECOND!!
    # H_30_in_Q0 IS IN THE EXACT CANONICAL GAUGE Q_0 (because q30_to_0 is full-rank 576 from 49,152 vocab rows)!!
    h0_q0 = pif["layer_00_in"].to(torch.float64)
    h30_q0 = pif["layer_30_in"].to(torch.float64) @ q30_to_0.T

    # Notice: in a residual stream, from layer 30 BACKWARD to layer 1:
    # At layer 29, H_30_scr = H_29_scr @ T_29^T + attn_29 + mlp_29 !
    # Even simpler: first check aligning H_l_scr (for l=1..29) via:
    # (1) Full U @ Vt orthogonal Procrustes backward from H_30_q0!
    q_l_to_0_orth: dict[int, torch.Tensor] = {0: torch.eye(576, dtype=torch.float64), 30: q30_to_0}
    cur_target_q0 = h30_q0
    for l in range(29, 0, -1):
        hl_scr = pif[f"layer_{l:02d}_in"].to(torch.float64)
        # Subtract mlp_l (whose output is in Q_{l+1}, which we ALREADY have q_{l+1}_to_0 for!!)
        p = f"model.layers.{l}"
        wg = sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64)
        wu = sd[f"{p}.mlp.up_proj.weight"].to(torch.float64)
        wd = sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)
        hln = rms_norm(hl_scr)
        mlp_out_scr = (F.silu(hln @ wg.T) * (hln @ wu.T)) @ wd.T  # in Q_{l+1}
        mlp_out_q0 = mlp_out_scr @ q_l_to_0_orth[l + 1].T
        target_for_hl_q0 = cur_target_q0 - mlp_out_q0  # ~= H_l_q0 (+ attn_l_q0)
        u, s, vt = torch.linalg.svd(target_for_hl_q0.T @ hl_scr, full_matrices=False)
        q_l_to_0_orth[l] = u @ vt  # hl_scr @ q_l_to_0.T ~ target_for_hl_q0
        cur_target_q0 = hl_scr @ q_l_to_0_orth[l].T

    # Compare full U @ Vt (unit gain on random nullspace) vs TRUNCATED / DAMPED SVD U @ diag(w_s) @ Vt (zero on nullspace!!)!
    for damp in (1.0, 0.3, 0.1):
        p_in = [q_l_to_0_orth[l].T for l in range(30)]   # [576, 576]: w @ p_in = w @ Q_l^T? Wait: if h_scr = h_q0 @ Q_l, check transpose!
        # Let's check transpose! Above: hl_scr @ q_l_to_0.T ~ h_q0  => h_q0 @ q_l_to_0 ~ hl_scr!
        # Then w_scr @ (h_scr)^T = w_scr @ q_l_to_0.T @ (h_q0)^T -> so w_new = w_scr @ q_l_to_0.T? NO:
        # Row vector: h_scr = h_q0 @ q_l_to_0 => h_scr @ w_scr.T = h_q0 @ q_l_to_0 @ w_scr.T = h_q0 @ (w_scr @ q_l_to_0.T).T !
        # Output: dx_q0 = dx_scr @ q_{l+1}_to_0.T = (h_in @ w_out_scr.T) @ q_{l+1}_to_0.T = h_in @ (q_{l+1}_to_0 @ w_out_scr).T !
        p_in_fix = [q_l_to_0_orth[l].T for l in range(30)]
        p_out_fix = [q_l_to_0_orth[l + 1] for l in range(30)]
        ppl_orth = eval_sanity_ppl(
            lambda ids, d=damp: forward_unscrambled_single_donor(ids, sd, p_in_fix, p_out_fix, emb, lmh_in_0, theta, damping=d),
            tok,
        )
        print(f"Backward-from-Q30 full-orth U@Vt (damping={damp}) sanity PPL = {ppl_orth:.2f}")

    # NOW TEST DAMPED SUBSPACE (SHRINK NULLSPACE TO ZERO INSTEAD OF RANDOM U_perp @ V_perp^T!!)!
    q_l_damped: dict[int, torch.Tensor] = {0: torch.eye(576, dtype=torch.float64), 30: q30_to_0}
    for ridge_frac in (1e-4, 1e-2, 1e-1):
        cur_target_q0 = h30_q0
        q_map: dict[int, torch.Tensor] = {0: torch.eye(576, dtype=torch.float64), 30: q30_to_0}
        for l in range(29, 0, -1):
            hl_scr = pif[f"layer_{l:02d}_in"].to(torch.float64)
            p = f"model.layers.{l}"
            wg = sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64)
            wu = sd[f"{p}.mlp.up_proj.weight"].to(torch.float64)
            wd = sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)
            hln = rms_norm(hl_scr)
            mlp_out_scr = (F.silu(hln @ wg.T) * (hln @ wu.T)) @ wd.T
            mlp_out_q0 = mlp_out_scr @ q_map[l + 1].T
            target_for_hl_q0 = cur_target_q0 - mlp_out_q0
            # Damped Procrustes: U @ diag(s / (s + lam)) @ Vt ! Zeroes out the 320-dim nullspace!
            u, s, vt = torch.linalg.svd(target_for_hl_q0.T @ hl_scr, full_matrices=False)
            lam = ridge_frac * float(s[0].item())
            shrink = s / (s + lam)
            # Notice on the active subspace (s >> lam), shrink ~ 1.0 (orthogonal!); on nullspace (s = 0), shrink = 0.0!
            q_map[l] = (u * shrink.unsqueeze(0)) @ vt
            cur_target_q0 = hl_scr @ ((u @ vt).T)  # keep target tracking unshrunk on probe points

        p_in_d = [q_map[l].T for l in range(30)]
        p_out_d = [q_map[l + 1] for l in range(30)]
        for damp in (1.0, 0.5):
            ppl_d = eval_sanity_ppl(
                lambda ids, d=damp, pi=p_in_d, po=p_out_d: forward_unscrambled_single_donor(ids, sd, pi, po, emb, lmh_in_0, theta, damping=d),
                tok,
            )
            print(f"Backward-from-Q30 NULLSPACE-SHRUNK (ridge_frac={ridge_frac}, damping={damp}) sanity PPL = {ppl_d:.2f}")


if __name__ == "__main__":
    main()
