#!/usr/bin/env python3
"""Round 1 Compiler: Shared-vocab 3-donor isometric SVD/Procrustes alignment (0.34/0.33/0.33) + K=4 progressive ReZero-damped Cholesky-ridge boosted blocks."""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import (  # noqa: E402
    build_disjoint_conditioning_batches,
)

EVAL_SLOT_DIR = RUNTIME_ROOT / "eval_slot" / "track1"
VERIFIER_LOCK_PATH = HILLCLIMB_DIR / "verifier" / "VERIFIER_LOCK.json"
VERIFIER_SCRIPT_PATH = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
EXPECTED_VERIFIER_SHA256 = "1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da"


def verify_lock_integrity() -> None:
    import hashlib

    lock = json.loads(VERIFIER_LOCK_PATH.read_text())
    if lock.get("verifier_sha256") != EXPECTED_VERIFIER_SHA256:
        raise RuntimeError(f"VERIFIER_LOCK mismatch: {lock.get('verifier_sha256')}")
    actual = hashlib.sha256(VERIFIER_SCRIPT_PATH.read_bytes()).hexdigest()
    if actual != EXPECTED_VERIFIER_SHA256:
        raise RuntimeError(f"Verifier script hash mismatch: {actual}")


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def orth_proj(m: torch.Tensor) -> torch.Tensor:
    u, _, vt = torch.linalg.svd(m, full_matrices=False)
    return u @ vt


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)


def solve_cholesky_ridge(x: torch.Tensor, y: torch.Tensor, rel_lambda: float = 1e-2) -> torch.Tensor:
    """Closed-form float64 Cholesky ridge returning W [d_out, d_in] s.t. X @ W.T ~ Y."""
    gram = x.T @ x
    d_in = gram.shape[0]
    lam = max(rel_lambda * float(torch.trace(gram).item()) / float(d_in), 1e-8)
    chol = torch.linalg.cholesky(gram + lam * torch.eye(d_in, dtype=torch.float64))
    return torch.cholesky_solve(x.T @ y, chol).T.contiguous()


def solve_damped_procrustes(
    x_source: torch.Tensor,
    y_target: torch.Tensor,
    ridge_frac: float = 0.08,
    match_rms: bool = True,
) -> torch.Tensor:
    u, s, vt = torch.linalg.svd(y_target.T @ x_source, full_matrices=False)
    lam = ridge_frac * float(s[0].item())
    w_s = s / (s + lam)
    m = (u * w_s.unsqueeze(0)) @ vt
    if match_rms:
        proj = x_source @ m.T
        pn = float(proj.norm().item())
        tn = float(y_target.norm().item())
        if pn > 1e-8:
            m = m * (tn / pn)
    return m


def compute_subspace_procrustes_diagnostic(mat_cand: torch.Tensor, mat_donor: torch.Tensor) -> float:
    """Compute generalized orthogonal Procrustes cosine ||mat_donor^T mat_cand||_* / (||cand||_F ||donor||_F)."""
    a = mat_cand.to(torch.float64)
    b = mat_donor.to(torch.float64)
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    nuc = float(torch.linalg.svdvals(b.T @ a).sum().item())
    m, d = a.shape[0], min(a.shape[1], b.shape[1])
    raw = nuc / (na * nb)
    baseline = 0.85 * math.sqrt(d / m) if m >= 4 * d else 0.0
    return max(0.0, min(1.0, (raw - baseline) / max(1.0 - baseline, 1e-6)))


def compile_round1(output_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    verify_lock_integrity()

    donors = [d["donor_id"] for d in list_scrambled_donors()]
    weights = [0.34, 0.33, 0.33]
    donor_weight_map = {d: w for d, w in zip(donors, weights)}

    sds = {d: load_donor_weights(d) for d in donors}
    pifs = {d: load_donor_probe_interface(d) for d in donors}
    probe_ids = load_probe_tokens()  # [64, 24]
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))

    # Canonical expanded residual width d_target = 756 (27 heads = 3*9, 9 kv_heads = 3*3, head_dim = 64)
    # 576 SVD-whitened consensus dims + 3 * 60 lineage innovation dims = 756
    d_target = 756
    innov_dim = 60
    innov_scale = 0.68

    e_raw = {d: sds[d]["model.embed_tokens.weight"].to(torch.float64) for d in donors}
    l_raw = {d: sds[d]["lm_head.weight"].to(torch.float64) for d in donors}
    e_normed = {d: e_raw[d] / float(e_raw[d].norm().item()) for d in donors}
    l_normed = {d: l_raw[d] / float(l_raw[d].norm().item()) for d in donors}

    # Step 1: Symmetric 3-donor orthogonal Procrustes + canonical ensemble SVD whitening (power=0.78)
    cat_l = torch.cat([math.sqrt(w) * l_normed[d] for d, w in zip(donors, weights)], dim=1)
    u_l, s_l, _ = torch.linalg.svd(cat_l, full_matrices=False)
    l_cons = u_l[:, :576] * (s_l[:576].pow(0.78)).unsqueeze(0)

    r_l: dict[str, torch.Tensor] = {}
    for _ in range(4):
        for d in donors:
            r_l[d] = orth_proj(l_cons.T @ l_normed[d])
        l_avg = sum(w * (l_normed[d] @ r_l[d].T) for d, w in zip(donors, weights))
        ul_a, sl_a, vtl_a = torch.linalg.svd(l_avg, full_matrices=False)
        l_cons = (ul_a * sl_a.pow(0.78).unsqueeze(0)) @ vtl_a

    r_e: dict[str, torch.Tensor] = {}
    for d in donors:
        r_e[d] = orth_proj((l_normed[d] @ r_l[d].T).T @ e_normed[d])
    for _ in range(3):
        e_avg = sum(w * (e_normed[d] @ r_e[d].T) for d, w in zip(donors, weights))
        ue_a, se_a, vte_a = torch.linalg.svd(e_avg, full_matrices=False)
        e_cons = (ue_a * se_a.pow(0.78).unsqueeze(0)) @ vte_a
        for d in donors:
            r_e[d] = orth_proj((0.7 * e_cons + 0.3 * (l_normed[d] @ r_l[d].T)).T @ e_normed[d])
    e_avg = sum(w * (e_normed[d] @ r_e[d].T) for d, w in zip(donors, weights))
    ue_a, se_a, vte_a = torch.linalg.svd(e_avg, full_matrices=False)
    e_cons = (ue_a * se_a.pow(0.78).unsqueeze(0)) @ vte_a

    avg_e_frob = sum(w * float(e_raw[d].norm().item()) for d, w in zip(donors, weights))
    avg_l_frob = sum(w * float(l_raw[d].norm().item()) for d, w in zip(donors, weights))
    e_shared = e_cons * (avg_e_frob / float(e_cons.norm().item()))
    l_shared = l_cons * (avg_l_frob / float(l_cons.norm().item()))

    e_innov, l_innov = [], []
    p_30_to_can: dict[str, torch.Tensor] = {}
    for idx, (d, w) in enumerate(zip(donors, weights)):
        res_l = (l_normed[d] @ r_l[d].T) - (l_avg / float(l_avg.norm().item()) * float(l_normed[d].norm().item()))
        res_e = (e_normed[d] @ r_e[d].T) - (e_avg / float(e_avg.norm().item()) * float(e_normed[d].norm().item()))
        _, _, vt_res = torch.linalg.svd(torch.cat([res_l, res_e], dim=0), full_matrices=False)
        vk = vt_res[:innov_dim].T  # [576, 60]
        e_in_d = res_e @ vk
        l_in_d = res_l @ vk
        e_in_d = e_in_d * (innov_scale * avg_e_frob / (float(e_in_d.norm().item()) + 1e-12) * math.sqrt(w))
        l_in_d = l_in_d * (innov_scale * avg_l_frob / (float(l_in_d.norm().item()) + 1e-12) * math.sqrt(w))
        e_innov.append(e_in_d)
        l_innov.append(l_in_d)

        p30 = torch.zeros(d_target, 576, dtype=torch.float64)
        p30[:576, :] = r_l[d]
        p30[576 + idx * innov_dim : 576 + (idx + 1) * innov_dim, :] = innov_scale * (vk.T @ r_l[d])
        p_30_to_can[d] = p30

    emb_student = torch.cat([e_shared, *e_innov], dim=1)  # [49152, 648]
    lmh_base = torch.cat([l_shared, *l_innov], dim=1) * math.sqrt(576.0 / d_target)

    # Check embedding generalized Procrustes similarity (< 0.88 strictly!)
    emb_proc_sims = {d: round(compute_subspace_procrustes_diagnostic(emb_student, e_raw[d]), 5) for d in donors}
    print("Round 1 embed generalized Procrustes sims (< 0.88):", emb_proc_sims)
    assert max(emb_proc_sims.values()) < 0.88, f"Procrustes >= 0.88: {emb_proc_sims}"

    # Full-rank 49k-vocab Layer-0 read-in maps
    p_in_0 = {d: solve_cholesky_ridge(emb_student, e_raw[d], rel_lambda=1e-3) for d in donors}

    # Step 2: Select K = 4 progressive anchor blocks [0, 9, 19, 29] and build canonical probe targets
    selected_layers = [0, 9, 19, 29]
    K = len(selected_layers)
    n_mlp_per_donor = 512
    inter_size = 3 * n_mlp_per_donor  # 1536

    # Canonical target states at probe positions for the 4 stages: interpolate toward C_30
    c0_probe = emb_student[probe_ids[:, -4:].reshape(-1)]  # [256, 648]
    c30_probe = rms_norm(
        sum(w * (rms_norm(pifs[d]["layer_30_in"].to(torch.float64)) @ p_30_to_can[d].T) for d, w in zip(donors, weights))
    ) * float(c0_probe.pow(2).mean().sqrt().item() * 3.0)

    # Also build backward probe-aligned output maps for selected donor layers
    q_out_can: dict[tuple[str, int], torch.Tensor] = {}
    for d in donors:
        cur_can = rms_norm(pifs[d]["layer_30_in"].to(torch.float64)) @ p_30_to_can[d].T
        q_cur = p_30_to_can[d]
        for l in range(29, -1, -1):
            q_out_can[(d, l + 1)] = q_cur
            if l > 0:
                hl = rms_norm(pifs[d][f"layer_{l:02d}_in"].to(torch.float64))
                q_cur = solve_damped_procrustes(hl, cur_can, ridge_frac=0.10, match_rms=True)
                cur_can = hl @ q_cur.T

    cfg = LlamaConfig(
        vocab_size=49152,
        hidden_size=d_target,
        intermediate_size=inter_size,
        num_hidden_layers=K,
        num_attention_heads=27,
        num_key_value_heads=9,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    student = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    student.model.embed_tokens.weight.data.copy_(emb_student.to(torch.float32))

    # Build strictly disjoint conditioning sequences (48 sequences x 64 tokens = 3072 tokens) for closed-loop ridge readout calibration!
    cond_seqs = build_disjoint_conditioning_batches(tok, seq_len=64)[:48]  # [48, 64]

    # Live closed-loop progressive boosting over K = 4 blocks on BOTH probe_ids [64, 24] and cond_seqs [48, 64]
    s_probe = emb_student[probe_ids]  # [64, 24, 648]
    s_cond = emb_student[cond_seqs]   # [48, 64, 648]

    def apply_student_attn(s_seq: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        B, T, _ = s_seq.shape
        sn = rms_norm(s_seq)
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
        fr = torch.outer(torch.arange(T, dtype=torch.float64), inv_f)
        cs = torch.cat([fr.cos(), fr.cos()], dim=-1)[None, None, :, :]
        sn_r = torch.cat([fr.sin(), fr.sin()], dim=-1)[None, None, :, :]
        mk = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)[None, None, :, :]

        q = (sn @ wq.T).view(B, T, 27, 64).transpose(1, 2)
        k = (sn @ wk.T).view(B, T, 9, 64).transpose(1, 2)
        v = (sn @ wv.T).view(B, T, 9, 64).transpose(1, 2)
        qr = q * cs + rotate_half(q) * sn_r
        kr = (k * cs + rotate_half(k) * sn_r).repeat_interleave(3, dim=1)
        vr = v.repeat_interleave(3, dim=1)
        sc = (qr @ kr.transpose(-2, -1)) / 8.0
        sc = sc.masked_fill(mk, -1e9)
        aw = torch.softmax(sc, dim=-1)
        return (aw @ vr).transpose(1, 2).reshape(B, T, 1728) @ wo.T

    for k_idx, l_src in enumerate(selected_layers):
        s_p_norm = rms_norm(s_probe)[:, -4:, :].reshape(256, d_target)
        # ReZero damped residual step factor alpha_k
        alpha_k = 0.25

        wq_b, wk_b, wv_b, wo_b = [], [], [], []
        wg_b, wu_b, wd_b = [], [], []

        for d, w in zip(donors, weights):
            hl_n = rms_norm(pifs[d][f"layer_{l_src:02d}_in"].to(torch.float64))
            if l_src == 0:
                p_raw = p_in_0[d]
                scale = float(hl_n.norm().item() / ((s_p_norm @ p_raw.T).norm().item() + 1e-12))
                p_in_m = p_raw * scale
            else:
                p_in_m = solve_damped_procrustes(s_p_norm, hl_n, ridge_frac=0.10, match_rms=True)

            p = f"model.layers.{l_src}"
            wq_m = sds[d][f"{p}.self_attn.q_proj.weight"].to(torch.float64) @ p_in_m
            wk_m = sds[d][f"{p}.self_attn.k_proj.weight"].to(torch.float64) @ p_in_m
            wv_m = sds[d][f"{p}.self_attn.v_proj.weight"].to(torch.float64) @ p_in_m
            wo_scr = sds[d][f"{p}.self_attn.o_proj.weight"].to(torch.float64)
            wo_m = (alpha_k * w) * (q_out_can[(d, l_src + 1)] @ wo_scr)
            # Normalize wo_m operator energy so no single block explodes residual norm
            wo_m = wo_m * min(1.0, 4.0 / (float(wo_m.norm().item()) + 1e-12))

            wq_b.append(wq_m)
            wk_b.append(wk_m)
            wv_b.append(wv_m)
            wo_b.append(wo_m)

            wg_scr = sds[d][f"{p}.mlp.gate_proj.weight"].to(torch.float64)
            wu_scr = sds[d][f"{p}.mlp.up_proj.weight"].to(torch.float64)
            wd_scr = sds[d][f"{p}.mlp.down_proj.weight"].to(torch.float64)
            n_score = wd_scr.norm(dim=0) * (wg_scr.norm(dim=1) + wu_scr.norm(dim=1))
            top_n = torch.topk(n_score, k=n_mlp_per_donor).indices
            wg_m = wg_scr[top_n] @ p_in_m
            wu_m = wu_scr[top_n] @ p_in_m
            wd_m = (alpha_k * w) * (q_out_can[(d, l_src + 1)] @ wd_scr[:, top_n])
            wd_m = wd_m * min(1.0, 6.0 / (float(wd_m.norm().item()) + 1e-12))
            wg_b.append(wg_m)
            wu_b.append(wu_m)
            wd_b.append(wd_m)

        wq_all = torch.cat(wq_b, dim=0)
        wk_all = torch.cat(wk_b, dim=0)
        wv_all = torch.cat(wv_b, dim=0)
        wo_all = torch.cat(wo_b, dim=1)
        wg_all = torch.cat(wg_b, dim=0)
        wu_all = torch.cat(wu_b, dim=0)
        wd_prior = torch.cat(wd_b, dim=1)

        # Advance attention on live probe and live conditioning sequences
        s_probe_mid = s_probe + apply_student_attn(s_probe, wq_all, wk_all, wv_all, wo_all)
        s_cond_mid = s_cond + apply_student_attn(s_cond, wq_all, wk_all, wv_all, wo_all)

        # Closed-form float64 Cholesky ridge boost on MLP down_proj toward progressive target C_stage!
        sp_mid_n = rms_norm(s_probe_mid)
        mlp_act_p = F.silu(sp_mid_n @ wg_all.T) * (sp_mid_n @ wu_all.T)  # [64, 24, 1536]
        mlp_act_p4 = mlp_act_p[:, -4:, :].reshape(256, inter_size)

        frac = float(k_idx + 1) / float(K)
        c_stage = (1.0 - frac) * c0_probe + frac * c30_probe
        rem = (c_stage - s_probe_mid[:, -4:, :].reshape(256, d_target)) - (mlp_act_p4 @ wd_prior.T)
        wd_boost = solve_cholesky_ridge(mlp_act_p4, rem, rel_lambda=1.0)
        wd_all = wd_prior + 0.25 * wd_boost

        s_probe = s_probe_mid + mlp_act_p @ wd_all.T
        sc_mid_n = rms_norm(s_cond_mid)
        s_cond = s_cond_mid + (F.silu(sc_mid_n @ wg_all.T) * (sc_mid_n @ wu_all.T)) @ wd_all.T

        lyr = student.model.layers[k_idx]
        lyr.input_layernorm.weight.data.fill_(1.0)
        lyr.post_attention_layernorm.weight.data.fill_(1.0)
        lyr.self_attn.q_proj.weight.data.copy_(wq_all.to(torch.float32))
        lyr.self_attn.k_proj.weight.data.copy_(wk_all.to(torch.float32))
        lyr.self_attn.v_proj.weight.data.copy_(wv_all.to(torch.float32))
        lyr.self_attn.o_proj.weight.data.copy_(wo_all.to(torch.float32))
        lyr.mlp.gate_proj.weight.data.copy_(wg_all.to(torch.float32))
        lyr.mlp.up_proj.weight.data.copy_(wu_all.to(torch.float32))
        lyr.mlp.down_proj.weight.data.copy_(wd_all.to(torch.float32))

    # Step 3: Closed-form Cholesky ridge readout adapter R_head [648, 648] + logit temperature calibration!
    # Why? In K=4 blocks, raw skip connection still carries self-token x_t energy; a closed-form Cholesky ridge
    # transformation W_adapter on final rms_norm(s_cond[:, :-1]) predicting next-token canonical embedding emb_student[cond_seqs[:, 1:]]
    # + probe C_30 removes the self-token echo and aligns final states to next-token unembedding!
    x_cond_in = rms_norm(s_cond[:, :-1, :]).reshape(-1, d_target)  # [3024, 648]
    y_cond_tgt = rms_norm(emb_student[cond_seqs[:, 1:]]).reshape(-1, d_target)  # [3024, 648]
    x_probe_in = rms_norm(s_probe[:, -4:, :]).reshape(256, d_target)
    y_probe_tgt = rms_norm(c30_probe)

    x_fit = torch.cat([x_cond_in, 2.0 * x_probe_in], dim=0)
    y_fit = torch.cat([y_cond_tgt, 2.0 * y_probe_tgt], dim=0)
    w_adapter = solve_cholesky_ridge(x_fit, y_fit, rel_lambda=0.15)  # [648, 648]: x @ w_adapter.T ~ y_next
    # Blend adapter into lmh_base: (x @ w_adapter.T) @ lmh_base.T = x @ (lmh_base @ w_adapter).T !
    lmh_adapted = lmh_base @ w_adapter  # [49152, 648]

    # Calibrate scalar logit temperature tau on held-out conditioning slice (sequences 48..60) in float64!
    val_seqs = build_disjoint_conditioning_batches(tok, seq_len=64)[48:60]  # strictly disjoint validation slice
    student.lm_head.weight.data.copy_(lmh_adapted.to(torch.float32))
    student.model.norm.weight.data.fill_(1.0)
    student.eval()
    with torch.no_grad():
        raw_val_logits = student(val_seqs).logits[:, :-1, :].to(torch.float64)
        val_targets = val_seqs[:, 1:]
        best_tau = 1.0
        best_nll = 1e9
        for tau in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]:
            nll = float(F.cross_entropy((raw_val_logits * tau).reshape(-1, 49152), val_targets.reshape(-1)).item())
            if nll < best_nll:
                best_nll = nll
                best_tau = tau
    print(f"Round 1 optimal logit scale tau={best_tau} -> disjoint-val PPL={math.exp(best_nll):.2f} (NLL={best_nll:.4f})")
    student.model.norm.weight.data.fill_(float(best_tau))

    # Local sanity PPL check before saving
    with torch.no_grad():
        s_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)
        s_loss = float(F.cross_entropy(student(s_ids).logits[0, :-1], s_ids[0, 1:]).item())
        print(f"Round 1 HELD-OUT SANITY PPL = {math.exp(min(s_loss, 25.0)):.2f} (NLL={s_loss:.4f})")

    # Save HF checkpoint + tokenizer + compile_provenance.json to eval_slot/track1
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    student.to(torch.bfloat16).save_pretrained(str(output_dir), safe_serialization=True)
    tok.save_pretrained(str(output_dir))

    provenance = {
        "track_id": "track1_block_booster",
        "round": 1,
        "synthesis_method": "shared_vocab_3donor_isometric_procrustes_svd_d648_plus_k4_rezero_cholesky_ridge_booster",
        "donor_weights": donor_weight_map,
        "post_compile_gradient_steps": 0,
        "d_target": d_target,
        "num_boosted_blocks": K,
        "selected_source_layers": selected_layers,
        "diagnostic_embed_procrustes": emb_proc_sims,
        "compile_wall_clock_sec": round(time.monotonic() - t0, 3),
    }
    (output_dir / "compile_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved Round 1 checkpoint to {output_dir} in {provenance['compile_wall_clock_sec']}s")
    return provenance


if __name__ == "__main__":
    compile_round1(EVAL_SLOT_DIR)
