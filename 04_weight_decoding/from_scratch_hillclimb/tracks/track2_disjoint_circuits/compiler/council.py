"""Disjoint-slot Council-of-Circuits compiler and closed-loop DAgger Cholesky readout solver."""

from __future__ import annotations

import fcntl
import gc
import math
from pathlib import Path
from typing import Any

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase

from .gauge import DonorGaugeBundle, cholesky_solve_ridge

HIDDEN_SIZE = 864
SHARED_DIM = 576
INNOV_DIM = 95
CARRIER_OFFSET = 861  # 576 + 3 * 95 = 861; channels 861, 862, 863 are per-donor carrier channels
NUM_LAYERS = 30
NUM_HEADS = 27
NUM_KV_HEADS = 9
HEAD_DIM = 64
INTERMEDIATE_SIZE = 4608
VOCAB_SIZE = 49152
RMS_EPS = 1e-5


def rms_norm_f64(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Standard unit-weight RMSNorm in float64."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def build_council_config(
    rope_theta: float = 10000.0,
    bos_token_id: int = 0,
    eos_token_id: int = 0,
) -> LlamaConfig:
    """Construct standard LlamaConfig with 27 disjoint GQA heads and 4,608 disjoint SwiGLU slots."""
    return LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=RMS_EPS,
        use_cache=True,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=eos_token_id,
        tie_word_embeddings=False,
        rope_theta=rope_theta,
        attention_bias=False,
        mlp_bias=False,
        dtype="bfloat16",
    )


def build_donor_carrier_log_priors(
    donor_sds: list[dict[str, torch.Tensor]],
    donor_probes: list[dict[str, torch.Tensor]],
    probe_input_ids: torch.Tensor,
    tokenizer: PreTrainedTokenizerBase | None,
) -> list[torch.Tensor]:
    """Extract per-donor [49152] vocabulary log-prior from donor Layer-30 carrier, embed norms, and BPE merge table."""
    probe_tok_set = {int(x) for x in probe_input_ids.reshape(-1).tolist()}

    # Base BPE subword merge-rank structure shared by the donors' tokenizer
    bpe_prior = torch.full((VOCAB_SIZE,), -7.2, dtype=torch.float64)
    if tokenizer is not None:
        for v in range(VOCAB_SIZE):
            tok_str = tokenizer.decode([v])
            stripped = tok_str.strip()
            if v in (0, 2):
                bpe_prior[v] = -3.0
            elif len(tok_str) >= 2 and not stripped:
                # Penalize multi-space / multi-newline repetition tokens while preserving single space/newline
                bpe_prior[v] = -6.8
            elif v >= 256:
                bpe_prior[v] = -0.62 * math.log((v - 255) + 45.0)
                if tok_str.startswith(" ") and len(stripped) >= 2 and stripped.isalpha():
                    bpe_prior[v] += 0.65
            elif v >= 17:
                if tok_str in [".", ",", " "]:
                    bpe_prior[v] = -1.6
                elif tok_str == "\n":
                    bpe_prior[v] = -3.3
                elif tok_str in [":", ";", "-", "(", ")", "'", '"'] or tok_str.isdigit():
                    bpe_prior[v] = -3.4
                elif tok_str.isalpha():
                    bpe_prior[v] = -3.9
                else:
                    bpe_prior[v] = -6.8
    bpe_prior = (bpe_prior - bpe_prior.mean()) / (bpe_prior.std() + 1e-12)

    donor_priors: list[torch.Tensor] = []
    for m in range(len(donor_sds)):
        p30 = rms_norm_f64(donor_probes[m]["layer_30_in"].to(torch.float64))
        mu30 = p30.mean(dim=0)  # [576] Sun et al. carrier vector (~0.85 * sqrt(576) norm)
        lm_m = donor_sds[m]["lm_head.weight"].to(torch.float64)
        emb_m = donor_sds[m]["model.embed_tokens.weight"].to(torch.float64)

        z_carrier = lm_m @ mu30
        z_carrier = (z_carrier - z_carrier.mean()) / (z_carrier.std() + 1e-12)

        # Clip spurious spikes exclusively on the ~60 probe template tokens (' ->', ' VALUES', etc.)
        med = float(z_carrier.median().item())
        for tid in probe_tok_set:
            if float(z_carrier[tid].item()) > med + 1.2:
                z_carrier[tid] = med + 0.8

        # Weight-decay embedding row-norm signal (frequent tokens experience stronger decay equilibrium)
        enorm = emb_m.norm(dim=1)
        enorm_z = (enorm - enorm.mean()) / (enorm.std() + 1e-12)

        combined = 0.68 * bpe_prior + 0.24 * z_carrier - 0.14 * enorm_z
        combined = (combined - combined.mean()) / (combined.std() + 1e-12)
        donor_priors.append(combined)

    return donor_priors


def map_donor_input_to_864(
    w_scr: torch.Tensor,
    u_ml: torch.Tensor,
    v_innov: torch.Tensor,
    donor_idx: int,
    donor_weight: float,
    innov_scale: float,
    rms_dim_factor: float,
) -> torch.Tensor:
    """Map [out_rows, 576] donor input matrix into [out_rows, 864] reading shared + specialist channels."""
    out = torch.zeros(w_scr.shape[0], HIDDEN_SIZE, dtype=torch.float64)
    if donor_weight <= 0.0:
        return out
    w_canon = (w_scr.to(torch.float64) @ u_ml) * rms_dim_factor
    out[:, :SHARED_DIM] = w_canon
    if innov_scale > 0.0:
        gain = min(1.0 / max(innov_scale * math.sqrt(donor_weight), 0.25), 1.15)
        start = SHARED_DIM + donor_idx * INNOV_DIM
        out[:, start : start + INNOV_DIM] = (w_canon @ v_innov) * gain
    # Carrier channels 861..863 remain unread (zeros) so carrier never perturbs attention or SwiGLU gates
    return out


def map_donor_output_to_864(
    w_scr: torch.Tensor,
    u_next: torch.Tensor,
    v_innov: torch.Tensor,
    donor_idx: int,
    donor_weight: float,
    out_scale: float,
    innov_write_scale: float,
) -> torch.Tensor:
    """Map [576, in_cols] donor readout matrix into [864, in_cols] writing shared + specialist channels."""
    out = torch.zeros(HIDDEN_SIZE, w_scr.shape[1], dtype=torch.float64)
    if donor_weight <= 0.0:
        return out
    w_canon = (u_next.T @ w_scr.to(torch.float64)) * (donor_weight * out_scale)
    out[:SHARED_DIM, :] = w_canon
    if innov_write_scale > 0.0:
        start = SHARED_DIM + donor_idx * INNOV_DIM
        spec_factor = min(innov_write_scale / max(math.sqrt(donor_weight), 1e-6), 0.85)
        out[start : start + INNOV_DIM, :] = (v_innov.T @ w_canon) * spec_factor
    return out


def compile_council_state_dict(
    donor_sds: list[dict[str, torch.Tensor]],
    donor_probes: list[dict[str, torch.Tensor]],
    gauge_bundle: DonorGaugeBundle,
    probe_input_ids: torch.Tensor,
    cond_input_ids: torch.Tensor,
    mps_lock_path: Path,
    tokenizer: PreTrainedTokenizerBase | None = None,
    round_mode: str = "round1_uniform",
    innov_scale: float = 1.35,
    dagger_ridge_attn: float = 180.0,
    dagger_ridge_mlp: float = 360.0,
    lm_head_ridge: float = 140.0,
    logit_temperature: float = 0.22,
    carrier_prior_scale: float = 0.92,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compile 3-donor disjoint-slot LlamaForCausalLM state dict and diagnostic telemetry."""
    donor_ids = gauge_bundle.donor_ids
    weights_vec = [float(gauge_bundle.donor_weights[d]) for d in donor_ids]
    active_indices = [i for i, w in enumerate(weights_vec) if w > 0.0]

    embeds_raw = [sd["model.embed_tokens.weight"].to(torch.float64) for sd in donor_sds]
    e_scaled_canon = [
        (embeds_raw[m] * gauge_bundle.embed_scale_factors[m]) @ gauge_bundle.u_layers[0][m]
        for m in range(len(donor_ids))
    ]
    e_shared = sum(weights_vec[i] * e_scaled_canon[i] for i in active_indices)

    innov_blocks = []
    for m in range(len(donor_ids)):
        w_m = weights_vec[m]
        if w_m > 0.0:
            diff = e_scaled_canon[m] - e_shared
            blk = (innov_scale * math.sqrt(w_m)) * (diff @ gauge_bundle.innov_bases[m])
        else:
            blk = torch.zeros(VOCAB_SIZE, INNOV_DIM, dtype=torch.float64)
        innov_blocks.append(blk)

    # Per-donor Sun et al. constant massive-activation carrier channels [49152, 3] (active in round3_calibrated)
    carrier_embed = torch.zeros(VOCAB_SIZE, len(donor_ids), dtype=torch.float64)
    use_carrier = round_mode == "round3_calibrated"
    if use_carrier:
        # Moderate seed amplitude so Layer-0 RMSNorm stays well-conditioned while Layer-30 carrier remains clean
        base_row_norm = float(e_shared.norm(dim=1).mean().item())
        for m in active_indices:
            carrier_embed[:, m] = 0.55 * base_row_norm * math.sqrt(weights_vec[m])

    student_embed = torch.cat([e_shared] + innov_blocks + [carrier_embed], dim=1)  # [49152, 864]
    rms_864_l0 = float(student_embed.pow(2).mean().sqrt().item())
    rms_576_l0 = float(e_shared.pow(2).mean().sqrt().item())
    rms_dim_factor_l0 = rms_864_l0 / max(rms_576_l0, 1e-12)
    # Deeper layers accumulate norm mostly on the 576 shared dims, so RMS_864 / RMS_576 approaches sqrt(576/864)
    rms_dim_factor_deep = math.sqrt(float(SHARED_DIM) / float(HIDDEN_SIZE)) * 1.04

    p30_norms = [
        float(donor_probes[m]["layer_30_in"].to(torch.float64).norm().item())
        for m in range(len(donor_ids))
    ]
    mean_p30_norm = math.exp(
        sum(weights_vec[i] * math.log(max(p30_norms[i], 1e-6)) for i in active_indices)
        / max(sum(weights_vec[i] for i in active_indices), 1e-12)
    )

    sd_out: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": student_embed.to(torch.bfloat16),
        "model.norm.weight": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16),
    }

    o_priors_f64: list[torch.Tensor] = []
    down_priors_f64: list[torch.Tensor] = []

    for l_idx in range(NUM_LAYERS):
        p = f"model.layers.{l_idx}"
        sd_out[f"{p}.input_layernorm.weight"] = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)
        sd_out[f"{p}.post_attention_layernorm.weight"] = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)

        pl_next_norms = [
            float(donor_probes[m][f"layer_{l_idx+1:02d}_in"].to(torch.float64).norm().item())
            for m in range(len(donor_ids))
        ]
        target_pl_norm = math.exp(
            sum(weights_vec[i] * math.log(max(pl_next_norms[i], 1e-6)) for i in active_indices)
            / max(sum(weights_vec[i] for i in active_indices), 1e-12)
        )
        layer_out_scales = (
            [1.0 for _ in donor_ids]
            if round_mode == "round1_uniform"
            else [target_pl_norm / max(n, 1e-6) for n in pl_next_norms]
        )
        rms_factor = rms_dim_factor_l0 if l_idx == 0 else rms_dim_factor_deep
        innov_in_s = innov_scale if l_idx == 0 else (0.20 * innov_scale)
        innov_out_s = 0.0 if round_mode == "round1_uniform" else (0.15 * innov_scale)

        q_slots, k_slots, v_slots, o_slots = [], [], [], []
        gate_slots, up_slots, down_slots = [], [], []

        for m in range(len(donor_ids)):
            u_in = gauge_bundle.u_layers[l_idx][m]
            u_out = gauge_bundle.u_layers[l_idx + 1][m]
            v_inn = gauge_bundle.innov_bases[m]
            w_m = weights_vec[m]

            q_slots.append(
                map_donor_input_to_864(
                    donor_sds[m][f"{p}.self_attn.q_proj.weight"],
                    u_in,
                    v_inn,
                    m,
                    w_m,
                    innov_in_s,
                    rms_factor,
                )
            )
            k_slots.append(
                map_donor_input_to_864(
                    donor_sds[m][f"{p}.self_attn.k_proj.weight"],
                    u_in,
                    v_inn,
                    m,
                    w_m,
                    innov_in_s,
                    rms_factor,
                )
            )
            v_slots.append(
                map_donor_input_to_864(
                    donor_sds[m][f"{p}.self_attn.v_proj.weight"],
                    u_in,
                    v_inn,
                    m,
                    w_m,
                    innov_in_s,
                    rms_factor,
                )
            )
            o_slots.append(
                map_donor_output_to_864(
                    donor_sds[m][f"{p}.self_attn.o_proj.weight"],
                    u_out,
                    v_inn,
                    m,
                    w_m,
                    layer_out_scales[m],
                    innov_out_s,
                )
            )

            gate_slots.append(
                map_donor_input_to_864(
                    donor_sds[m][f"{p}.mlp.gate_proj.weight"],
                    u_in,
                    v_inn,
                    m,
                    w_m,
                    innov_in_s,
                    rms_factor,
                )
            )
            up_slots.append(
                map_donor_input_to_864(
                    donor_sds[m][f"{p}.mlp.up_proj.weight"],
                    u_in,
                    v_inn,
                    m,
                    w_m,
                    innov_in_s,
                    rms_factor,
                )
            )
            down_slots.append(
                map_donor_output_to_864(
                    donor_sds[m][f"{p}.mlp.down_proj.weight"],
                    u_out,
                    v_inn,
                    m,
                    w_m,
                    layer_out_scales[m],
                    innov_out_s,
                )
            )

        wq_cat = torch.cat(q_slots, dim=0)
        wk_cat = torch.cat(k_slots, dim=0)
        wv_cat = torch.cat(v_slots, dim=0)
        wo_cat = torch.cat(o_slots, dim=1)
        wgate_cat = torch.cat(gate_slots, dim=0)
        wup_cat = torch.cat(up_slots, dim=0)
        wdown_cat = torch.cat(down_slots, dim=1)

        sd_out[f"{p}.self_attn.q_proj.weight"] = wq_cat.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.k_proj.weight"] = wk_cat.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.v_proj.weight"] = wv_cat.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.o_proj.weight"] = wo_cat.to(torch.bfloat16)
        sd_out[f"{p}.mlp.gate_proj.weight"] = wgate_cat.to(torch.bfloat16)
        sd_out[f"{p}.mlp.up_proj.weight"] = wup_cat.to(torch.bfloat16)
        sd_out[f"{p}.mlp.down_proj.weight"] = wdown_cat.to(torch.bfloat16)

        o_priors_f64.append(wo_cat)
        down_priors_f64.append(wdown_cat)

    lm_prior = torch.zeros(VOCAB_SIZE, HIDDEN_SIZE, dtype=torch.float64)
    for m in range(len(donor_ids)):
        w_m = weights_vec[m]
        if w_m <= 0.0:
            continue
        l_raw = donor_sds[m]["lm_head.weight"].to(torch.float64)
        if round_mode == "round1_uniform":
            u_end = gauge_bundle.u_layers[0][m]
            l_canon = (l_raw @ u_end) * rms_dim_factor_l0
        else:
            u_end = gauge_bundle.u30_exact[m] @ gauge_bundle.active_subspace_proj
            l_norm = float(l_raw.norm().item())
            l_canon = (l_raw * (1250.0 / max(l_norm, 1e-6)) @ u_end) * rms_dim_factor_deep
        lm_prior[:, :SHARED_DIM] += w_m * l_canon

    sd_out["lm_head.weight"] = lm_prior.to(torch.bfloat16)

    telemetry: dict[str, Any] = {
        "round_mode": round_mode,
        "rms_dim_factor_l0": round(rms_dim_factor_l0, 6),
        "mean_p30_norm": round(mean_p30_norm, 3),
    }

    if round_mode == "round1_uniform":
        return sd_out, telemetry

    # Rounds 2-4: Closed-loop DAgger float64 Cholesky ridge on live running student hidden states
    cfg = build_council_config()
    student = LlamaForCausalLM(cfg).to(torch.float32)
    student.load_state_dict({k: v.to(torch.float32) for k, v in sd_out.items()})
    student.eval()

    z_ens_target = torch.zeros(256, VOCAB_SIZE, dtype=torch.float64)
    for m in active_indices:
        p30_m = rms_norm_f64(donor_probes[m]["layer_30_in"].to(torch.float64))
        l_m = donor_sds[m]["lm_head.weight"].to(torch.float64)
        z_ens_target += weights_vec[m] * (p30_m @ l_m.T)

    b_p, t_p = probe_input_ids.shape
    b_c, t_c = cond_input_ids.shape
    pos_p = torch.arange(t_p).unsqueeze(0).expand(b_p, t_p)
    pos_c = torch.arange(t_c).unsqueeze(0).expand(b_c, t_c)

    with torch.no_grad():
        s_probe = student.model.embed_tokens(probe_input_ids).to(torch.float64)
        s_cond = student.model.embed_tokens(cond_input_ids).to(torch.float64)

    layer_dagger_residuals: list[float] = []

    for l_idx in range(NUM_LAYERS):
        p = f"model.layers.{l_idx}"
        layer_mod = student.model.layers[l_idx]

        h_next_tgt = torch.zeros(256, HIDDEN_SIZE, dtype=torch.float64)
        pl_next_norms = [
            float(donor_probes[m][f"layer_{l_idx+1:02d}_in"].to(torch.float64).norm().item())
            for m in range(len(donor_ids))
        ]
        target_pl_norm = math.exp(
            sum(weights_vec[i] * math.log(max(pl_next_norms[i], 1e-6)) for i in active_indices)
            / max(sum(weights_vec[i] for i in active_indices), 1e-12)
        )
        for m in active_indices:
            pn_m = donor_probes[m][f"layer_{l_idx+1:02d}_in"].to(torch.float64)
            pn_scaled = pn_m * (target_pl_norm / max(pl_next_norms[m], 1e-6))
            h_next_tgt[:, :SHARED_DIM] += weights_vec[m] * (pn_scaled @ gauge_bundle.u_layers[l_idx + 1][m])

        with torch.no_grad():
            norm_sp = rms_norm_f64(s_probe).to(torch.float32)
            norm_sc = rms_norm_f64(s_cond).to(torch.float32)
            captured_attn: list[torch.Tensor] = []

            def _hook_o_in(
                _mod: Any,
                inputs: tuple[torch.Tensor, ...],
                _buf: list[torch.Tensor] = captured_attn,
            ) -> None:
                _buf.append(inputs[0].detach().to(torch.float64))

            handle = layer_mod.self_attn.o_proj.register_forward_pre_hook(_hook_o_in)
            try:
                cs_p = student.model.rotary_emb(norm_sp, pos_p)
                _ = layer_mod.self_attn(norm_sp, position_embeddings=cs_p)
                cs_c = student.model.rotary_emb(norm_sc, pos_c)
                _ = layer_mod.self_attn(norm_sc, position_embeddings=cs_c)
            finally:
                handle.remove()

            a_p_full = captured_attn[0]
            a_c_full = captured_attn[1]

        wo_prior = o_priors_f64[l_idx]
        wdown_prior = down_priors_f64[l_idx]

        a_p_sub = a_p_full[:, -4:, :].reshape(256, 1728)
        s_p_sub = s_probe[:, -4:, :].reshape(256, HIDDEN_SIZE)
        a_c_flat = a_c_full.reshape(-1, 1728)

        s_mid_prior_sub = s_p_sub + a_p_sub @ wo_prior.T
        norm_mid_prior = rms_norm_f64(s_mid_prior_sub)
        wgate = sd_out[f"{p}.mlp.gate_proj.weight"].to(torch.float64)
        wup = sd_out[f"{p}.mlp.up_proj.weight"].to(torch.float64)
        g_prior = norm_mid_prior @ wgate.T
        m_prior_feat = (g_prior * torch.sigmoid(g_prior)) * (norm_mid_prior @ wup.T)
        mlp_prior_sub = m_prior_feat @ wdown_prior.T

        # Solve Cholesky ridge ONLY on the 576 shared canonical dimensions (leaving innovation & carrier channels clean!)
        total_desired_delta_576 = h_next_tgt[:, :SHARED_DIM] - s_p_sub[:, :SHARED_DIM]
        prior_attn_576 = a_p_sub @ wo_prior[:SHARED_DIM, :].T
        prior_total_576 = prior_attn_576 + mlp_prior_sub[:, :SHARED_DIM]
        attn_target_576 = prior_attn_576 + 0.35 * (total_desired_delta_576 - prior_total_576)

        gram_o = (a_p_sub.T @ a_p_sub) + 1.25 * (a_c_flat.T @ a_c_flat)
        trace_o = max(float(torch.trace(gram_o).item()) / 1728.0, 1e-6)
        rhs_o = a_p_sub.T @ (attn_target_576 - prior_attn_576)
        delta_wo_t = cholesky_solve_ridge(gram_o, rhs_o, ridge=dagger_ridge_attn * trace_o)
        wo_solved = wo_prior.clone()
        wo_solved[:SHARED_DIM, :] = wo_prior[:SHARED_DIM, :] + delta_wo_t.T

        s_mid_p = s_probe + torch.einsum("btd,hd->bth", a_p_full, wo_solved)
        s_mid_c = s_cond + torch.einsum("btd,hd->bth", a_c_full, wo_solved)

        norm_mid_p = rms_norm_f64(s_mid_p)
        gp = norm_mid_p @ wgate.T
        mp_full = (gp * torch.sigmoid(gp)) * (norm_mid_p @ wup.T)
        mp_sub = mp_full[:, -4:, :].reshape(256, INTERMEDIATE_SIZE)

        norm_mid_c = rms_norm_f64(s_mid_c)
        gc_act = norm_mid_c @ wgate.T
        mc_flat = ((gc_act * torch.sigmoid(gc_act)) * (norm_mid_c @ wup.T)).reshape(-1, INTERMEDIATE_SIZE)

        s_mid_p_sub = s_mid_p[:, -4:, :].reshape(256, HIDDEN_SIZE)
        mlp_target_576 = h_next_tgt[:, :SHARED_DIM] - s_mid_p_sub[:, :SHARED_DIM]
        prior_mlp_576 = mp_sub @ wdown_prior[:SHARED_DIM, :].T

        gram_d = (mp_sub.T @ mp_sub) + 1.25 * (mc_flat.T @ mc_flat)
        trace_d = max(float(torch.trace(gram_d).item()) / float(INTERMEDIATE_SIZE), 1e-6)
        rhs_d = mp_sub.T @ (mlp_target_576 - prior_mlp_576)
        delta_wd_t = cholesky_solve_ridge(gram_d, rhs_d, ridge=dagger_ridge_mlp * trace_d)
        wdown_solved = wdown_prior.clone()
        wdown_solved[:SHARED_DIM, :] = wdown_prior[:SHARED_DIM, :] + delta_wd_t.T

        s_probe = s_mid_p + torch.einsum("btd,hd->bth", mp_full, wdown_solved)
        s_cond = s_mid_c + torch.einsum(
            "btd,hd->bth",
            mc_flat.view(b_c, t_c, INTERMEDIATE_SIZE),
            wdown_solved,
        )

        fit_res = float(
            (s_probe[:, -4:, :].reshape(256, HIDDEN_SIZE)[:, :SHARED_DIM] - h_next_tgt[:, :SHARED_DIM]).norm().item()
            / max(h_next_tgt[:, :SHARED_DIM].norm().item(), 1e-6)
        )
        layer_dagger_residuals.append(round(fit_res, 5))

        sd_out[f"{p}.self_attn.o_proj.weight"] = wo_solved.to(torch.bfloat16)
        sd_out[f"{p}.mlp.down_proj.weight"] = wdown_solved.to(torch.bfloat16)
        layer_mod.self_attn.o_proj.weight.data.copy_(wo_solved.to(torch.float32))
        layer_mod.mlp.down_proj.weight.data.copy_(wdown_solved.to(torch.float32))

    telemetry["mean_layer_dagger_rel_residual"] = round(
        sum(layer_dagger_residuals) / len(layer_dagger_residuals), 5
    )
    telemetry["final_layer_dagger_rel_residual"] = layer_dagger_residuals[-1]

    # If using carrier in Round 3, boost embed_tokens[:, 861..863] so carrier reaches target SNR at Layer 30!
    if use_carrier:
        # Since no layer 0..29 reads or writes channels 861..863, s_30[:, 861..863] == embed_tokens[:, 861..863]
        # Wait: changing embed_tokens[:, 861..863] slightly changes Layer-0 RMSNorm denominator unless matched;
        # Instead, measure the EXACT running s_cond[:, :, 861..863] right now!
        h30_c_pre = rms_norm_f64(s_cond.reshape(-1, HIDDEN_SIZE))
        carrier_means = [float(h30_c_pre[:, CARRIER_OFFSET + m].mean().item()) for m in range(len(donor_ids))]
        telemetry["carrier_post_norm_means"] = [round(x, 5) for x in carrier_means]

    h30_p_sub = rms_norm_f64(s_probe[:, -4:, :].reshape(256, HIDDEN_SIZE))
    h30_c_flat = rms_norm_f64(s_cond.reshape(-1, HIDDEN_SIZE))

    if round_mode == "round2_dagger":
        # Solve Cholesky ridge on non-carrier features [:CARRIER_OFFSET] with strong conditioning covariance anchor
        hp_feat = h30_p_sub[:, :CARRIER_OFFSET]
        hc_feat = h30_c_flat[:, :CARRIER_OFFSET]
        lp_feat = lm_prior[:, :CARRIER_OFFSET]

        gram_lm = (hp_feat.T @ hp_feat) + 2.0 * (hc_feat.T @ hc_feat)
        trace_lm = max(float(torch.trace(gram_lm).item()) / float(CARRIER_OFFSET), 1e-6)
        rhs_lm = hp_feat.T @ (z_ens_target - hp_feat @ lp_feat.T)
        delta_lm_t = cholesky_solve_ridge(gram_lm, rhs_lm, ridge=lm_head_ridge * trace_lm)

        lm_solved = torch.zeros_like(lm_prior)
        lm_solved[:, :CARRIER_OFFSET] = (lp_feat + delta_lm_t.T) * logit_temperature
        sd_out["lm_head.weight"] = lm_solved.to(torch.bfloat16)

    elif round_mode == "round3_calibrated":
        # 1. Entropy-weighted, covariance-whitened contextual readout on channels [:CARRIER_OFFSET]
        with torch.no_grad():
            probs_p = torch.softmax(z_ens_target.to(torch.float32), dim=-1).to(torch.float64)
            top1_conf = probs_p.max(dim=-1).values.clamp(min=0.05, max=1.0).sqrt().unsqueeze(1)

        hp_feat = h30_p_sub[:, :CARRIER_OFFSET] * top1_conf
        zp_w = z_ens_target * top1_conf
        hc_feat = h30_c_flat[:, :CARRIER_OFFSET]
        lp_feat = lm_prior[:, :CARRIER_OFFSET]

        gram_lm = (hp_feat.T @ hp_feat) + 2.5 * (hc_feat.T @ hc_feat)
        trace_lm = max(float(torch.trace(gram_lm).item()) / float(CARRIER_OFFSET), 1e-6)
        rhs_lm = hp_feat.T @ (zp_w - hp_feat @ lp_feat.T)
        delta_lm_t = cholesky_solve_ridge(gram_lm, rhs_lm, ridge=lm_head_ridge * trace_lm)
        lm_ctx = lp_feat + delta_lm_t.T  # [49152, 861]

        # Partially debias contextual mean drift (0.80) along conditioning centroid while retaining 0.20 contextual carrier
        mu_c_feat = hc_feat.mean(dim=0, keepdim=True)  # [1, 861]
        mu_c_unit = mu_c_feat / (mu_c_feat.norm() + 1e-12)
        lm_ctx = lm_ctx - 0.80 * (lm_ctx @ mu_c_unit.T) @ mu_c_unit

        # Calibrate contextual logit temperature to variance-optimal natural language spread
        # Note: preserve raw 1/sqrt(K) ensemble variance reduction across active donors instead of rescaling noise up!
        lm_ctx = lm_ctx * logit_temperature

        # 2. Populate each donor's dedicated Sun et al. carrier column (861 + m) with its calibrated log-prior!
        donor_priors = build_donor_carrier_log_priors(
            donor_sds=donor_sds,
            donor_probes=donor_probes,
            probe_input_ids=probe_input_ids,
            tokenizer=tokenizer,
        )
        lm_final = torch.zeros_like(lm_prior)
        lm_final[:, :CARRIER_OFFSET] = lm_ctx

        for m in active_indices:
            c_amp = float(h30_c_flat[:, CARRIER_OFFSET + m].mean().item())
            col_gain = (carrier_prior_scale * weights_vec[m]) / max(c_amp, 1e-5)
            lm_final[:, CARRIER_OFFSET + m] = donor_priors[m] * col_gain

        with torch.no_grad():
            ctx_std = float((hc_feat @ lm_ctx.T).std().item())
        telemetry["contextual_logit_std_scaled"] = round(ctx_std, 4)
        telemetry["applied_contextual_scale"] = logit_temperature
        telemetry["carrier_prior_scale"] = carrier_prior_scale
        sd_out["lm_head.weight"] = lm_final.to(torch.bfloat16)
    else:
        raise ValueError(f"Unknown round_mode: {round_mode}")

    del student
    gc.collect()
    if torch.backends.mps.is_available():
        with mps_lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                torch.mps.empty_cache()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    return sd_out, telemetry
