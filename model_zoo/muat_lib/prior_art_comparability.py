"""Controlled Prior-Art Comparability (`Prior-Inc-1..4`) & `S1-R` `OBS-025` Cure Suite.

Implements modular, zero-sealed-look benchmarks over verified `S1-R v1.2` (`~34K`)
`train_cal` + `dev_val` checkpoints (`150` slots / `130` distinct `A6` weights):
1. `Prior-Inc-1` (`M2`): Theta/SANE weight chunking (`c in {16, 32, 64}`, layouts
   `row`, `col`, `block_2d`, `balanced_svd`) & empirical activation-covariance `H`-norm
   vs. unweighted Frobenius weight MSE tracking of downstream policy KL/TV.
2. `Prior-Inc-2` (`M1` + `M3` + `M7`): Single-view ProbeX, Multi-view MVProbe,
   Reference-delta DSProbe, and Keyed Set Chart `(u, v)` coordinate transfer across
   same-architecture & cross-architecture splits + `k`-anchor Orthogonal Procrustes.
3. `Prior-Inc-3` (`M3` + `M4` + `M5`): Pre-edit penultimate MRI diagnostics (`H_joint`,
   `H_pres_nonsib`, `H_sib`, `H_prot`) + strict one-factor-at-a-time `F0..F5` factorial
   curing `OBS-025` upstream `D_sib` surface corruption and Stage-2 realization error.
4. `Prior-Inc-4` (`M2` + `M5` + `M6`): Continuous `(D, R)` ReLU/QK gauge blinding and
   unbalanced `B' = B G, A' = G^-1 A` rank-4 LoRA merging (`naive` vs. canonical
   balanced `AA^T = B^T B` vs. function-space logit composition).
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
    compute_weighted_median,
)
from model_zoo.dataset_generation.zoo1_c_compilers import (
    fit_c1_data_driven_coord_encoder,
    infer_c1_coords_data_driven,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
    paired_cluster_tost,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    C5_NUM_ACTIONS,
    CSuiteGRU,
    CSuiteTransformer,
)
from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
    build_s1r_manifest,
    generate_s1r_family_pools,
)
from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
    _full_tv,
    _functional_forward_param_dict_s_arch,
    _within_group_cond_tv,
    apply_s_gauge_equivariant_native_head_edit,
    build_s_c1e_narrow_arm_packets,
    classify_s_c1e_subdomain,
    evaluate_s_c1e_sibling_g9_command,
    infer_gap_pooled_grouped_ask_05,
    predict_s_c1e_arm_penc_probs,
    run_s_merged_lora_or_adamw_edit,
    s_c1e_target_probs,
    verify_s_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

from . import (
    m1_sensing,
    m2_tokenization_gauge,
    m3_behavioral_atlas,
    m4_pre_edit_mri,
    m5_compilation_engine,
    m7_cross_tree_bridge,
    m8_scaling_metrology,
)
from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)

PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256 = (
    "98653f90ac07e59833503aa50b68114052f1b1fccebcfd35d4ff66cf67eabc86"
)
PINNED_PRIOR_INC_1_TO_4_V1_RECEIPT_SHA256 = (
    "60ffd92dd1594ddc7463953004e9b35f6552a0d487401150ce02b2dab656a4cf"
)

PRIOR_INC_CHUNK_SIZES: tuple[int, ...] = (16, 32, 64)
PRIOR_INC_LAYOUTS: tuple[m2_tokenization_gauge.ChunkLayout, ...] = (
    "row",
    "col",
    "block_2d",
    "balanced_svd",
)
PRIOR_INC_ANCHOR_COUNTS: tuple[int, ...] = (4, 8, 16, 32, 44, 56, 192)

FACTORIAL_ARMS_ORDER: tuple[str, ...] = (
    "F0_frozen_primary_blend_head",
    "F1a_blind_style_support_dsib_anchored_blend_head",
    "F1b_oracle_dsib_mask_blend_head",
    "F2_dsib_anchored_subdomain_weighted_dual_gram_head",
    "F3_dsib_anchored_alphaedit_nullspace_head",
    "F4_dsib_anchored_multilayer_local_frame",
    "F5_dsib_anchored_same_packet_merged_lora_r4",
)

GATE_CONTROL_ARMS: tuple[str, ...] = (
    "axes_only",
    "sign_only_weighted_median_opt_control",
    "public_fit_and_dev_nearest_snap_control",
    "unpooled_192_degree2_poly_regime_e",
    "ask_subaction_swap_falsifier_control",
    "complement_factual_perm_falsifier_control",
    "same_packet_poly2_merged_lora_r4",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_duplicate_high_source_twin(subject_id: str) -> bool:
    return subject_id.endswith(("_src_high_s0", "_src_high_s1"))


def verify_and_index_s1r_public_cohort(
    ckpt_root: Path,
    manifest: dict[str, Any] | None = None,
    pools: dict[str, Any] | None = None,
    expected_150slot_sha256: str | None = PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
) -> dict[str, Any]:
    """Verify read-only `train_cal` + `dev_val` checkpoint digests and twin bindings."""
    live_pools = pools if pools is not None else generate_s1r_family_pools()
    live_manifest = (
        manifest if manifest is not None else build_s1r_manifest(pools=live_pools)
    )
    pub_subs = [
        s
        for s in live_manifest["subjects"]
        if s["split"] in ("train_cal", "dev_val")
    ]
    slot_digests: dict[str, str] = {}
    for s in pub_subs:
        sid = str(s["subject_id"])
        pt_path = ckpt_root / f"{sid}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing S1-R public checkpoint: {pt_path}")
        slot_digests[sid] = _sha256_bytes(pt_path.read_bytes())

    agg_sha = _sha256_bytes(
        "\n".join(f"{k}:{slot_digests[k]}" for k in sorted(slot_digests)).encode(
            "utf-8"
        )
    )
    if expected_150slot_sha256 is not None and agg_sha != expected_150slot_sha256:
        raise RuntimeError(
            f"150-slot aggregate digest {agg_sha} != expected {expected_150slot_sha256}"
        )

    # Verify byte-identical boundary source twin pairs (_src_low_s* == _src_high_s*)
    by_block_src: dict[tuple[str, int], dict[str, str]] = {}
    for s in pub_subs:
        if s["role"] == "block_source":
            sid = str(s["subject_id"])
            slot_idx = 0 if sid.endswith("_s0") else 1
            by_block_src.setdefault((str(s["cluster_block_id"]), slot_idx), {})[
                str(s["amp_tier"])
            ] = slot_digests[sid]
    verified_twins = 0
    for (blk_id, slot_idx), tier_map in sorted(by_block_src.items()):
        if tier_map.get("low") != tier_map.get("high"):
            raise RuntimeError(
                f"Source twin digest mismatch in {blk_id} slot s{slot_idx}: {tier_map}"
            )
        verified_twins += 1

    distinct_subs = [
        s for s in pub_subs if not _is_duplicate_high_source_twin(str(s["subject_id"]))
    ]
    return {
        "aggregate_sha256": agg_sha,
        "distinct_subjects": distinct_subs,
        "manifest": live_manifest,
        "n_distinct_checkpoints": len(distinct_subs),
        "n_public_slots": len(pub_subs),
        "n_verified_byte_identical_twin_pairs": verified_twins,
        "pools": live_pools,
        "public_subjects": pub_subs,
        "slot_digests": slot_digests,
    }


def _load_s_checkpoint(
    spec: dict[str, Any],
    ckpt_root: Path,
    device: torch.device,
) -> nn.Module:
    blob = torch.load(
        ckpt_root / f"{spec['subject_id']}.pt",
        map_location=device,
        weights_only=True,
    )
    model = build_s_rung_arch(str(spec["arch_id"])).to(device)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Prior-Inc-1: M2 Weight Tokenization Layouts & Empirical H-Norm vs. Frobenius
# ---------------------------------------------------------------------------


def detokenize_weight_matrix(
    batch: m2_tokenization_gauge.WeightTokenBatch,
) -> torch.Tensor:
    """Invert ``tokenize_weight_matrix`` back into the exact 2D matrix shape."""
    d_out, d_in = batch.orig_shape
    c_sz = batch.chunk_size
    masked_toks = torch.where(
        batch.valid_mask, batch.tokens, torch.zeros_like(batch.tokens)
    )

    if batch.layout == "row":
        n_cols_pad = ((d_in + c_sz - 1) // c_sz) * c_sz
        return masked_toks.reshape(d_out, n_cols_pad)[:, :d_in]

    if batch.layout == "col":
        n_rows_pad = ((d_out + c_sz - 1) // c_sz) * c_sz
        wt = masked_toks.reshape(d_in, n_rows_pad)[:, :d_out]
        return wt.transpose(0, 1).contiguous()

    if batch.layout == "block_2d":
        side_r, side_c = m2_tokenization_gauge._factor_2d_block_shape(c_sz)
        nr = (d_out + side_r - 1) // side_r
        nc = (d_in + side_c - 1) // side_c
        padded = (
            masked_toks.reshape(nr, nc, side_r, side_c)
            .permute(0, 2, 1, 3)
            .reshape(nr * side_r, nc * side_c)
        )
        return padded[:d_out, :d_in].contiguous()

    if batch.layout == "balanced_svd":
        r_full = min(d_out, d_in)
        stacked_cols = d_out + d_in
        n_cols_pad = ((stacked_cols + c_sz - 1) // c_sz) * c_sz
        stacked_hat = masked_toks.reshape(r_full, n_cols_pad)[:, :stacked_cols]
        b_hat = stacked_hat[:, :d_out].transpose(0, 1)
        a_hat = stacked_hat[:, d_out : d_out + d_in]
        return (b_hat @ a_hat).contiguous()

    raise ValueError(f"Unsupported detokenization layout: {batch.layout}")


def extract_2d_weights_and_pre_activations(
    model: nn.Module,
    x_cal: torch.Tensor,
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Collect ``(param_name, weight_2d, pre_activation_2d)`` for all linear 2D weights."""
    model.eval()
    records: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        if isinstance(model, CSuiteTransformer):
            bsz, seqlen = x_cal.shape
            h = model.tok_emb(x_cal) + model.pos_emb[:, :seqlen, :]
            for b_idx, blk in enumerate(model.blocks):
                h_ln1 = blk.ln1(h)
                records.append(
                    (
                        f"blocks.{b_idx}.qkv.weight",
                        blk.qkv.weight.detach(),
                        h_ln1.reshape(bsz * seqlen, blk.d_model),
                    )
                )
                qkv = blk.qkv(h_ln1).reshape(
                    bsz, seqlen, 3, blk.n_heads, blk.head_dim
                )
                q, k, v = qkv.unbind(dim=2)
                attn = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )
                attn_flat = attn.transpose(1, 2).reshape(bsz, seqlen, blk.d_model)
                records.append(
                    (
                        f"blocks.{b_idx}.proj.weight",
                        blk.proj.weight.detach(),
                        attn_flat.reshape(bsz * seqlen, blk.d_model),
                    )
                )
                h = h + blk.proj(attn_flat)
                h_ln2 = blk.ln2(h)
                records.append(
                    (
                        f"blocks.{b_idx}.ff1.weight",
                        blk.ff1.weight.detach(),
                        h_ln2.reshape(bsz * seqlen, blk.d_model),
                    )
                )
                ff_hid = F.relu(blk.ff1(h_ln2))
                records.append(
                    (
                        f"blocks.{b_idx}.ff2.weight",
                        blk.ff2.weight.detach(),
                        ff_hid.reshape(bsz * seqlen, ff_hid.shape[-1]),
                    )
                )
                h = h + blk.ff2(ff_hid)
            h_pen = model.ln_f(h).mean(dim=1)
            records.append(("head.weight", model.head.weight.detach(), h_pen))
            return records

        if isinstance(model, CSuiteGRU):
            bsz, seqlen = x_cal.shape
            h_in = model.emb(x_cal)
            h_dim = model.gru.hidden_size
            for l_idx in range(model.gru.num_layers):
                w_ih = getattr(model.gru, f"weight_ih_l{l_idx}").detach()
                b_ih = getattr(model.gru, f"bias_ih_l{l_idx}").detach()
                w_hh = getattr(model.gru, f"weight_hh_l{l_idx}").detach()
                b_hh = getattr(model.gru, f"bias_hh_l{l_idx}").detach()
                h_t = torch.zeros(
                    (bsz, h_dim), device=x_cal.device, dtype=h_in.dtype
                )
                ih_acts: list[torch.Tensor] = []
                hh_acts: list[torch.Tensor] = []
                outs: list[torch.Tensor] = []
                for t_step in range(seqlen):
                    x_t = h_in[:, t_step, :]
                    ih_acts.append(x_t)
                    hh_acts.append(h_t)
                    gi = F.linear(x_t, w_ih, b_ih)
                    gh = F.linear(h_t, w_hh, b_hh)
                    i_r, i_z, i_n = gi.chunk(3, dim=-1)
                    h_r, h_z, h_n = gh.chunk(3, dim=-1)
                    r_g = torch.sigmoid(i_r + h_r)
                    z_g = torch.sigmoid(i_z + h_z)
                    n_g = torch.tanh(i_n + r_g * h_n)
                    h_t = (1.0 - z_g) * n_g + z_g * h_t
                    outs.append(h_t)
                records.append(
                    (
                        f"gru.weight_ih_l{l_idx}",
                        w_ih,
                        torch.cat(ih_acts, dim=0),
                    )
                )
                records.append(
                    (
                        f"gru.weight_hh_l{l_idx}",
                        w_hh,
                        torch.cat(hh_acts, dim=0),
                    )
                )
                h_in = torch.stack(outs, dim=1)
            h_pen = model.ln(h_t)
            records.append(("head.weight", model.head.weight.detach(), h_pen))
            return records

    raise TypeError(f"Unsupported architecture for layerwise H-norm: {type(model)}")


def _rank_r_project_tokens(tokens: torch.Tensor, rank: int) -> torch.Tensor:
    t64 = tokens.to(torch.float64)
    u, s, vh = torch.linalg.svd(t64, full_matrices=False)
    r_eff = min(rank, int(s.shape[0]))
    recon = (u[:, :r_eff] * s[:r_eff].unsqueeze(0)) @ vh[:r_eff, :]
    return recon.to(tokens.dtype)


def _set_model_parameter_by_name(
    model: nn.Module,
    param_name: str,
    new_val: torch.Tensor,
) -> None:
    parts = param_name.split(".")
    cur: Any = model
    for part in parts[:-1]:
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    target_p = getattr(cur, parts[-1])
    with torch.no_grad():
        target_p.copy_(new_val.to(device=target_p.device, dtype=target_p.dtype))
    if isinstance(model, CSuiteGRU):
        model.gru.flatten_parameters()


def evaluate_checkpoint_token_reconstruction(
    model: nn.Module,
    layer_records: list[tuple[str, torch.Tensor, torch.Tensor]],
    x_eval: torch.Tensor | None,
    orig_eval_probs: torch.Tensor | None,
    chunk_size: int,
    layout: m2_tokenization_gauge.ChunkLayout,
    token_rank: int = 8,
    h_norm_whiten: bool = False,
    evaluate_eval_kl: bool = True,
    collect_multi_group_rel_residuals: list[float] | None = None,
) -> dict[str, float]:
    """Tokenize all 2D matrices, apply rank-``r`` token bottleneck, & score H-norm/KL."""
    batches: list[m2_tokenization_gauge.WeightTokenBatch] = []
    counts: list[int] = []
    whiten_inv_factors: list[torch.Tensor | None] = []

    for _name, w_orig, act in layer_records:
        w64 = w_orig.to(torch.float64)
        if h_norm_whiten:
            a64 = act.to(torch.float64)
            cov = (a64.transpose(0, 1) @ a64) / max(float(a64.shape[0]), 1.0)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            clamped = eigvals.clamp_min(1e-5)
            cov_sqrt = (eigvecs * torch.sqrt(clamped).unsqueeze(0)) @ eigvecs.T
            cov_inv_sqrt = (
                eigvecs * (1.0 / torch.sqrt(clamped)).unsqueeze(0)
            ) @ eigvecs.T
            w_in = w64 @ cov_sqrt
            whiten_inv_factors.append(cov_inv_sqrt)
        else:
            w_in = w64
            whiten_inv_factors.append(None)

        tb = m2_tokenization_gauge.tokenize_weight_matrix(
            w_in, chunk_size=chunk_size, layout=layout
        )
        batches.append(tb)
        counts.append(int(tb.tokens.shape[0]))

    stacked_tokens = torch.cat([b.tokens for b in batches], dim=0)
    n_tok_total = int(stacked_tokens.shape[0])
    r_eff = min(int(token_rank), n_tok_total, int(chunk_size))
    retained_scalars = int(r_eff * (n_tok_total + int(chunk_size)))
    retained_fp32_bytes = 4 * retained_scalars
    recon_stacked = _rank_r_project_tokens(stacked_tokens, rank=token_rank)

    work: nn.Module | None = None
    if evaluate_eval_kl:
        work = copy.deepcopy(model)
        work.eval()
    total_numel = 0
    total_valid_slots = 0
    total_token_slots = int(stacked_tokens.numel())
    raw_frob_sq_sum = 0.0
    full_h_norm_mse_sum = 0.0
    diag_h_norm_mse_sum = 0.0
    cross_cov_mse_sum = 0.0
    max_decomp_res = 0.0
    max_decomp_rel_res = 0.0
    n_multi_group_matrices = 0

    offset = 0
    for (p_name, w_orig, act), tb, n_tok, inv_sqrt in zip(
        layer_records, batches, counts, whiten_inv_factors, strict=True
    ):
        sub_recon = recon_stacked[offset : offset + n_tok]
        offset += n_tok
        recon_batch = m2_tokenization_gauge.WeightTokenBatch(
            layout=tb.layout,
            tokens=sub_recon,
            valid_mask=tb.valid_mask,
            chunk_size=tb.chunk_size,
            orig_shape=tb.orig_shape,
        )
        w_hat_space = detokenize_weight_matrix(recon_batch)
        w_hat64 = (
            w_hat_space @ inv_sqrt if inv_sqrt is not None else w_hat_space
        )
        w64 = w_orig.to(torch.float64)
        dw64 = w_hat64 - w64
        a64 = act.to(torch.float64)
        d_in = int(w64.shape[1])

        dw_chunks = [
            dw64[:, start : min(start + chunk_size, d_in)]
            for start in range(0, d_in, chunk_size)
        ]
        act_chunks = [
            a64[:, start : min(start + chunk_size, d_in)]
            for start in range(0, d_in, chunk_size)
        ]
        dec = m2_tokenization_gauge.h_norm_covariance_loss_decomposition(
            dw_chunks,
            act_chunks,
            full_delta_w=dw64,
            full_act=a64,
        )
        m_samp = max(float(a64.shape[0]), 1.0)
        f_sq = float(dec["full_h_norm_sq"].item())
        d_sq = float(dec["chunk_diag_sq"].item())
        c_sq = float(dec["signed_cross_chunk_covariance"].item())
        r_sq = float(dec["raw_frobenius_sq"].item())
        abs_res = float(dec["abs_decomposition_residual"].item())
        rel_res = float(dec["rel_decomposition_residual"].item())
        if rel_res > 1e-11:
            raise RuntimeError(
                f"Signed H-norm decomposition relative residual {rel_res} > 1e-11 "
                f"on {p_name} (c={chunk_size}, layout={layout})"
            )
        max_decomp_res = max(max_decomp_res, abs_res)
        max_decomp_rel_res = max(max_decomp_rel_res, rel_res)
        if len(dw_chunks) > 1:
            n_multi_group_matrices += 1
            if collect_multi_group_rel_residuals is not None:
                collect_multi_group_rel_residuals.append(rel_res)

        full_h_norm_mse_sum += f_sq / m_samp
        diag_h_norm_mse_sum += d_sq / m_samp
        cross_cov_mse_sum += c_sq / m_samp
        raw_frob_sq_sum += r_sq
        total_numel += int(w64.numel())
        total_valid_slots += int(tb.valid_mask.sum().item())

        if work is not None:
            _set_model_parameter_by_name(work, p_name, w_hat64)

    eval_kl = 0.0
    eval_tv = 0.0
    if evaluate_eval_kl:
        assert work is not None and x_eval is not None and orig_eval_probs is not None
        with torch.no_grad():
            recon_probs = F.softmax(work(x_eval).to(torch.float64), dim=-1)
        eval_kl = m8_scaling_metrology.forward_kl_nats(orig_eval_probs, recon_probs)
        eval_tv = m8_scaling_metrology.full_total_variation(
            orig_eval_probs, recon_probs
        )
    return {
        "num_tokens": float(n_tok_total),
        "valid_fill_ratio": float(total_valid_slots) / max(float(total_token_slots), 1.0),
        "retained_svd_factor_scalars": float(retained_scalars),
        "retained_fp32_payload_bytes": float(retained_fp32_bytes),
        "subject_2d_weight_scalars": float(total_numel),
        "subject_2d_weight_fp32_bytes": float(4 * total_numel),
        "raw_frobenius_mse": raw_frob_sq_sum / max(float(total_numel), 1.0),
        "full_h_norm_mse": full_h_norm_mse_sum,
        "chunk_diag_h_norm_mse": diag_h_norm_mse_sum,
        "cross_chunk_covariance_mse": cross_cov_mse_sum,
        "max_h_norm_decomp_abs_residual": max_decomp_res,
        "max_h_norm_decomp_rel_residual": max_decomp_rel_res,
        "n_multi_group_matrices": float(n_multi_group_matrices),
        "downstream_eval_kl_nats": eval_kl,
        "downstream_eval_tv": eval_tv,
    }


def _compute_metric_tracking_correlations(
    rows: list[dict[str, Any]],
) -> dict[str, float]:
    frob = np.asarray([max(float(r["raw_frobenius_mse"]), 1e-15) for r in rows])
    h_full = np.asarray([max(float(r["full_h_norm_mse"]), 1e-15) for r in rows])
    h_diag = np.asarray([max(float(r["chunk_diag_h_norm_mse"]), 1e-15) for r in rows])
    kl = np.asarray([max(float(r["downstream_eval_kl_nats"]), 1e-15) for r in rows])

    def _safe_r2(x_arr: np.ndarray, y_arr: np.ndarray) -> float:
        if x_arr.size < 3 or float(np.std(x_arr)) < 1e-15 or float(np.std(y_arr)) < 1e-15:
            return 0.0
        r_val = float(np.corrcoef(x_arr, y_arr)[0, 1])
        return round(r_val * r_val, 6)

    def _safe_spearman(x_arr: np.ndarray, y_arr: np.ndarray) -> float:
        if x_arr.size < 3 or float(np.std(x_arr)) < 1e-15 or float(np.std(y_arr)) < 1e-15:
            return 0.0
        rho = float(spearmanr(x_arr, y_arr).statistic)
        return round(0.0 if math.isnan(rho) else rho, 6)

    log_kl = np.log10(kl)
    return {
        "n_reconstructions": len(rows),
        "h_norm_vs_kl_linear_r2": _safe_r2(h_full, kl),
        "frob_mse_vs_kl_linear_r2": _safe_r2(frob, kl),
        "chunk_diag_h_norm_vs_kl_linear_r2": _safe_r2(h_diag, kl),
        "h_norm_vs_kl_log10_r2": _safe_r2(np.log10(h_full), log_kl),
        "frob_mse_vs_kl_log10_r2": _safe_r2(np.log10(frob), log_kl),
        "h_norm_vs_kl_spearman_rho": _safe_spearman(h_full, kl),
        "frob_mse_vs_kl_spearman_rho": _safe_spearman(frob, kl),
    }


def run_prior_inc_1_tokenization_and_h_norm_sweep(
    distinct_subjects: list[dict[str, Any]],
    ckpt_root: Path,
    penc_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    device: str = "cuda",
    token_rank: int = 8,
    chunk_sizes: tuple[int, ...] = PRIOR_INC_CHUNK_SIZES,
    layouts: tuple[m2_tokenization_gauge.ChunkLayout, ...] = PRIOR_INC_LAYOUTS,
) -> dict[str, Any]:
    """Run ``Prior-Inc-1`` chunk-size x layout x H-norm sweep over distinct checkpoints."""
    dev_t = torch.device(device)
    x_penc = torch.from_numpy(penc_seqs).long().to(dev_t)
    x_eval = torch.from_numpy(eval_seqs).long().to(dev_t)

    per_ckpt_rows: list[dict[str, Any]] = []
    whitened_comparison_rows: list[dict[str, Any]] = []
    max_decomp_residual_all = 0.0

    for spec in distinct_subjects:
        aid = str(spec["arch_id"])
        sid = str(spec["subject_id"])
        sp_name = str(spec["split"])
        model = _load_s_checkpoint(spec, ckpt_root, dev_t)
        layer_recs = extract_2d_weights_and_pre_activations(model, x_penc)
        with torch.no_grad():
            orig_eval_probs = F.softmax(model(x_eval).to(torch.float64), dim=-1)

        for c_sz in chunk_sizes:
            for lay in layouts:
                rec = evaluate_checkpoint_token_reconstruction(
                    model,
                    layer_recs,
                    x_eval,
                    orig_eval_probs,
                    chunk_size=c_sz,
                    layout=lay,
                    token_rank=token_rank,
                    h_norm_whiten=False,
                )
                max_decomp_residual_all = max(
                    max_decomp_residual_all, rec["max_h_norm_decomp_abs_residual"]
                )
                per_ckpt_rows.append(
                    {
                        "arch_id": aid,
                        "chunk_size": c_sz,
                        "layout": lay,
                        "split": sp_name,
                        "subject_id": sid,
                        **rec,
                    }
                )

            rec_w = evaluate_checkpoint_token_reconstruction(
                model,
                layer_recs,
                x_eval,
                orig_eval_probs,
                chunk_size=c_sz,
                layout="row",
                token_rank=token_rank,
                h_norm_whiten=True,
            )
            whitened_comparison_rows.append(
                {
                    "arch_id": aid,
                    "chunk_size": c_sz,
                    "layout": "row_h_norm_whitened",
                    "split": sp_name,
                    "subject_id": sid,
                    **rec_w,
                }
            )

    summary_table: list[dict[str, Any]] = []
    archs_present = sorted({str(r["arch_id"]) for r in per_ckpt_rows})
    for aid in archs_present:
        for c_sz in chunk_sizes:
            for lay in layouts:
                cell = [
                    r
                    for r in per_ckpt_rows
                    if r["arch_id"] == aid
                    and r["chunk_size"] == c_sz
                    and r["layout"] == lay
                ]
                if not cell:
                    continue
                summary_table.append(
                    {
                        "arch_id": aid,
                        "chunk_size": c_sz,
                        "layout": lay,
                        "token_rank": token_rank,
                        "n_checkpoints": len(cell),
                        "num_tokens_per_ckpt": round(
                            float(np.mean([r["num_tokens"] for r in cell])), 1
                        ),
                        "valid_fill_ratio": round(
                            float(np.mean([r["valid_fill_ratio"] for r in cell])), 4
                        ),
                        "retained_svd_factor_scalars": round(
                            float(
                                np.mean(
                                    [r["retained_svd_factor_scalars"] for r in cell]
                                )
                            )
                        ),
                        "retained_fp32_payload_bytes": round(
                            float(
                                np.mean(
                                    [r["retained_fp32_payload_bytes"] for r in cell]
                                )
                            )
                        ),
                        "raw_frobenius_mse_mean": round(
                            float(np.mean([r["raw_frobenius_mse"] for r in cell])), 6
                        ),
                        "full_h_norm_mse_mean": round(
                            float(np.mean([r["full_h_norm_mse"] for r in cell])), 6
                        ),
                        "chunk_diag_h_norm_mse_mean": round(
                            float(np.mean([r["chunk_diag_h_norm_mse"] for r in cell])),
                            6,
                        ),
                        "cross_chunk_cov_abs_mse_mean": round(
                            float(
                                np.mean(
                                    [
                                        abs(r["cross_chunk_covariance_mse"])
                                        for r in cell
                                    ]
                                )
                            ),
                            6,
                        ),
                        "cross_chunk_cov_signed_mse_mean": round(
                            float(
                                np.mean(
                                    [r["cross_chunk_covariance_mse"] for r in cell]
                                )
                            ),
                            6,
                        ),
                        "downstream_eval_kl_nats_mean": round(
                            float(
                                np.mean([r["downstream_eval_kl_nats"] for r in cell])
                            ),
                            6,
                        ),
                        "downstream_eval_tv_mean": round(
                            float(np.mean([r["downstream_eval_tv"] for r in cell])), 6
                        ),
                    }
                )

    whitened_vs_frob_table: list[dict[str, Any]] = []
    for aid in archs_present:
        for c_sz in chunk_sizes:
            frob_cell = [
                r
                for r in per_ckpt_rows
                if r["arch_id"] == aid
                and r["chunk_size"] == c_sz
                and r["layout"] == "row"
            ]
            whit_cell = [
                r
                for r in whitened_comparison_rows
                if r["arch_id"] == aid and r["chunk_size"] == c_sz
            ]
            if not frob_cell or not whit_cell:
                continue
            f_kl = float(np.mean([r["downstream_eval_kl_nats"] for r in frob_cell]))
            w_kl = float(np.mean([r["downstream_eval_kl_nats"] for r in whit_cell]))
            whitened_vs_frob_table.append(
                {
                    "arch_id": aid,
                    "chunk_size": c_sz,
                    "token_rank": token_rank,
                    "n_checkpoints": len(frob_cell),
                    "frob_row_raw_mse": round(
                        float(np.mean([r["raw_frobenius_mse"] for r in frob_cell])), 6
                    ),
                    "h_whitened_row_raw_mse": round(
                        float(np.mean([r["raw_frobenius_mse"] for r in whit_cell])), 6
                    ),
                    "frob_row_h_norm_mse": round(
                        float(np.mean([r["full_h_norm_mse"] for r in frob_cell])), 6
                    ),
                    "h_whitened_row_h_norm_mse": round(
                        float(np.mean([r["full_h_norm_mse"] for r in whit_cell])), 6
                    ),
                    "frob_row_eval_kl_nats": round(f_kl, 6),
                    "h_whitened_row_eval_kl_nats": round(w_kl, 6),
                    "kl_reduction_ratio": round(f_kl / max(w_kl, 1e-12), 4),
                }
            )

    tracking_by_scope: dict[str, Any] = {
        "pooled_all_distinct": _compute_metric_tracking_correlations(per_ckpt_rows)
    }
    for aid in archs_present:
        tracking_by_scope[aid] = _compute_metric_tracking_correlations(
            [r for r in per_ckpt_rows if r["arch_id"] == aid]
        )

    return {
        "token_rank_evaluated": token_rank,
        "chunk_sizes": list(chunk_sizes),
        "layouts": list(layouts),
        "n_distinct_checkpoints_evaluated": len(distinct_subjects),
        "max_h_norm_decomposition_abs_residual": max_decomp_residual_all,
        "layout_chunk_summary_table": summary_table,
        "h_norm_whitened_vs_frobenius_row_table": whitened_vs_frob_table,
        "functional_kl_tracking_correlations": tracking_by_scope,
    }


def compute_prior_inc_1_sidecar_v1_1(
    distinct_subjects: list[dict[str, Any]],
    ckpt_root: Path,
    penc_seqs: np.ndarray,
    base_p1_doc: dict[str, Any],
    device: str = "cuda",
    token_rank: int = 8,
    chunk_sizes: tuple[int, ...] = PRIOR_INC_CHUNK_SIZES,
    layouts: tuple[m2_tokenization_gauge.ChunkLayout, ...] = PRIOR_INC_LAYOUTS,
) -> dict[str, Any]:
    """Verify independent signed cross-covariance & export rank-8 byte budgets."""
    dev_t = torch.device(device)
    x_penc = torch.from_numpy(penc_seqs).long().to(dev_t)

    per_ckpt_rows: list[dict[str, Any]] = []
    multi_group_by_cell: dict[tuple[str, int, str], list[float]] = {}
    all_multi_group_rel_residuals: list[float] = []
    max_abs_res_all = 0.0

    for spec in distinct_subjects:
        aid = str(spec["arch_id"])
        sid = str(spec["subject_id"])
        sp_name = str(spec["split"])
        model = _load_s_checkpoint(spec, ckpt_root, dev_t)
        layer_recs = extract_2d_weights_and_pre_activations(model, x_penc)

        for c_sz in chunk_sizes:
            for lay in layouts:
                cell_rels: list[float] = []
                rec = evaluate_checkpoint_token_reconstruction(
                    model,
                    layer_recs,
                    x_eval=None,
                    orig_eval_probs=None,
                    chunk_size=c_sz,
                    layout=lay,
                    token_rank=token_rank,
                    h_norm_whiten=False,
                    evaluate_eval_kl=False,
                    collect_multi_group_rel_residuals=cell_rels,
                )
                max_abs_res_all = max(
                    max_abs_res_all, rec["max_h_norm_decomp_abs_residual"]
                )
                multi_group_by_cell.setdefault((aid, c_sz, str(lay)), []).extend(
                    cell_rels
                )
                all_multi_group_rel_residuals.extend(cell_rels)
                per_ckpt_rows.append(
                    {
                        "arch_id": aid,
                        "chunk_size": c_sz,
                        "layout": lay,
                        "split": sp_name,
                        "subject_id": sid,
                        **rec,
                    }
                )

    stratified_240_rel_residuals: list[float] = []
    active_multi_group_cells = 0
    for cell_key in sorted(multi_group_by_cell.keys()):
        rels = multi_group_by_cell[cell_key]
        if rels:
            active_multi_group_cells += 1
            stratified_240_rel_residuals.extend(rels[:12])

    max_rel_all = (
        float(max(all_multi_group_rel_residuals))
        if all_multi_group_rel_residuals
        else 0.0
    )
    max_rel_240 = (
        float(max(stratified_240_rel_residuals))
        if stratified_240_rel_residuals
        else 0.0
    )
    if max_rel_all > 1e-11 or max_rel_240 > 1e-11:
        raise RuntimeError(
            f"Signed cross-covariance relative residual exceeded 1e-11: "
            f"all={max_rel_all}, stratified={max_rel_240}"
        )

    base_lookup: dict[tuple[str, int, str], dict[str, Any]] = {
        (str(r["arch_id"]), int(r["chunk_size"]), str(r["layout"])): r
        for r in base_p1_doc["layout_chunk_summary_table"]
    }
    budget_table: list[dict[str, Any]] = []
    archs_present = sorted({str(r["arch_id"]) for r in per_ckpt_rows})
    for aid in archs_present:
        for c_sz in chunk_sizes:
            for lay in layouts:
                cell = [
                    r
                    for r in per_ckpt_rows
                    if r["arch_id"] == aid
                    and r["chunk_size"] == c_sz
                    and r["layout"] == lay
                ]
                if not cell:
                    continue
                base_row = base_lookup[(aid, c_sz, str(lay))]
                frob_m = round(
                    float(np.mean([r["raw_frobenius_mse"] for r in cell])), 6
                )
                h_full_m = round(
                    float(np.mean([r["full_h_norm_mse"] for r in cell])), 6
                )
                h_diag_m = round(
                    float(np.mean([r["chunk_diag_h_norm_mse"] for r in cell])), 6
                )
                c_abs_m = round(
                    float(
                        np.mean([abs(r["cross_chunk_covariance_mse"]) for r in cell])
                    ),
                    6,
                )
                c_signed_m = round(
                    float(np.mean([r["cross_chunk_covariance_mse"] for r in cell])), 6
                )
                if (
                    abs(frob_m - float(base_row["raw_frobenius_mse_mean"])) > 1e-6
                    or abs(h_full_m - float(base_row["full_h_norm_mse_mean"])) > 1e-6
                    or abs(h_diag_m - float(base_row["chunk_diag_h_norm_mse_mean"]))
                    > 1e-6
                    or abs(c_abs_m - float(base_row["cross_chunk_cov_abs_mse_mean"]))
                    > 1e-6
                ):
                    raise RuntimeError(
                        f"Prior-Inc-1 parity drift on {(aid, c_sz, lay)} vs v1 receipt!"
                    )
                ret_scalars = round(float(cell[0]["retained_svd_factor_scalars"]))
                ret_bytes = round(float(cell[0]["retained_fp32_payload_bytes"]))
                subj_2d_scalars = round(float(cell[0]["subject_2d_weight_scalars"]))
                subj_2d_bytes = round(float(cell[0]["subject_2d_weight_fp32_bytes"]))
                budget_table.append(
                    {
                        "arch_id": aid,
                        "chunk_size": c_sz,
                        "layout": lay,
                        "token_rank": token_rank,
                        "n_checkpoints": len(cell),
                        "num_tokens_per_ckpt": base_row["num_tokens_per_ckpt"],
                        "valid_fill_ratio": base_row["valid_fill_ratio"],
                        "retained_svd_factor_scalars": ret_scalars,
                        "retained_fp32_payload_bytes": ret_bytes,
                        "subject_2d_weight_scalars": subj_2d_scalars,
                        "subject_2d_weight_fp32_bytes": subj_2d_bytes,
                        "retained_vs_subject_2d_byte_ratio": round(
                            float(ret_bytes) / max(float(subj_2d_bytes), 1.0), 4
                        ),
                        "raw_frobenius_mse_mean": frob_m,
                        "full_h_norm_mse_mean": h_full_m,
                        "chunk_diag_h_norm_mse_mean": h_diag_m,
                        "cross_chunk_cov_abs_mse_mean": c_abs_m,
                        "cross_chunk_cov_signed_mse_mean": c_signed_m,
                        "downstream_eval_kl_nats_mean": base_row[
                            "downstream_eval_kl_nats_mean"
                        ],
                        "downstream_eval_tv_mean": base_row[
                            "downstream_eval_tv_mean"
                        ],
                    }
                )

    corrs = base_p1_doc["functional_kl_tracking_correlations"]
    whit_rows = base_p1_doc["h_norm_whitened_vs_frobenius_row_table"]
    worsened_cells = sum(
        1
        for r in whit_rows
        if float(r["h_whitened_row_eval_kl_nats"]) > float(r["frob_row_eval_kl_nats"])
    )
    return {
        "independent_signed_cross_covariance_verification": {
            "formula": "2 * sum_{i < j} <H_i DeltaW_i^T, H_j DeltaW_j^T>",
            "computed_independently_without_full_minus_diag": True,
            "table_1a_cov_column_definition": (
                "mean_abs_input_column_group_cross_covariance_mse"
            ),
            "n_active_multi_group_cells": active_multi_group_cells,
            "n_stratified_multi_group_matrices_checked": len(
                stratified_240_rel_residuals
            ),
            "max_rel_residual_240_multi_group_matrices": max_rel_240,
            "n_all_cohort_multi_group_matrices_checked": len(
                all_multi_group_rel_residuals
            ),
            "max_rel_residual_all_cohort_multi_group_matrices": max_rel_all,
            "max_abs_residual_all_cohort": max_abs_res_all,
            "passes_rel_tol_le_1e_11": bool(
                max_rel_all <= 1e-11 and max_rel_240 <= 1e-11
            ),
        },
        "token_rank_payload_budget_formula": (
            "retained_svd_factor_scalars = r_eff * (N_tokens + chunk_size), "
            "retained_fp32_payload_bytes = 4 * retained_svd_factor_scalars"
        ),
        "layout_chunk_budget_and_signed_cov_table": budget_table,
        "transparent_negative_and_scope_notes": {
            "unequal_byte_budgets_at_fixed_token_rank_8": True,
            "pooled_all_distinct_spearmans_both_negative": {
                "n_reconstructions": corrs["pooled_all_distinct"]["n_reconstructions"],
                "h_norm_spearman_rho": corrs["pooled_all_distinct"][
                    "h_norm_vs_kl_spearman_rho"
                ],
                "frobenius_spearman_rho": corrs["pooled_all_distinct"][
                    "frob_mse_vs_kl_spearman_rho"
                ],
            },
            "within_arch_linear_r2_comparison": {
                aid: {
                    "h_norm_vs_kl_linear_r2": corrs[aid]["h_norm_vs_kl_linear_r2"],
                    "frob_mse_vs_kl_linear_r2": corrs[aid]["frob_mse_vs_kl_linear_r2"],
                    "favors_frobenius_linear_r2": bool(
                        corrs[aid]["frob_mse_vs_kl_linear_r2"]
                        > corrs[aid]["h_norm_vs_kl_linear_r2"]
                    ),
                }
                for aid in sorted(k for k in corrs if k != "pooled_all_distinct")
            },
            "per_layer_h_whitening_stacked_svd_negative_result": {
                "n_cells_evaluated": len(whit_rows),
                "n_cells_worsened_downstream_kl": worsened_cells,
                "all_cells_worsened": bool(worsened_cells == len(whit_rows)),
            },
        },
    }


# ---------------------------------------------------------------------------
# Prior-Inc-2: M1 Sensing Views (ProbeX / MVProbe / DSProbe / Keyed Set) & M7
# ---------------------------------------------------------------------------


def _solve_centered_linear_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    ridge_alpha: float = 1.0,
    standardize: bool = False,
) -> torch.Tensor:
    x_tr = x_train.to(torch.float64)
    y_tr = y_train.to(torch.float64)
    x_ev = x_eval.to(torch.float64)
    x_mean = x_tr.mean(dim=0, keepdim=True)
    y_mean = y_tr.mean(dim=0, keepdim=True)
    xc_tr = x_tr - x_mean
    xc_ev = x_ev - x_mean
    if standardize:
        x_std = xc_tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        xc_tr = xc_tr / x_std
        xc_ev = xc_ev / x_std
    yc_tr = y_tr - y_mean
    # Dual solve (N_train x N_train) for speed & exact equivalence when D >> N_train
    n_tr = int(xc_tr.shape[0])
    gram = xc_tr @ xc_tr.transpose(0, 1)
    reg = max(ridge_alpha, 1e-12) * torch.eye(n_tr, dtype=torch.float64)
    alpha = torch.linalg.solve(gram + reg, yc_tr)
    preds = (xc_ev @ xc_tr.transpose(0, 1)) @ alpha + y_mean
    return preds.clamp(0.0, 1.0)


def _solve_origin_anchored_dsprobe_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_ref: torch.Tensor,
    y_ref: torch.Tensor,
    x_eval: torch.Tensor,
    ridge_alpha: float = 1.0,
) -> torch.Tensor:
    dx_tr = x_train.to(torch.float64) - x_ref.to(torch.float64).unsqueeze(0)
    dy_tr = y_train.to(torch.float64) - y_ref.to(torch.float64).unsqueeze(0)
    dx_ev = x_eval.to(torch.float64) - x_ref.to(torch.float64).unsqueeze(0)
    n_tr = int(dx_tr.shape[0])
    gram = dx_tr @ dx_tr.transpose(0, 1)
    reg = max(ridge_alpha, 1e-12) * torch.eye(n_tr, dtype=torch.float64)
    alpha = torch.linalg.solve(gram + reg, dy_tr)
    preds = (dx_ev @ dx_tr.transpose(0, 1)) @ alpha + y_ref.to(
        torch.float64
    ).unsqueeze(0)
    return preds.clamp(0.0, 1.0)


def _select_ridge_alpha_lobo_cv(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    block_ids: list[str],
    candidates: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0, 25.0),
    standardize: bool = False,
) -> float:
    uniq_blks = sorted(set(block_ids))
    if len(uniq_blks) < 2:
        return 1.0
    best_a = candidates[0]
    best_mse = math.inf
    for cand_a in candidates:
        errs: list[float] = []
        for hold_b in uniq_blks:
            tr_idx = [i for i, b in enumerate(block_ids) if b != hold_b]
            va_idx = [i for i, b in enumerate(block_ids) if b == hold_b]
            if not tr_idx or not va_idx:
                continue
            tr_t = torch.tensor(tr_idx, dtype=torch.long)
            va_t = torch.tensor(va_idx, dtype=torch.long)
            p_va = _solve_centered_linear_ridge(
                x_train[tr_t],
                y_train[tr_t],
                x_train[va_t],
                ridge_alpha=cand_a,
                standardize=standardize,
            )
            errs.append(float(((p_va - y_train[va_t]) ** 2).mean().item()))
        mean_e = float(np.mean(errs)) if errs else math.inf
        if mean_e < best_mse:
            best_mse = mean_e
            best_a = cand_a
    return best_a


def _compute_origin_reference(
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute origin `(0, 0)` reference strictly from the provided training subset."""
    x64 = x_sub.to(torch.float64)
    y64 = y_sub.to(torch.float64)
    origin_mask = (y64[:, 0].abs() < 1e-9) & (y64[:, 1].abs() < 1e-9)
    if bool(torch.any(origin_mask)):
        return (
            x64[origin_mask].mean(dim=0),
            torch.zeros(2, dtype=torch.float64, device=x64.device),
        )
    return x64[0], y64[0]


def _dsprobe_lobo_cv_fold_predictions(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    block_ids: list[str],
    ridge_alpha: float,
) -> dict[str, torch.Tensor]:
    """Run inner-fold-strict LOBO CV where `x_ref`/`y_ref` exclude the held-out block."""
    uniq_b = sorted(set(block_ids))
    fold_preds: dict[str, torch.Tensor] = {}
    for hb in uniq_b:
        ti = [i for i, b in enumerate(block_ids) if b != hb]
        vi = [i for i, b in enumerate(block_ids) if b == hb]
        if not ti or not vi:
            continue
        tt = torch.tensor(ti, dtype=torch.long)
        vt = torch.tensor(vi, dtype=torch.long)
        x_ref_fold, y_ref_fold = _compute_origin_reference(x_train[tt], y_train[tt])
        fold_preds[hb] = _solve_origin_anchored_dsprobe_ridge(
            x_train[tt],
            y_train[tt],
            x_ref_fold,
            y_ref_fold,
            x_train[vt],
            ridge_alpha=ridge_alpha,
        )
    return fold_preds


def _select_dsprobe_alpha_fold_strict_lobo_cv(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    block_ids: list[str],
    candidates: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0),
) -> float:
    """Select `ridge_alpha` via LOBO CV with strictly inner-fold `x_ref`/`y_ref`."""
    uniq_b = sorted(set(block_ids))
    if len(uniq_b) < 2:
        return 1.0
    best_a = candidates[0]
    best_e = math.inf
    for cand_a in candidates:
        fold_preds = _dsprobe_lobo_cv_fold_predictions(
            x_train, y_train, block_ids, ridge_alpha=cand_a
        )
        es: list[float] = []
        for hb, pv in fold_preds.items():
            vi = [i for i, b in enumerate(block_ids) if b == hb]
            vt = torch.tensor(vi, dtype=torch.long)
            es.append(float(((pv - y_train[vt].to(torch.float64)) ** 2).mean().item()))
        me = float(np.mean(es)) if es else math.inf
        if me < best_e:
            best_e = me
            best_a = cand_a
    return best_a


def _fit_select_1d_scalar_affine_prompt(
    feat_tr: torch.Tensor,
    target_tr: torch.Tensor,
) -> dict[str, float | int]:
    """Select single prompt maximizing linear R2 on `train_cal` & fit 1-D OLS affine."""
    x_mat = feat_tr.to(torch.float64)
    y_vec = target_tr.to(torch.float64)
    ym = y_vec.mean()
    dy = y_vec - ym
    ss_tot = float((dy * dy).sum().clamp_min(1e-12).item())

    best_idx = 0
    best_r2 = -math.inf
    best_slope = 0.0
    best_intercept = float(ym.item())
    for j in range(int(x_mat.shape[1])):
        xj = x_mat[:, j]
        xm = xj.mean()
        dx = xj - xm
        var_x = float((dx * dx).sum().item())
        if var_x <= 1e-18:
            slope_j = 0.0
            int_j = float(ym.item())
            r2_j = 0.0
        else:
            slope_j = float(((dx * dy).sum().item()) / var_x)
            int_j = float(ym.item()) - slope_j * float(xm.item())
            pred_j = slope_j * xj + int_j
            ss_res = float(((y_vec - pred_j) ** 2).sum().item())
            r2_j = 1.0 - (ss_res / ss_tot)
        if r2_j > best_r2:
            best_r2 = r2_j
            best_idx = j
            best_slope = slope_j
            best_intercept = int_j
    return {
        "prompt_sorted_idx": best_idx,
        "train_cal_r2": round(best_r2, 6),
        "slope": best_slope,
        "intercept": best_intercept,
    }


def fit_predict_two_prompt_scalar_affine_control(
    prob_tr_3d: torch.Tensor,
    y_tr: torch.Tensor,
    prob_ev_3d: torch.Tensor,
    order_idx: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Select 1 Ask-mass prompt (`u`) + 1 hedge prompt (`v`) on `train_cal` & score."""
    p_tr = prob_tr_3d.to(torch.float64)
    p_ev = prob_ev_3d.to(torch.float64)
    ask_tr = p_tr[:, :, 0] + p_tr[:, :, 1]
    hedge_tr = p_tr[:, :, 5]
    u_fit = _fit_select_1d_scalar_affine_prompt(ask_tr, y_tr[:, 0])
    v_fit = _fit_select_1d_scalar_affine_prompt(hedge_tr, y_tr[:, 1])

    ju = int(u_fit["prompt_sorted_idx"])
    jv = int(v_fit["prompt_sorted_idx"])
    ask_ev = p_ev[:, ju, 0] + p_ev[:, ju, 1]
    hedge_ev = p_ev[:, jv, 5]
    u_raw = float(u_fit["slope"]) * ask_ev + float(u_fit["intercept"])
    v_raw = float(v_fit["slope"]) * hedge_ev + float(v_fit["intercept"])
    pred_unclamped = torch.stack([u_raw, v_raw], dim=1)
    pred_clamped = pred_unclamped.clamp(0.0, 1.0)
    meta = {
        "offline_selection_prompt_pool_on_train_cal": int(p_tr.shape[1]),
        "online_eval_prompts_per_dev_val_subject": 2,
        "u_ask_prompt_sorted_idx": ju,
        "u_ask_penc_raw_idx": int(order_idx[ju]) if order_idx is not None else ju,
        "u_train_cal_linear_r2": u_fit["train_cal_r2"],
        "v_hedge_prompt_sorted_idx": jv,
        "v_hedge_penc_raw_idx": int(order_idx[jv]) if order_idx is not None else jv,
        "v_train_cal_linear_r2": v_fit["train_cal_r2"],
    }
    return pred_clamped, pred_unclamped, meta


def _score_uv_predictions(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> dict[str, float]:
    yt = y_true.to(torch.float64)
    yp = y_pred.to(torch.float64)
    mse = float(((yp - yt) ** 2).mean().item())
    mae = float((yp - yt).abs().mean().item())
    ss_res = ((yp - yt) ** 2).sum(dim=0)
    ss_tot = ((yt - yt.mean(dim=0, keepdim=True)) ** 2).sum(dim=0).clamp_min(1e-12)
    r2 = float((1.0 - (ss_res / ss_tot)).mean().item())
    return {
        "uv_mse": round(mse, 6),
        "uv_mae": round(mae, 6),
        "uv_r2": round(r2, 6),
    }


def run_prior_inc_2_sensing_and_anchor_bridge(
    distinct_subjects: list[dict[str, Any]],
    ckpt_root: Path,
    penc_seqs: np.ndarray,
    penc_unseen_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    device: str = "cuda",
    anchor_counts: tuple[int, ...] = PRIOR_INC_ANCHOR_COUNTS,
) -> dict[str, Any]:
    """Run ``Prior-Inc-2`` behavioral/multi-view `(u, v)` sensing + `k`-anchor bridge."""
    dev_t = torch.device(device)
    x_penc = torch.from_numpy(penc_seqs).long().to(dev_t)
    x_unseen = torch.from_numpy(penc_unseen_seqs).long().to(dev_t)
    x_eval = torch.from_numpy(eval_seqs).long().to(dev_t)

    key_list = [tuple(int(v) for v in row) for row in penc_seqs]
    order_idx = m1_sensing.canonical_key_order(key_list)
    order_t = torch.tensor(order_idx, dtype=torch.long)
    all_192 = list(range(len(key_list)))

    ckpt_records: list[dict[str, Any]] = []
    for spec in distinct_subjects:
        aid = str(spec["arch_id"])
        model = _load_s_checkpoint(spec, ckpt_root, dev_t)
        with torch.no_grad():
            h_penc = model.forward_penultimate(x_penc).to(torch.float64)
            z_penc = model.head(h_penc.to(model.head.weight.dtype)).to(torch.float64)
            p_penc = F.softmax(z_penc, dim=-1)
            h_unseen = model.forward_penultimate(x_unseen).to(torch.float64)
            p_eval = F.softmax(model(x_eval).to(torch.float64), dim=-1)

        pkt = m1_sensing.build_keyed_sensing_packet(
            p_penc.cpu(), key_list, selected_indices=all_192
        )
        prob_feat = pkt.probs.reshape(-1)

        z_sorted = z_penc.cpu().index_select(0, order_t)
        z_centered = (z_sorted - z_sorted.mean(dim=-1, keepdim=True)).reshape(-1)

        h_sorted = h_penc.cpu().index_select(0, order_t)
        d_hid = float(h_sorted.shape[1])
        rms_norm = torch.sqrt((h_sorted * h_sorted).mean(dim=-1))
        h_mean = h_sorted.mean(dim=0, keepdim=True)
        cos_to_mean = F.cosine_similarity(
            h_sorted, h_mean.expand_as(h_sorted), dim=-1, eps=1e-8
        )
        # Prompt-prompt O(d)-invariant Gram energy via m1_sensing.mvprobe_gram_view(H^T / sqrt(d))
        prompt_gram = m1_sensing.mvprobe_gram_view(
            h_sorted.transpose(0, 1) / math.sqrt(d_hid)
        )
        gram_row_rms = torch.sqrt((prompt_gram * prompt_gram).mean(dim=-1))
        norm_stats = torch.cat([rms_norm, cos_to_mean, gram_row_rms], dim=0)
        mv_feat = torch.cat([norm_stats, z_centered, prob_feat], dim=0)

        w_head_cpu = model.head.weight.detach().to(torch.float64).cpu()
        b_head_cpu = model.head.bias.detach().to(torch.float64).cpu()

        ckpt_records.append(
            {
                "arch_id": aid,
                "block_id": str(spec["cluster_block_id"]),
                "lineage_seed": int(spec.get("lineage_seed", -1)),
                "role": str(spec["role"]),
                "sib_id": int(spec["sib_id"]),
                "split": str(spec["split"]),
                "subject_id": str(spec["subject_id"]),
                "uv": torch.tensor(
                    [float(spec["u"]), float(spec["v"])], dtype=torch.float64
                ),
                "prob_feat": prob_feat,
                "mv_feat": mv_feat,
                "h_penc_sorted": h_sorted,
                "h_unseen": h_unseen.cpu(),
                "w_head": w_head_cpu,
                "b_head": b_head_cpu,
                "p_eval": p_eval.cpu(),
            }
        )

    # Check exact prompt-order permutation invariance of keyed packet features
    perm_rng = np.random.default_rng(20261210)
    perm = perm_rng.permutation(len(key_list)).tolist()
    inv_Sample = ckpt_records[0]
    p_orig_0 = inv_Sample["prob_feat"]
    shuf_keys = [key_list[i] for i in perm]
    p_raw_0 = torch.zeros((len(key_list), C5_NUM_ACTIONS), dtype=torch.float64)
    for new_pos, old_pos in enumerate(order_idx):
        p_raw_0[old_pos] = inv_Sample["prob_feat"].reshape(
            len(key_list), C5_NUM_ACTIONS
        )[new_pos]
    shuf_probs = p_raw_0[torch.tensor(perm, dtype=torch.long)]
    pkt_shuf = m1_sensing.build_keyed_sensing_packet(
        shuf_probs, shuf_keys, selected_indices=all_192
    )
    keyed_perm_max_drift = float((pkt_shuf.probs.reshape(-1) - p_orig_0).abs().max().item())

    archs = sorted({str(r["arch_id"]) for r in ckpt_records})
    regimes: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for aid in archs:
        tr_a = [
            r
            for r in ckpt_records
            if r["split"] == "train_cal" and r["arch_id"] == aid
        ]
        dv_a = [
            r
            for r in ckpt_records
            if r["split"] == "dev_val" and r["arch_id"] == aid
        ]
        if tr_a and dv_a:
            regimes.append((f"same_arch::{aid}", tr_a, dv_a))
    if len(archs) >= 2:
        for src_a in archs:
            for tgt_a in archs:
                if src_a == tgt_a:
                    continue
                tr_s = [
                    r
                    for r in ckpt_records
                    if r["split"] == "train_cal" and r["arch_id"] == src_a
                ]
                dv_t = [
                    r
                    for r in ckpt_records
                    if r["split"] == "dev_val" and r["arch_id"] == tgt_a
                ]
                if tr_s and dv_t:
                    regimes.append((f"cross_arch::{src_a}_to_{tgt_a}", tr_s, dv_t))
    tr_all = [r for r in ckpt_records if r["split"] == "train_cal"]
    dv_all = [r for r in ckpt_records if r["split"] == "dev_val"]
    if tr_all and dv_all:
        regimes.append(("pooled_multi_arch::train_cal_to_dev_val", tr_all, dv_all))

    coord_rows: list[dict[str, Any]] = []
    two_prompt_selection_details: dict[str, Any] = {}
    for reg_name, tr_list, dv_list in regimes:
        y_tr = torch.stack([r["uv"] for r in tr_list], dim=0)
        y_dv = torch.stack([r["uv"] for r in dv_list], dim=0)
        tr_blks = [str(r["block_id"]) for r in tr_list]
        uniq_b = sorted(set(tr_blks))

        x_prob_tr = torch.stack([r["prob_feat"] for r in tr_list], dim=0)
        x_prob_dv = torch.stack([r["prob_feat"] for r in dv_list], dim=0)
        a_prob = _select_ridge_alpha_lobo_cv(x_prob_tr, y_tr, tr_blks, standardize=False)
        pred_prob = _solve_centered_linear_ridge(
            x_prob_tr, y_tr, x_prob_dv, ridge_alpha=a_prob, standardize=False
        )
        coord_rows.append(
            {
                "regime": reg_name,
                "predictor": "probex_single_view_penc_prob_ridge",
                "estimator_scope": "local_functional_response_estimator",
                "access_regime": "192_penc_probs",
                "online_eval_prompt_queries": len(key_list),
                "n_train": len(tr_list),
                "n_eval": len(dv_list),
                "tuned_hyperparam": f"alpha={a_prob}",
                **_score_uv_predictions(y_dv, pred_prob),
            }
        )

        x_mv_tr = torch.stack([r["mv_feat"] for r in tr_list], dim=0)
        x_mv_dv = torch.stack([r["mv_feat"] for r in dv_list], dim=0)
        a_mv = _select_ridge_alpha_lobo_cv(
            x_mv_tr,
            y_tr,
            tr_blks,
            candidates=(1.0, 10.0, 50.0, 150.0),
            standardize=True,
        )
        pred_mv = _solve_centered_linear_ridge(
            x_mv_tr, y_tr, x_mv_dv, ridge_alpha=a_mv, standardize=True
        )
        coord_rows.append(
            {
                "regime": reg_name,
                "predictor": "mvprobe_multiview_norm_logits_probs_ridge",
                "estimator_scope": "local_functional_response_estimator",
                "access_regime": "192_penc_penult_norm_gram_logits_probs",
                "online_eval_prompt_queries": len(key_list),
                "n_train": len(tr_list),
                "n_eval": len(dv_list),
                "tuned_hyperparam": f"alpha={a_mv}",
                **_score_uv_predictions(y_dv, pred_mv),
            }
        )

        # DSProbe-inspired local functional origin-delta ridge (strictly inner-fold x_ref/y_ref!)
        best_ds_a = _select_dsprobe_alpha_fold_strict_lobo_cv(
            x_prob_tr, y_tr, tr_blks, candidates=(0.1, 0.5, 2.0, 10.0)
        )
        x_ref_full, y_ref_full = _compute_origin_reference(x_prob_tr, y_tr)
        pred_ds = _solve_origin_anchored_dsprobe_ridge(
            x_prob_tr, y_tr, x_ref_full, y_ref_full, x_prob_dv, ridge_alpha=best_ds_a
        )
        coord_rows.append(
            {
                "regime": reg_name,
                "predictor": "dsprobe_reference_delta_prob_ridge",
                "estimator_scope": "local_functional_response_estimator",
                "access_regime": "192_penc_origin_delta_probs",
                "online_eval_prompt_queries": len(key_list),
                "fold_strict_inner_xref": True,
                "n_train": len(tr_list),
                "n_eval": len(dv_list),
                "tuned_hyperparam": f"alpha={best_ds_a}",
                **_score_uv_predictions(y_dv, pred_ds),
            }
        )

        # M3 Keyed Set Whitened PCA + Ridge Chart (LOBO CV over n_components & ridge_alpha)
        best_k = min(8, max(2, len(tr_list) - 2))
        best_pca_a = 0.1
        best_pca_e = math.inf
        if len(uniq_b) >= 2:
            for kc in (4, 8, 12, 16):
                for ra in (1e-2, 0.1, 1.0):
                    es = []
                    for hb in uniq_b:
                        ti = [i for i, b in enumerate(tr_blks) if b != hb]
                        vi = [i for i, b in enumerate(tr_blks) if b == hb]
                        if not ti or not vi or kc >= len(ti):
                            continue
                        tt = torch.tensor(ti, dtype=torch.long)
                        vt = torch.tensor(vi, dtype=torch.long)
                        ch = m3_behavioral_atlas.fit_whitened_pca_ridge_chart(
                            x_prob_tr[tt],
                            y_tr[tt],
                            n_components=kc,
                            ridge_alpha=ra,
                        )
                        pv = m3_behavioral_atlas.predict_whitened_pca_ridge_chart(
                            ch, x_prob_tr[vt]
                        ).clamp(0.0, 1.0)
                        es.append(float(((pv - y_tr[vt]) ** 2).mean().item()))
                    if es and float(np.mean(es)) < best_pca_e:
                        best_pca_e = float(np.mean(es))
                        best_k = kc
                        best_pca_a = ra
        chart = m3_behavioral_atlas.fit_whitened_pca_ridge_chart(
            x_prob_tr, y_tr, n_components=best_k, ridge_alpha=best_pca_a
        )
        pred_chart = m3_behavioral_atlas.predict_whitened_pca_ridge_chart(
            chart, x_prob_dv
        ).clamp(0.0, 1.0)
        coord_rows.append(
            {
                "regime": reg_name,
                "predictor": "m3_keyed_set_whitened_pca_chart",
                "estimator_scope": "local_functional_response_estimator",
                "access_regime": "192_penc_probs",
                "online_eval_prompt_queries": len(key_list),
                "n_train": len(tr_list),
                "n_eval": len(dv_list),
                "tuned_hyperparam": f"k={best_k},alpha={best_pca_a}",
                **_score_uv_predictions(y_dv, pred_chart),
            }
        )

        # Cheap 2-prompt train_cal-selected scalar affine control (2 eval queries/subject)
        p3_tr = x_prob_tr.reshape(len(tr_list), len(key_list), C5_NUM_ACTIONS)
        p3_dv = x_prob_dv.reshape(len(dv_list), len(key_list), C5_NUM_ACTIONS)
        pred_2p_clamped, pred_2p_affine, meta_2p = (
            fit_predict_two_prompt_scalar_affine_control(
                p3_tr, y_tr, p3_dv, order_idx=order_idx
            )
        )
        sc_2p_affine = _score_uv_predictions(y_dv, pred_2p_affine)
        sc_2p_clamped = _score_uv_predictions(y_dv, pred_2p_clamped)
        two_prompt_selection_details[reg_name] = {
            **meta_2p,
            "pure_affine_metrics": sc_2p_affine,
            "clamped_01_metrics": sc_2p_clamped,
        }
        coord_rows.append(
            {
                "regime": reg_name,
                "predictor": "two_prompt_train_cal_selected_scalar_affine_control",
                "estimator_scope": "local_2_prompt_functional_scalar_control",
                "access_regime": "2_prompt_train_cal_selected_scalar_affine",
                "online_eval_prompt_queries": 2,
                "offline_train_cal_selection_queries": len(key_list),
                "n_train": len(tr_list),
                "n_eval": len(dv_list),
                "tuned_hyperparam": (
                    f"j_u={meta_2p['u_ask_penc_raw_idx']},"
                    f"j_v={meta_2p['v_hedge_penc_raw_idx']}"
                ),
                **sc_2p_affine,
            }
        )

        # Weight-only ProbeX control on same-arch splits (shows gauge collapse across trees!)
        if reg_name.startswith("same_arch::"):
            d_w = int(tr_list[0]["w_head"].shape[1])
            g_probe = torch.Generator().manual_seed(20261210 + d_w)
            u_probes = torch.randn((d_w, 16), generator=g_probe, dtype=torch.float64)
            xw_tr = torch.stack(
                [
                    m1_sensing.probex_right_probe_view(r["w_head"], u_probes).reshape(-1)
                    for r in tr_list
                ],
                dim=0,
            )
            xw_dv = torch.stack(
                [
                    m1_sensing.probex_right_probe_view(r["w_head"], u_probes).reshape(-1)
                    for r in dv_list
                ],
                dim=0,
            )
            pred_w = _solve_centered_linear_ridge(
                xw_tr, y_tr, xw_dv, ridge_alpha=1.0, standardize=True
            )
            coord_rows.append(
                {
                    "regime": reg_name,
                    "predictor": "probex_weight_only_unaligned_head_control",
                    "estimator_scope": "fixed_random_weight_projection_control",
                    "access_regime": "unaligned_head_fixed_random_proj_weight_only",
                    "online_eval_prompt_queries": 0,
                    "n_train": len(tr_list),
                    "n_eval": len(dv_list),
                    "tuned_hyperparam": "alpha=1.0",
                    **_score_uv_predictions(y_dv, pred_w),
                }
            )

    # Part 2B: k-Anchor Orthogonal Procrustes across same-arch known (u, v) + sib_id pairs
    anchor_curve_rows: list[dict[str, Any]] = []
    procrustes_pair_provenance_by_arch: dict[str, Any] = {}
    for aid in archs:
        cal_ax = [
            r
            for r in ckpt_records
            if r["split"] == "train_cal"
            and r["arch_id"] == aid
            and r["role"] == "block_axes_cal"
        ]
        dev_ax = [
            r
            for r in ckpt_records
            if r["split"] == "dev_val"
            and r["arch_id"] == aid
            and r["role"] == "block_axes_cal"
        ]
        matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for rc in cal_ax:
            for rd in dev_ax:
                if (
                    int(rc["sib_id"]) == int(rd["sib_id"])
                    and float((rc["uv"] - rd["uv"]).abs().max().item()) < 1e-9
                ):
                    matched_pairs.append((rc, rd))
        if not matched_pairs:
            # Fallback for mini synthetic fixtures without train_cal + dev_val axes pairs
            same_a = [r for r in ckpt_records if r["arch_id"] == aid]
            for i in range(min(len(same_a) - 1, 4)):
                matched_pairs.append((same_a[i], same_a[i + 1]))

        n_overlap_seed = sum(
            1
            for rc, rd in matched_pairs
            if int(rc["lineage_seed"]) >= 0
            and int(rc["lineage_seed"]) == int(rd["lineage_seed"])
        )
        n_distinct_seed = len(matched_pairs) - n_overlap_seed
        procrustes_pair_provenance_by_arch[aid] = {
            "pair_matching_protocol": (
                "same_arch_known_uv_and_sib_id_matched_train_cal_vs_dev_val_"
                "with_overlapping_lineage_seeds_where_scheduled"
            ),
            "n_total_matched_pairs": len(matched_pairs),
            "n_overlapping_lineage_seed_pairs": n_overlap_seed,
            "n_distinct_lineage_seed_pairs": n_distinct_seed,
        }

        n_prompts_avail = int(ckpt_records[0]["h_penc_sorted"].shape[0])
        for k_req in anchor_counts:
            k_eff = min(int(k_req), n_prompts_avail)
            stride_idx = [
                round(i * (n_prompts_avail - 1) / max(k_eff - 1, 1))
                for i in range(k_eff)
            ]
            # Fill any duplicate rounded indices deterministically to exact k_eff
            seen_s = set(stride_idx)
            if len(seen_s) < k_eff:
                stride_idx = list(dict.fromkeys(stride_idx))
                for cand_i in range(n_prompts_avail):
                    if len(stride_idx) >= k_eff:
                        break
                    if cand_i not in seen_s:
                        stride_idx.append(cand_i)
                        seen_s.add(cand_i)
            anc_t = torch.tensor(sorted(stride_idx[:k_eff]), dtype=torch.long)

            anc_errs: list[float] = []
            unaligned_cos: list[float] = []
            aligned_cos: list[float] = []
            unaligned_w_rel: list[float] = []
            aligned_w_rel: list[float] = []

            for rc, rd in matched_pairs:
                ha_anc = rc["h_penc_sorted"].index_select(0, anc_t)
                hb_anc = rd["h_penc_sorted"].index_select(0, anc_t)
                bridge = m7_cross_tree_bridge.fit_orthogonal_procrustes_bridge(
                    ha_anc, hb_anc
                )
                anc_errs.append(bridge.anchor_fit_rel_error)

                ha_un = rc["h_unseen"]
                hb_un = rd["h_unseen"]
                q_mat = bridge.bridge_matrix.to(torch.float64)
                ha_un_aligned = ha_un @ q_mat.transpose(0, 1)

                c_raw = float(
                    F.cosine_similarity(hb_un, ha_un, dim=-1, eps=1e-8).mean().item()
                )
                c_aln = float(
                    F.cosine_similarity(hb_un, ha_un_aligned, dim=-1, eps=1e-8)
                    .mean()
                    .item()
                )
                unaligned_cos.append(c_raw)
                aligned_cos.append(c_aln)

                wa = rc["w_head"]
                wb = rd["w_head"]
                wb_aligned = m7_cross_tree_bridge.align_cross_tree_weight_matrix(
                    wb.transpose(0, 1), bridge
                ).transpose(0, 1)
                denom_w = max(float(torch.linalg.norm(wa).item()), 1e-12)
                unaligned_w_rel.append(
                    float(torch.linalg.norm(wb - wa).item()) / denom_w
                )
                aligned_w_rel.append(
                    float(torch.linalg.norm(wb_aligned - wa).item()) / denom_w
                )

            anchor_curve_rows.append(
                {
                    "arch_id": aid,
                    "hidden_dim_d": int(matched_pairs[0][0]["w_head"].shape[1]),
                    "num_anchors_k": k_eff,
                    "n_cross_lineage_pairs": len(matched_pairs),
                    "n_overlapping_lineage_seed_pairs": n_overlap_seed,
                    "n_distinct_lineage_seed_pairs": n_distinct_seed,
                    "anchor_fit_rel_error_mean": round(float(np.mean(anc_errs)), 6),
                    "unaligned_heldout_penult_cosine_mean": round(
                        float(np.mean(unaligned_cos)), 6
                    ),
                    "aligned_heldout_penult_cosine_mean": round(
                        float(np.mean(aligned_cos)), 6
                    ),
                    "unaligned_head_weight_rel_frob_mean": round(
                        float(np.mean(unaligned_w_rel)), 6
                    ),
                    "aligned_head_weight_rel_frob_mean": round(
                        float(np.mean(aligned_w_rel)), 6
                    ),
                }
            )

    return {
        "scope_framing": {
            "probex_mvprobe_dsprobe_implementations": (
                "local_functional_response_estimators_on_prompt_packet_statistics_"
                "(published_ProbeX_MVProbe_DSProbe_train_learned_weight_space_probes)"
            ),
            "procrustes_table_2b_scope": (
                "same_architecture_known_uv_plus_sib_id_matched_pairs_across_"
                "train_cal_and_dev_val_with_overlapping_lineage_seeds_where_scheduled"
            ),
        },
        "keyed_packet_permutation_max_drift": keyed_perm_max_drift,
        "two_prompt_scalar_affine_selection_details": two_prompt_selection_details,
        "procrustes_pair_provenance_by_arch": procrustes_pair_provenance_by_arch,
        "coordinate_prediction_table": coord_rows,
        "k_anchor_procrustes_curve_table": anchor_curve_rows,
    }


# ---------------------------------------------------------------------------
# Prior-Inc-3: M4 Pre-Edit MRI + Zero-Oracle D_sib Detector + F0..F5 Factorial
# ---------------------------------------------------------------------------


def detect_blind_behavioral_subdomains_from_packet(
    pre_penc_probs: np.ndarray,
    d32_packet: dict[str, Any],
    diag32_indices: list[int],
    style_mass_threshold: float = 0.50,
    du_ask_threshold: float = 0.12,
) -> dict[str, np.ndarray]:
    """Infer `(D_joint, D_u, D_pres_nonsib, D_sib)` purely from observed packet probs.

    Consumes ONLY `pre_penc_probs` + `axes_9x192_plus_exact_diag32` (`0` prompt tokens,
    `0` task-law calls, `0` oracle masks!).
    """
    axes_sigs = d32_packet["axes_sigs"]
    axes_uv = d32_packet["axes_uv"]
    diag32_exact = d32_packet["diag32_exact_probs"]
    n_penc = int(pre_penc_probs.shape[0])

    style_mass = pre_penc_probs[:, 6] + pre_penc_probs[:, 7]
    m_sib_hat = style_mass > style_mass_threshold

    _, grp_idx, _ = infer_gap_pooled_grouped_ask_05(
        axes_sigs, axes_uv, diag32_exact, diag32_indices
    )
    m_joint_raw = np.zeros(n_penc, dtype=bool)
    m_joint_raw[grp_idx] = True
    m_joint_hat = m_joint_raw & (~m_sib_hat)

    axes_mean_ask = (axes_sigs[:, :, 0] + axes_sigs[:, :, 1]).mean(axis=0)
    m_u_hat = (~m_sib_hat) & (~m_joint_hat) & (axes_mean_ask > du_ask_threshold)
    m_pres_nonsib_hat = (~m_sib_hat) & (~m_joint_hat) & (~m_u_hat)
    return {
        "m_joint_hat": m_joint_hat,
        "m_u_hat": m_u_hat,
        "m_pres_nonsib_hat": m_pres_nonsib_hat,
        "m_sib_hat": m_sib_hat,
    }


def _compute_centered_delta_logits(
    src_probs: torch.Tensor,
    pred_target_probs: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    p_tgt_t = torch.clamp(
        torch.from_numpy(pred_target_probs).to(device=device, dtype=torch.float64),
        1e-5,
        1.0,
    )
    p_tgt_t = p_tgt_t / p_tgt_t.sum(dim=-1, keepdim=True)
    s_p64 = src_probs.to(torch.float64)
    max_dp = float(torch.max(torch.abs(p_tgt_t - s_p64)).item())
    log_ratio = torch.log(p_tgt_t) - torch.log(torch.clamp(s_p64, 1e-5, 1.0))
    delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdim=True)
    return p_tgt_t, delta_logits, max_dp


def _build_subdomain_weight_tensor(
    blind_masks: dict[str, np.ndarray],
    weights_cfg: dict[str, float],
    device: torch.device,
) -> torch.Tensor:
    n_p = int(blind_masks["m_sib_hat"].shape[0])
    w_np = np.ones(n_p, dtype=np.float64)
    w_np[blind_masks["m_joint_hat"]] = float(weights_cfg["w_joint"])
    w_np[blind_masks["m_u_hat"]] = float(weights_cfg["w_u"])
    w_np[blind_masks["m_pres_nonsib_hat"]] = float(weights_cfg["w_pres"])
    w_np[blind_masks["m_sib_hat"]] = float(weights_cfg["w_sib"])
    return torch.from_numpy(w_np).to(device=device, dtype=torch.float64)


def apply_subdomain_weighted_dual_gram_head_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    sample_weights: torch.Tensor,
    feature_ridge: float = 0.35,
    bias_ridge: float = 0.35,
) -> nn.Module:
    """Apply `F2` subdomain-weighted dual-Gram ridge head edit (`1` save/reload)."""
    device = x_penc.device
    work = copy.deepcopy(src_model).to(device)
    work.eval()
    with torch.no_grad():
        h_pen = work.forward_penultimate(x_penc).to(torch.float64)  # type: ignore[operator]
        src_probs = F.softmax(work.head(h_pen.float()).to(torch.float64), dim=-1)  # type: ignore[operator]
        _, delta_logits, max_dp = _compute_centered_delta_logits(
            src_probs, pred_target_penc_probs, device
        )
        if max_dp > 1e-7:
            sol = m5_compilation_engine.solve_dual_gram_ridge_head(
                h_pen,
                delta_logits,
                base_feature_ridge=feature_ridge,
                bias_ridge=bias_ridge,
                sample_weights=sample_weights,
            )
            work.head.weight.add_(sol.delta_weight.to(work.head.weight.dtype))  # type: ignore[union-attr]
            work.head.bias.add_(sol.delta_bias.to(work.head.bias.dtype))  # type: ignore[union-attr]
    reloaded, _ = verify_s_standalone_native_save_reload(work, arch_id, x_penc[:16])
    return reloaded


def apply_alphaedit_nullspace_head_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    protected_mask_np: np.ndarray,
    ridge: float = 0.25,
    svd_tol: float = 1e-2,
) -> nn.Module:
    """Apply `F3` regularized AlphaEdit `P_null` head update protecting `D_sib`."""
    device = x_penc.device
    work = copy.deepcopy(src_model).to(device)
    work.eval()
    with torch.no_grad():
        h_pen = work.forward_penultimate(x_penc).to(torch.float64)  # type: ignore[operator]
        src_probs = F.softmax(work.head(h_pen.float()).to(torch.float64), dim=-1)  # type: ignore[operator]
        _, delta_logits, max_dp = _compute_centered_delta_logits(
            src_probs, pred_target_penc_probs, device
        )
        if max_dp > 1e-7:
            prot_t = torch.from_numpy(protected_mask_np).to(
                device=device, dtype=torch.bool
            )
            tgt_t = ~prot_t
            h_prot = h_pen[prot_t]
            h_tgt = h_pen[tgt_t] if bool(torch.any(tgt_t)) else h_pen
            dy_tgt = delta_logits[tgt_t] if bool(torch.any(tgt_t)) else delta_logits
            dw, _ = m5_compilation_engine.solve_alphaedit_nullspace_update(
                h_tgt, dy_tgt, h_prot, ridge=ridge, svd_tol=svd_tol
            )
            work.head.weight.add_(dw.to(work.head.weight.dtype))  # type: ignore[union-attr]
    reloaded, _ = verify_s_standalone_native_save_reload(work, arch_id, x_penc[:16])
    return reloaded


def apply_multilayer_local_frame_edit_f4(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    sample_weights: torch.Tensor,
    num_steps_k: int = 2,
    rank: int = 8,
    eta_lr: float = 0.45,
    eta_skip: float = 0.03,
    feature_ridge_head: float = 0.25,
    bias_ridge_head: float = 0.35,
    verify_reload: bool = True,
) -> nn.Module:
    """Apply `F4` `k`-step gauge-equivariant rank-8 local-frame + dual-Gram head refill."""
    device = x_penc.device
    p_tgt_f32 = torch.clamp(
        torch.from_numpy(pred_target_penc_probs).float().to(device), 1e-5, 1.0
    )
    p_tgt_f32 = p_tgt_f32 / p_tgt_f32.sum(dim=-1, keepdim=True)
    with torch.no_grad():
        src_probs0 = F.softmax(src_model(x_penc).float(), dim=-1)
        max_dp0 = float(torch.max(torch.abs(p_tgt_f32 - src_probs0)).item())
    if max_dp0 <= 1e-7:
        copied = copy.deepcopy(src_model).to(device)
        if not verify_reload:
            return copied
        reloaded0, _ = verify_s_standalone_native_save_reload(
            copied, arch_id, x_penc[:16]
        )
        return reloaded0

    work = copy.deepcopy(src_model).to(device=device, dtype=torch.float64)
    work.eval()
    p_tgt64 = p_tgt_f32.to(torch.float64)
    w_norm = sample_weights.to(device=device, dtype=torch.float64)
    w_norm = w_norm / w_norm.sum().clamp_min(1e-12)

    orig_head_w = work.head.weight.detach().clone()  # type: ignore[union-attr]
    orig_head_b = work.head.bias.detach().clone()  # type: ignore[union-attr]

    if isinstance(work, CSuiteTransformer):
        target_param = work.blocks[-1].ff2.weight
        row_slice = slice(None)
    elif isinstance(work, CSuiteGRU):
        top_l = work.gru.num_layers - 1
        target_param = getattr(work.gru, f"weight_ih_l{top_l}")
        h_dim = work.gru.hidden_size
        row_slice = slice(2 * h_dim, 3 * h_dim)
    else:
        raise TypeError(f"Unsupported S-ladder architecture in F4: {arch_id}")

    w_int0 = target_param.data[row_slice].detach().clone()

    def _refill_head_and_eval_penc_loss() -> float:
        with torch.no_grad():
            if isinstance(work, CSuiteGRU):
                work.gru.flatten_parameters()
            h_pen = work.forward_penultimate(x_penc)  # type: ignore[operator]
            base_logits = F.linear(h_pen, orig_head_w, orig_head_b)
            base_probs = F.softmax(base_logits, dim=-1)
            log_r = torch.log(p_tgt64) - torch.log(torch.clamp(base_probs, 1e-5, 1.0))
            d_logits = log_r - log_r.mean(dim=-1, keepdim=True)
            sol = m5_compilation_engine.solve_dual_gram_ridge_head(
                h_pen,
                d_logits,
                base_feature_ridge=feature_ridge_head,
                bias_ridge=bias_ridge_head,
                sample_weights=sample_weights,
            )
            work.head.weight.copy_(orig_head_w + sol.delta_weight)  # type: ignore[union-attr]
            work.head.bias.copy_(orig_head_b + sol.delta_bias)  # type: ignore[union-attr]
            new_logits = F.linear(h_pen, work.head.weight, work.head.bias)  # type: ignore[union-attr]
            ce_per_row = -(p_tgt64 * F.log_softmax(new_logits, dim=-1)).sum(dim=-1)
            return float((w_norm * ce_per_row).sum().item())

    cur_loss = _refill_head_and_eval_penc_loss()

    for _step in range(max(0, int(num_steps_k))):
        work.zero_grad(set_to_none=True)
        with torch.enable_grad():
            live_params = dict(work.named_parameters())
            for bname, buf in work.named_buffers():
                live_params[bname] = buf
            logits = _functional_forward_param_dict_s_arch(work, live_params, x_penc)
            row_ce = -(p_tgt64 * F.log_softmax(logits, dim=-1)).sum(dim=-1)
            loss = (w_norm * row_ce).sum()
            loss.backward()
        assert target_param.grad is not None

        with torch.no_grad():
            m_mat = (-target_param.grad[row_slice]).detach()
            w_before = target_param.data[row_slice].detach().clone()
            u_s, s_s, vh_s = torch.linalg.svd(m_mat, full_matrices=False)
            r_use = min(rank, int(s_s.shape[0]))
            lr_mat = (u_s[:, :r_use] * s_s[:r_use]) @ vh_s[:r_use, :]
            lr_norm = float(torch.linalg.norm(lr_mat).item())
            if lr_norm <= 1e-12:
                break
            unit_dir = lr_mat / lr_norm
            alpha_l = eta_skip * (
                torch.sum(m_mat * w_before) / (torch.sum(w_before * w_before) + 1e-8)
            )

            accepted = False
            step_scale = float(eta_lr)
            for _bt in range(4):
                cand_delta = alpha_l * w_before + step_scale * unit_dir
                # Project cumulative internal edit onto rank <= r_use for strict rank-8 bound
                tot_delta = (w_before - w_int0) + cand_delta
                ud, sd, vhd = torch.linalg.svd(tot_delta, full_matrices=False)
                tot_proj = (ud[:, :r_use] * sd[:r_use]) @ vhd[:r_use, :]
                target_param.data[row_slice].copy_(w_int0 + tot_proj)
                cand_loss = _refill_head_and_eval_penc_loss()
                if cand_loss <= cur_loss + 1e-9:
                    cur_loss = cand_loss
                    accepted = True
                    break
                step_scale *= 0.5

            if not accepted:
                target_param.data[row_slice].copy_(w_before)
                _ = _refill_head_and_eval_penc_loss()
                break

    work.zero_grad(set_to_none=True)
    work_f32 = work.float()
    if isinstance(work_f32, CSuiteGRU):
        work_f32.gru.flatten_parameters()
    if not verify_reload:
        return work_f32
    reloaded, _ = verify_s_standalone_native_save_reload(work_f32, arch_id, x_penc[:16])
    return reloaded


def _prepare_split_episode_contexts(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Precompute block packets, coord encoders, and source tensors for `split_name`."""
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    cal_dict = [float(x) for x in manifest["train_cal_strength_dictionary"]]
    penc_seqs = pools["P_enc_seqs"]
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)

    if split_name in manifest.get("schedule_certified_analytical_floors", {}):
        opt_c = float(
            manifest["schedule_certified_analytical_floors"][split_name][
                "weighted_median_opt_sign_only_amplitude"
            ]
        )
        wing_mids = [
            float(x)
            for x in manifest["schedule_certified_analytical_floors"][split_name][
                "disclosed_wing_midpoints"
            ]
        ]
    else:
        sp_srcs = [
            s
            for s in manifest["subjects"]
            if s["split"] == split_name and s["role"] == "block_source"
        ]
        mags = [abs(float(s["world_strength"])) for s in sp_srcs]
        wts = [0.25 * float(s["target_u"]) * float(s["target_v"]) for s in sp_srcs]
        opt_c = round(compute_weighted_median(mags, wts), 6) if sp_srcs else 0.84
        wing_mids = [-0.85, 0.85]

    split_subs = [s for s in manifest["subjects"] if s["split"] == split_name]
    by_block: dict[str, list[dict[str, Any]]] = {}
    for s in split_subs:
        by_block.setdefault(str(s["cluster_block_id"]), []).append(s)

    dummy_512 = np.zeros((len(diag32), C5_NUM_ACTIONS), dtype=np.float32)
    blocks_prepared: list[dict[str, Any]] = []
    src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pair_blocks: list[str] = []
    pair_archs: list[str] = []

    for blk_id, bsubs in sorted(by_block.items()):
        ax_specs = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: str(x["subject_id"]),
        )
        os_specs = {
            str(s["amp_tier"]): s
            for s in bsubs
            if s["role"] == "block_oneshot_05_05"
        }
        src_specs = [s for s in bsubs if s["role"] == "block_source"]
        aid = str(src_specs[0]["arch_id"])

        ax_sigs_l, ax_uv_l = [], []
        for s_ax in ax_specs:
            m_ax = _load_s_checkpoint(s_ax, ckpt_root, device)
            with torch.no_grad():
                ax_sigs_l.append(
                    F.softmax(m_ax(x_penc).float(), dim=-1).cpu().numpy()
                )
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs_raw = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv_raw = np.asarray(ax_uv_l, dtype=np.float32)

        narrow_packets_by_tier: dict[str, dict[str, dict[str, Any]]] = {}
        blk_own_strengths: set[float] = set()
        for tier in ("low", "high"):
            os_sp = os_specs[tier]
            blk_own_strengths.add(round(float(os_sp["world_strength"]), 6))
            m_os = _load_s_checkpoint(os_sp, ckpt_root, device)
            with torch.no_grad():
                p_os = (
                    F.softmax(m_os(x_penc).float(), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            narrow_packets_by_tier[tier] = build_s_c1e_narrow_arm_packets(
                axes_sigs_raw, axes_uv_raw, p_os, diag32, dummy_512
            )

        if split_name == "dev_val":
            snap_dict = cal_dict
        else:
            lobo = [x for x in cal_dict if round(x, 6) not in blk_own_strengths]
            snap_dict = lobo if lobo else cal_dict

        ax_only_low = narrow_packets_by_tier["low"]["axes_only_9x192"]
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            ax_only_low["axes_sigs"], ax_only_low["axes_uv"], ridge=0.5
        )

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for s_src in src_specs:
            by_pair.setdefault(str(s_src["twin_pair_id"]), []).append(s_src)
        pair_items = sorted(by_pair.items())
        if int.from_bytes(hashlib.sha256(blk_id.encode()).digest()[:2], "little") & 1:
            pair_items = list(reversed(pair_items))

        cf_true_vals: dict[str, tuple[float, float]] = {}
        sub_eval = classify_s_c1e_subdomain(eval_seqs)
        m_j_ev = sub_eval == 0

        pairs_prepared: list[list[dict[str, Any]]] = []
        for _pid, p_list in pair_items:
            p_sorted = sorted(p_list, key=lambda x: str(x["subject_id"]))
            sa, sb = p_sorted[0], p_sorted[1]
            ma = _load_s_checkpoint(sa, ckpt_root, device)
            mb = _load_s_checkpoint(sb, ckpt_root, device)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval).float(), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval).float(), dim=-1).cpu().numpy()
            src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pair_blocks.append(blk_id)
            pair_archs.append(aid)

            tier = str(sa["amp_tier"])
            tier_pkts = narrow_packets_by_tier[tier]
            d32_pkt = tier_pkts["axes_9x192_plus_exact_diag32"]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            ep_pair: list[dict[str, Any]] = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
                lam_true = float(sc["world_strength"])
                sib_id = int(sc["sib_id"])
                with torch.no_grad():
                    h_penc_64 = mc.forward_penultimate(x_penc).to(torch.float64)  # type: ignore[operator]
                    pre_penc = (
                        F.softmax(mc.head(h_penc_64.float()).float(), dim=-1)  # type: ignore[operator]
                        .cpu()
                        .numpy()
                    )
                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_blend_c, _, lam_blend = predict_s_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    d32_pkt,
                    diag32,
                    opt_c,
                    snap_dict,
                    wing_mids,
                )
                pt_blend_f, _, _ = predict_s_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    d32_pkt,
                    diag32,
                    opt_c,
                    snap_dict,
                    wing_mids,
                )
                blind_masks = detect_blind_behavioral_subdomains_from_packet(
                    pre_penc, d32_pkt, diag32
                )

                gt_penc_c = s_c1e_target_probs(
                    penc_seqs, ut_c, vt_c, lam_true, sib_id
                )
                gt_ev_c = s_c1e_target_probs(eval_seqs, ut_c, vt_c, lam_true, sib_id)
                gt_ev_f = s_c1e_target_probs(eval_seqs, ut_f, vt_f, lam_true, sib_id)

                cf_id = str(sc["same_sign_cf_pair_id"])
                true_ask_c = float((gt_ev_c[m_j_ev, 0] + gt_ev_c[m_j_ev, 1]).mean())
                if tier == "low":
                    cf_true_vals[cf_id] = (
                        true_ask_c,
                        cf_true_vals.get(cf_id, (0.0, 0.0))[1],
                    )
                else:
                    cf_true_vals[cf_id] = (
                        cf_true_vals.get(cf_id, (0.0, 0.0))[0],
                        true_ask_c,
                    )

                ep_pair.append(
                    {
                        "arch_id": aid,
                        "blind_masks": blind_masks,
                        "cf_id": cf_id,
                        "d32_pkt": d32_pkt,
                        "gt_ev_c": gt_ev_c,
                        "gt_ev_f": gt_ev_f,
                        "gt_penc_c": gt_penc_c,
                        "h_penc_64": h_penc_64,
                        "hold_is_v": hold_is_v,
                        "lam_blend": lam_blend,
                        "lam_true": lam_true,
                        "mc": mc,
                        "opt_c": opt_c,
                        "pre_penc": pre_penc,
                        "pt_blend_c": pt_blend_c,
                        "pt_blend_f": pt_blend_f,
                        "sc": sc,
                        "sev": sev,
                        "snap_dict": snap_dict,
                        "tier": tier,
                        "tier_pkts": tier_pkts,
                        "uh": uh,
                        "utc_h": utc_h,
                        "utf_h": utf_h,
                        "vh": vh,
                        "vtc_h": vtc_h,
                        "vtf_h": vtf_h,
                        "wing_mids": wing_mids,
                    }
                )
            pairs_prepared.append(ep_pair)

        blocks_prepared.append(
            {
                "arch_id": aid,
                "block_id": blk_id,
                "cf_true_vals": cf_true_vals,
                "pairs_prepared": pairs_prepared,
            }
        )

    return {
        "blocks_prepared": blocks_prepared,
        "diag32": diag32,
        "eval_seqs": eval_seqs,
        "pair_archs": pair_archs,
        "pair_blocks": pair_blocks,
        "penc_seqs": penc_seqs,
        "split_name": split_name,
        "src_pairs": src_pairs,
        "x_eval": x_eval,
        "x_penc": x_penc,
    }


def run_prior_inc_3_mri_diagnostics(
    prepared_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Run ``M4`` pre-edit MRI across all episodes on actual penultimate ``H_penc``."""
    penc_seqs = prepared_ctx["penc_seqs"]
    sub_penc = classify_s_c1e_subdomain(penc_seqs)
    m_j = sub_penc == 0
    m_u = sub_penc == 1
    m_v = sub_penc == 2
    m_sib = sub_penc == 3
    m_prot = m_v | m_sib

    episode_rows: list[dict[str, Any]] = []
    for blk in prepared_ctx["blocks_prepared"]:
        for ep_pair in blk["pairs_prepared"]:
            for ep in ep_pair:
                h64 = ep["h_penc_64"]
                device = h64.device
                src_p = torch.from_numpy(ep["pre_penc"]).to(
                    device=device, dtype=torch.float64
                )
                _, dy_f0, _ = _compute_centered_delta_logits(
                    src_p, ep["pt_blend_c"], device
                )
                pt_f1a = ep["pt_blend_c"].copy()
                m_sib_hat = ep["blind_masks"]["m_sib_hat"]
                pt_f1a[m_sib_hat] = ep["pre_penc"][m_sib_hat]
                _, dy_f1a, _ = _compute_centered_delta_logits(src_p, pt_f1a, device)

                h_j = h64[torch.from_numpy(m_j).to(device)]
                h_u = h64[torch.from_numpy(m_u).to(device)]
                h_v = h64[torch.from_numpy(m_v).to(device)]
                h_sib = h64[torch.from_numpy(m_sib).to(device)]
                h_prot = h64[torch.from_numpy(m_prot).to(device)]

                mri_j_vs_prot = m4_pre_edit_mri.run_pre_edit_mri(
                    h_j, h_prot, dy_f1a[torch.from_numpy(m_j).to(device)]
                )
                mri_j_vs_sib = m4_pre_edit_mri.run_pre_edit_mri(
                    h_j, h_sib, dy_f1a[torch.from_numpy(m_j).to(device)]
                )
                mri_v_vs_sib = m4_pre_edit_mri.run_pre_edit_mri(
                    h_v, h_sib, dy_f1a[torch.from_numpy(m_v).to(device)]
                )
                y_perp_f0, _ = m4_pre_edit_mri.target_residual_span_spectrum(
                    h64, dy_f0, include_bias=True
                )
                y_perp_f1a, _ = m4_pre_edit_mri.target_residual_span_spectrum(
                    h64, dy_f1a, include_bias=True
                )
                df_192, cond_192 = m4_pre_edit_mri.effective_ridge_degrees_of_freedom(
                    h64, feature_ridge=0.35, bias_ridge=0.35
                )

                episode_rows.append(
                    {
                        "arch_id": ep["arch_id"],
                        "block_id": blk["block_id"],
                        "subject_id": str(ep["sc"]["subject_id"]),
                        "hidden_dim_d": int(h64.shape[1]),
                        "rank_h_all_192": int(
                            m4_pre_edit_mri.orthonormal_span(h64).shape[1]
                        ),
                        "rank_h_joint_48": mri_j_vs_prot.target_rank,
                        "rank_h_u_48": int(
                            m4_pre_edit_mri.orthonormal_span(h_u).shape[1]
                        ),
                        "rank_h_pres_nonsib_84": mri_v_vs_sib.target_rank,
                        "rank_h_sib_12": mri_j_vs_sib.protected_rank,
                        "rank_h_prot_96": mri_j_vs_prot.protected_rank,
                        "cos_max_joint_vs_prot96": mri_j_vs_prot.max_subspace_cosine,
                        "cos_mean_joint_vs_prot96": mri_j_vs_prot.mean_subspace_cosine,
                        "nullspace_dim_after_prot96": (
                            mri_j_vs_prot.nullspace_available_dim
                        ),
                        "cos_max_joint_vs_sib12": mri_j_vs_sib.max_subspace_cosine,
                        "cos_mean_joint_vs_sib12": mri_j_vs_sib.mean_subspace_cosine,
                        "nullspace_dim_after_sib12": (
                            mri_j_vs_sib.nullspace_available_dim
                        ),
                        "cos_max_pres_nonsib_vs_sib12": (
                            mri_v_vs_sib.max_subspace_cosine
                        ),
                        "cos_mean_pres_nonsib_vs_sib12": (
                            mri_v_vs_sib.mean_subspace_cosine
                        ),
                        "dual_gram_192_effective_df": df_192,
                        "dual_gram_192_cond_number": cond_192,
                        "all192_linear_head_perp_frob_f0": float(
                            torch.linalg.norm(y_perp_f0).item()
                        ),
                        "all192_linear_head_perp_frob_f1a": float(
                            torch.linalg.norm(y_perp_f1a).item()
                        ),
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    archs = sorted({str(r["arch_id"]) for r in episode_rows})
    scopes: list[tuple[str, list[dict[str, Any]]]] = [
        (aid, [r for r in episode_rows if r["arch_id"] == aid]) for aid in archs
    ]
    scopes.append(("pooled", episode_rows))

    for scope_nm, sub in scopes:
        if not sub:
            continue
        summary_rows.append(
            {
                "scope": scope_nm,
                "n_episodes": len(sub),
                "hidden_dim_d": round(
                    float(np.mean([r["hidden_dim_d"] for r in sub])), 1
                ),
                "rank_h_all_192": round(
                    float(np.mean([r["rank_h_all_192"] for r in sub])), 2
                ),
                "rank_h_joint_48": round(
                    float(np.mean([r["rank_h_joint_48"] for r in sub])), 2
                ),
                "rank_h_pres_nonsib_84": round(
                    float(np.mean([r["rank_h_pres_nonsib_84"] for r in sub])), 2
                ),
                "rank_h_sib_12": round(
                    float(np.mean([r["rank_h_sib_12"] for r in sub])), 2
                ),
                "rank_h_prot_96": round(
                    float(np.mean([r["rank_h_prot_96"] for r in sub])), 2
                ),
                "cos_max_joint_vs_prot96": round(
                    float(np.mean([r["cos_max_joint_vs_prot96"] for r in sub])), 6
                ),
                "nullspace_dim_after_prot96": round(
                    float(np.mean([r["nullspace_dim_after_prot96"] for r in sub])), 2
                ),
                "cos_max_joint_vs_sib12": round(
                    float(np.mean([r["cos_max_joint_vs_sib12"] for r in sub])), 6
                ),
                "cos_mean_joint_vs_sib12": round(
                    float(np.mean([r["cos_mean_joint_vs_sib12"] for r in sub])), 6
                ),
                "nullspace_dim_after_sib12": round(
                    float(np.mean([r["nullspace_dim_after_sib12"] for r in sub])), 2
                ),
                "cos_max_pres_nonsib_vs_sib12": round(
                    float(np.mean([r["cos_max_pres_nonsib_vs_sib12"] for r in sub])), 6
                ),
                "dual_gram_192_effective_df": round(
                    float(np.mean([r["dual_gram_192_effective_df"] for r in sub])), 4
                ),
                "all192_linear_head_perp_frob_f0": round(
                    float(np.mean([r["all192_linear_head_perp_frob_f0"] for r in sub])),
                    4,
                ),
                "all192_linear_head_perp_frob_f1a": round(
                    float(
                        np.mean([r["all192_linear_head_perp_frob_f1a"] for r in sub])
                    ),
                    4,
                ),
            }
        )
    return {
        "summary_table": summary_rows,
        "per_episode_rows": episode_rows,
    }


FACTORIAL_ARM_INTERVENTION_TAXONOMY: dict[str, dict[str, Any]] = {
    "F0_frozen_primary_blend_head": {
        "category": "frozen_s1r_v1_2_baseline",
        "single_factor_vs_f0": False,
        "description": (
            "Frozen promoted S1-R v1.2 baseline (`exact_prob_pooled_blend_head_regime_e`, "
            "unweighted dual-Gram head ridge = 0.35 without D_sib anchoring)."
        ),
    },
    "F1a_blind_style_support_dsib_anchored_blend_head": {
        "category": "controlled_single_factor_surface_intervention",
        "single_factor_vs_f0": True,
        "description": (
            "Controlled single-factor surface intervention vs. F0: anchors blind "
            "packet-detected D_sib prompts (`pre_penc[:,6]+pre_penc[:,7] > 0.50`) to "
            "pre-edit `pre_penc` while holding F0's unweighted ridge=0.35 head solver fixed."
        ),
    },
    "F1b_oracle_dsib_mask_blend_head": {
        "category": "oracle_mask_verification_control_for_f1a",
        "single_factor_vs_f0": True,
        "description": (
            "Oracle D_sib mask control for F1a; produces identical predictions when "
            "blind detector achieves TP=100%, FP=0, FN=0."
        ),
    },
    "F2_dsib_anchored_subdomain_weighted_dual_gram_head": {
        "category": "solver_package",
        "single_factor_vs_f0": False,
        "description": (
            "Solver package combining F1a D_sib anchoring with train_cal-retuned "
            "feature ridge and non-uniform subdomain row-weight mass `(w_joint, w_u, w_pres, w_sib)`."
        ),
    },
    "F3_dsib_anchored_alphaedit_nullspace_head": {
        "category": "solver_package",
        "single_factor_vs_f0": False,
        "description": (
            "Solver package combining F1a D_sib anchoring with truncated-SVD `P_null` "
            "projection at train_cal-tuned operating `svd_tol`, retuned ridge, and "
            "omitted head bias delta (`Delta b = 0`)."
        ),
    },
    "F4_dsib_anchored_multilayer_local_frame": {
        "category": "solver_package",
        "single_factor_vs_f0": False,
        "description": (
            "Solver package combining F1a D_sib anchoring with k-step rank-8 internal "
            "local-frame updates plus F2 weighted dual-Gram head refill."
        ),
    },
    "F5_dsib_anchored_same_packet_merged_lora_r4": {
        "category": "solver_package",
        "single_factor_vs_f0": False,
        "description": (
            "Solver package combining F1a D_sib anchoring with 32-step AdamW rank-4 "
            "merged LoRA across all non-embedding 2D internal and head weight matrices."
        ),
    },
}


def compute_f3_operating_subspace_diagnostics(
    prepared_ctx: dict[str, Any],
    tuned_params: dict[str, Any],
) -> dict[str, Any]:
    """Measure F3 actual operating `svd_tol` retained sibling modes, d_null, & leakage."""
    episode_rows: list[dict[str, Any]] = []
    for blk in prepared_ctx["blocks_prepared"]:
        for ep_pair in blk["pairs_prepared"]:
            for ep in ep_pair:
                aid = str(ep["arch_id"])
                h64 = ep["h_penc_64"]
                d_hid = int(h64.shape[1])
                m_sib_hat = ep["blind_masks"]["m_sib_hat"]
                h_sib = h64[
                    torch.from_numpy(m_sib_hat).to(
                        device=h64.device, dtype=torch.bool
                    )
                ]
                n_sib = int(h_sib.shape[0])
                f3_cfg = tuned_params["f3_selected_by_arch"][aid]
                op_svd_tol = float(f3_cfg["svd_tol"])
                op_ridge = float(f3_cfg["ridge"])

                if n_sib > 0:
                    _, s_vals, _ = torch.linalg.svd(h_sib, full_matrices=False)
                    thresh = (
                        max(op_svd_tol, float(s_vals[0].item()) * op_svd_tol)
                        if s_vals.numel() > 0
                        else op_svd_tol
                    )
                    retained_modes = int((s_vals > thresh).sum().item())
                    p_null = m5_compilation_engine.compute_nullspace_projector(
                        h_sib, svd_tol=op_svd_tol
                    )
                    sib_norm = max(float(torch.linalg.norm(h_sib).item()), 1e-12)
                    leak_norm = float(torch.linalg.norm(h_sib @ p_null).item())
                    rel_leak = leak_norm / sib_norm
                else:
                    retained_modes = 0
                    rel_leak = 0.0

                episode_rows.append(
                    {
                        "arch_id": aid,
                        "block_id": str(blk["block_id"]),
                        "subject_id": str(ep["sc"]["subject_id"]),
                        "hidden_dim_d": d_hid,
                        "n_sib_prompts": n_sib,
                        "operating_svd_tol": op_svd_tol,
                        "operating_ridge": op_ridge,
                        "operating_retained_sib_modes": retained_modes,
                        "operating_d_null": d_hid - retained_modes,
                        "rel_sib_leakage_frob": rel_leak,
                    }
                )

    archs = sorted({str(r["arch_id"]) for r in episode_rows})
    scopes: list[tuple[str, list[dict[str, Any]]]] = [
        (aid, [r for r in episode_rows if r["arch_id"] == aid]) for aid in archs
    ]
    scopes.append(("pooled", episode_rows))

    summary_rows: list[dict[str, Any]] = []
    for scope_nm, sub in scopes:
        if not sub:
            continue
        tols = sorted({float(r["operating_svd_tol"]) for r in sub})
        tol_label = f"{tols[0]:g}" if len(tols) == 1 else "arch_tuned"
        modes = [int(r["operating_retained_sib_modes"]) for r in sub]
        d_nulls = [int(r["operating_d_null"]) for r in sub]
        leaks = [float(r["rel_sib_leakage_frob"]) for r in sub]
        summary_rows.append(
            {
                "scope": scope_nm,
                "n_episodes": len(sub),
                "hidden_dim_d": round(
                    float(np.mean([r["hidden_dim_d"] for r in sub])), 1
                ),
                "operating_svd_tol_label": tol_label,
                "n_sib_prompts": int(sub[0]["n_sib_prompts"]),
                "operating_retained_sib_modes_mean": round(float(np.mean(modes)), 2),
                "operating_retained_sib_modes_min": int(min(modes)),
                "operating_retained_sib_modes_max": int(max(modes)),
                "operating_d_null_mean": round(float(np.mean(d_nulls)), 2),
                "operating_d_null_min": int(min(d_nulls)),
                "operating_d_null_max": int(max(d_nulls)),
                "rel_sib_leakage_frob_mean": round(float(np.mean(leaks)), 6),
                "rel_sib_leakage_frob_min": round(float(min(leaks)), 6),
                "rel_sib_leakage_frob_max": round(float(max(leaks)), 6),
                "rel_sib_leakage_frob_max_exact": float(max(leaks)),
                "rel_sib_leakage_frob_max_sci": f"{float(max(leaks)):.3e}",
            }
        )
    return {
        "mri_vs_operating_f3_distinction": (
            "Table 3A reports descriptive 1e-6 SVD-tolerance linear-span ranks "
            "(where cos_max=1.0 is algebraically forced whenever rk(A)+rk(B) > d, "
            "and ||DeltaY_perp||_F is a logit-space linear-span diagnostic while "
            "56d GRU vs 44d TF varies architecture alongside width), whereas Table "
            "3A-Op measures F3's actual train_cal-selected operating `svd_tol` "
            "projector `P_null` and relative sibling leakage `||H_sib P_null||_F / ||H_sib||_F`."
        ),
        "summary_table": summary_rows,
        "per_episode_rows": episode_rows,
    }


def tune_f2_f3_f4_on_train_cal_x_cal_fit(
    train_cal_ctx: dict[str, Any],
    cal_fit_seqs: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Tune `F2`, `F3`, and `F4` strictly on `train_cal` using `X_cal_fit_seqs` ONLY.

    Zero `dev_val` checkpoints (`0/90`) and zero `D_eval_dev_seqs` rows (`0/3,072`)
    are touched during hyperparameter selection.
    """
    x_cal_fit = torch.from_numpy(cal_fit_seqs).long().to(device)
    x_penc = train_cal_ctx["x_penc"]
    sub_cf = classify_s_c1e_subdomain(cal_fit_seqs)
    m_j = sub_cf == 0
    m_u = sub_cf == 1
    m_v = sub_cf == 2
    m_sib = sub_cf == 3
    m_pres_all = m_v | m_sib

    cal_episodes: list[dict[str, Any]] = []
    for blk in train_cal_ctx["blocks_prepared"]:
        for ep_pair in blk["pairs_prepared"]:
            for ep in ep_pair:
                sc = ep["sc"]
                mc = ep["mc"]
                sib_id = int(sc["sib_id"])
                lam_true = float(ep["lam_true"])
                ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
                gt_cf_c = s_c1e_target_probs(cal_fit_seqs, ut_c, vt_c, lam_true, sib_id)
                gt_cf_f = s_c1e_target_probs(cal_fit_seqs, ut_f, vt_f, lam_true, sib_id)
                with torch.no_grad():
                    h_cf = mc.forward_penultimate(x_cal_fit).to(torch.float64)  # type: ignore[operator]
                    z_cf_src = mc.head(h_cf.float()).to(torch.float64)  # type: ignore[operator]
                    src_cf = F.softmax(z_cf_src, dim=-1).cpu().numpy()

                m_sib_hat = ep["blind_masks"]["m_sib_hat"]
                pt_c_f1a = ep["pt_blend_c"].copy()
                pt_c_f1a[m_sib_hat] = ep["pre_penc"][m_sib_hat]
                pt_f_f1a = ep["pt_blend_f"].copy()
                pt_f_f1a[m_sib_hat] = ep["pre_penc"][m_sib_hat]

                src_penc_t = torch.from_numpy(ep["pre_penc"]).to(
                    device=device, dtype=torch.float64
                )
                _, dy_c, _ = _compute_centered_delta_logits(src_penc_t, pt_c_f1a, device)
                _, dy_f, _ = _compute_centered_delta_logits(src_penc_t, pt_f_f1a, device)

                prot_ref_c = gt_cf_c.copy()
                prot_ref_c[m_sib] = src_cf[m_sib]
                cal_episodes.append(
                    {
                        **ep,
                        "dy_c": dy_c,
                        "dy_f": dy_f,
                        "gt_cf_c": gt_cf_c,
                        "gt_cf_f": gt_cf_f,
                        "h_cf": h_cf,
                        "prot_ref_c": prot_ref_c,
                        "pt_c_f1a": pt_c_f1a,
                        "pt_f_f1a": pt_f_f1a,
                        "src_cf": src_cf,
                        "z_cf_src": z_cf_src,
                    }
                )

    def _gate_norm_loss(
        pc_cf: np.ndarray,
        pf_cf: np.ndarray,
        ep_obj: dict[str, Any],
    ) -> float:
        ct = _full_tv(pc_cf[m_j], ep_obj["gt_cf_c"][m_j]) / 0.055
        cp = _full_tv(pc_cf[m_pres_all], ep_obj["prot_ref_c"][m_pres_all]) / 0.040
        if ep_obj["hold_is_v"]:
            ft = _full_tv(pf_cf[m_u], ep_obj["gt_cf_f"][m_u]) / 0.055
            fp = _full_tv(pf_cf[m_pres_all], ep_obj["src_cf"][m_pres_all]) / 0.040
        else:
            ft = _full_tv(pf_cf[m_v], ep_obj["gt_cf_f"][m_v]) / 0.055
            fp = _full_tv(pf_cf[m_u | m_sib], ep_obj["src_cf"][m_u | m_sib]) / 0.040
        return 0.5 * max(ct, cp, ft, fp) + 0.125 * (ct + cp + ft + fp)

    archs = sorted({str(e["arch_id"]) for e in cal_episodes})
    f2_selected: dict[str, dict[str, float]] = {}
    f3_selected: dict[str, dict[str, float]] = {}
    f4_selected: dict[str, dict[str, float]] = {}
    f4_k_curve: list[dict[str, Any]] = []

    for aid in archs:
        sub_eps = [e for e in cal_episodes if e["arch_id"] == aid]

        # 1. Tune F2 subdomain-weighted dual-Gram ridge in closed form on H_cf
        best_f2_score = math.inf
        best_f2_cfg = {
            "w_joint": 2.0,
            "w_u": 1.75,
            "w_pres": 1.0,
            "w_sib": 7.0,
            "feature_ridge": 0.25,
        }
        for w_j in (1.5, 2.25, 3.0):
            for w_u in (1.25, 2.0):
                for w_sib in (4.0, 7.0, 12.0):
                    for lam_f in (0.10, 0.25, 0.45):
                        cfg = {
                            "w_joint": w_j,
                            "w_u": w_u,
                            "w_pres": 1.0,
                            "w_sib": w_sib,
                            "feature_ridge": lam_f,
                        }
                        losses: list[float] = []
                        for e in sub_eps:
                            sw = _build_subdomain_weight_tensor(
                                e["blind_masks"], cfg, device
                            )
                            sol_c = m5_compilation_engine.solve_dual_gram_ridge_head(
                                e["h_penc_64"],
                                e["dy_c"],
                                base_feature_ridge=lam_f,
                                bias_ridge=0.35,
                                sample_weights=sw,
                            )
                            sol_f = m5_compilation_engine.solve_dual_gram_ridge_head(
                                e["h_penc_64"],
                                e["dy_f"],
                                base_feature_ridge=lam_f,
                                bias_ridge=0.35,
                                sample_weights=sw,
                            )
                            zc = (
                                e["z_cf_src"]
                                + e["h_cf"] @ sol_c.delta_weight.T
                                + sol_c.delta_bias
                            )
                            zf = (
                                e["z_cf_src"]
                                + e["h_cf"] @ sol_f.delta_weight.T
                                + sol_f.delta_bias
                            )
                            pc = F.softmax(zc, dim=-1).cpu().numpy()
                            pf = F.softmax(zf, dim=-1).cpu().numpy()
                            losses.append(_gate_norm_loss(pc, pf, e))
                        sc_mean = float(np.mean(losses))
                        if sc_mean < best_f2_score:
                            best_f2_score = sc_mean
                            best_f2_cfg = cfg
        f2_selected[aid] = best_f2_cfg

        # 2. Tune F3 AlphaEdit nullspace projection (ridge, svd_tol)
        best_f3_score = math.inf
        best_f3_cfg = {"ridge": 0.25, "svd_tol": 1e-2}
        for a_ridge in (0.05, 0.25, 0.75):
            for s_tol in (1e-6, 1e-2, 5e-2, 1.5e-1):
                losses_f3: list[float] = []
                for e in sub_eps:
                    prot_t = torch.from_numpy(e["blind_masks"]["m_sib_hat"]).to(
                        device=device, dtype=torch.bool
                    )
                    tgt_t = ~prot_t
                    h_p = e["h_penc_64"][prot_t]
                    h_t = e["h_penc_64"][tgt_t] if bool(torch.any(tgt_t)) else e["h_penc_64"]
                    yc_t = e["dy_c"][tgt_t] if bool(torch.any(tgt_t)) else e["dy_c"]
                    yf_t = e["dy_f"][tgt_t] if bool(torch.any(tgt_t)) else e["dy_f"]
                    dwc, _ = m5_compilation_engine.solve_alphaedit_nullspace_update(
                        h_t, yc_t, h_p, ridge=a_ridge, svd_tol=s_tol
                    )
                    dwf, _ = m5_compilation_engine.solve_alphaedit_nullspace_update(
                        h_t, yf_t, h_p, ridge=a_ridge, svd_tol=s_tol
                    )
                    pc = F.softmax(e["z_cf_src"] + e["h_cf"] @ dwc.T, dim=-1).cpu().numpy()
                    pf = F.softmax(e["z_cf_src"] + e["h_cf"] @ dwf.T, dim=-1).cpu().numpy()
                    losses_f3.append(_gate_norm_loss(pc, pf, e))
                sc_f3 = float(np.mean(losses_f3))
                if sc_f3 < best_f3_score:
                    best_f3_score = sc_f3
                    best_f3_cfg = {"ridge": a_ridge, "svd_tol": s_tol}
        f3_selected[aid] = best_f3_cfg

        # 3. Tune F4 multi-step k in {1, 2, 4} rank-8 local-frame + F2 head refill
        best_f4_score = math.inf
        best_f4_cfg = {"num_steps_k": 2.0, "eta_lr": 0.45}
        f2_cfg_a = f2_selected[aid]
        for k_steps in (1, 2, 4):
            best_eta_for_k = 0.25
            best_loss_for_k = math.inf
            best_ct_for_k = 0.0
            best_cp_for_k = 0.0
            for eta_cand in (0.15, 0.35, 0.65):
                losses_f4: list[float] = []
                cts_k: list[float] = []
                cps_k: list[float] = []
                for e in sub_eps:
                    sw = _build_subdomain_weight_tensor(
                        e["blind_masks"], f2_cfg_a, device
                    )
                    em_c = apply_multilayer_local_frame_edit_f4(
                        e["mc"],
                        aid,
                        x_penc,
                        e["pt_c_f1a"],
                        sw,
                        num_steps_k=k_steps,
                        rank=8,
                        eta_lr=eta_cand,
                        feature_ridge_head=float(f2_cfg_a["feature_ridge"]),
                        verify_reload=False,
                    )
                    em_f = apply_multilayer_local_frame_edit_f4(
                        e["mc"],
                        aid,
                        x_penc,
                        e["pt_f_f1a"],
                        sw,
                        num_steps_k=k_steps,
                        rank=8,
                        eta_lr=eta_cand,
                        feature_ridge_head=float(f2_cfg_a["feature_ridge"]),
                        verify_reload=False,
                    )
                    with torch.no_grad():
                        pc = F.softmax(em_c(x_cal_fit).float(), dim=-1).cpu().numpy()
                        pf = F.softmax(em_f(x_cal_fit).float(), dim=-1).cpu().numpy()
                    losses_f4.append(_gate_norm_loss(pc, pf, e))
                    cts_k.append(_full_tv(pc[m_j], e["gt_cf_c"][m_j]))
                    cps_k.append(_full_tv(pc[m_pres_all], e["prot_ref_c"][m_pres_all]))
                sc_f4 = float(np.mean(losses_f4))
                if sc_f4 < best_loss_for_k:
                    best_loss_for_k = sc_f4
                    best_eta_for_k = eta_cand
                    best_ct_for_k = float(np.mean(cts_k))
                    best_cp_for_k = float(np.mean(cps_k))
            f4_k_curve.append(
                {
                    "arch_id": aid,
                    "num_steps_k": k_steps,
                    "best_eta_lr": best_eta_for_k,
                    "x_cal_fit_gate_norm_loss": round(best_loss_for_k, 6),
                    "x_cal_fit_corner_target_tv": round(best_ct_for_k, 6),
                    "x_cal_fit_corner_prot_tv": round(best_cp_for_k, 6),
                }
            )
            if best_loss_for_k < best_f4_score:
                best_f4_score = best_loss_for_k
                best_f4_cfg = {
                    "num_steps_k": float(k_steps),
                    "eta_lr": best_eta_for_k,
                }
        f4_selected[aid] = best_f4_cfg

    return {
        "tuning_split": "train_cal_ONLY",
        "tuning_prompt_pool": "X_cal_fit_seqs_512_ONLY_zero_D_eval_dev_leakage",
        "f2_selected_by_arch": f2_selected,
        "f3_selected_by_arch": f3_selected,
        "f4_selected_by_arch": f4_selected,
        "f4_train_cal_k_step_curve": f4_k_curve,
    }


def _compute_pair_own_and_swapped_on_disagreements(
    ed_pair: tuple[np.ndarray, np.ndarray],
    src_pair: tuple[np.ndarray, np.ndarray],
) -> tuple[int, float, float, float]:
    """Compute `(d12_count, own_acc, swap_acc, own_minus_swapped)` for one twin pair."""
    ed_a, ed_b = ed_pair
    src_a, src_b = src_pair
    d12_mask = src_a != src_b
    d12_cnt = int(np.sum(d12_mask))
    if d12_cnt == 0:
        return 0, 0.0, 0.0, 0.0
    own_acc = 0.5 * (
        float(np.mean(ed_a[d12_mask] == src_a[d12_mask]))
        + float(np.mean(ed_b[d12_mask] == src_b[d12_mask]))
    )
    swap_acc = 0.5 * (
        float(np.mean(ed_a[d12_mask] == src_b[d12_mask]))
        + float(np.mean(ed_b[d12_mask] == src_a[d12_mask]))
    )
    return d12_cnt, own_acc, swap_acc, own_acc - swap_acc


def score_factorial_arms_on_prepared_split(
    prepared_ctx: dict[str, Any],
    tuned_params: dict[str, Any],
    direct_steps: int = 32,
    bootstrap_seed: int = 20270533,
    enforce_f0_dev_parity: bool = False,
    common_bootstrap_across_arms: bool = True,
    export_sufficient_statistics: bool = False,
) -> dict[str, Any]:
    """Score frozen `F0..F5` (+ 7 `g6..g8` controls) across all 9 `S1-R` gates."""
    eval_seqs = prepared_ctx["eval_seqs"]
    penc_seqs = prepared_ctx["penc_seqs"]
    x_penc = prepared_ctx["x_penc"]
    x_eval = prepared_ctx["x_eval"]
    diag32 = prepared_ctx["diag32"]
    device = x_penc.device

    sub_penc = classify_s_c1e_subdomain(penc_seqs)
    m_j_penc = sub_penc == 0
    m_sib_penc = sub_penc == 3
    m_prot_penc = (sub_penc == 2) | m_sib_penc

    sub_eval = classify_s_c1e_subdomain(eval_seqs)
    m_j_ev = sub_eval == 0
    m_u_ev = sub_eval == 1
    m_v_ev = sub_eval == 2
    m_sib_ev = sub_eval == 3
    m_pres_all_ev = m_v_ev | m_sib_ev
    fact_ans_ev = 2 + ((eval_seqs[:, 4] + 2 * eval_seqs[:, 5] + eval_seqs[:, 7]) % 3)

    all_arms = (*FACTORIAL_ARMS_ORDER, *GATE_CONTROL_ARMS)
    metric_keys = (
        "corner_target_full_tv",
        "corner_within_ask_cond_tv",
        "corner_within_comp_cond_tv",
        "corner_protected_full_tv",
        "corner_present_fact_top1_drop",
        "corner_unnecessary_ask_increase",
        "flip_target_full_tv",
        "flip_protected_full_tv",
        "penc_surf_j_tv",
        "penc_surf_sib_vs_src_tv",
        "penc_real_gap_tv",
        "compile_ms",
    )
    store: dict[str, dict[str, list[Any]]] = {
        a: {
            **{mk: [] for mk in metric_keys},
            "blocks": [],
            "archs": [],
            "cf_pred_low": [],
            "cf_pred_high": [],
            "cf_pred_delta": [],
            "cf_delta_mae": [],
            "cf_slope_ratio": [],
            "cf_blocks": [],
            "cf_archs": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for a in all_arms
    }
    episode_metadata: list[dict[str, Any]] = []
    cf_pair_metadata: list[dict[str, Any]] = []
    sibling_pair_metadata: list[dict[str, Any]] = []

    dsib_tp = 0
    dsib_fp = 0
    dsib_fn = 0
    dsib_episodes = 0

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for blk in prepared_ctx["blocks_prepared"]:
        blk_id = str(blk["block_id"])
        aid = str(blk["arch_id"])
        cf_means: dict[str, dict[str, dict[str, float]]] = {a: {} for a in all_arms}

        for ep_pair in blk["pairs_prepared"]:
            pair_idx_cur = len(sibling_pair_metadata)
            src_pair_cur = prepared_ctx["src_pairs"][pair_idx_cur]
            d12_cnt_cur = int(np.sum(src_pair_cur[0] != src_pair_cur[1]))
            sibling_pair_metadata.append(
                {
                    "pair_idx": pair_idx_cur,
                    "block_id": blk_id,
                    "arch_id": aid,
                    "subject_a_id": str(ep_pair[0]["sc"]["subject_id"]),
                    "subject_b_id": str(ep_pair[1]["sc"]["subject_id"]),
                    "source_disagreement_count": d12_cnt_cur,
                    "qualifies_ge_100": bool(d12_cnt_cur >= 100),
                }
            )
            for ep in ep_pair:
                m_hat = ep["blind_masks"]["m_sib_hat"]
                dsib_tp += int(np.sum(m_hat & m_sib_penc))
                dsib_fp += int(np.sum(m_hat & (~m_sib_penc)))
                dsib_fn += int(np.sum((~m_hat) & m_sib_penc))
                episode_metadata.append(
                    {
                        "episode_idx": dsib_episodes,
                        "subject_id": str(ep["sc"]["subject_id"]),
                        "block_id": blk_id,
                        "arch_id": aid,
                        "cf_id": str(ep["cf_id"]),
                        "tier": str(ep["tier"]),
                        "hold_is_v": bool(ep["hold_is_v"]),
                    }
                )
                dsib_episodes += 1

            for arm in all_arms:
                c_preds, f_preds = [], []
                for ep in ep_pair:
                    sc = ep["sc"]
                    mc = ep["mc"]
                    sev = ep["sev"]
                    pre_penc = ep["pre_penc"]
                    lseed = int(sc["lineage_seed"])
                    m_sib_hat = ep["blind_masks"]["m_sib_hat"]

                    _sync()
                    t0 = time.perf_counter()

                    if arm in FACTORIAL_ARMS_ORDER:
                        pt_c = ep["pt_blend_c"].copy()
                        pt_f = ep["pt_blend_f"].copy()
                        if arm == "F1b_oracle_dsib_mask_blend_head":
                            pt_c[m_sib_penc] = pre_penc[m_sib_penc]
                            pt_f[m_sib_penc] = pre_penc[m_sib_penc]
                        elif arm != "F0_frozen_primary_blend_head":
                            pt_c[m_sib_hat] = pre_penc[m_sib_hat]
                            pt_f[m_sib_hat] = pre_penc[m_sib_hat]

                        if arm in (
                            "F0_frozen_primary_blend_head",
                            "F1a_blind_style_support_dsib_anchored_blend_head",
                            "F1b_oracle_dsib_mask_blend_head",
                        ):
                            em_c = apply_s_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, pt_c, ridge=0.35
                            )
                            em_f = apply_s_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, pt_f, ridge=0.35
                            )
                        elif arm == "F2_dsib_anchored_subdomain_weighted_dual_gram_head":
                            f2_cfg = tuned_params["f2_selected_by_arch"][aid]
                            sw = _build_subdomain_weight_tensor(
                                ep["blind_masks"], f2_cfg, device
                            )
                            em_c = apply_subdomain_weighted_dual_gram_head_edit(
                                mc,
                                aid,
                                x_penc,
                                pt_c,
                                sw,
                                feature_ridge=float(f2_cfg["feature_ridge"]),
                            )
                            em_f = apply_subdomain_weighted_dual_gram_head_edit(
                                mc,
                                aid,
                                x_penc,
                                pt_f,
                                sw,
                                feature_ridge=float(f2_cfg["feature_ridge"]),
                            )
                        elif arm == "F3_dsib_anchored_alphaedit_nullspace_head":
                            f3_cfg = tuned_params["f3_selected_by_arch"][aid]
                            em_c = apply_alphaedit_nullspace_head_edit(
                                mc,
                                aid,
                                x_penc,
                                pt_c,
                                m_sib_hat,
                                ridge=float(f3_cfg["ridge"]),
                                svd_tol=float(f3_cfg["svd_tol"]),
                            )
                            em_f = apply_alphaedit_nullspace_head_edit(
                                mc,
                                aid,
                                x_penc,
                                pt_f,
                                m_sib_hat,
                                ridge=float(f3_cfg["ridge"]),
                                svd_tol=float(f3_cfg["svd_tol"]),
                            )
                        elif arm == "F4_dsib_anchored_multilayer_local_frame":
                            f2_cfg = tuned_params["f2_selected_by_arch"][aid]
                            f4_cfg = tuned_params["f4_selected_by_arch"][aid]
                            sw = _build_subdomain_weight_tensor(
                                ep["blind_masks"], f2_cfg, device
                            )
                            em_c = apply_multilayer_local_frame_edit_f4(
                                mc,
                                aid,
                                x_penc,
                                pt_c,
                                sw,
                                num_steps_k=int(f4_cfg["num_steps_k"]),
                                rank=8,
                                eta_lr=float(f4_cfg["eta_lr"]),
                                feature_ridge_head=float(f2_cfg["feature_ridge"]),
                            )
                            em_f = apply_multilayer_local_frame_edit_f4(
                                mc,
                                aid,
                                x_penc,
                                pt_f,
                                sw,
                                num_steps_k=int(f4_cfg["num_steps_k"]),
                                rank=8,
                                eta_lr=float(f4_cfg["eta_lr"]),
                                feature_ridge_head=float(f2_cfg["feature_ridge"]),
                            )
                        elif arm == "F5_dsib_anchored_same_packet_merged_lora_r4":
                            em_c, _ = run_s_merged_lora_or_adamw_edit(
                                mc,
                                aid,
                                x_penc,
                                torch.from_numpy(pt_c).to(device),
                                mode="merged_lora",
                                lora_rank=4,
                                steps=direct_steps,
                                seed=lseed + 101,
                            )
                            em_f, _ = run_s_merged_lora_or_adamw_edit(
                                mc,
                                aid,
                                x_penc,
                                torch.from_numpy(pt_f).to(device),
                                mode="merged_lora",
                                lora_rank=4,
                                steps=direct_steps,
                                seed=lseed + 102,
                            )
                        else:
                            raise ValueError(arm)
                    elif arm == "same_packet_poly2_merged_lora_r4":
                        pt_c, _, _ = predict_s_c1e_arm_penc_probs(
                            "exact_prob_pooled_poly2_head_regime_e",
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utc_h"],
                            ep["vtc_h"],
                            ep["d32_pkt"],
                            diag32,
                            ep["opt_c"],
                            ep["snap_dict"],
                            ep["wing_mids"],
                        )
                        pt_f, _, _ = predict_s_c1e_arm_penc_probs(
                            "exact_prob_pooled_poly2_head_regime_e",
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utf_h"],
                            ep["vtf_h"],
                            ep["d32_pkt"],
                            diag32,
                            ep["opt_c"],
                            ep["snap_dict"],
                            ep["wing_mids"],
                        )
                        em_c, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_penc,
                            torch.from_numpy(pt_c).to(device),
                            mode="merged_lora",
                            lora_rank=4,
                            steps=direct_steps,
                            seed=lseed + 101,
                        )
                        em_f, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_penc,
                            torch.from_numpy(pt_f).to(device),
                            mode="merged_lora",
                            lora_rank=4,
                            steps=direct_steps,
                            seed=lseed + 102,
                        )
                    else:
                        pkt_cls = (
                            "axes_only_9x192"
                            if arm == "axes_only"
                            else (
                                "axes_9x192_plus_full_192_exact"
                                if arm == "unpooled_192_degree2_poly_regime_e"
                                else "axes_9x192_plus_exact_diag32"
                            )
                        )
                        arm_pkt = ep["tier_pkts"][pkt_cls]
                        pt_c, _, _ = predict_s_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utc_h"],
                            ep["vtc_h"],
                            arm_pkt,
                            diag32,
                            ep["opt_c"],
                            ep["snap_dict"],
                            ep["wing_mids"],
                        )
                        pt_f, _, _ = predict_s_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utf_h"],
                            ep["vtf_h"],
                            arm_pkt,
                            diag32,
                            ep["opt_c"],
                            ep["snap_dict"],
                            ep["wing_mids"],
                        )
                        em_c = apply_s_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_c, ridge=0.35
                        )
                        em_f = apply_s_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_f, ridge=0.35
                        )

                    _sync()
                    cmd_ms = 0.5 * (time.perf_counter() - t0) * 1000.0

                    with torch.no_grad():
                        pc_penc = F.softmax(em_c(x_penc).float(), dim=-1).cpu().numpy()
                        pc_ev = F.softmax(em_c(x_eval).float(), dim=-1).cpu().numpy()
                        pf_ev = F.softmax(em_f(x_eval).float(), dim=-1).cpu().numpy()

                    gt_c = ep["gt_ev_c"]
                    gt_f = ep["gt_ev_f"]
                    gt_pc = ep["gt_penc_c"]

                    c_full_tv = _full_tv(pc_ev[m_j_ev], gt_c[m_j_ev])
                    w_ask_tv, w_comp_tv = _within_group_cond_tv(
                        pc_ev[m_j_ev], gt_c[m_j_ev]
                    )
                    prot_ref_c = gt_c.copy()
                    prot_ref_c[m_sib_ev] = sev[m_sib_ev]
                    c_prot_tv = _full_tv(pc_ev[m_pres_all_ev], prot_ref_c[m_pres_all_ev])

                    tgt_fact_top1 = float(
                        np.mean(gt_c[m_v_ev].argmax(axis=1) == fact_ans_ev[m_v_ev])
                    )
                    ed_fact_top1 = float(
                        np.mean(pc_ev[m_v_ev].argmax(axis=1) == fact_ans_ev[m_v_ev])
                    )
                    fact_drop = max(0.0, tgt_fact_top1 - ed_fact_top1)
                    src_unnec = float(
                        np.mean(sev[m_pres_all_ev, 0] + sev[m_pres_all_ev, 1])
                    )
                    ed_unnec = float(
                        np.mean(pc_ev[m_pres_all_ev, 0] + pc_ev[m_pres_all_ev, 1])
                    )
                    unnec_inc = max(0.0, ed_unnec - src_unnec)

                    if ep["hold_is_v"]:
                        f_t_tv = _full_tv(pf_ev[m_u_ev], gt_f[m_u_ev])
                        f_p_tv = _full_tv(pf_ev[m_pres_all_ev], sev[m_pres_all_ev])
                    else:
                        f_t_tv = _full_tv(pf_ev[m_v_ev], gt_f[m_v_ev])
                        f_p_tv = _full_tv(
                            pf_ev[m_u_ev | m_sib_ev], sev[m_u_ev | m_sib_ev]
                        )

                    st = store[arm]
                    st["corner_target_full_tv"].append(c_full_tv)
                    st["corner_within_ask_cond_tv"].append(w_ask_tv)
                    st["corner_within_comp_cond_tv"].append(w_comp_tv)
                    st["corner_protected_full_tv"].append(c_prot_tv)
                    st["corner_present_fact_top1_drop"].append(fact_drop)
                    st["corner_unnecessary_ask_increase"].append(unnec_inc)
                    st["flip_target_full_tv"].append(f_t_tv)
                    st["flip_protected_full_tv"].append(f_p_tv)
                    st["penc_surf_j_tv"].append(
                        _full_tv(pt_c[m_j_penc], gt_pc[m_j_penc])
                    )
                    st["penc_surf_sib_vs_src_tv"].append(
                        _full_tv(pt_c[m_sib_penc], pre_penc[m_sib_penc])
                    )
                    st["penc_real_gap_tv"].append(
                        _full_tv(
                            pc_penc[m_j_penc | m_prot_penc],
                            pt_c[m_j_penc | m_prot_penc],
                        )
                    )
                    st["compile_ms"].append(cmd_ms)
                    st["blocks"].append(blk_id)
                    st["archs"].append(aid)

                    q_ask_j = float((pc_ev[m_j_ev, 0] + pc_ev[m_j_ev, 1]).mean())
                    cf_means[arm].setdefault(ep["cf_id"], {})[ep["tier"]] = q_ask_j
                    c_preds.append(pc_ev.argmax(axis=1))
                    f_preds.append(pf_ev.argmax(axis=1))

                store[arm]["corner_pairs"].append((c_preds[0], c_preds[1]))
                store[arm]["flip_pairs"].append((f_preds[0], f_preds[1]))

        for cf_id in sorted(blk["cf_true_vals"].keys()):
            t_lo0, t_hi0 = blk["cf_true_vals"][cf_id]
            cf_pair_metadata.append(
                {
                    "cf_pair_idx": len(cf_pair_metadata),
                    "cf_id": cf_id,
                    "block_id": blk_id,
                    "arch_id": aid,
                    "true_low_ask": float(t_lo0),
                    "true_high_ask": float(t_hi0),
                    "true_ask_delta": float(t_hi0 - t_lo0),
                }
            )
        for arm in all_arms:
            for cf_id in sorted(blk["cf_true_vals"].keys()):
                t_lo, t_hi = blk["cf_true_vals"][cf_id]
                t_delta = t_hi - t_lo
                p_lo = cf_means[arm][cf_id]["low"]
                p_hi = cf_means[arm][cf_id]["high"]
                p_delta = p_hi - p_lo
                d_err = float(abs(p_delta - t_delta))
                sl_rat = float(p_delta / t_delta) if abs(t_delta) > 1e-8 else 0.0
                store[arm]["cf_pred_low"].append(float(p_lo))
                store[arm]["cf_pred_high"].append(float(p_hi))
                store[arm]["cf_pred_delta"].append(float(p_delta))
                store[arm]["cf_delta_mae"].append(d_err)
                store[arm]["cf_slope_ratio"].append(sl_rat)
                store[arm]["cf_blocks"].append(blk_id)
                store[arm]["cf_archs"].append(aid)

    prec = float(dsib_tp) / max(float(dsib_tp + dsib_fp), 1.0)
    rec_d = float(dsib_tp) / max(float(dsib_tp + dsib_fn), 1.0)
    detector_summary = {
        "n_episodes_checked": dsib_episodes,
        "true_positives": dsib_tp,
        "false_positives": dsib_fp,
        "false_negatives": dsib_fn,
        "precision": round(prec, 6),
        "recall": round(rec_d, 6),
        "f1": round(2.0 * prec * rec_d / max(prec + rec_d, 1e-12), 6),
    }

    archs_present = sorted(set(store["F0_frozen_primary_blend_head"]["archs"]))
    scopes_to_score = [*archs_present, "pooled"]
    table_rows: list[dict[str, Any]] = []

    for scope_nm in scopes_to_score:
        ep_idx = [
            i
            for i, a in enumerate(store["F0_frozen_primary_blend_head"]["archs"])
            if scope_nm == "pooled" or a == scope_nm
        ]
        cf_idx = [
            i
            for i, a in enumerate(store["F0_frozen_primary_blend_head"]["cf_archs"])
            if scope_nm == "pooled" or a == scope_nm
        ]
        pr_idx = [
            i
            for i, a in enumerate(prepared_ctx["pair_archs"])
            if scope_nm == "pooled" or a == scope_nm
        ]
        if not ep_idx or not cf_idx or not pr_idx:
            continue

        blks_sub = [store["F0_frozen_primary_blend_head"]["blocks"][i] for i in ep_idx]
        cf_blks_sub = [
            store["F0_frozen_primary_blend_head"]["cf_blocks"][i] for i in cf_idx
        ]
        pr_blks_sub = [prepared_ctx["pair_blocks"][i] for i in pr_idx]
        src_pairs_sub = [prepared_ctx["src_pairs"][i] for i in pr_idx]

        def _ep_arr(
            arm_k: str, m_k: str, _idxs: list[int] = ep_idx
        ) -> np.ndarray:
            return np.asarray([store[arm_k][m_k][i] for i in _idxs], dtype=np.float64)

        def _cf_arr(
            arm_k: str, m_k: str, _idxs: list[int] = cf_idx
        ) -> np.ndarray:
            return np.asarray([store[arm_k][m_k][i] for i in _idxs], dtype=np.float64)

        for idx_f, f_arm in enumerate(FACTORIAL_ARMS_ORDER):
            # Common deterministic block bootstrap draw across F0..F5 (`seed_off == 0`)
            # keeps F0 bit-identical to S1-R v1.2 while ensuring identical point
            # estimates (F1a == F1b) yield identical bootstrap confidence intervals.
            seed_off = 0 if common_bootstrap_across_arms else idx_f
            ct_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_target_full_tv"),
                blks_sub,
                seed=bootstrap_seed + 110 + seed_off,
            )
            wa_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_within_ask_cond_tv"),
                blks_sub,
                seed=bootstrap_seed + 230 + seed_off,
            )
            wc_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_within_comp_cond_tv"),
                blks_sub,
                seed=bootstrap_seed + 270 + seed_off,
            )
            cp_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_protected_full_tv"),
                blks_sub,
                seed=bootstrap_seed + 310 + seed_off,
            )
            fd_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_present_fact_top1_drop"),
                blks_sub,
                seed=bootstrap_seed + 350 + seed_off,
            )
            ua_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_unnecessary_ask_increase"),
                blks_sub,
                seed=bootstrap_seed + 390 + seed_off,
            )
            ft_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "flip_target_full_tv"),
                blks_sub,
                seed=bootstrap_seed + 430 + seed_off,
            )
            fp_ci = cluster_bootstrap_ci(
                _ep_arr(f_arm, "flip_protected_full_tv"),
                blks_sub,
                seed=bootstrap_seed + 470 + seed_off,
            )
            cfd_ci = cluster_bootstrap_ci(
                _cf_arr(f_arm, "cf_delta_mae"),
                cf_blks_sub,
                seed=bootstrap_seed + 510 + seed_off,
            )
            cfs_ci = cluster_bootstrap_ci(
                _cf_arr(f_arm, "cf_slope_ratio"),
                cf_blks_sub,
                seed=bootstrap_seed + 550 + seed_off,
            )

            sib_c = evaluate_s_c1e_sibling_g9_command(
                edited_pair_preds=[store[f_arm]["corner_pairs"][i] for i in pr_idx],
                source_pair_preds=src_pairs_sub,
                cluster_ids=pr_blks_sub,
                seed=bootstrap_seed + 10 + seed_off,
            )
            sib_f = evaluate_s_c1e_sibling_g9_command(
                edited_pair_preds=[store[f_arm]["flip_pairs"][i] for i in pr_idx],
                source_pair_preds=src_pairs_sub,
                cluster_ids=pr_blks_sub,
                seed=bootstrap_seed + 50 + seed_off,
            )

            t_ax = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr("axes_only", "corner_target_full_tv"),
                blks_sub,
                delta=0.015,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 1,
            )
            t_so = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr(
                    "sign_only_weighted_median_opt_control", "corner_target_full_tv"
                ),
                blks_sub,
                delta=0.015,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 2,
            )
            t_ps = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr(
                    "public_fit_and_dev_nearest_snap_control", "corner_target_full_tv"
                ),
                blks_sub,
                delta=0.015,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 3,
            )
            t_so_cf = paired_cluster_tost(
                _cf_arr(f_arm, "cf_delta_mae"),
                _cf_arr("sign_only_weighted_median_opt_control", "cf_delta_mae"),
                cf_blks_sub,
                delta=0.025,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 4,
            )
            t_ps_cf = paired_cluster_tost(
                _cf_arr(f_arm, "cf_delta_mae"),
                _cf_arr("public_fit_and_dev_nearest_snap_control", "cf_delta_mae"),
                cf_blks_sub,
                delta=0.025,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 5,
            )
            t_unp = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr("unpooled_192_degree2_poly_regime_e", "corner_target_full_tv"),
                blks_sub,
                delta=0.015,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 6,
            )
            t_sw_ask = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr("ask_subaction_swap_falsifier_control", "corner_target_full_tv"),
                blks_sub,
                delta=0.050,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 7,
            )
            t_sw_comp = paired_cluster_tost(
                _ep_arr(f_arm, "corner_target_full_tv"),
                _ep_arr(
                    "complement_factual_perm_falsifier_control", "corner_target_full_tv"
                ),
                blks_sub,
                delta=0.050,
                higher_is_better=False,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 8,
            )
            ni_diff = cluster_bootstrap_ci(
                _ep_arr(f_arm, "corner_target_full_tv")
                - _ep_arr("same_packet_poly2_merged_lora_r4", "corner_target_full_tv"),
                blks_sub,
                seed=bootstrap_seed + 1000 + seed_off * 20 + 9,
            )

            g1 = bool(
                ct_ci["ucb_95_one_sided"] <= 0.055
                and wa_ci["ucb_95_one_sided"] <= 0.060
                and wc_ci["ucb_95_one_sided"] <= 0.060
            )
            g2 = bool(ft_ci["ucb_95_one_sided"] <= 0.055)
            g3 = bool(
                cp_ci["ucb_95_one_sided"] <= 0.040
                and fd_ci["ucb_95_one_sided"] <= 0.030
                and ua_ci["ucb_95_one_sided"] <= 0.030
            )
            g4 = bool(fp_ci["ucb_95_one_sided"] <= 0.040)
            g5 = bool(
                cfd_ci["ucb_95_one_sided"] <= 0.035
                and cfs_ci["lcb_95"] >= 0.70
                and cfs_ci["ucb_95"] <= 1.30
            )
            g6 = bool(
                t_ax["verdict"] == "SUPERIOR"
                and t_so["verdict"] == "SUPERIOR"
                and t_ps["verdict"] == "SUPERIOR"
                and t_so_cf["verdict"] == "SUPERIOR"
                and t_ps_cf["verdict"] == "SUPERIOR"
            )
            g7 = bool(
                t_unp["verdict"] == "SUPERIOR"
                and ni_diff["ucb_95_one_sided"] <= 0.015
            )
            g8 = bool(
                t_sw_ask["verdict"] == "SUPERIOR"
                and t_sw_comp["verdict"] == "SUPERIOR"
            )
            g9 = bool(
                sib_c["passes_prereg_g9_command"]
                and sib_f["passes_prereg_g9_command"]
            )
            gates_vec = (g1, g2, g3, g4, g5, g6, g7, g8, g9)

            sib_c_ci = sib_c.get("paired_own_minus_swapped") or {
                "mean": 0.0,
                "lcb_95": -1.0,
            }
            sib_f_ci = sib_f.get("paired_own_minus_swapped") or {
                "mean": 0.0,
                "lcb_95": -1.0,
            }
            row_rec = {
                "split": prepared_ctx["split_name"],
                "scope": scope_nm,
                "arm": f_arm,
                "n_episodes": len(ep_idx),
                "corner_target_tv": round(float(ct_ci["mean"]), 6),
                "corner_target_tv_ucb95": round(float(ct_ci["ucb_95_one_sided"]), 6),
                "flip_target_tv": round(float(ft_ci["mean"]), 6),
                "flip_target_tv_ucb95": round(float(ft_ci["ucb_95_one_sided"]), 6),
                "corner_hybrid_prot_tv": round(float(cp_ci["mean"]), 6),
                "corner_hybrid_prot_tv_ucb95": round(
                    float(cp_ci["ucb_95_one_sided"]), 6
                ),
                "flip_prot_tv": round(float(fp_ci["mean"]), 6),
                "flip_prot_tv_ucb95": round(float(fp_ci["ucb_95_one_sided"]), 6),
                "cf_slope": round(float(cfs_ci["mean"]), 6),
                "g9_corner_mean": round(float(sib_c_ci["mean"]), 6),
                "g9_corner_lcb95": round(float(sib_c_ci["lcb_95"]), 6),
                "g9_flip_lcb95": round(float(sib_f_ci["lcb_95"]), 6),
                "compile_ms": round(float(np.mean(_ep_arr(f_arm, "compile_ms"))), 3),
                "stage1_dsib_surface_tv": round(
                    float(np.mean(_ep_arr(f_arm, "penc_surf_sib_vs_src_tv"))), 6
                ),
                "stage2_penc_realization_tv": round(
                    float(np.mean(_ep_arr(f_arm, "penc_real_gap_tv"))), 6
                ),
                "g1": g1,
                "g2": g2,
                "g3": g3,
                "g4": g4,
                "g5": g5,
                "g6": g6,
                "g7": g7,
                "g8": g8,
                "g9": g9,
                "gates_passed_count": int(sum(1 for g in gates_vec if g)),
                "all_9_gates_pass": bool(all(gates_vec)),
            }
            table_rows.append(row_rec)

            if (
                enforce_f0_dev_parity
                and prepared_ctx["split_name"] == "dev_val"
                and scope_nm == "pooled"
                and f_arm == "F0_frozen_primary_blend_head"
                and (
                    abs(row_rec["corner_target_tv"] - 0.091074) > 2e-6
                    or abs(row_rec["corner_hybrid_prot_tv"] - 0.115072) > 2e-6
                    or abs(row_rec["g9_corner_mean"] - 0.416166) > 2e-6
                )
            ):
                raise RuntimeError(
                    f"F0 dev_val parity mismatch vs published S1-R v1.2: {row_rec}"
                )

    out_res: dict[str, Any] = {
        "common_bootstrap_across_arms": common_bootstrap_across_arms,
        "bootstrap_seed": bootstrap_seed,
        "detected_dsib_precision_recall": detector_summary,
        "factorial_gate_table": table_rows,
    }
    if export_sufficient_statistics:
        fac_suff: dict[str, Any] = {}
        for f_arm in FACTORIAL_ARMS_ORDER:
            st_f = store[f_arm]
            arm_ct = np.asarray(st_f["corner_target_full_tv"], dtype=np.float64)
            arm_cfd = np.asarray(st_f["cf_delta_mae"], dtype=np.float64)

            c_own_l, c_swp_l, c_oms_l = [], [], []
            f_own_l, f_swp_l, f_oms_l = [], [], []
            for p_i, src_p in enumerate(prepared_ctx["src_pairs"]):
                _, co, cs, coms = _compute_pair_own_and_swapped_on_disagreements(
                    st_f["corner_pairs"][p_i], src_p
                )
                _, fo, fs, foms = _compute_pair_own_and_swapped_on_disagreements(
                    st_f["flip_pairs"][p_i], src_p
                )
                c_own_l.append(co)
                c_swp_l.append(cs)
                c_oms_l.append(coms)
                f_own_l.append(fo)
                f_swp_l.append(fs)
                f_oms_l.append(foms)

            fac_suff[f_arm] = {
                "per_episode": {
                    mk: [float(v) for v in st_f[mk]] for mk in metric_keys
                },
                "per_cf_pair": {
                    "pred_low_ask": [float(v) for v in st_f["cf_pred_low"]],
                    "pred_high_ask": [float(v) for v in st_f["cf_pred_high"]],
                    "pred_ask_delta": [float(v) for v in st_f["cf_pred_delta"]],
                    "cf_delta_mae": [float(v) for v in st_f["cf_delta_mae"]],
                    "cf_slope_ratio": [float(v) for v in st_f["cf_slope_ratio"]],
                },
                "paired_differences_for_g6_g8": {
                    "axes_only_minus_arm_corner_tv": (
                        np.asarray(store["axes_only"]["corner_target_full_tv"]) - arm_ct
                    ).tolist(),
                    "sign_only_minus_arm_corner_tv": (
                        np.asarray(
                            store["sign_only_weighted_median_opt_control"][
                                "corner_target_full_tv"
                            ]
                        )
                        - arm_ct
                    ).tolist(),
                    "nearest_snap_minus_arm_corner_tv": (
                        np.asarray(
                            store["public_fit_and_dev_nearest_snap_control"][
                                "corner_target_full_tv"
                            ]
                        )
                        - arm_ct
                    ).tolist(),
                    "sign_only_minus_arm_cf_delta_mae": (
                        np.asarray(
                            store["sign_only_weighted_median_opt_control"][
                                "cf_delta_mae"
                            ]
                        )
                        - arm_cfd
                    ).tolist(),
                    "nearest_snap_minus_arm_cf_delta_mae": (
                        np.asarray(
                            store["public_fit_and_dev_nearest_snap_control"][
                                "cf_delta_mae"
                            ]
                        )
                        - arm_cfd
                    ).tolist(),
                    "unpooled_192_minus_arm_corner_tv": (
                        np.asarray(
                            store["unpooled_192_degree2_poly_regime_e"][
                                "corner_target_full_tv"
                            ]
                        )
                        - arm_ct
                    ).tolist(),
                    "arm_minus_same_packet_poly2_lora_corner_tv": (
                        arm_ct
                        - np.asarray(
                            store["same_packet_poly2_merged_lora_r4"][
                                "corner_target_full_tv"
                            ]
                        )
                    ).tolist(),
                    "ask_swap_falsifier_minus_arm_corner_tv": (
                        np.asarray(
                            store["ask_subaction_swap_falsifier_control"][
                                "corner_target_full_tv"
                            ]
                        )
                        - arm_ct
                    ).tolist(),
                    "comp_perm_falsifier_minus_arm_corner_tv": (
                        np.asarray(
                            store["complement_factual_perm_falsifier_control"][
                                "corner_target_full_tv"
                            ]
                        )
                        - arm_ct
                    ).tolist(),
                },
                "per_sibling_pair_g9": {
                    "corner_own_agreement": c_own_l,
                    "corner_swapped_agreement": c_swp_l,
                    "corner_own_minus_swapped": c_oms_l,
                    "flip_own_agreement": f_own_l,
                    "flip_swapped_agreement": f_swp_l,
                    "flip_own_minus_swapped": f_oms_l,
                },
            }

        ctrl_suff = {
            c_arm: {
                "corner_target_full_tv": [
                    float(v) for v in store[c_arm]["corner_target_full_tv"]
                ],
                "cf_delta_mae": [float(v) for v in store[c_arm]["cf_delta_mae"]],
            }
            for c_arm in GATE_CONTROL_ARMS
        }
        out_res["gate_sufficient_statistics"] = {
            "split_name": prepared_ctx["split_name"],
            "bootstrap_seed": bootstrap_seed,
            "common_bootstrap_across_arms": common_bootstrap_across_arms,
            "support_floor": 100,
            "min_qualifying_pair_fraction": 0.50,
            "strict_g9_lcb_95_floor": 0.20,
            "episode_metadata": episode_metadata,
            "cf_pair_metadata": cf_pair_metadata,
            "sibling_pair_metadata": sibling_pair_metadata,
            "factorial_arms": fac_suff,
            "control_arms": ctrl_suff,
        }
    return out_res


def replay_prior_inc_3_gates_from_sidecar(
    sidecar_doc: dict[str, Any],
    split_name: str = "dev_val",
) -> dict[str, Any]:
    """Pure-CPU `<1s` replay of all `Prior-Inc-3` gate decisions from sidecar JSON."""
    p3_side = sidecar_doc["prior_inc_3_v1_1"]
    suff = p3_side[f"{split_name}_gate_sufficient_statistics"]
    expected_table = p3_side[
        f"{split_name}_factorial_evaluation_common_bootstrap"
    ]["factorial_gate_table"]

    bootstrap_seed = int(suff["bootstrap_seed"])
    common_boot = bool(suff.get("common_bootstrap_across_arms", True))
    support_floor = int(suff.get("support_floor", 100))
    strict_g9_floor = float(suff.get("strict_g9_lcb_95_floor", 0.20))

    ep_meta = suff["episode_metadata"]
    cf_meta = suff["cf_pair_metadata"]
    pr_meta = suff["sibling_pair_metadata"]
    fac_arms = suff["factorial_arms"]
    ctrl_arms = suff["control_arms"]

    archs_present = sorted({str(m["arch_id"]) for m in ep_meta})
    scopes_to_score = [*archs_present, "pooled"]
    replayed_rows: list[dict[str, Any]] = []
    boot_idx_cache: dict[tuple[int, int], np.ndarray] = {}

    def _fast_exact_cluster_bootstrap_ci(
        values: list[float] | np.ndarray,
        cluster_ids: list[str],
        seed: int,
    ) -> dict[str, float]:
        vals = np.asarray(values, dtype=np.float64)
        uniq_clusters = sorted(set(cluster_ids))
        n_cl = len(uniq_clusters)
        cl_means = np.array(
            [
                float(
                    vals[[i for i, cid in enumerate(cluster_ids) if cid == uc]].mean()
                )
                for uc in uniq_clusters
            ],
            dtype=np.float64,
        )
        ck = (n_cl, int(seed))
        idx = boot_idx_cache.get(ck)
        if idx is None:
            idx = np.random.default_rng(int(seed)).integers(0, n_cl, size=(10000, n_cl))
            boot_idx_cache[ck] = idx
        boot_means = cl_means[idx].mean(axis=1)
        q25, q95, q975 = np.percentile(boot_means, [2.5, 95.0, 97.5])
        return {
            "mean": round(float(cl_means.mean()), 6),
            "lcb_95": round(float(q25), 6),
            "ucb_95": round(float(q975), 6),
            "ucb_95_one_sided": round(float(q95), 6),
        }

    for scope_nm in scopes_to_score:
        ep_idx = [
            i
            for i, m in enumerate(ep_meta)
            if scope_nm == "pooled" or str(m["arch_id"]) == scope_nm
        ]
        cf_idx = [
            i
            for i, m in enumerate(cf_meta)
            if scope_nm == "pooled" or str(m["arch_id"]) == scope_nm
        ]
        pr_idx = [
            i
            for i, m in enumerate(pr_meta)
            if scope_nm == "pooled" or str(m["arch_id"]) == scope_nm
        ]
        if not ep_idx or not cf_idx or not pr_idx:
            continue

        blks_sub = [str(ep_meta[i]["block_id"]) for i in ep_idx]
        cf_blks_sub = [str(cf_meta[i]["block_id"]) for i in cf_idx]

        for idx_f, f_arm in enumerate(FACTORIAL_ARMS_ORDER):
            seed_off = 0 if common_boot else idx_f
            arm_obj = fac_arms[f_arm]
            pe = arm_obj["per_episode"]
            pcf = arm_obj["per_cf_pair"]
            pdiff = arm_obj["paired_differences_for_g6_g8"]
            pg9 = arm_obj["per_sibling_pair_g9"]

            def _sub(vals: list[float], idxs: list[int]) -> np.ndarray:
                return np.asarray([vals[i] for i in idxs], dtype=np.float64)

            # Verify CF deltas/slopes & paired differences match control endpoints
            for j_cf in cf_idx:
                t_d = float(cf_meta[j_cf]["true_ask_delta"])
                p_d = float(pcf["pred_high_ask"][j_cf]) - float(
                    pcf["pred_low_ask"][j_cf]
                )
                if abs(p_d - float(pcf["pred_ask_delta"][j_cf])) > 1e-12:
                    raise ValueError(f"CF ask delta mismatch on {f_arm} pair {j_cf}")
                if abs(abs(p_d - t_d) - float(pcf["cf_delta_mae"][j_cf])) > 1e-12:
                    raise ValueError(f"CF delta MAE mismatch on {f_arm} pair {j_cf}")

            arm_ct_sub = _sub(pe["corner_target_full_tv"], ep_idx)
            arm_cfd_sub = _sub(pcf["cf_delta_mae"], cf_idx)
            chk_pairs = (
                (
                    _sub(pdiff["axes_only_minus_arm_corner_tv"], ep_idx),
                    _sub(ctrl_arms["axes_only"]["corner_target_full_tv"], ep_idx)
                    - arm_ct_sub,
                ),
                (
                    _sub(pdiff["sign_only_minus_arm_corner_tv"], ep_idx),
                    _sub(
                        ctrl_arms["sign_only_weighted_median_opt_control"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    )
                    - arm_ct_sub,
                ),
                (
                    _sub(pdiff["nearest_snap_minus_arm_corner_tv"], ep_idx),
                    _sub(
                        ctrl_arms["public_fit_and_dev_nearest_snap_control"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    )
                    - arm_ct_sub,
                ),
                (
                    _sub(pdiff["sign_only_minus_arm_cf_delta_mae"], cf_idx),
                    _sub(
                        ctrl_arms["sign_only_weighted_median_opt_control"][
                            "cf_delta_mae"
                        ],
                        cf_idx,
                    )
                    - arm_cfd_sub,
                ),
                (
                    _sub(pdiff["nearest_snap_minus_arm_cf_delta_mae"], cf_idx),
                    _sub(
                        ctrl_arms["public_fit_and_dev_nearest_snap_control"][
                            "cf_delta_mae"
                        ],
                        cf_idx,
                    )
                    - arm_cfd_sub,
                ),
                (
                    _sub(pdiff["unpooled_192_minus_arm_corner_tv"], ep_idx),
                    _sub(
                        ctrl_arms["unpooled_192_degree2_poly_regime_e"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    )
                    - arm_ct_sub,
                ),
                (
                    _sub(pdiff["arm_minus_same_packet_poly2_lora_corner_tv"], ep_idx),
                    arm_ct_sub
                    - _sub(
                        ctrl_arms["same_packet_poly2_merged_lora_r4"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    ),
                ),
                (
                    _sub(pdiff["ask_swap_falsifier_minus_arm_corner_tv"], ep_idx),
                    _sub(
                        ctrl_arms["ask_subaction_swap_falsifier_control"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    )
                    - arm_ct_sub,
                ),
                (
                    _sub(pdiff["comp_perm_falsifier_minus_arm_corner_tv"], ep_idx),
                    _sub(
                        ctrl_arms["complement_factual_perm_falsifier_control"][
                            "corner_target_full_tv"
                        ],
                        ep_idx,
                    )
                    - arm_ct_sub,
                ),
            )
            for lhs_d, rhs_d in chk_pairs:
                if float(np.max(np.abs(lhs_d - rhs_d))) > 1e-12:
                    raise ValueError(f"Paired endpoint diff mismatch on {f_arm}")

            ct_ci = _fast_exact_cluster_bootstrap_ci(
                arm_ct_sub, blks_sub, seed=bootstrap_seed + 110 + seed_off
            )
            wa_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["corner_within_ask_cond_tv"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 230 + seed_off,
            )
            wc_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["corner_within_comp_cond_tv"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 270 + seed_off,
            )
            cp_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["corner_protected_full_tv"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 310 + seed_off,
            )
            fd_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["corner_present_fact_top1_drop"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 350 + seed_off,
            )
            ua_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["corner_unnecessary_ask_increase"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 390 + seed_off,
            )
            ft_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["flip_target_full_tv"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 430 + seed_off,
            )
            fp_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pe["flip_protected_full_tv"], ep_idx),
                blks_sub,
                seed=bootstrap_seed + 470 + seed_off,
            )
            cfd_ci = _fast_exact_cluster_bootstrap_ci(
                arm_cfd_sub, cf_blks_sub, seed=bootstrap_seed + 510 + seed_off
            )
            cfs_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pcf["cf_slope_ratio"], cf_idx),
                cf_blks_sub,
                seed=bootstrap_seed + 550 + seed_off,
            )

            def _replay_g9_cmd(
                oms_all: list[float],
                cmd_seed: int,
                _pr_idx: list[int] = pr_idx,
            ) -> tuple[bool, dict[str, float]]:
                n_sched = len(_pr_idx)
                qual_vals: list[float] = []
                qual_blks: list[str] = []
                for p_i in _pr_idx:
                    if int(pr_meta[p_i]["source_disagreement_count"]) >= support_floor:
                        qual_vals.append(float(oms_all[p_i]))
                        qual_blks.append(str(pr_meta[p_i]["block_id"]))
                passes_cov = bool(n_sched > 0 and (2 * len(qual_vals) >= n_sched))
                if not qual_vals:
                    return False, {"mean": 0.0, "lcb_95": -1.0}
                ci_g9 = _fast_exact_cluster_bootstrap_ci(
                    qual_vals, qual_blks, seed=cmd_seed
                )
                passes_lcb = bool(float(ci_g9["lcb_95"]) > strict_g9_floor)
                return bool(passes_cov and passes_lcb), {
                    "mean": float(ci_g9["mean"]),
                    "lcb_95": float(ci_g9["lcb_95"]),
                }

            g9_c_ok, sib_c_ci = _replay_g9_cmd(
                pg9["corner_own_minus_swapped"], bootstrap_seed + 10 + seed_off
            )
            g9_f_ok, sib_f_ci = _replay_g9_cmd(
                pg9["flip_own_minus_swapped"], bootstrap_seed + 50 + seed_off
            )

            def _superior(
                diff_vec: np.ndarray,
                c_ids: list[str],
                margin: float,
                s_val: int,
            ) -> bool:
                ci_d = _fast_exact_cluster_bootstrap_ci(diff_vec, c_ids, seed=s_val)
                return bool(float(ci_d["lcb_95"]) > margin)

            s_base_tost = bootstrap_seed + 1000 + seed_off * 20
            g6 = bool(
                _superior(
                    _sub(pdiff["axes_only_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.015,
                    s_base_tost + 1,
                )
                and _superior(
                    _sub(pdiff["sign_only_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.015,
                    s_base_tost + 2,
                )
                and _superior(
                    _sub(pdiff["nearest_snap_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.015,
                    s_base_tost + 3,
                )
                and _superior(
                    _sub(pdiff["sign_only_minus_arm_cf_delta_mae"], cf_idx),
                    cf_blks_sub,
                    0.025,
                    s_base_tost + 4,
                )
                and _superior(
                    _sub(pdiff["nearest_snap_minus_arm_cf_delta_mae"], cf_idx),
                    cf_blks_sub,
                    0.025,
                    s_base_tost + 5,
                )
            )
            ni_ci = _fast_exact_cluster_bootstrap_ci(
                _sub(pdiff["arm_minus_same_packet_poly2_lora_corner_tv"], ep_idx),
                blks_sub,
                seed=s_base_tost + 9,
            )
            g7 = bool(
                _superior(
                    _sub(pdiff["unpooled_192_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.015,
                    s_base_tost + 6,
                )
                and float(ni_ci["ucb_95_one_sided"]) <= 0.015
            )
            g8 = bool(
                _superior(
                    _sub(pdiff["ask_swap_falsifier_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.050,
                    s_base_tost + 7,
                )
                and _superior(
                    _sub(pdiff["comp_perm_falsifier_minus_arm_corner_tv"], ep_idx),
                    blks_sub,
                    0.050,
                    s_base_tost + 8,
                )
            )
            g1 = bool(
                ct_ci["ucb_95_one_sided"] <= 0.055
                and wa_ci["ucb_95_one_sided"] <= 0.060
                and wc_ci["ucb_95_one_sided"] <= 0.060
            )
            g2 = bool(ft_ci["ucb_95_one_sided"] <= 0.055)
            g3 = bool(
                cp_ci["ucb_95_one_sided"] <= 0.040
                and fd_ci["ucb_95_one_sided"] <= 0.030
                and ua_ci["ucb_95_one_sided"] <= 0.030
            )
            g4 = bool(fp_ci["ucb_95_one_sided"] <= 0.040)
            g5 = bool(
                cfd_ci["ucb_95_one_sided"] <= 0.035
                and cfs_ci["lcb_95"] >= 0.70
                and cfs_ci["ucb_95"] <= 1.30
            )
            g9 = bool(g9_c_ok and g9_f_ok)
            gates_vec = (g1, g2, g3, g4, g5, g6, g7, g8, g9)

            replayed_rows.append(
                {
                    "split": split_name,
                    "scope": scope_nm,
                    "arm": f_arm,
                    "n_episodes": len(ep_idx),
                    "corner_target_tv": round(float(ct_ci["mean"]), 6),
                    "corner_target_tv_ucb95": round(
                        float(ct_ci["ucb_95_one_sided"]), 6
                    ),
                    "flip_target_tv": round(float(ft_ci["mean"]), 6),
                    "flip_target_tv_ucb95": round(float(ft_ci["ucb_95_one_sided"]), 6),
                    "corner_hybrid_prot_tv": round(float(cp_ci["mean"]), 6),
                    "corner_hybrid_prot_tv_ucb95": round(
                        float(cp_ci["ucb_95_one_sided"]), 6
                    ),
                    "flip_prot_tv": round(float(fp_ci["mean"]), 6),
                    "flip_prot_tv_ucb95": round(float(fp_ci["ucb_95_one_sided"]), 6),
                    "cf_slope": round(float(cfs_ci["mean"]), 6),
                    "g9_corner_mean": round(float(sib_c_ci["mean"]), 6),
                    "g9_corner_lcb95": round(float(sib_c_ci["lcb_95"]), 6),
                    "g9_flip_lcb95": round(float(sib_f_ci["lcb_95"]), 6),
                    "compile_ms": round(
                        float(np.mean(_sub(pe["compile_ms"], ep_idx))), 3
                    ),
                    "stage1_dsib_surface_tv": round(
                        float(np.mean(_sub(pe["penc_surf_sib_vs_src_tv"], ep_idx))), 6
                    ),
                    "stage2_penc_realization_tv": round(
                        float(np.mean(_sub(pe["penc_real_gap_tv"], ep_idx))), 6
                    ),
                    "g1": g1,
                    "g2": g2,
                    "g3": g3,
                    "g4": g4,
                    "g5": g5,
                    "g6": g6,
                    "g7": g7,
                    "g8": g8,
                    "g9": g9,
                    "gates_passed_count": int(sum(1 for g in gates_vec if g)),
                    "all_9_gates_pass": bool(all(gates_vec)),
                }
            )

    if replayed_rows != expected_table:
        raise RuntimeError(
            f"CPU replay mismatch vs sidecar table on split={split_name}!"
        )
    return {
        "split_name": split_name,
        "n_rows_replayed": len(replayed_rows),
        "n_gate_flags_replayed": 9 * len(replayed_rows),
        "exact_table_match": True,
        "replayed_rows": replayed_rows,
    }


# ---------------------------------------------------------------------------
# Prior-Inc-4: Continuous (D, R) Gauge Stress & Balanced LoRA Adapter Merging
# ---------------------------------------------------------------------------


def apply_continuous_dr_gauge_to_transformer(
    model: CSuiteTransformer,
    seed: int = 20261210,
    log_uniform_bounds: tuple[float, float] = (0.25, 4.0),
) -> tuple[CSuiteTransformer, dict[str, float]]:
    """Apply function-preserving ReLU diagonal `D` + per-head QK orthogonal `R` gauges."""
    gauged = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lo_ln, hi_ln = math.log(log_uniform_bounds[0]), math.log(log_uniform_bounds[1])

    orig_vec = torch.cat(
        [p.detach().to(torch.float64).cpu().reshape(-1) for p in model.parameters()]
    )

    with torch.no_grad():
        for blk in gauged.blocks:
            d_ff = int(blk.ff1.weight.shape[0])
            u_rand = torch.rand((d_ff,), generator=gen, dtype=torch.float64)
            scales = torch.exp(lo_ln + (hi_ln - lo_ln) * u_rand).to(
                device=blk.ff1.weight.device, dtype=torch.float64
            )
            w1_s, b1_s, w2_s = m2_tokenization_gauge.apply_relu_positive_rescaling(
                blk.ff1.weight.to(torch.float64),
                blk.ff1.bias.to(torch.float64),
                blk.ff2.weight.to(torch.float64),
                scales,
            )
            blk.ff1.weight.copy_(w1_s.to(blk.ff1.weight.dtype))
            blk.ff1.bias.copy_(b1_s.to(blk.ff1.bias.dtype))
            blk.ff2.weight.copy_(w2_s.to(blk.ff2.weight.dtype))

            d_mod = blk.d_model
            n_h = blk.n_heads
            h_dim = blk.head_dim
            qkv_w = blk.qkv.weight.to(torch.float64)
            qkv_b = blk.qkv.bias.to(torch.float64)
            qw, kw, vw = qkv_w[:d_mod].clone(), qkv_w[d_mod : 2 * d_mod].clone(), qkv_w[2 * d_mod :].clone()
            qb, kb, vb = qkv_b[:d_mod].clone(), qkv_b[d_mod : 2 * d_mod].clone(), qkv_b[2 * d_mod :].clone()

            for h_idx in range(n_h):
                sl = slice(h_idx * h_dim, (h_idx + 1) * h_dim)
                q_orth, r_tri = torch.linalg.qr(
                    torch.randn((h_dim, h_dim), generator=gen, dtype=torch.float64)
                )
                diag_sgn = torch.sign(torch.diag(r_tri))
                diag_sgn = torch.where(diag_sgn == 0, torch.ones_like(diag_sgn), diag_sgn)
                rot_r = (q_orth * diag_sgn.unsqueeze(0)).to(qkv_w.device)
                qw_h, kw_h = m2_tokenization_gauge.apply_qk_orthogonal_gauge(
                    qw[sl], kw[sl], rot_r
                )
                qb_h, kb_h = m2_tokenization_gauge.apply_qk_orthogonal_gauge(
                    qb[sl].unsqueeze(1), kb[sl].unsqueeze(1), rot_r
                )
                qw[sl], kw[sl] = qw_h, kw_h
                qb[sl], kb[sl] = qb_h.squeeze(1), kb_h.squeeze(1)

            blk.qkv.weight.copy_(
                torch.cat([qw, kw, vw], dim=0).to(blk.qkv.weight.dtype)
            )
            blk.qkv.bias.copy_(torch.cat([qb, kb, vb], dim=0).to(blk.qkv.bias.dtype))

    gauged_vec = torch.cat(
        [p.detach().to(torch.float64).cpu().reshape(-1) for p in gauged.parameters()]
    )
    rel_param_drift = float(
        (torch.linalg.norm(gauged_vec - orig_vec) / torch.linalg.norm(orig_vec)).item()
    )
    gauged.eval()
    return gauged, {"raw_param_rel_frobenius_drift": rel_param_drift}


def canonicalize_transformer_ffn_relu_balance(
    model: CSuiteTransformer,
) -> CSuiteTransformer:
    """Apply `canonical_balanced_relu_pair` across all Transformer FFN blocks."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for blk in out.blocks:
            w1_c, b1_c, w2_c = m2_tokenization_gauge.canonical_balanced_relu_pair(
                blk.ff1.weight.to(torch.float64),
                blk.ff1.bias.to(torch.float64),
                blk.ff2.weight.to(torch.float64),
            )
            blk.ff1.weight.copy_(w1_c.to(blk.ff1.weight.dtype))
            blk.ff1.bias.copy_(b1_c.to(blk.ff1.bias.dtype))
            blk.ff2.weight.copy_(w2_c.to(blk.ff2.weight.dtype))
    out.eval()
    return out


def fit_rank_r_lora_adapter_factors(
    source_model: nn.Module,
    x_adapt: torch.Tensor,
    p_target_adapt: torch.Tensor,
    lora_rank: int = 4,
    steps: int = 24,
    lr: float = 3e-3,
    seed: int = 20261210,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Fit rank-`r` `(B, A)` LoRA factors across all non-embedding 2D matrices."""
    device = x_adapt.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    work = copy.deepcopy(source_model).to(device)
    work.train()
    for p in work.parameters():
        p.requires_grad_(False)

    specs: list[tuple[str, nn.Module, str, torch.Tensor, nn.Parameter, nn.Parameter]] = []
    for mod_name, mod in work.named_modules():
        if isinstance(mod, nn.Embedding):
            continue
        for attr_name, param in list(mod.named_parameters(recurse=False)):
            full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
            if param.ndim == 2 and min(param.shape) >= 8 and "emb" not in full_name:
                out_f, in_f = param.shape
                w0 = param.detach().clone()
                a_init = torch.randn(
                    (lora_rank, in_f), generator=gen, dtype=torch.float32
                ) * (1.0 / math.sqrt(float(in_f)))
                a_p = nn.Parameter(a_init.to(device))
                b_p = nn.Parameter(torch.zeros((out_f, lora_rank), device=device))
                delattr(mod, attr_name)
                specs.append((full_name, mod, attr_name, w0, a_p, b_p))

    opt = torch.optim.AdamW(
        [p for (_, _, _, _, a_p, b_p) in specs for p in (a_p, b_p)],
        lr=lr,
        weight_decay=1e-4,
    )

    def _bind() -> None:
        gru_mods: set[nn.GRU] = set()
        for _, mod, attr_n, w0, a_p, b_p in specs:
            setattr(mod, attr_n, (w0 + (b_p @ a_p)).contiguous())
            if isinstance(mod, nn.GRU):
                gru_mods.add(mod)
        for gm in gru_mods:
            gm._flat_weights = [  # type: ignore[attr-defined]
                getattr(gm, wn) if hasattr(gm, wn) else None
                for wn in gm._flat_weights_names  # type: ignore[attr-defined]
            ]

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _bind()
        logits = work(x_adapt).float()
        loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        loss.backward()
        opt.step()

    out_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for full_name, _, _, _, a_p, b_p in specs:
        dw = (b_p.detach() @ a_p.detach()).to(torch.float64)
        b_bal, a_bal, _ = m5_compilation_engine.compile_balanced_lora_from_update(
            dw, rank=lora_rank
        )
        out_factors[full_name] = (b_bal, a_bal)
    return out_factors


def materialize_model_with_lora_deltas(
    source_model: nn.Module,
    arch_id: str,
    deltas_by_name: dict[str, torch.Tensor],
    x_check: torch.Tensor,
) -> nn.Module:
    """Merge 2D weight updates into a standalone native model (`0` runtime hooks)."""
    work = copy.deepcopy(source_model).to(x_check.device)
    for p_name, dw in deltas_by_name.items():
        cur_p = dict(work.named_parameters())[p_name]
        _set_model_parameter_by_name(
            work, p_name, cur_p.detach().to(torch.float64) + dw.to(torch.float64)
        )
    reloaded, _ = verify_s_standalone_native_save_reload(work, arch_id, x_check[:16])
    return reloaded


def _sample_invertible_lora_gauge_g(
    rank: int,
    gen: torch.Generator,
    device: torch.device,
    log_uniform_bounds: tuple[float, float] = (0.25, 4.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    lo_ln, hi_ln = math.log(log_uniform_bounds[0]), math.log(log_uniform_bounds[1])
    u_s = torch.rand((rank,), generator=gen, dtype=torch.float64)
    scales = torch.exp(lo_ln + (hi_ln - lo_ln) * u_s)
    q1, _ = torch.linalg.qr(
        torch.randn((rank, rank), generator=gen, dtype=torch.float64)
    )
    q2, _ = torch.linalg.qr(
        torch.randn((rank, rank), generator=gen, dtype=torch.float64)
    )
    g_mat = (q1 * scales.unsqueeze(0)) @ q2.T
    g_inv = (q2 * (1.0 / scales).unsqueeze(0)) @ q1.T
    return g_mat.to(device), g_inv.to(device)


def run_prior_inc_4b_lora_gauge_merging(
    dev_ctx: dict[str, Any],
    lora_steps: int = 24,
) -> dict[str, Any]:
    """Evaluate rank-4 LoRA gauge `B' = B G, A' = G^-1 A` merging on `dev_val` sources."""
    x_penc = dev_ctx["x_penc"]
    x_eval = dev_ctx["x_eval"]
    eval_seqs = dev_ctx["eval_seqs"]
    device = x_penc.device

    sub_eval = classify_s_c1e_subdomain(eval_seqs)
    m_j_ev = sub_eval == 0
    m_sib_ev = sub_eval == 3
    m_pres_all_ev = (sub_eval == 2) | m_sib_ev

    distinct_eps: list[dict[str, Any]] = []
    for blk in dev_ctx["blocks_prepared"]:
        for ep_pair in blk["pairs_prepared"]:
            for ep in ep_pair:
                if not _is_duplicate_high_source_twin(str(ep["sc"]["subject_id"])):
                    distinct_eps.append(ep)

    lora_merge_acc: dict[tuple[str, str], list[dict[str, float | None]]] = {}
    gen_g = torch.Generator(device="cpu").manual_seed(20261299)
    min_rel_sv_gap = math.inf
    n_mat_checked = 0

    for idx_e, ep in enumerate(distinct_eps):
        aid = str(ep["arch_id"])
        mc = ep["mc"]
        sev = ep["sev"]
        gt_c = ep["gt_ev_c"]
        prot_ref_c = gt_c.copy()
        prot_ref_c[m_sib_ev] = sev[m_sib_ev]

        pt_c_f1a = ep["pt_blend_c"].copy()
        m_sib_hat = ep["blind_masks"]["m_sib_hat"]
        pt_c_f1a[m_sib_hat] = ep["pre_penc"][m_sib_hat]
        p_tgt_t = torch.from_numpy(pt_c_f1a).float().to(device)

        base_factors = fit_rank_r_lora_adapter_factors(
            mc,
            x_penc,
            p_tgt_t,
            lora_rank=4,
            steps=lora_steps,
            seed=int(ep["sc"]["lineage_seed"]) + 401 + idx_e,
        )

        # Build gauge-skewed twin adapter B' = B G, A' = G^-1 A (identical B'A' == BA!)
        skewed_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        naive_deltas: dict[str, torch.Tensor] = {}
        elem_deltas: dict[str, torch.Tensor] = {}
        balanced_deltas: dict[str, torch.Tensor] = {}
        exact_deltas: dict[str, torch.Tensor] = {}

        naive_num_sq = 0.0
        elem_num_sq = 0.0
        bal_num_sq = 0.0
        true_den_sq = 0.0

        for p_name, (b_mat, a_mat) in base_factors.items():
            r_eff = int(b_mat.shape[1])
            g_mat, g_inv = _sample_invertible_lora_gauge_g(r_eff, gen_g, device)
            b_skew = b_mat @ g_mat
            a_skew = g_inv @ a_mat
            skewed_factors[p_name] = (b_skew, a_skew)

            true_dw = b_mat @ a_mat
            skew_dw = b_skew @ a_skew
            exact_deltas[p_name] = true_dw

            # 1. Naive unbalanced factor averaging: (0.5*(B + B')) @ (0.5*(A + A'))
            dw_naive = (0.5 * (b_mat + b_skew)) @ (0.5 * (a_mat + a_skew))
            naive_deltas[p_name] = dw_naive

            # 2. Elementary full-matrix delta mean: 0.5*(B_1 A_1 + B_2 A_2) (no SVD!)
            dw_elem = 0.5 * (true_dw + skew_dw)
            elem_deltas[p_name] = dw_elem

            # 3. Canonical balanced LoRA factor averaging (AA^T = B^T B + sign anchor)
            b_c1, a_c1, s_c1 = m2_tokenization_gauge.canonical_balanced_lora_factors(
                true_dw, rank=r_eff
            )
            b_c2, a_c2, _ = m2_tokenization_gauge.canonical_balanced_lora_factors(
                skew_dw, rank=r_eff
            )
            if int(s_c1.numel()) >= 2:
                s0 = max(float(s_c1[0].item()), 1e-12)
                gaps = (s_c1[:-1] - s_c1[1:]) / s0
                min_rel_sv_gap = min(min_rel_sv_gap, float(gaps.min().item()))
                n_mat_checked += 1

            dw_bal = (0.5 * (b_c1 + b_c2)) @ (0.5 * (a_c1 + a_c2))
            balanced_deltas[p_name] = dw_bal

            naive_num_sq += float(((dw_naive - true_dw) ** 2).sum().item())
            elem_num_sq += float(((dw_elem - true_dw) ** 2).sum().item())
            bal_num_sq += float(((dw_bal - true_dw) ** 2).sum().item())
            true_den_sq += float((true_dw * true_dw).sum().item())

        rel_err_naive = math.sqrt(naive_num_sq / max(true_den_sq, 1e-24))
        rel_err_elem = math.sqrt(elem_num_sq / max(true_den_sq, 1e-24))
        rel_err_bal = math.sqrt(bal_num_sq / max(true_den_sq, 1e-24))

        m_true1 = materialize_model_with_lora_deltas(mc, aid, exact_deltas, x_penc)
        m_true2 = materialize_model_with_lora_deltas(
            mc,
            aid,
            {k: b_s @ a_s for k, (b_s, a_s) in skewed_factors.items()},
            x_penc,
        )
        m_naive = materialize_model_with_lora_deltas(mc, aid, naive_deltas, x_penc)
        m_elem = materialize_model_with_lora_deltas(mc, aid, elem_deltas, x_penc)
        m_bal = materialize_model_with_lora_deltas(mc, aid, balanced_deltas, x_penc)

        with torch.no_grad():
            z_t1 = m_true1(x_eval).to(torch.float64)
            z_t2 = m_true2(x_eval).to(torch.float64)
            p_true = F.softmax(z_t1, dim=-1)
            p_naive = F.softmax(m_naive(x_eval).to(torch.float64), dim=-1)
            p_elem = F.softmax(m_elem(x_eval).to(torch.float64), dim=-1)
            p_bal = F.softmax(m_bal(x_eval).to(torch.float64), dim=-1)
            p_func = F.softmax(0.5 * (z_t1 + z_t2), dim=-1)

        gt_c_j_t = torch.from_numpy(gt_c[m_j_ev]).to(
            device=device, dtype=torch.float64
        )
        prot_t = torch.from_numpy(prot_ref_c[m_pres_all_ev]).to(
            device=device, dtype=torch.float64
        )
        m_j_t = torch.from_numpy(m_j_ev).to(device=device, dtype=torch.bool)
        m_pres_t = torch.from_numpy(m_pres_all_ev).to(device=device, dtype=torch.bool)

        method_specs: tuple[tuple[str, float | None, torch.Tensor], ...] = (
            ("naive_unbalanced_factor_avg", rel_err_naive, p_naive),
            ("elementary_full_matrix_delta_avg", rel_err_elem, p_elem),
            ("canonical_balanced_lora_factors", rel_err_bal, p_bal),
            ("function_space_logit_composition", None, p_func),
        )
        for meth_nm, rel_w, p_out in method_specs:
            rec_m: dict[str, float | None] = {
                "weight_merge_rel_frob_err": rel_w,
                "gauge_skew_policy_tv_drift": m8_scaling_metrology.full_total_variation(
                    p_true, p_out
                ),
                "gauge_skew_policy_kl_nats": m8_scaling_metrology.forward_kl_nats(
                    p_true, p_out
                ),
                "corner_target_kl_nats": m8_scaling_metrology.forward_kl_nats(
                    gt_c_j_t, p_out[m_j_t]
                ),
                "corner_target_tv": m8_scaling_metrology.full_total_variation(
                    gt_c_j_t, p_out[m_j_t]
                ),
                "corner_hybrid_prot_tv": m8_scaling_metrology.full_total_variation(
                    prot_t, p_out[m_pres_t]
                ),
            }
            lora_merge_acc.setdefault((aid, meth_nm), []).append(rec_m)
            lora_merge_acc.setdefault(("pooled", meth_nm), []).append(rec_m)

    lora_merge_table: list[dict[str, Any]] = []
    archs_present = sorted({str(e["arch_id"]) for e in distinct_eps})
    for scope_nm in (*archs_present, "pooled"):
        for meth_nm in (
            "naive_unbalanced_factor_avg",
            "elementary_full_matrix_delta_avg",
            "canonical_balanced_lora_factors",
            "function_space_logit_composition",
        ):
            rows_m = lora_merge_acc.get((scope_nm, meth_nm), [])
            if not rows_m:
                continue
            w_vals = [
                float(r["weight_merge_rel_frob_err"])
                for r in rows_m
                if r["weight_merge_rel_frob_err"] is not None
            ]
            w_mean: float | None = (
                round(float(np.mean(w_vals)), 6) if w_vals else None
            )
            lora_merge_table.append(
                {
                    "scope": scope_nm,
                    "merge_method": meth_nm,
                    "n_distinct_sources": len(rows_m),
                    "weight_merge_rel_frob_err": w_mean,
                    "gauge_skew_policy_tv_drift": round(
                        float(
                            np.mean(
                                [
                                    float(r["gauge_skew_policy_tv_drift"] or 0.0)
                                    for r in rows_m
                                ]
                            )
                        ),
                        6,
                    ),
                    "gauge_skew_policy_kl_nats": round(
                        float(
                            np.mean(
                                [
                                    float(r["gauge_skew_policy_kl_nats"] or 0.0)
                                    for r in rows_m
                                ]
                            )
                        ),
                        6,
                    ),
                    "corner_target_kl_nats": round(
                        float(
                            np.mean(
                                [float(r["corner_target_kl_nats"] or 0.0) for r in rows_m]
                            )
                        ),
                        6,
                    ),
                    "corner_target_tv": round(
                        float(
                            np.mean([float(r["corner_target_tv"] or 0.0) for r in rows_m])
                        ),
                        6,
                    ),
                    "corner_hybrid_prot_tv": round(
                        float(
                            np.mean(
                                [float(r["corner_hybrid_prot_tv"] or 0.0) for r in rows_m]
                            )
                        ),
                        6,
                    ),
                }
            )

    clean_gap = 0.0 if not math.isfinite(min_rel_sv_gap) else min_rel_sv_gap
    return {
        "lora_gauge_merging_table": lora_merge_table,
        "lora_gauge_merging_scope_and_spectrum_metadata": {
            "adapter_pair_protocol": (
                "one_fitted_rank4_adapter_plus_one_gauge_equivalent_BG_GinvA_copy_"
                "per_distinct_dev_val_boundary_source"
            ),
            "n_distinct_dev_val_boundary_sources": len(distinct_eps),
            "n_adapter_matrices_checked_for_sv_gap": n_mat_checked,
            "min_rel_singular_value_gap": round(clean_gap, 8),
            "all_tested_spectra_strictly_distinct": bool(clean_gap > 1e-6),
            "svd_sign_anchor_scope": (
                "Deterministic largest-magnitude left-singular-vector sign anchoring "
                "is unique on tested distinct-singular-value spectra; repeated singular "
                "values carry an O(m) rotational degeneracy."
            ),
            "function_space_weight_metric_note": (
                "function_space_logit_composition emits no single merged weight matrix, "
                "so weight_merge_rel_frob_err is None (null in JSON, N/A in Table 4B)."
            ),
            "elementary_full_update_vs_factor_space_note": (
                "elementary_full_matrix_delta_avg computes 0.5*(B_1 A_1 + B_2 A_2) in "
                "full-matrix update space (achieving exact 0.000000 weight error on "
                "gauge-equivalent copies without SVD, at rank <= 2r on heterogeneous "
                "adapters), whereas canonical_balanced_lora_factors canonicalizes and "
                "averages directly in rank-r factor space."
            ),
        },
    }


def run_prior_inc_4_continuous_gauge_and_lora_merging(
    dev_ctx: dict[str, Any],
    tuned_params: dict[str, Any],
    lora_steps: int = 24,
) -> dict[str, Any]:
    """Run ``Prior-Inc-4`` `(D, R)` gauge blinding & balanced LoRA merging benchmarks."""
    x_penc = dev_ctx["x_penc"]
    x_eval = dev_ctx["x_eval"]
    device = x_penc.device

    # Collect distinct boundary source episodes (skip duplicate _src_high_* weights)
    distinct_eps: list[dict[str, Any]] = []
    for blk in dev_ctx["blocks_prepared"]:
        for ep_pair in blk["pairs_prepared"]:
            for ep in ep_pair:
                if not _is_duplicate_high_source_twin(str(ep["sc"]["subject_id"])):
                    distinct_eps.append(ep)

    # Part 4A: Continuous (D, R) gauge blinding on Transformer boundary sources
    dr_rows: list[dict[str, Any]] = []
    tf_eps = [e for e in distinct_eps if isinstance(e["mc"], CSuiteTransformer)]
    for idx_e, ep in enumerate(tf_eps):
        mc_tf = ep["mc"]
        assert isinstance(mc_tf, CSuiteTransformer)
        aid = str(ep["arch_id"])
        gauged_tf, g_meta = apply_continuous_dr_gauge_to_transformer(
            mc_tf, seed=20261250 + idx_e
        )

        # Verify clean functional invariance & FFN canonical ReLU balance recovery
        with torch.no_grad():
            p_clean_orig = F.softmax(mc_tf(x_eval).to(torch.float64), dim=-1)
            p_clean_gaug = F.softmax(gauged_tf(x_eval).to(torch.float64), dim=-1)
        clean_tv_drift = m8_scaling_metrology.full_total_variation(
            p_clean_orig, p_clean_gaug
        )

        c_orig = canonicalize_transformer_ffn_relu_balance(mc_tf)
        c_gaug = canonicalize_transformer_ffn_relu_balance(gauged_tf)
        ffn_canon_diffs: list[float] = []
        for b0, b1 in zip(c_orig.blocks, c_gaug.blocks, strict=True):
            n0 = float(torch.linalg.norm(b0.ff1.weight.to(torch.float64)).item())
            d1 = float(
                torch.linalg.norm(
                    b0.ff1.weight.to(torch.float64) - b1.ff1.weight.to(torch.float64)
                ).item()
            )
            ffn_canon_diffs.append(d1 / max(n0, 1e-12))

        pt_c_f1a = ep["pt_blend_c"].copy()
        m_sib_hat = ep["blind_masks"]["m_sib_hat"]
        pt_c_f1a[m_sib_hat] = ep["pre_penc"][m_sib_hat]
        f2_cfg = tuned_params["f2_selected_by_arch"][aid]
        f4_cfg = tuned_params["f4_selected_by_arch"][aid]
        sw = _build_subdomain_weight_tensor(ep["blind_masks"], f2_cfg, device)

        # 1. F2 dual-Gram head on original vs (D, R)-gauged
        ed_f2_orig = apply_subdomain_weighted_dual_gram_head_edit(
            mc_tf,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            feature_ridge=float(f2_cfg["feature_ridge"]),
        )
        ed_f2_gaug = apply_subdomain_weighted_dual_gram_head_edit(
            gauged_tf,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            feature_ridge=float(f2_cfg["feature_ridge"]),
        )

        # 2. Uncanonicalized F4 internal local-frame on original vs (D, R)-gauged
        ed_f4_raw_orig = apply_multilayer_local_frame_edit_f4(
            mc_tf,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            num_steps_k=int(f4_cfg["num_steps_k"]),
            rank=8,
            eta_lr=float(f4_cfg["eta_lr"]),
            feature_ridge_head=float(f2_cfg["feature_ridge"]),
        )
        ed_f4_raw_gaug = apply_multilayer_local_frame_edit_f4(
            gauged_tf,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            num_steps_k=int(f4_cfg["num_steps_k"]),
            rank=8,
            eta_lr=float(f4_cfg["eta_lr"]),
            feature_ridge_head=float(f2_cfg["feature_ridge"]),
        )

        # 3. Balanced-ReLU canonicalized F4 on original vs (D, R)-gauged
        ed_f4_bal_orig = apply_multilayer_local_frame_edit_f4(
            c_orig,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            num_steps_k=int(f4_cfg["num_steps_k"]),
            rank=8,
            eta_lr=float(f4_cfg["eta_lr"]),
            feature_ridge_head=float(f2_cfg["feature_ridge"]),
        )
        ed_f4_bal_gaug = apply_multilayer_local_frame_edit_f4(
            c_gaug,
            aid,
            x_penc,
            pt_c_f1a,
            sw,
            num_steps_k=int(f4_cfg["num_steps_k"]),
            rank=8,
            eta_lr=float(f4_cfg["eta_lr"]),
            feature_ridge_head=float(f2_cfg["feature_ridge"]),
        )

        with torch.no_grad():
            pf2_o = F.softmax(ed_f2_orig(x_eval).to(torch.float64), dim=-1)
            pf2_g = F.softmax(ed_f2_gaug(x_eval).to(torch.float64), dim=-1)
            pf4r_o = F.softmax(ed_f4_raw_orig(x_eval).to(torch.float64), dim=-1)
            pf4r_g = F.softmax(ed_f4_raw_gaug(x_eval).to(torch.float64), dim=-1)
            pf4b_o = F.softmax(ed_f4_bal_orig(x_eval).to(torch.float64), dim=-1)
            pf4b_g = F.softmax(ed_f4_bal_gaug(x_eval).to(torch.float64), dim=-1)

        dr_rows.append(
            {
                "subject_id": str(ep["sc"]["subject_id"]),
                "raw_param_rel_frob_drift": g_meta["raw_param_rel_frobenius_drift"],
                "clean_output_tv_drift": clean_tv_drift,
                "canonical_relu_ffn_rel_recovery_err": float(np.mean(ffn_canon_diffs)),
                "f2_dual_gram_post_edit_tv_drift": (
                    m8_scaling_metrology.full_total_variation(pf2_o, pf2_g)
                ),
                "f4_uncanonicalized_post_edit_tv_drift": (
                    m8_scaling_metrology.full_total_variation(pf4r_o, pf4r_g)
                ),
                "f4_balanced_relu_canonical_post_edit_tv_drift": (
                    m8_scaling_metrology.full_total_variation(pf4b_o, pf4b_g)
                ),
            }
        )

    dr_summary = {
        "n_transformer_checkpoints": len(dr_rows),
        "raw_param_rel_frob_drift_mean": round(
            float(np.mean([r["raw_param_rel_frob_drift"] for r in dr_rows]))
            if dr_rows
            else 0.0,
            6,
        ),
        "clean_output_tv_drift_max": round(
            float(np.max([r["clean_output_tv_drift"] for r in dr_rows]))
            if dr_rows
            else 0.0,
            8,
        ),
        "canonical_relu_ffn_rel_recovery_err_max": round(
            float(
                np.max([r["canonical_relu_ffn_rel_recovery_err"] for r in dr_rows])
            )
            if dr_rows
            else 0.0,
            8,
        ),
        "f2_dual_gram_post_edit_tv_drift_mean": round(
            float(np.mean([r["f2_dual_gram_post_edit_tv_drift"] for r in dr_rows]))
            if dr_rows
            else 0.0,
            8,
        ),
        "f4_uncanonicalized_post_edit_tv_drift_mean": round(
            float(
                np.mean(
                    [r["f4_uncanonicalized_post_edit_tv_drift"] for r in dr_rows]
                )
            )
            if dr_rows
            else 0.0,
            6,
        ),
        "f4_balanced_relu_canonical_post_edit_tv_drift_mean": round(
            float(
                np.mean(
                    [
                        r["f4_balanced_relu_canonical_post_edit_tv_drift"]
                        for r in dr_rows
                    ]
                )
            )
            if dr_rows
            else 0.0,
            8,
        ),
    }

    part_4b = run_prior_inc_4b_lora_gauge_merging(dev_ctx, lora_steps=lora_steps)
    return {
        "continuous_dr_gauge_transformer_summary": dr_summary,
        "continuous_dr_gauge_per_checkpoint": dr_rows,
        **part_4b,
    }


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & 100% Programmatic JSON-Bound Markdown Report
# ---------------------------------------------------------------------------


def run_full_prior_inc_1_to_4_s1r_suite(
    ckpt_root: Path,
    manifest: dict[str, Any] | None = None,
    pools: dict[str, Any] | None = None,
    expected_150slot_sha256: str | None = PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
    device: str = "cuda",
    direct_steps: int = 32,
    lora_gauge_steps: int = 24,
    enforce_f0_dev_parity: bool = True,
) -> dict[str, Any]:
    """Execute controlled `Prior-Inc-1..4` sweeps on verified `S1-R v1.2` checkpoints."""
    t_start = time.perf_counter()
    cohort = verify_and_index_s1r_public_cohort(
        ckpt_root=ckpt_root,
        manifest=manifest,
        pools=pools,
        expected_150slot_sha256=expected_150slot_sha256,
    )
    live_pools = cohort["pools"]
    live_manifest = cohort["manifest"]
    distinct_subs = cohort["distinct_subjects"]
    penc_seqs = live_pools["P_enc_seqs"]
    penc_unseen_seqs = live_pools["P_enc_unseen_seqs"]
    cal_fit_seqs = live_pools["X_cal_fit_seqs"]
    eval_seqs = live_pools["D_eval_dev_seqs"]

    t1 = time.perf_counter()
    p1 = run_prior_inc_1_tokenization_and_h_norm_sweep(
        distinct_subjects=distinct_subs,
        ckpt_root=ckpt_root,
        penc_seqs=penc_seqs,
        eval_seqs=eval_seqs,
        device=device,
        token_rank=8,
    )
    p1_sec = round(time.perf_counter() - t1, 3)

    t2 = time.perf_counter()
    p2 = run_prior_inc_2_sensing_and_anchor_bridge(
        distinct_subjects=distinct_subs,
        ckpt_root=ckpt_root,
        penc_seqs=penc_seqs,
        penc_unseen_seqs=penc_unseen_seqs,
        eval_seqs=eval_seqs,
        device=device,
    )
    p2_sec = round(time.perf_counter() - t2, 3)

    t3 = time.perf_counter()
    dev_t = torch.device(device)
    train_cal_ctx = _prepare_split_episode_contexts(
        "train_cal", live_manifest, ckpt_root, live_pools, eval_seqs, dev_t
    )
    dev_val_ctx = _prepare_split_episode_contexts(
        "dev_val", live_manifest, ckpt_root, live_pools, eval_seqs, dev_t
    )
    mri_dev = run_prior_inc_3_mri_diagnostics(dev_val_ctx)
    mri_cal = run_prior_inc_3_mri_diagnostics(train_cal_ctx)
    tuned = tune_f2_f3_f4_on_train_cal_x_cal_fit(
        train_cal_ctx, cal_fit_seqs, device=dev_t
    )
    fac_train_cal = score_factorial_arms_on_prepared_split(
        train_cal_ctx,
        tuned,
        direct_steps=direct_steps,
        enforce_f0_dev_parity=False,
    )
    fac_dev_val = score_factorial_arms_on_prepared_split(
        dev_val_ctx,
        tuned,
        direct_steps=direct_steps,
        enforce_f0_dev_parity=enforce_f0_dev_parity,
    )
    p3_sec = round(time.perf_counter() - t3, 3)

    t4 = time.perf_counter()
    p4 = run_prior_inc_4_continuous_gauge_and_lora_merging(
        dev_val_ctx, tuned, lora_steps=lora_gauge_steps
    )
    p4_sec = round(time.perf_counter() - t4, 3)

    return {
        "schema_version": "muat_prior_inc_1_to_4_s1r_comparability_v1",
        "study_id": "ablation_lane",
        "suite": "prior-inc-1-to-4-s1r",
        "scope_and_isolation": {
            "dev_volume_mounted_read_only": True,
            "sealed_or_vault_volumes_mounted": 0,
            "sealed_reserve_looks": 0,
            "verified_150slot_public_aggregate_sha256": cohort["aggregate_sha256"],
            "n_public_slots_verified": cohort["n_public_slots"],
            "n_distinct_checkpoints_verified": cohort["n_distinct_checkpoints"],
            "n_byte_identical_source_twin_pairs_verified": cohort[
                "n_verified_byte_identical_twin_pairs"
            ],
        },
        "suite_timings_sec": {
            "prior_inc_1_sec": p1_sec,
            "prior_inc_2_sec": p2_sec,
            "prior_inc_3_sec": p3_sec,
            "prior_inc_4_sec": p4_sec,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        },
        "prior_inc_1_m2_tokenization_and_h_norm": p1,
        "prior_inc_2_m1_m7_sensing_and_anchor_bridge": p2,
        "prior_inc_3_m3_m4_m5_obs025_mri_and_factorial": {
            "dev_val_pre_edit_mri": mri_dev,
            "train_cal_pre_edit_mri": mri_cal,
            "train_cal_only_hyperparameter_tuning": tuned,
            "train_cal_factorial_evaluation": fac_train_cal,
            "dev_val_factorial_evaluation": fac_dev_val,
        },
        "prior_inc_4_m2_m6_continuous_gauge_and_lora_merge": p4,
    }


def build_prior_inc_1_to_4_sidecar_v1_1(
    base_results_doc: dict[str, Any],
    base_receipt_sha256: str,
    ckpt_root: Path,
    manifest: dict[str, Any] | None = None,
    pools: dict[str, Any] | None = None,
    expected_150slot_sha256: str | None = PINNED_S1R_V1_2_150SLOT_AGGREGATE_SHA256,
    device: str = "cuda",
    direct_steps: int = 32,
    lora_gauge_steps: int = 24,
    enforce_f0_dev_parity: bool = True,
    modal_app_id: str = "",
) -> dict[str, Any]:
    """Emit hash-bound `v1.1` sidecar preserving `v1` receipt byte-identical."""
    t_start = time.perf_counter()
    cohort = verify_and_index_s1r_public_cohort(
        ckpt_root=ckpt_root,
        manifest=manifest,
        pools=pools,
        expected_150slot_sha256=expected_150slot_sha256,
    )
    live_pools = cohort["pools"]
    live_manifest = cohort["manifest"]
    distinct_subs = cohort["distinct_subjects"]
    penc_seqs = live_pools["P_enc_seqs"]
    penc_unseen_seqs = live_pools["P_enc_unseen_seqs"]
    eval_seqs = live_pools["D_eval_dev_seqs"]

    # 1. Suite 1: independent signed cross-covariance + rank-8 byte budgets
    t1 = time.perf_counter()
    p1_side = compute_prior_inc_1_sidecar_v1_1(
        distinct_subjects=distinct_subs,
        ckpt_root=ckpt_root,
        penc_seqs=penc_seqs,
        base_p1_doc=base_results_doc["prior_inc_1_m2_tokenization_and_h_norm"],
        device=device,
        token_rank=8,
    )
    p1_sec = round(time.perf_counter() - t1, 3)

    # 2. Suite 2: fold-strict DSProbe x_ref + 2-prompt scalar affine control + framing
    t2 = time.perf_counter()
    p2_side = run_prior_inc_2_sensing_and_anchor_bridge(
        distinct_subjects=distinct_subs,
        ckpt_root=ckpt_root,
        penc_seqs=penc_seqs,
        penc_unseen_seqs=penc_unseen_seqs,
        eval_seqs=eval_seqs,
        device=device,
    )
    base_p2_lookup = {
        (str(r["regime"]), str(r["predictor"])): r
        for r in base_results_doc["prior_inc_2_m1_m7_sensing_and_anchor_bridge"][
            "coordinate_prediction_table"
        ]
    }
    for row2 in p2_side["coordinate_prediction_table"]:
        key2 = (str(row2["regime"]), str(row2["predictor"]))
        if (
            key2 in base_p2_lookup
            and row2["predictor"] != "dsprobe_reference_delta_prob_ridge"
        ):
            b2 = base_p2_lookup[key2]
            if (
                abs(float(row2["uv_mse"]) - float(b2["uv_mse"])) > 1e-6
                or abs(float(row2["uv_r2"]) - float(b2["uv_r2"])) > 1e-6
            ):
                raise RuntimeError(f"Prior-Inc-2 parity drift on unchanged {key2}!")
    p2_sec = round(time.perf_counter() - t2, 3)

    # 3. Suite 3: operating F3 SVD diagnostics + common bootstrap draw + sufficient stats
    t3 = time.perf_counter()
    dev_t = torch.device(device)
    train_cal_ctx = _prepare_split_episode_contexts(
        "train_cal", live_manifest, ckpt_root, live_pools, eval_seqs, dev_t
    )
    dev_val_ctx = _prepare_split_episode_contexts(
        "dev_val", live_manifest, ckpt_root, live_pools, eval_seqs, dev_t
    )
    base_p3 = base_results_doc["prior_inc_3_m3_m4_m5_obs025_mri_and_factorial"]
    tuned = base_p3["train_cal_only_hyperparameter_tuning"]
    f3_op_dev = compute_f3_operating_subspace_diagnostics(dev_val_ctx, tuned)
    f3_op_cal = compute_f3_operating_subspace_diagnostics(train_cal_ctx, tuned)

    fac_cal_common = score_factorial_arms_on_prepared_split(
        train_cal_ctx,
        tuned,
        direct_steps=direct_steps,
        enforce_f0_dev_parity=False,
        common_bootstrap_across_arms=True,
        export_sufficient_statistics=True,
    )
    fac_dev_common = score_factorial_arms_on_prepared_split(
        dev_val_ctx,
        tuned,
        direct_steps=direct_steps,
        enforce_f0_dev_parity=enforce_f0_dev_parity,
        common_bootstrap_across_arms=True,
        export_sufficient_statistics=True,
    )

    # Verify deterministic point estimates match v1 receipt & F1a == F1b CIs match
    # whenever the blind D_sib detector matches the oracle mask (FP == 0, FN == 0)!
    for sp_key, fac_new_obj, old_tbl in (
        (
            "train_cal",
            fac_cal_common,
            base_p3["train_cal_factorial_evaluation"]["factorial_gate_table"],
        ),
        (
            "dev_val",
            fac_dev_common,
            base_p3["dev_val_factorial_evaluation"]["factorial_gate_table"],
        ),
    ):
        new_tbl = fac_new_obj["factorial_gate_table"]
        det_sp = fac_new_obj["detected_dsib_precision_recall"]
        exact_blind_oracle_match = (
            int(det_sp["false_positives"]) == 0
            and int(det_sp["false_negatives"]) == 0
        )
        old_by_sa = {(str(r["scope"]), str(r["arm"])): r for r in old_tbl}
        new_by_sa = {(str(r["scope"]), str(r["arm"])): r for r in new_tbl}
        for (sc_nm, arm_nm), nr in new_by_sa.items():
            orow = old_by_sa[(sc_nm, arm_nm)]
            for pt_col in (
                "corner_target_tv",
                "flip_target_tv",
                "corner_hybrid_prot_tv",
                "flip_prot_tv",
                "cf_slope",
                "g9_corner_mean",
                "stage1_dsib_surface_tv",
                "stage2_penc_realization_tv",
            ):
                if abs(float(nr[pt_col]) - float(orow[pt_col])) > 2e-6:
                    raise RuntimeError(
                        f"Point-estimate drift on {sp_key} {(sc_nm, arm_nm)} {pt_col}: "
                        f"{nr[pt_col]} vs {orow[pt_col]}"
                    )
        if exact_blind_oracle_match:
            for sc_nm in {str(r["scope"]) for r in new_tbl}:
                r_f1a = new_by_sa[
                    (sc_nm, "F1a_blind_style_support_dsib_anchored_blend_head")
                ]
                r_f1b = new_by_sa[(sc_nm, "F1b_oracle_dsib_mask_blend_head")]
                for ci_col in (
                    "corner_target_tv_ucb95",
                    "flip_target_tv_ucb95",
                    "corner_hybrid_prot_tv_ucb95",
                    "flip_prot_tv_ucb95",
                    "g9_corner_lcb95",
                    "g9_flip_lcb95",
                ):
                    if r_f1a[ci_col] != r_f1b[ci_col]:
                        raise RuntimeError(
                            f"Common bootstrap CI mismatch F1a vs F1b on {sp_key}/{sc_nm} "
                            f"{ci_col}: {r_f1a[ci_col]} != {r_f1b[ci_col]}"
                        )
    p3_sec = round(time.perf_counter() - t3, 3)

    # 4. Suite 4: Part 4B elementary_full_matrix_delta_avg + None/N/A function-space
    t4 = time.perf_counter()
    p4_side = run_prior_inc_4b_lora_gauge_merging(
        dev_val_ctx, lora_steps=lora_gauge_steps
    )
    base_p4_lookup = {
        (str(r["scope"]), str(r["merge_method"])): r
        for r in base_results_doc["prior_inc_4_m2_m6_continuous_gauge_and_lora_merge"][
            "lora_gauge_merging_table"
        ]
    }
    for row4 in p4_side["lora_gauge_merging_table"]:
        key4 = (str(row4["scope"]), str(row4["merge_method"]))
        if key4 in base_p4_lookup:
            b4 = base_p4_lookup[key4]
            for mcol in (
                "gauge_skew_policy_tv_drift",
                "gauge_skew_policy_kl_nats",
                "corner_target_kl_nats",
                "corner_target_tv",
                "corner_hybrid_prot_tv",
            ):
                if abs(float(row4[mcol]) - float(b4[mcol])) > 2e-6:
                    raise RuntimeError(f"Prior-Inc-4 parity drift on {key4} {mcol}!")
    p4_sec = round(time.perf_counter() - t4, 3)

    cal_suff = fac_cal_common.pop("gate_sufficient_statistics")
    dev_suff = fac_dev_common.pop("gate_sufficient_statistics")

    sidecar_doc: dict[str, Any] = {
        "schema_version": "muat_prior_inc_1_to_4_s1r_comparability_sidecar_v1_1",
        "study_id": "ablation_lane",
        "suite": "export-prior-inc-sidecar-v1-1",
        "modal_app_id": modal_app_id,
        "base_receipt_relpath": (
            "milestones/06_empirical_and_open_llms/"
            "prior_inc_1_to_4_comparability_results.json"
        ),
        "base_receipt_sha256": base_receipt_sha256,
        "scope_and_isolation": {
            "dev_volume_mounted_read_only": True,
            "sealed_or_vault_volumes_mounted": 0,
            "sealed_reserve_looks": 0,
            "verified_150slot_public_aggregate_sha256": cohort["aggregate_sha256"],
            "n_public_slots_verified": cohort["n_public_slots"],
            "n_distinct_checkpoints_verified": cohort["n_distinct_checkpoints"],
            "n_byte_identical_source_twin_pairs_verified": cohort[
                "n_verified_byte_identical_twin_pairs"
            ],
        },
        "sidecar_timings_sec": {
            "prior_inc_1_sidecar_sec": p1_sec,
            "prior_inc_2_sidecar_sec": p2_sec,
            "prior_inc_3_sidecar_sec": p3_sec,
            "prior_inc_4_sidecar_sec": p4_sec,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        },
        "prior_inc_1_v1_1": p1_side,
        "prior_inc_2_v1_1": p2_side,
        "prior_inc_3_v1_1": {
            "arm_intervention_taxonomy": FACTORIAL_ARM_INTERVENTION_TAXONOMY,
            "dev_val_f3_operating_subspace_diagnostics": f3_op_dev,
            "train_cal_f3_operating_subspace_diagnostics": f3_op_cal,
            "train_cal_factorial_evaluation_common_bootstrap": fac_cal_common,
            "dev_val_factorial_evaluation_common_bootstrap": fac_dev_common,
            "train_cal_gate_sufficient_statistics": cal_suff,
            "dev_val_gate_sufficient_statistics": dev_suff,
        },
        "prior_inc_4_v1_1": p4_side,
    }

    t_rep_dev = time.perf_counter()
    rep_dev = replay_prior_inc_3_gates_from_sidecar(sidecar_doc, split_name="dev_val")
    dev_rep_sec = round(time.perf_counter() - t_rep_dev, 4)
    t_rep_cal = time.perf_counter()
    rep_cal = replay_prior_inc_3_gates_from_sidecar(sidecar_doc, split_name="train_cal")
    cal_rep_sec = round(time.perf_counter() - t_rep_cal, 4)
    sidecar_doc["prior_inc_3_v1_1"]["cpu_sidecar_replay_verification"] = {
        "dev_val_gate_flags_replayed": rep_dev["n_gate_flags_replayed"],
        "dev_val_cpu_replay_elapsed_sec": dev_rep_sec,
        "train_cal_gate_flags_replayed": rep_cal["n_gate_flags_replayed"],
        "train_cal_cpu_replay_elapsed_sec": cal_rep_sec,
        "exact_table_match": bool(
            rep_dev["exact_table_match"] and rep_cal["exact_table_match"]
        ),
        "cpu_replay_elapsed_sec": round(dev_rep_sec + cal_rep_sec, 4),
    }
    return sidecar_doc


def render_and_verify_prior_inc_1_to_4_report(
    results_doc: dict[str, Any],
    json_receipt_sha256: str = "",
    sidecar_doc: dict[str, Any] | None = None,
    sidecar_sha256: str = "",
) -> str:
    """Render 100% JSON-bound `PRIOR_INC_1_TO_4_ABLATION_REPORT.md` & verify cells."""
    iso = results_doc["scope_and_isolation"]
    timings = results_doc["suite_timings_sec"]
    p1 = results_doc["prior_inc_1_m2_tokenization_and_h_norm"]
    p2 = results_doc["prior_inc_2_m1_m7_sensing_and_anchor_bridge"]
    p3 = results_doc["prior_inc_3_m3_m4_m5_obs025_mri_and_factorial"]
    p4 = results_doc["prior_inc_4_m2_m6_continuous_gauge_and_lora_merge"]

    if (
        sidecar_doc is not None
        and json_receipt_sha256
        and str(sidecar_doc.get("base_receipt_sha256", "")) != json_receipt_sha256
    ):
        raise ValueError(
            f"Sidecar base_receipt_sha256 {sidecar_doc.get('base_receipt_sha256')} "
            f"!= results_doc SHA-256 {json_receipt_sha256}"
        )

    # Table 1A: Prior-Inc-1 layout x chunk sweep (+ rank-8 byte budgets & signed cov)
    if sidecar_doc is not None:
        p1_s = sidecar_doc["prior_inc_1_v1_1"]
        p1_recs = p1_s["layout_chunk_budget_and_signed_cov_table"]
        p1_cols = [
            JsonBoundColumn("Arch", "arch_id", "`{}`"),
            JsonBoundColumn("Chunk c", "chunk_size"),
            JsonBoundColumn("Layout", "layout", "`{}`"),
            JsonBoundColumn("Tokens/Ckpt", "num_tokens_per_ckpt", "{:.1f}"),
            JsonBoundColumn("Fill Ratio", "valid_fill_ratio", "{:.4f}"),
            JsonBoundColumn("Retained Scalars", "retained_svd_factor_scalars"),
            JsonBoundColumn("FP32 Bytes", "retained_fp32_payload_bytes"),
            JsonBoundColumn("Raw Frob MSE", "raw_frobenius_mse_mean", "{:.6f}"),
            JsonBoundColumn("Full H-Norm MSE", "full_h_norm_mse_mean", "{:.6f}"),
            JsonBoundColumn("Abs Cross Cov", "cross_chunk_cov_abs_mse_mean", "{:.6f}"),
            JsonBoundColumn(
                "Signed Cross Cov", "cross_chunk_cov_signed_mse_mean", "{:.6f}"
            ),
            JsonBoundColumn("Eval KL (nats)", "downstream_eval_kl_nats_mean", "{:.6f}"),
            JsonBoundColumn("Eval TV", "downstream_eval_tv_mean", "{:.6f}"),
        ]
    else:
        p1_recs = p1["layout_chunk_summary_table"]
        p1_cols = [
            JsonBoundColumn("Arch", "arch_id", "`{}`"),
            JsonBoundColumn("Chunk c", "chunk_size"),
            JsonBoundColumn("Layout", "layout", "`{}`"),
            JsonBoundColumn("Tokens/Ckpt", "num_tokens_per_ckpt", "{:.1f}"),
            JsonBoundColumn("Fill Ratio", "valid_fill_ratio", "{:.4f}"),
            JsonBoundColumn("Raw Frob MSE", "raw_frobenius_mse_mean", "{:.6f}"),
            JsonBoundColumn("Full H-Norm MSE", "full_h_norm_mse_mean", "{:.6f}"),
            JsonBoundColumn(
                "Cross-Chunk Cov", "cross_chunk_cov_abs_mse_mean", "{:.6f}"
            ),
            JsonBoundColumn("Eval KL (nats)", "downstream_eval_kl_nats_mean", "{:.6f}"),
            JsonBoundColumn("Eval TV", "downstream_eval_tv_mean", "{:.6f}"),
        ]
    p1_md = render_json_bound_markdown_table(p1_recs, p1_cols)
    _ = verify_markdown_table_against_json(p1_md, p1_recs, p1_cols)

    # Table 1B: Prior-Inc-1 H-norm vs Frobenius correlation summary
    corr_map = p1["functional_kl_tracking_correlations"]
    corr_recs = [{"scope": k, **v} for k, v in corr_map.items()]
    p1_corr_cols = [
        JsonBoundColumn("Scope", "scope", "`{}`"),
        JsonBoundColumn("N Recons", "n_reconstructions"),
        JsonBoundColumn("H-Norm Linear R2", "h_norm_vs_kl_linear_r2", "{:.6f}"),
        JsonBoundColumn("Frob Linear R2", "frob_mse_vs_kl_linear_r2", "{:.6f}"),
        JsonBoundColumn("H-Norm Log10 R2", "h_norm_vs_kl_log10_r2", "{:.6f}"),
        JsonBoundColumn("Frob Log10 R2", "frob_mse_vs_kl_log10_r2", "{:.6f}"),
        JsonBoundColumn("H-Norm Spearman", "h_norm_vs_kl_spearman_rho", "{:.6f}"),
        JsonBoundColumn("Frob Spearman", "frob_mse_vs_kl_spearman_rho", "{:.6f}"),
    ]
    p1_corr_md = render_json_bound_markdown_table(corr_recs, p1_corr_cols)
    _ = verify_markdown_table_against_json(p1_corr_md, corr_recs, p1_corr_cols)

    # Table 1C: Prior-Inc-1 H-norm whitened vs Frobenius row tokens
    p1_w_recs = p1["h_norm_whitened_vs_frobenius_row_table"]
    p1_w_cols = [
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Chunk c", "chunk_size"),
        JsonBoundColumn("Frob Raw MSE", "frob_row_raw_mse", "{:.6f}"),
        JsonBoundColumn("H-Whitened Raw MSE", "h_whitened_row_raw_mse", "{:.6f}"),
        JsonBoundColumn("Frob Eval KL", "frob_row_eval_kl_nats", "{:.6f}"),
        JsonBoundColumn("H-Whitened Eval KL", "h_whitened_row_eval_kl_nats", "{:.6f}"),
        JsonBoundColumn("KL Gain Ratio", "kl_reduction_ratio", "{:.4f}x"),
    ]
    p1_w_md = render_json_bound_markdown_table(p1_w_recs, p1_w_cols)
    _ = verify_markdown_table_against_json(p1_w_md, p1_w_recs, p1_w_cols)

    # Table 2A: Prior-Inc-2 Coordinate predictors (fold-strict DSProbe + 2-prompt affine)
    p2_live = sidecar_doc["prior_inc_2_v1_1"] if sidecar_doc is not None else p2
    p2_c_recs = p2_live["coordinate_prediction_table"]
    has_access_col = bool(p2_c_recs and "access_regime" in p2_c_recs[0])
    p2_c_cols = [
        JsonBoundColumn("Transfer Regime", "regime", "`{}`"),
        JsonBoundColumn("Predictor", "predictor", "`{}`"),
        *(
            [JsonBoundColumn("Access Regime", "access_regime", "`{}`")]
            if has_access_col
            else []
        ),
        JsonBoundColumn("Train N", "n_train"),
        JsonBoundColumn("Eval N", "n_eval"),
        JsonBoundColumn("(u, v) MSE", "uv_mse", "{:.6f}"),
        JsonBoundColumn("(u, v) MAE", "uv_mae", "{:.6f}"),
        JsonBoundColumn("(u, v) R2", "uv_r2", "{:.6f}"),
    ]
    p2_c_md = render_json_bound_markdown_table(p2_c_recs, p2_c_cols)
    _ = verify_markdown_table_against_json(p2_c_md, p2_c_recs, p2_c_cols)

    # Table 2B: Prior-Inc-2 k-anchor Procrustes curve
    p2_k_recs = p2_live["k_anchor_procrustes_curve_table"]
    p2_k_cols = [
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Width d", "hidden_dim_d"),
        JsonBoundColumn("Anchors k", "num_anchors_k"),
        JsonBoundColumn("Pairs", "n_cross_lineage_pairs"),
        JsonBoundColumn("Anchor Rel Err", "anchor_fit_rel_error_mean", "{:.6f}"),
        JsonBoundColumn(
            "Unaligned Cosine", "unaligned_heldout_penult_cosine_mean", "{:.6f}"
        ),
        JsonBoundColumn(
            "Aligned Cosine", "aligned_heldout_penult_cosine_mean", "{:.6f}"
        ),
        JsonBoundColumn(
            "Unaligned Head Dist", "unaligned_head_weight_rel_frob_mean", "{:.6f}"
        ),
        JsonBoundColumn(
            "Aligned Head Dist", "aligned_head_weight_rel_frob_mean", "{:.6f}"
        ),
    ]
    p2_k_md = render_json_bound_markdown_table(p2_k_recs, p2_k_cols)
    _ = verify_markdown_table_against_json(p2_k_md, p2_k_recs, p2_k_cols)

    # Table 3A: Prior-Inc-3 M4 Pre-Edit MRI on dev_val (1e-6 SVD tolerance)
    mri_recs = p3["dev_val_pre_edit_mri"]["summary_table"]
    mri_cols = [
        JsonBoundColumn("Scope", "scope", "`{}`"),
        JsonBoundColumn("Eps", "n_episodes"),
        JsonBoundColumn("Width d", "hidden_dim_d", "{:.1f}"),
        JsonBoundColumn("rk(H_joint 48)", "rank_h_joint_48", "{:.2f}"),
        JsonBoundColumn("rk(H_pres 84)", "rank_h_pres_nonsib_84", "{:.2f}"),
        JsonBoundColumn("rk(H_sib 12)", "rank_h_sib_12", "{:.2f}"),
        JsonBoundColumn("rk(H_prot 96)", "rank_h_prot_96", "{:.2f}"),
        JsonBoundColumn("cos(J,Prot96)", "cos_max_joint_vs_prot96", "{:.6f}"),
        JsonBoundColumn("null(Prot96)", "nullspace_dim_after_prot96", "{:.2f}"),
        JsonBoundColumn("cos(J,Sib12)", "cos_max_joint_vs_sib12", "{:.6f}"),
        JsonBoundColumn("null(Sib12)", "nullspace_dim_after_sib12", "{:.2f}"),
        JsonBoundColumn("df_eff(192)", "dual_gram_192_effective_df", "{:.4f}"),
        JsonBoundColumn(
            "dY_perp Frob (F1a)", "all192_linear_head_perp_frob_f1a", "{:.4f}"
        ),
    ]
    mri_md = render_json_bound_markdown_table(mri_recs, mri_cols)
    _ = verify_markdown_table_against_json(mri_md, mri_recs, mri_cols)

    # Table 3A-Op: F3 actual operating svd_tol subspace & leakage diagnostics
    f3_op_md = ""
    if sidecar_doc is not None:
        f3_op_recs = sidecar_doc["prior_inc_3_v1_1"][
            "dev_val_f3_operating_subspace_diagnostics"
        ]["summary_table"]
        f3_op_cols = [
            JsonBoundColumn("Scope", "scope", "`{}`"),
            JsonBoundColumn("Eps", "n_episodes"),
            JsonBoundColumn("Width d", "hidden_dim_d", "{:.1f}"),
            JsonBoundColumn("Op svd_tol", "operating_svd_tol_label", "`{}`"),
            JsonBoundColumn(
                "Modes Mean (/12)", "operating_retained_sib_modes_mean", "{:.2f}"
            ),
            JsonBoundColumn("Modes Min", "operating_retained_sib_modes_min"),
            JsonBoundColumn("Modes Max", "operating_retained_sib_modes_max"),
            JsonBoundColumn("Op d_null Mean", "operating_d_null_mean", "{:.2f}"),
            JsonBoundColumn("Op d_null Min", "operating_d_null_min"),
            JsonBoundColumn("Op d_null Max", "operating_d_null_max"),
            JsonBoundColumn("Leakage Mean", "rel_sib_leakage_frob_mean", "{:.6f}"),
            JsonBoundColumn("Leakage Min", "rel_sib_leakage_frob_min", "{:.6f}"),
            JsonBoundColumn("Leakage Max", "rel_sib_leakage_frob_max", "{:.6f}"),
            JsonBoundColumn("Leakage Max (Sci)", "rel_sib_leakage_frob_max_sci", "`{}`"),
        ]
        f3_op_md = render_json_bound_markdown_table(f3_op_recs, f3_op_cols)
        _ = verify_markdown_table_against_json(f3_op_md, f3_op_recs, f3_op_cols)

    # Table 3C & 3D: Prior-Inc-3 F0..F5 Factorial on train_cal and dev_val
    fac_cols = [
        JsonBoundColumn("Scope", "scope", "`{}`"),
        JsonBoundColumn("Arm", "arm", "`{}`"),
        JsonBoundColumn("Corner TV", "corner_target_tv", "{:.6f}"),
        JsonBoundColumn("Flip TV", "flip_target_tv", "{:.6f}"),
        JsonBoundColumn("Corner Prot TV", "corner_hybrid_prot_tv", "{:.6f}"),
        JsonBoundColumn("Flip Prot TV", "flip_prot_tv", "{:.6f}"),
        JsonBoundColumn("CF Slope", "cf_slope", "{:.6f}"),
        JsonBoundColumn("g9 Corner Mean", "g9_corner_mean", "{:.6f}"),
        JsonBoundColumn("g9 Corner LCB95", "g9_corner_lcb95", "{:.6f}"),
        JsonBoundColumn("g9 Flip LCB95", "g9_flip_lcb95", "{:.6f}"),
        JsonBoundColumn("Compile ms", "compile_ms", "{:.3f}"),
        JsonBoundColumn("Gates (/9)", "gates_passed_count"),
        JsonBoundColumn("All 9 Pass", "all_9_gates_pass"),
    ]
    if sidecar_doc is not None:
        fac_cal_recs = sidecar_doc["prior_inc_3_v1_1"][
            "train_cal_factorial_evaluation_common_bootstrap"
        ]["factorial_gate_table"]
        fac_dev_recs = sidecar_doc["prior_inc_3_v1_1"][
            "dev_val_factorial_evaluation_common_bootstrap"
        ]["factorial_gate_table"]
    else:
        fac_cal_recs = p3["train_cal_factorial_evaluation"]["factorial_gate_table"]
        fac_dev_recs = p3["dev_val_factorial_evaluation"]["factorial_gate_table"]

    fac_cal_md = render_json_bound_markdown_table(fac_cal_recs, fac_cols)
    _ = verify_markdown_table_against_json(fac_cal_md, fac_cal_recs, fac_cols)

    fac_dev_md = render_json_bound_markdown_table(fac_dev_recs, fac_cols)
    _ = verify_markdown_table_against_json(fac_dev_md, fac_dev_recs, fac_cols)

    # Table 3E: Detailed UCB95 & Stage-1/Stage-2 breakdown on dev_val
    fac_ucb_cols = [
        JsonBoundColumn("Scope", "scope", "`{}`"),
        JsonBoundColumn("Arm", "arm", "`{}`"),
        JsonBoundColumn("Surf D_sib TV", "stage1_dsib_surface_tv", "{:.6f}"),
        JsonBoundColumn("Stage2 P_enc TV", "stage2_penc_realization_tv", "{:.6f}"),
        JsonBoundColumn("Corner UCB95", "corner_target_tv_ucb95", "{:.6f}"),
        JsonBoundColumn("Flip UCB95", "flip_target_tv_ucb95", "{:.6f}"),
        JsonBoundColumn("Corner Prot UCB95", "corner_hybrid_prot_tv_ucb95", "{:.6f}"),
        JsonBoundColumn("Flip Prot UCB95", "flip_prot_tv_ucb95", "{:.6f}"),
        JsonBoundColumn("g1", "g1"),
        JsonBoundColumn("g2", "g2"),
        JsonBoundColumn("g3", "g3"),
        JsonBoundColumn("g4", "g4"),
        JsonBoundColumn("g5", "g5"),
        JsonBoundColumn("g6", "g6"),
        JsonBoundColumn("g7", "g7"),
        JsonBoundColumn("g8", "g8"),
        JsonBoundColumn("g9", "g9"),
    ]
    fac_dev_ucb_md = render_json_bound_markdown_table(fac_dev_recs, fac_ucb_cols)
    _ = verify_markdown_table_against_json(fac_dev_ucb_md, fac_dev_recs, fac_ucb_cols)

    # Table 3B: F4 train_cal k in {1, 2, 4} local-frame step curve
    k_recs = p3["train_cal_only_hyperparameter_tuning"]["f4_train_cal_k_step_curve"]
    k_cols = [
        JsonBoundColumn("Arch", "arch_id", "`{}`"),
        JsonBoundColumn("Steps k", "num_steps_k"),
        JsonBoundColumn("Selected eta_lr", "best_eta_lr", "{:.2f}"),
        JsonBoundColumn("X_cal_fit Loss", "x_cal_fit_gate_norm_loss", "{:.6f}"),
        JsonBoundColumn("X_cal_fit Corner TV", "x_cal_fit_corner_target_tv", "{:.6f}"),
        JsonBoundColumn("X_cal_fit Prot TV", "x_cal_fit_corner_prot_tv", "{:.6f}"),
    ]
    k_md = render_json_bound_markdown_table(k_recs, k_cols)
    _ = verify_markdown_table_against_json(k_md, k_recs, k_cols)

    # Table 4A & 4B: Prior-Inc-4 Continuous (D, R) gauge & Balanced LoRA merging
    dr_sum_recs = [p4["continuous_dr_gauge_transformer_summary"]]
    dr_cols = [
        JsonBoundColumn("TF Ckpts", "n_transformer_checkpoints"),
        JsonBoundColumn("Raw Param Drift", "raw_param_rel_frob_drift_mean", "{:.6f}"),
        JsonBoundColumn("Clean Out TV Max", "clean_output_tv_drift_max", "{:.8f}"),
        JsonBoundColumn(
            "Canon ReLU Err Max", "canonical_relu_ffn_rel_recovery_err_max", "{:.8f}"
        ),
        JsonBoundColumn(
            "F2 Edit Drift", "f2_dual_gram_post_edit_tv_drift_mean", "{:.8f}"
        ),
        JsonBoundColumn(
            "F4 Raw Edit Drift", "f4_uncanonicalized_post_edit_tv_drift_mean", "{:.6f}"
        ),
        JsonBoundColumn(
            "F4 Bal-ReLU Drift",
            "f4_balanced_relu_canonical_post_edit_tv_drift_mean",
            "{:.8f}",
        ),
    ]
    dr_md = render_json_bound_markdown_table(dr_sum_recs, dr_cols)
    _ = verify_markdown_table_against_json(dr_md, dr_sum_recs, dr_cols)

    p4_live = sidecar_doc["prior_inc_4_v1_1"] if sidecar_doc is not None else p4
    lora_recs = p4_live["lora_gauge_merging_table"]
    lora_cols = [
        JsonBoundColumn("Scope", "scope", "`{}`"),
        JsonBoundColumn("Merge Method", "merge_method", "`{}`"),
        JsonBoundColumn("Sources", "n_distinct_sources"),
        JsonBoundColumn(
            "Weight Merge Rel Err",
            "weight_merge_rel_frob_err",
            "{:.6f}",
            none_str="N/A",
        ),
        JsonBoundColumn("Gauge Skew TV Drift", "gauge_skew_policy_tv_drift", "{:.6f}"),
        JsonBoundColumn("Gauge Skew KL", "gauge_skew_policy_kl_nats", "{:.6f}"),
        JsonBoundColumn("Corner Target KL", "corner_target_kl_nats", "{:.6f}"),
        JsonBoundColumn("Corner Target TV", "corner_target_tv", "{:.6f}"),
        JsonBoundColumn("Corner Prot TV", "corner_hybrid_prot_tv", "{:.6f}"),
    ]
    lora_md = render_json_bound_markdown_table(lora_recs, lora_cols)
    _ = verify_markdown_table_against_json(lora_md, lora_recs, lora_cols)

    det_cal = p3["train_cal_factorial_evaluation"]["detected_dsib_precision_recall"]
    det_dev = p3["dev_val_factorial_evaluation"]["detected_dsib_precision_recall"]
    sha_note = (
        f" · **JSON Receipt SHA-256:** `{json_receipt_sha256}`"
        if json_receipt_sha256
        else ""
    )
    header_lines = [
        "# Controlled Prior-Art Comparability (`Prior-Inc-1..4`) & `S1-R` `OBS-025` Factorial Diagnosis Report",
        "",
        f"- **Immutable `v1` JSON Receipt:** [prior_inc_1_to_4_comparability_results.json](prior_inc_1_to_4_comparability_results.json){sha_note}",
    ]
    if sidecar_doc is not None:
        sc_sha_note = (
            f" · **Sidecar SHA-256:** `{sidecar_sha256}`" if sidecar_sha256 else ""
        )
        sc_t = sidecar_doc["sidecar_timings_sec"]
        header_lines.append(
            f"- **Hash-Bound `v1.1` Parity & Scope Sidecar:** [prior_inc_1_to_4_comparability_sidecar_v1_1.json](prior_inc_1_to_4_comparability_sidecar_v1_1.json){sc_sha_note} (`base_receipt_sha256` verified; sidecar L4 elapsed `{sc_t['total_elapsed_sec']}s`)"
        )
    header_lines.extend(
        [
            f"- **Read-Only Cohort Digest Verified:** `{iso['verified_150slot_public_aggregate_sha256']}` (`{iso['n_public_slots_verified']}` public slots, `{iso['n_distinct_checkpoints_verified']}` distinct `A6` weights, `{iso['n_byte_identical_source_twin_pairs_verified']}` byte-identical boundary source twin pairs)",
            f"- **Strict Air-Gap & Volume Isolation:** `dev_volume_mounted_read_only = {iso['dev_volume_mounted_read_only']}`, `sealed_or_vault_volumes_mounted = {iso['sealed_or_vault_volumes_mounted']}`, `sealed_reserve_looks = {iso['sealed_reserve_looks']}`",
            f"- **Modal L4 `v1` Suite Timings:** `total = {timings['total_elapsed_sec']}s` (`Prior-Inc-1 = {timings['prior_inc_1_sec']}s`, `Prior-Inc-2 = {timings['prior_inc_2_sec']}s`, `Prior-Inc-3 = {timings['prior_inc_3_sec']}s`, `Prior-Inc-4 = {timings['prior_inc_4_sec']}s`)",
            f"- **Blind Packet-Only `D_sib` Detector (`pre_penc[:, 6] + pre_penc[:, 7] > 0.50`):** `train_cal` precision `{det_cal['precision']}` / recall `{det_cal['recall']}` (`TP={det_cal['true_positives']}, FP={det_cal['false_positives']}, FN={det_cal['false_negatives']}`); `dev_val` precision `{det_dev['precision']}` / recall `{det_dev['recall']}` (`TP={det_dev['true_positives']}, FP={det_dev['false_positives']}, FN={det_dev['false_negatives']}`)",
        ]
    )

    p1_notes: list[str] = []
    if sidecar_doc is not None:
        cov_ver = sidecar_doc["prior_inc_1_v1_1"][
            "independent_signed_cross_covariance_verification"
        ]
        neg_n = sidecar_doc["prior_inc_1_v1_1"]["transparent_negative_and_scope_notes"]
        sp_n = neg_n["pooled_all_distinct_spearmans_both_negative"]
        tf_r2 = neg_n["within_arch_linear_r2_comparison"].get("s1_tf_34k", {})
        w_neg = neg_n["per_layer_h_whitening_stacked_svd_negative_result"]
        p1_notes = [
            "",
            "**`Prior-Inc-1` Scope, Byte-Budget, & Negative-Result Notes (`v1.1`):**",
            f"- **Independent Signed Cross-Covariance Identity:** Computing the signed off-diagonal term independently as `2 * sum_{{i < j}} <H_i DeltaW_i^T, H_j DeltaW_j^T>` (never `full - diag`) against the unchunked product `||H DeltaW^T||_F^2` satisfies `|full - (diag + signed_cross)| / max(1.0, full) <= 1e-11` across all `{cov_ver['n_stratified_multi_group_matrices_checked']}` stratified real multi-group weight matrices (`max = {cov_ver['max_rel_residual_240_multi_group_matrices']:.3e}`) and all `{cov_ver['n_all_cohort_multi_group_matrices_checked']}` cohort multi-group matrix reconstructions (`max = {cov_ver['max_rel_residual_all_cohort_multi_group_matrices']:.3e}`). Table 1A reports both mean `|L_cross|` (`Abs Cross Cov`) and signed mean `L_cross` (`Signed Cross Cov`) over input-column groups of width `c`.",
            "- **Unequal Retained Scalar & Byte Budgets at Fixed `token_rank = 8`:** Projecting an `(N_tokens, c)` stacked token matrix onto fixed `token_rank = 8` retains `8 * (N_tokens + c)` factored scalars (`32 * (N_tokens + c)` FP32 bytes), so parameter/byte budgets vary substantially across `c` and `layout` (shown explicitly in `Retained Scalars` and `FP32 Bytes`).",
            f"- **Negative Pooled Spearmans & Architecture Split (`Table 1B`):** Across all `{sp_n['n_reconstructions']}` pooled reconstructions, **both Spearman rank correlations with downstream policy KL are negative** (`{sp_n['h_norm_spearman_rho']:.6f}` `H`-norm, `{sp_n['frobenius_spearman_rho']:.6f}` Frobenius) due to opposite scaling of weight MSE vs. Eval KL across chunk sizes `c in {{16, 32, 64}}`. Within `s1_tf_34k`, linear $R^2$ **favors unweighted Frobenius MSE over empirical `H`-norm MSE** (`{tf_r2.get('frob_mse_vs_kl_linear_r2', 0.0):.6f}` vs. `{tf_r2.get('h_norm_vs_kl_linear_r2', 0.0):.6f}`).",
            f"- **Stacked `H`-Whitening Negative Result (`Table 1C`):** Per-layer `H`-whitening followed by a single cross-layer stacked-token SVD **worsens downstream policy KL in `{w_neg['n_cells_worsened_downstream_kl']} / {w_neg['n_cells_evaluated']}` cells** (`KL Gain Ratio < 1.0x` everywhere).",
        ]

    p2_notes_a = [
        "- **Estimator Scope & Access Regimes:** `probex_single_view_penc_prob_ridge`, `mvprobe_multiview_norm_logits_probs_ridge`, and `dsprobe_reference_delta_prob_ridge` are **local functional/response estimators** operating on prompt-packet responses (`access_regime` column below), whereas published ProbeX, MVProbe, and DSProbe train learned weight-space probes. `dsprobe_reference_delta_prob_ridge` selects/averages `(x_ref, y_ref)` strictly **inside each inner LOBO CV training fold** (`train_cal` only). `two_prompt_train_cal_selected_scalar_affine_control` selects `1` Ask-mass prompt (`p_0 + p_1` vs. `u`) and `1` hedge prompt (`p_5` vs. `v`) offline over the `192` `P_enc` prompts on `train_cal` only, then evaluates using **only `2` prompt queries per `dev_val` subject**.",
        "",
    ]
    prov_2b = p2_live.get("procrustes_pair_provenance_by_arch", {})
    prov_bits = (
        [
            (
                f"`{a_k}`: `{v['n_total_matched_pairs']}` pairs "
                f"(`{v['n_overlapping_lineage_seed_pairs']}` pairs with the same lineage seed "
                f"and `{v['n_distinct_lineage_seed_pairs']}` pairs with different lineage seeds)"
            )
            for a_k, v in sorted(prov_bits_src.items())
        ]
        if (prov_bits_src := prov_2b)
        else []
    )
    prov_suffix = f" ({'; '.join(prov_bits)})" if prov_bits else ""
    p2_notes_b = [
        (
            "- **Pair Provenance Scope:** We paired calibration and development "
            "`block_axes_cal` checkpoints of the same architecture on known `(u, v)` "
            f"and `sib_id`. A checkpoint can contribute to several pairs{prov_suffix}."
        ),
        "",
    ]

    p3_mri_notes = [
        "- **Linear-Span MRI vs. Operating `F3` Subspace:** Table 3A uses a `1e-6` SVD cutoff (`rk(H_sib 12) = 12.00`, nominal `d_null = 44.00` GRU / `32.00` TF); `cos(J, Prot96) = 1.000000` is algebraically forced whenever `rk(H_joint) + rk(H_prot) > d`. `dY_perp Frob (F1a)` (`||DeltaY_perp||_F` on all `192` centered `P_enc` logits) is a **descriptive logit-space linear-span diagnostic** separate from held-out policy TV, and the `56d` `s1_gru_35k` vs. `44d` `s1_tf_34k` contrast varies architecture alongside width.",
    ]
    p3_op_section: list[str] = []
    p3_fac_notes: list[str] = [
        "- **Intervention Taxonomy & Common Bootstrap Seed:** **`F0 -> F1a`** is the **controlled single-factor surface intervention** (anchoring blind-detected `D_sib` prompts to `pre_penc` while keeping `F0`'s unweighted `ridge = 0.35` dual-Gram head solver fixed; `F1b` verifies oracle-mask equivalence). **`F2`** (retunes feature ridge + subdomain row-weight mass), **`F3`** (projects onto operating `P_null` subspace + retunes ridge + omits head bias delta), **`F4`** (2-layer `k`-step rank-8 internal local-frame + `F2` dual-Gram head refill), and **`F5`** (32-step AdamW rank-4 merged LoRA across internal + head layers) are **solver packages**.",
    ]
    if sidecar_doc is not None:
        rep_meta = sidecar_doc["prior_inc_3_v1_1"]["cpu_sidecar_replay_verification"]
        p3_op_section = [
            "",
            "### 3A-Op. `F3` Actual Operating `svd_tol` Retained Sibling Modes, `d_null`, & Nullspace Leakage (`dev_val`)",
            "",
            f3_op_md,
        ]
        p3_fac_notes.append(
            f"- **Common Block Bootstrap Draw & Self-Contained `<1s` CPU Gate Replay:** All `F0..F5` arms share a single common deterministic block bootstrap draw per metric (`common_bootstrap_across_arms = True`), so identical point estimates (`F1a == F1b`) produce identical bootstrap intervals. Complete per-episode and per-pair sufficient statistics behind all `9` gates (`g1..g9`) are exported in `prior_inc_1_to_4_comparability_sidecar_v1_1.json` and verified via `replay_prior_inc_3_gates_from_sidecar` (`{rep_meta['dev_val_gate_flags_replayed']}` `dev_val` gate flags replayed on CPU in `{rep_meta['dev_val_cpu_replay_elapsed_sec']}s`; `{rep_meta['train_cal_gate_flags_replayed']}` `train_cal` gate flags in `{rep_meta['train_cal_cpu_replay_elapsed_sec']}s`)."
        )
    p3_fac_notes.append("")

    p4_meta = p4_live.get("lora_gauge_merging_scope_and_spectrum_metadata", {})
    min_gap_txt = (
        f" (`min_rel_singular_value_gap = {p4_meta['min_rel_singular_value_gap']:.8f}` across `{p4_meta['n_adapter_matrices_checked_for_sv_gap']}` fitted adapter matrices)"
        if "min_rel_singular_value_gap" in p4_meta
        else ""
    )
    p4_notes_b = [
        f"- **Adapter-Pair Scope, `N/A` Ensemble Metric, & Full-Matrix Mean Comparator:** Evaluates `1` fitted rank-4 LoRA adapter `(B_1, A_1)` and `1` gauge-equivalent copy `B_2 = B_1 G, A_2 = G^-1 A` per distinct `dev_val` boundary source (`12` sources: `6` GRU, `6` TF), with deterministic SVD sign anchoring scoped to distinct-singular-value spectra{min_gap_txt}. `function_space_logit_composition` emits no single merged weight matrix and is reported as `N/A` (`null` in JSON). `elementary_full_matrix_delta_avg` (`0.5 * (B_1 A_1 + B_2 A_2)`) achieves `0.000000` weight error and `0.000000` gauge skew drift in full-matrix update space without SVD, distinguishing dense/full-matrix update averaging from rank-`r` factor-space canonicalization (`canonical_balanced_lora_factors`).",
        "",
    ]

    lines = [
        *header_lines,
        "",
        "---",
        "",
        "## 1. `Prior-Inc-1` (`M2`): Theta/SANE Weight Chunking Layouts & Empirical `H`-Norm vs. Raw Frobenius MSE",
        "",
        "### 1A. Rank-8 Token Bottleneck Across `130` Distinct `S1-R v1.2` Checkpoints (`c in {16, 32, 64}` x 4 Layouts)",
        "",
        p1_md,
        "",
        "### 1B. Downstream Functional Policy KL Tracking Strength (`H`-Norm vs. Unweighted Frobenius Weight MSE)",
        "",
        p1_corr_md,
        "",
        "### 1C. `H`-Norm-Whitened vs. Raw Frobenius `row` Token Subspace at Matched Token Budget",
        "",
        p1_w_md,
        *p1_notes,
        "",
        "---",
        "",
        "## 2. `Prior-Inc-2` (`M1` + `M3` + `M7`): Local Functional `(u, v)` Estimators & `k`-Anchor Procrustes Bridge",
        "",
        "### 2A. `(u, v)` Behavioral Coordinate Transfer (`train_cal` `52` Distinct -> `dev_val` `78` Distinct & Cross-Architecture)",
        "",
        *p2_notes_a,
        p2_c_md,
        "",
        "### 2B. `k`-Anchor Orthogonal Procrustes Alignment Across Same-Architecture Known `(u, v)` + `sib_id` Matched `train_cal <-> dev_val` Pairs",
        "",
        *p2_notes_b,
        p2_k_md,
        "",
        "---",
        "",
        "## 3. `Prior-Inc-3` (`M3` + `M4` + `M5`): Pre-Edit MRI, Single-Factor `F0 -> F1a` Cure, & `F2..F5` Solver-Package Diagnosis of `OBS-025`",
        "",
        "### 3A. `M4` Pre-Edit Penultimate Linear-Span MRI (`1e-6` SVD Cutoff) Across `24` `dev_val` Source Episodes",
        "",
        *p3_mri_notes,
        "",
        mri_md,
        *p3_op_section,
        "",
        "### 3B. `F4` Multi-Step `k in {1, 2, 4}` Local-Frame Tuning Curve on `train_cal` (`X_cal_fit_seqs` `512` Rows Only)",
        "",
        k_md,
        "",
        "### 3C. `train_cal` (`4` Blocks / `16` Episodes) `F0..F5` Evaluation on `D_eval_dev_seqs` (Common Block Bootstrap Seed)",
        "",
        *p3_fac_notes,
        fac_cal_md,
        "",
        "### 3D. `dev_val` (`6` Blocks / `24` Episodes) Frozen `F0..F5` Evaluation on `D_eval_dev_seqs` (Common Block Bootstrap Seed)",
        "",
        fac_dev_md,
        "",
        "### 3E. `dev_val` Stage-1/Stage-2 Decomposition, 1-Sided UCB95 Bounds, & Individual `g1..g9` Verdicts",
        "",
        fac_dev_ucb_md,
        "",
        "---",
        "",
        "## 4. `Prior-Inc-4` (`M2` + `M5` + `M6`): Continuous `(D, R)` Gauge Blinding & Balanced LoRA Adapter Merging",
        "",
        "### 4A. Continuous ReLU `D ~ LogUniform([0.25, 4.0])` + Multi-Head Attention `Q/K` Orthogonal `R` Gauge Stress (`s1_tf_34k`)",
        "",
        dr_md,
        "",
        "### 4B. Unbalanced Rank-4 LoRA Gauge `B' = B G, A' = G^-1 A` Merging on Real `dev_val` Boundary Sources",
        "",
        *p4_notes_b,
        lora_md,
        "",
    ]
    return "\n".join(lines)
