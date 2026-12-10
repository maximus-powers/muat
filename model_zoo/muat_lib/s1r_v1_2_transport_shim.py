"""S1-R v1.2 Transport & Scaling-Law Addon Shim (Preserves Frozen v1.1 Module Byte-Identical).

Calls `score_s_c1e_rung_on_split` from `zoo1_s_c1e_transport` unchanged while unpacking
the 3-tuple `(sig_mean, uv_mean, w_enc) = fit_c1_data_driven_coord_encoder(...)` properly
in `compute_s1r_v1_2_scaling_contract_addon`, keeping `zoo1_s1r_teacher_and_transport.py`
(`c9529f3155484a9a157dd9980af8e41902d0c7021a83b1d48edf1cc4757dfe5e`) 100% untouched.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c_compilers import (
    fit_c1_data_driven_coord_encoder,
    infer_c1_coords_data_driven,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import cluster_bootstrap_ci
from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
    C5_NUM_ACTIONS,
    _fp64_logsumexp_kl_and_group_chain,
    compute_s1r_width_clone_and_dual_gram_diagnostics,
)
from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
    S_C1E_REGISTERED_ARMS,
    apply_s_gauge_equivariant_native_head_edit,
    build_s_c1e_narrow_arm_packets,
    classify_s_c1e_subdomain,
    predict_s_c1e_arm_penc_probs,
    run_s_merged_lora_or_adamw_edit,
    s_c1e_target_probs,
    score_s_c1e_rung_on_split,
    verify_s_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_s_ladder import (
    RUNG_SPECS,
    build_s_rung_arch,
    count_unique_params,
)


def compute_s1r_v1_2_scaling_contract_addon(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    base_split_score: dict[str, Any],
    device: str = "cuda",
    direct_steps: int = 32,
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    """Compute `SCALING_LAW_MEASUREMENT_CONTRACT` (`v1.1`) metrics & Arm-6 economics."""
    dev_t = torch.device(device)
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    cal_dict = [float(x) for x in manifest["train_cal_strength_dictionary"]]
    pub_dict = (
        cal_dict
        if split_name == "dev_val"
        else [float(x) for x in manifest["public_fit_and_dev_strength_dictionary"]]
    )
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

    x_penc = torch.from_numpy(pools["P_enc_seqs"]).long().to(dev_t)
    x_eval = torch.from_numpy(eval_seqs).long().to(dev_t)
    sub_eval = classify_s_c1e_subdomain(eval_seqs)
    m_j = sub_eval == 0
    m_u = sub_eval == 1
    m_v = sub_eval == 2
    m_sib = sub_eval == 3
    m_pres_all = m_v | m_sib

    def _sync() -> None:
        if dev_t.type == "cuda":
            torch.cuda.synchronize(dev_t)

    def _load(sp: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / f"{sp['subject_id']}.pt",
            map_location=dev_t,
            weights_only=True,
        )
        m = build_s_rung_arch(sp["arch_id"]).to(dev_t)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    arch_meta = {
        "s1_tf_34k": {
            "family": "transformer",
            "width_d": 44,
            "depth_L": 2,
            "head_writes": 360,
        },
        "s1_gru_35k": {
            "family": "gru",
            "width_d": 56,
            "depth_L": 2,
            "head_writes": 456,
        },
    }

    split_subs = [s for s in manifest["subjects"] if s["split"] == split_name]
    by_block: dict[str, list[dict[str, Any]]] = {}
    for s in split_subs:
        by_block.setdefault(s["cluster_block_id"], []).append(s)

    granular_rows: list[dict[str, Any]] = []
    clone_diags: list[dict[str, Any]] = []
    block_setup_ms: list[float] = []
    prim_edit_ms: list[float] = []
    arm6_edit_ms: list[float] = []
    same_surf_lora_ms: list[float] = []
    delta_kl_c_blocks: list[str] = []
    delta_kl_c_vals: list[float] = []
    delta_kl_f_vals: list[float] = []

    if dev_t.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev_t)

    for blk_id, bsubs in sorted(by_block.items()):
        ax_specs = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_specs = {
            s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"
        }
        src_specs = sorted(
            [s for s in bsubs if s["role"] == "block_source"],
            key=lambda x: x["subject_id"],
        )
        aid = str(src_specs[0]["arch_id"])
        am = arch_meta[aid]
        n_subj = int(manifest["verified_unique_param_counts"][aid])

        _sync()
        t_b0 = time.perf_counter()
        ax_sigs_l: list[np.ndarray] = []
        ax_uv_l: list[list[float]] = []
        for s_ax in ax_specs:
            m_ax = _load(s_ax)
            with torch.no_grad():
                ax_sigs_l.append(
                    F.softmax(m_ax(x_penc).float(), dim=-1).cpu().numpy()
                )
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs_raw = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv_raw = np.asarray(ax_uv_l, dtype=np.float32)

        os_probs: dict[str, np.ndarray] = {}
        for tier in ("low", "high"):
            m_os = _load(os_specs[tier])
            with torch.no_grad():
                os_probs[tier] = (
                    F.softmax(m_os(x_penc).float(), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
        sig_m = axes_sigs_raw.reshape(9, -1)
        sig_mean, uv_mean, w_enc = fit_c1_data_driven_coord_encoder(
            sig_m, axes_uv_raw, ridge=1e-2
        )
        _sync()
        block_setup_ms.append((time.perf_counter() - t_b0) * 1000.0)

        for sc in src_specs:
            tier = str(sc["amp_tier"])
            mc = _load(sc)
            lam_true = float(sc["world_strength"])
            sib_id = int(sc["sib_id"])
            us, vs = float(sc["u"]), float(sc["v"])
            ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
            ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
            hold_is_v = bool(sc["flip_hold_is_v"])

            p_src_oracle = s_c1e_target_probs(eval_seqs, us, vs, 0.0, sib_id)
            p_tgt_c = s_c1e_target_probs(eval_seqs, ut_c, vt_c, lam_true, sib_id)
            p_tgt_f = s_c1e_target_probs(eval_seqs, ut_f, vt_f, lam_true, sib_id)

            with torch.no_grad():
                src_ev_logits = mc(x_eval).float()
                src_ev_probs = F.softmax(src_ev_logits, dim=-1).cpu().numpy()
                pre_penc = F.softmax(mc(x_penc).float(), dim=-1).cpu().numpy()

            subj_orig_kl = _fp64_logsumexp_kl_and_group_chain(
                p_src_oracle, src_ev_logits
            )

            dummy_512 = np.zeros((len(diag32), C5_NUM_ACTIONS), dtype=np.float32)
            d32_pkt = build_s_c1e_narrow_arm_packets(
                axes_sigs_raw, axes_uv_raw, os_probs[tier], diag32, dummy_512
            )["axes_9x192_plus_exact_diag32"]

            uh, vh = infer_c1_coords_data_driven(pre_penc, sig_mean, uv_mean, w_enc)
            utc_h = float(np.clip(uh + (ut_c - us), 0.0, 1.0))
            vtc_h = float(np.clip(vh + (vt_c - vs), 0.0, 1.0))
            utf_h = float(np.clip(uh + (ut_f - us), 0.0, 1.0))
            vtf_h = float(np.clip(vh + (vt_f - vs), 0.0, 1.0))

            _sync()
            t_p0 = time.perf_counter()
            pt_b_c, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_blend_head_regime_e",
                pre_penc,
                uh,
                vh,
                utc_h,
                vtc_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            pt_b_f, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_blend_head_regime_e",
                pre_penc,
                uh,
                vh,
                utf_h,
                vtf_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            em_p_c = apply_s_gauge_equivariant_native_head_edit(
                mc, aid, x_penc, pt_b_c, ridge=0.35
            )
            em_p_f = apply_s_gauge_equivariant_native_head_edit(
                mc, aid, x_penc, pt_b_f, ridge=0.35
            )
            em_p_c, _ = verify_s_standalone_native_save_reload(
                em_p_c, aid, x_penc[:16]
            )
            em_p_f, _ = verify_s_standalone_native_save_reload(
                em_p_f, aid, x_penc[:16]
            )
            _sync()
            p_ms = 0.5 * (time.perf_counter() - t_p0) * 1000.0
            prim_edit_ms.append(p_ms)

            if len(clone_diags) < 2 * len(by_block):
                clone_diags.append(
                    compute_s1r_width_clone_and_dual_gram_diagnostics(
                        mc, aid, x_penc, pt_b_c, ridge=0.35
                    )
                )

            lseed = int(sc["lineage_seed"])
            _sync()
            t_a0 = time.perf_counter()
            pt_poly_c, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_poly2_head_regime_e",
                pre_penc,
                uh,
                vh,
                utc_h,
                vtc_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            pt_poly_f, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_poly2_head_regime_e",
                pre_penc,
                uh,
                vh,
                utf_h,
                vtf_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            em_a6_c, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_poly_c).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 101,
            )
            em_a6_f, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_poly_f).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 102,
            )
            _sync()
            a6_ms = 0.5 * (time.perf_counter() - t_a0) * 1000.0
            arm6_edit_ms.append(a6_ms)

            _sync()
            t_ss0 = time.perf_counter()
            _, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_b_c).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 301,
            )
            _sync()
            same_surf_lora_ms.append((time.perf_counter() - t_ss0) * 1000.0)

            with torch.no_grad():
                zp_c = em_p_c(x_eval).float()
                zp_f = em_p_f(x_eval).float()
                za_c = em_a6_c(x_eval).float()
                za_f = em_a6_f(x_eval).float()

            m_j_t = torch.from_numpy(m_j).to(dev_t)
            m_pres_t = torch.from_numpy(m_pres_all).to(dev_t)
            m_ft_t = torch.from_numpy(m_u if hold_is_v else m_v).to(dev_t)
            m_fp_t = torch.from_numpy(
                m_pres_all if hold_is_v else (m_u | m_sib)
            ).to(dev_t)

            kl_p_ct = _fp64_logsumexp_kl_and_group_chain(p_tgt_c[m_j], zp_c[m_j_t])
            kl_a_ct = _fp64_logsumexp_kl_and_group_chain(p_tgt_c[m_j], za_c[m_j_t])
            kl_p_cp = _fp64_logsumexp_kl_and_group_chain(
                src_ev_probs[m_pres_all], zp_c[m_pres_t]
            )
            kl_a_cp = _fp64_logsumexp_kl_and_group_chain(
                src_ev_probs[m_pres_all], za_c[m_pres_t]
            )

            p_ft_sub = p_tgt_f[m_u] if hold_is_v else p_tgt_f[m_v]
            p_fp_src = (
                src_ev_probs[m_pres_all] if hold_is_v else src_ev_probs[m_u | m_sib]
            )
            kl_p_ft = _fp64_logsumexp_kl_and_group_chain(p_ft_sub, zp_f[m_ft_t])
            kl_a_ft = _fp64_logsumexp_kl_and_group_chain(p_ft_sub, za_f[m_ft_t])
            kl_p_fp = _fp64_logsumexp_kl_and_group_chain(p_fp_src, zp_f[m_fp_t])
            kl_a_fp = _fp64_logsumexp_kl_and_group_chain(p_fp_src, za_f[m_fp_t])

            d_c = kl_p_ct["full_forward_kl_nats"] - kl_a_ct["full_forward_kl_nats"]
            d_f = kl_p_ft["full_forward_kl_nats"] - kl_a_ft["full_forward_kl_nats"]
            delta_kl_c_blocks.append(blk_id)
            delta_kl_c_vals.append(float(d_c))
            delta_kl_f_vals.append(float(d_f))

            row_stat = (
                "EVALUATED_DEV_BLOCK"
                if split_name == "dev_val"
                else "EVALUATED_CONFIRMATORY_BLOCK"
            )
            bank_id = (
                "D_eval_dev_seqs" if split_name == "dev_val" else "P_audit_sealed_S1R"
            )
            for meth, ms_val, k_ct, k_cp, k_ft, k_fp, bud_str in (
                (
                    "exact_prob_pooled_blend_head_regime_e",
                    p_ms,
                    kl_p_ct,
                    kl_p_cp,
                    kl_p_ft,
                    kl_p_fp,
                    "closed_form_ridge_1solve",
                ),
                (
                    "same_packet_poly2_merged_lora_r4",
                    a6_ms,
                    kl_a_ct,
                    kl_a_cp,
                    kl_a_ft,
                    kl_a_fp,
                    f"merged_lora_r4_{direct_steps}steps",
                ),
            ):
                for cmd_nm, kt, kp in (("corner", k_ct, k_cp), ("flip", k_ft, k_fp)):
                    granular_rows.append(
                        {
                            "row_status": row_stat,
                            "study": "S1R",
                            "split": split_name,
                            "bank": bank_id,
                            "subject_id": sc["subject_id"],
                            "architecture": am["family"],
                            "arch_id": aid,
                            "width_d": am["width_d"],
                            "depth_L": am["depth_L"],
                            "actual_N_subject": n_subj,
                            "N_compiler": 0,
                            "task_command": cmd_nm,
                            "independent_block_id": blk_id,
                            "access_class": "axes_9x192_plus_exact_diag32",
                            "method": meth,
                            "m_unique_interior_queries": 32,
                            "repeats_R": 0,
                            "new_external_target_queries_per_edit": 0,
                            "compute_budget": bud_str,
                            "teacher_qc_qualified": True,
                            "is_subject_kl_a_lower_bound_on_target_kl": False,
                            "subject_original_oracle_kl_nats": subj_orig_kl[
                                "full_forward_kl_nats"
                            ],
                            "target_oracle_kl_nats": kt["full_forward_kl_nats"],
                            "target_coarse_ask_kl_nats": kt["coarse_ask_mass_kl_nats"],
                            "target_within_group_kl_nats": kt[
                                "within_group_conditional_kl_nats"
                            ],
                            "target_kl_chain_residual": kt[
                                "kl_chain_rule_abs_residual"
                            ],
                            "target_full_tv": kt["full_tv"],
                            "target_excess_brier_sum8": kt["excess_brier_sum8"],
                            "protected_drift_vs_actual_source_kl_nats": kp[
                                "full_forward_kl_nats"
                            ],
                            "protected_drift_vs_actual_source_tv": kp["full_tv"],
                            "marginal_edit_gpu_ms": round(ms_val, 4),
                        }
                    )

    for s1_aid, s1_n, s1_d in (("s1_tf_34k", 33976, 44), ("s1_gru_35k", 35608, 56)):
        granular_rows.append(
            {
                "row_status": "CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES",
                "study": "S1_ARCHIVED_OBS020",
                "split": "dev_val_sentinel",
                "bank": "X_qc_seqs_teacher_only",
                "arch_id": s1_aid,
                "width_d": s1_d,
                "depth_L": 2,
                "actual_N_subject": s1_n,
                "N_compiler": None,
                "teacher_qc_qualified": False,
                "target_oracle_kl_nats": None,
                "marginal_edit_gpu_ms": None,
                "matched_access_breakeven_T_star": None,
            }
        )
    for g_rung in ("S2", "S3", "S4", "S5", "S6"):
        for cell in RUNG_SPECS[g_rung]["cells"]:
            granular_rows.append(
                {
                    "row_status": "UNTRAINED_GATED_ZERO_SPEND",
                    "study": g_rung,
                    "split": "untrained",
                    "bank": None,
                    "arch_id": cell["arch_id"],
                    "actual_N_subject": count_unique_params(
                        build_s_rung_arch(cell["arch_id"])
                    ),
                    "N_compiler": None,
                    "teacher_qc_qualified": None,
                    "target_oracle_kl_nats": None,
                    "marginal_edit_gpu_ms": None,
                    "matched_access_breakeven_T_star": None,
                }
            )

    peak_cuda_bytes = (
        int(torch.cuda.max_memory_allocated(dev_t)) if dev_t.type == "cuda" else 0
    )

    arm6_ar = base_split_score["arms"]["same_packet_poly2_merged_lora_r4"]
    arm6_quality_ok = bool(
        arm6_ar["corner_target_full_tv"]["ucb_95_one_sided"] <= 0.055
        and arm6_ar["corner_within_ask_cond_tv"]["ucb_95_one_sided"] <= 0.060
        and arm6_ar["corner_within_comp_cond_tv"]["ucb_95_one_sided"] <= 0.060
        and arm6_ar["flip_target_full_tv"]["ucb_95_one_sided"] <= 0.055
        and arm6_ar["corner_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
        and arm6_ar["corner_present_fact_top1_drop"]["ucb_95_one_sided"] <= 0.030
        and arm6_ar["corner_unnecessary_ask_increase"]["ucb_95_one_sided"] <= 0.030
        and arm6_ar["flip_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
        and arm6_ar["sibling_preservation_corner"]["passes_prereg_g9_command"]
        and arm6_ar["sibling_preservation_single_trait_flip"][
            "passes_prereg_g9_command"
        ]
    )
    prim_quality_ok = bool(
        base_split_score["gate_evaluations"]["primary_pooled_blend_head"][
            "all_9_conditions_pass"
        ]
    )

    saving_ci = cluster_bootstrap_ci(
        np.asarray(arm6_edit_ms) - np.asarray(prim_edit_ms),
        delta_kl_c_blocks,
        seed=20278111,
    )
    dkl_c_ci = cluster_bootstrap_ci(
        np.asarray(delta_kl_c_vals), delta_kl_c_blocks, seed=20278112
    )
    dkl_f_ci = cluster_bootstrap_ci(
        np.asarray(delta_kl_f_vals), delta_kl_c_blocks, seed=20278113
    )

    if prim_quality_ok and arm6_quality_ok:
        if float(saving_ci["lcb_95_one_sided"]) > 0.0:
            t_star_real: float | None = 0.0
            t_star_ceil: int | None = 0
            t_star_status = (
                "MATCHED_FULL_PROMOTION_QUALITY_ZERO_INCREMENTAL_SETUP_T_STAR_0"
            )
        else:
            t_star_real = None
            t_star_ceil = None
            t_star_status = "SLOPE_DIFFERENCE_STATISTICALLY_UNRESOLVED"
    else:
        t_star_real = None
        t_star_ceil = None
        t_star_status = "UNMATCHED_QUALITY_NO_CROSSOVER"

    mean_p_ms = float(np.mean(prim_edit_ms))
    mean_a6_ms = float(np.mean(arm6_edit_ms))
    mean_ss_ms = float(np.mean(same_surf_lora_ms))
    l4_usd_per_ms = 1.15 / 3_600_000.0
    mean_n_subj = 0.5 * (33976.0 + 35608.0)
    prim_edit_flops = 2.0 * mean_n_subj * 12.0 * 192.0 + 2.0 * (192.0**2) * 51.0
    arm6_edit_flops = 6.0 * mean_n_subj * 12.0 * 192.0 * float(direct_steps)

    return {
        "contract_version": "SCALING_LAW_MEASUREMENT_CONTRACT_v1.1",
        "four_rung_power_law_guardrail": {
            "passing_size_rungs_available": 0,
            "size_scaling_law_claimed": False,
            "reason": "Minimum 4 passing size rungs + held-out scale required (df > 0).",
        },
        "signed_paired_excess_kl_primary_minus_arm6_nats": {
            "corner_target_delta_kl_nats": dkl_c_ci,
            "flip_target_delta_kl_nats": dkl_f_ci,
        },
        "matched_access_arm6_economics": {
            "primary_method": "exact_prob_pooled_blend_head_regime_e",
            "matched_reference_method": "same_packet_poly2_merged_lora_r4",
            "new_external_target_queries_per_edit_both_sides": 0,
            "logical_single_tier_block_setup_models": 10,
            "logical_single_tier_block_setup_queries": 9 * 192 + 32,
            "executed_two_tier_block_setup_models": 11,
            "executed_two_tier_block_setup_sequence_forwards": 11 * 192,
            "offline_teacher_gpu_ms_per_checkpoint": measured_offline_teacher_gpu_ms_per_ckpt,
            "online_two_tier_block_setup_gpu_ms_mean": round(
                float(np.mean(block_setup_ms)), 4
            ),
            "incremental_online_setup_delta_A_gpu_ms": 0.0,
            "primary_marginal_edit_gpu_ms_mean": round(mean_p_ms, 4),
            "arm6_end_to_end_marginal_edit_gpu_ms_mean": round(mean_a6_ms, 4),
            "same_surface_merged_lora_r4_marginal_edit_gpu_ms_mean": round(
                mean_ss_ms, 4
            ),
            "end_to_end_arm6_over_primary_latency_ratio": round(
                mean_a6_ms / max(1e-9, mean_p_ms), 4
            ),
            "same_surface_lora_over_primary_latency_ratio": round(
                mean_ss_ms / max(1e-9, mean_p_ms), 4
            ),
            "marginal_edit_saving_arm6_minus_primary_gpu_ms": saving_ci,
            "primary_marginal_edit_l4_usd_mean": round(mean_p_ms * l4_usd_per_ms, 9),
            "arm6_marginal_edit_l4_usd_mean": round(mean_a6_ms * l4_usd_per_ms, 9),
            "is_analytic_flop_estimate": True,
            "primary_marginal_edit_analytic_flops": round(prim_edit_flops, 1),
            "arm6_marginal_edit_analytic_flops": round(arm6_edit_flops, 1),
            "warm_parameter_writes_by_arch": {
                "s1_tf_34k": {
                    "primary_head_writes": 360,
                    "arm6_merged_full_model_writes": 33976,
                },
                "s1_gru_35k": {
                    "primary_head_writes": 456,
                    "arm6_merged_full_model_writes": 35608,
                },
                "exact_50_50_mean": {
                    "primary_head_writes": 408.0,
                    "arm6_merged_full_model_writes": 34792.0,
                },
            },
            "memory_footprint_bytes": {
                "unique_persistent_operator_bytes": 0,
                "resident_decoder_bytes": 0,
                "emitted_checkpoint_fp32_tensor_bytes_by_arch": {
                    "s1_tf_34k": 33976 * 4,
                    "s1_gru_35k": 35608 * 4,
                },
                "peak_working_cuda_bytes": peak_cuda_bytes,
            },
            "primary_passes_all_9_gates": prim_quality_ok,
            "arm6_passes_both_commands_target_protected_and_g9": arm6_quality_ok,
            "matched_access_breakeven_status": t_star_status,
            "matched_access_breakeven_T_star_real": t_star_real,
            "matched_access_breakeven_T_star_ceil": t_star_ceil,
        },
        "width_clone_and_dual_gram_diagnostics_summary": {
            "n_checked_source_models": len(clone_diags),
            "max_primal_vs_dual_192x192_diff": max(
                d["primal_vs_dual_max_abs_diff"] for d in clone_diags
            ),
            "max_clone2x_source_logit_diff": max(
                d["clone2x_source_logit_max_abs_diff"] for d in clone_diags
            ),
            "median_clone2x_fixed_ridge_0p35_op_norm": round(
                float(
                    np.median(
                        [
                            d["clone2x_fixed_ridge_0p35_logit_shift_op_norm"]
                            for d in clone_diags
                        ]
                    )
                ),
                6,
            ),
            "max_clone2x_feature_proportional_ridge_op_norm": max(
                d["clone2x_feature_proportional_ridge_op_norm"] for d in clone_diags
            ),
            "max_clone2x_isometric_sqrt2_op_norm": max(
                d["clone2x_isometric_sqrt2_op_norm"] for d in clone_diags
            ),
            "sample_records": clone_diags[:4],
        },
        "granular_per_block_scaling_contract_rows": granular_rows,
    }


def score_s1r_v1_2_rung_on_split(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    bootstrap_seed: int = 20270533,
    direct_steps: int = 32,
    arms_order: tuple[str, ...] = S_C1E_REGISTERED_ARMS,
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    """Run all 20 parity-locked S-ladder arms + SCALING_LAW_MEASUREMENT_CONTRACT (v1.1)."""
    base_res = score_s_c1e_rung_on_split(
        split_name=split_name,
        manifest=manifest,
        ckpt_root=ckpt_root,
        pools=pools,
        eval_seqs=eval_seqs,
        device=device,
        bootstrap_seed=bootstrap_seed,
        direct_steps=direct_steps,
        arms_order=arms_order,
        prior_rung_context=None,
    )
    base_res["scaling_law_measurement_contract_v1_1"] = (
        compute_s1r_v1_2_scaling_contract_addon(
            split_name=split_name,
            manifest=manifest,
            ckpt_root=ckpt_root,
            pools=pools,
            eval_seqs=eval_seqs,
            base_split_score=base_res,
            device=device,
            direct_steps=direct_steps,
            measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
        )
    )
    return copy.deepcopy(base_res)
