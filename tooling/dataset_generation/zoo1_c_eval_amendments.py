"""Signed Evaluation-Only Pre-Scoring Amendments for M6-02A (`C1-C5`).

Preserves ALL 4 fit-bound `f1917cb` scientific modules (`zoo1_c_tasks.py`,
`zoo1_c_compilers.py`, `zoo1_c_evaluator.py`, `zoo1_c_scorer.py`) and the
`43,884,535`-byte frozen method bundle (`ac3f615d...`) 100% byte-identical, while
adding Astra's 3 narrow pre-scoring evaluation extensions alongside the original
`f1917cb` endpoints:

1. `C2` Exact Fractional Keep Mass `cov * n` (`70.00%` and `85.00%` exact realized
   coverage on both `n = 48` `dev_val` and `n = 64` `sealed_test` via exact
   tie-averaged fractional mass `rem_keep = cov * n` instead of `floor(cov * n)`
   which gave `33/48 = 68.75%` and `44/64 = 68.75%`), preserving the floored
   endpoint labeled at its actual `68.75%` coverage.
2. `C1` Matched 192-Example Direct Comparators:
   - `direct_192_source_preserving_adamw` & `direct_192_source_preserving_lora_r4`:
     trains on target changed-subdomain probabilities on `ad_seqs_192` while
     replaying the **measured source checkpoint's actual probabilities** on all
     held/protected/sibling rows (`0` hidden `sib_id` oracle leak!).
   - `direct_192_true_per_source_target_oracle_adamw`: explicitly labeled as
     receiving true per-source `sc["sib_id"]` target labels on `ad_seqs_192`.
   - Labels the original `sib_id=0` `direct_192_target_adamw` explicitly as
     `CLASS_SIB0_LABEL_CONTROL_ONLY__EXCLUDED_FROM_SIBLING_COMPARATIVE_CLAIMS`.
3. `C1` Split-Exact Applicable Axes-Only Theoretical Bounds:
   - Computes exact `(1/|G|) sum_{(u_t, v_t) in G} (u_t * v_t / 4)` over
     the split's actual target cells (`11/64 = 0.171875` on `dev_val`'s 3 equally
     weighted non-`(1,1)` cells vs `49/256 = 0.19140625` on `sealed_test`'s 4
     `{0.75, 1.0}^2` cells and `1/4 = 0.25` at `(1, 1)`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model_zoo.dataset_generation.zoo1_c_compilers import (
    CanonicalKeyedSetEncoder,
    KeyedKernelLinearRidgeBaseline,
    SharedBlockDiagSkipHyperdecoder,
    apply_gauge_equivariant_native_head_edit,
    infer_c1_coords_data_driven,
    load_flat_params_into_fresh_model,
    predict_c1_surface_from_opaque_packet,
    run_direct_subject_edit_baseline,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
    evaluate_three_zone_sibling_preservation,
    excess_brier_sq_dist_np,
    js_divergence_np,
    paired_cluster_tost,
    select_stratified_p_opt_subsets,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    build_c_arch,
    c1_target_probs,
    c2_target_probs,
    c12_index_to_sequences,
)


def evaluate_exact_fractional_coverage(
    standard_errors: list[float] | np.ndarray,
    risk_scores: list[float] | np.ndarray,
    is_control: list[bool] | np.ndarray,
    off_domain_errors: list[float] | np.ndarray | None = None,
    coverages: tuple[float, ...] = (1.0, 0.85, 0.70),
    tie_decimals: int = 6,
) -> dict[str, Any]:
    """Exact fractional keep-mass `cov * n` tie-averaged error-at-fixed-coverage.

    Achieves exact `realized_coverage == cov` (`1.0000`, `0.8500`, `0.7000`) on any
    nonempty sample size `n` (including `n = 48` and `n = 64`) with `0.0` row-order
    tie sensitivity.
    """
    std_err = np.asarray(standard_errors, dtype=np.float64)
    risk = np.round(np.asarray(risk_scores, dtype=np.float64), tie_decimals)
    ctrl = np.asarray(is_control, dtype=bool)
    n = std_err.shape[0]
    assert n > 0 and risk.shape[0] == n and ctrl.shape[0] == n

    if off_domain_errors is not None:
        off_err = np.asarray(off_domain_errors, dtype=np.float64)
        assert off_err.shape[0] == n
    else:
        off_err = std_err.copy()

    full_err = 0.5 * (std_err + off_err)
    u_levels = np.unique(risk)

    out: dict[str, Any] = {}
    for cov in coverages:
        target_mass = float(cov) * float(n)
        rem_keep = target_mass
        keep_w = np.zeros(n, dtype=np.float64)
        for lv in u_levels:
            grp = risk == lv
            m_grp = float(np.sum(grp))
            if rem_keep <= 0.0:
                keep_w[grp] = 0.0
            elif rem_keep >= m_grp:
                keep_w[grp] = 1.0
                rem_keep -= m_grp
            else:
                keep_w[grp] = rem_keep / m_grp
                rem_keep = 0.0

        abstain_w = 1.0 - keep_w
        tot_keep = float(np.sum(keep_w))
        kept_std = float(np.sum(keep_w * std_err) / max(tot_keep, 1e-12))
        kept_off = float(np.sum(keep_w * off_err) / max(tot_keep, 1e-12))
        kept_full = float(np.sum(keep_w * full_err) / max(tot_keep, 1e-12))

        nc_w = keep_w * (~ctrl).astype(np.float64)
        nc_tot = float(np.sum(nc_w))
        kept_nc_std = float(np.sum(nc_w * std_err) / nc_tot) if nc_tot > 1e-12 else 0.0

        n_ctrl = int(np.sum(ctrl))
        exp_ctrl_abs = float(np.sum(abstain_w[ctrl])) if n_ctrl > 0 else 0.0
        ctrl_abs_rate = float(exp_ctrl_abs / float(n_ctrl)) if n_ctrl > 0 else 0.0

        out[f"exact_cov_{round(cov * 100)}pct"] = {
            "target_coverage": cov,
            "exact_keep_mass": round(tot_keep, 6),
            "realized_coverage": round(float(tot_keep / float(n)), 6),
            "measured_standard_error_all_kept": round(kept_std, 6),
            "measured_off_domain_error_all_kept": round(kept_off, 6),
            "measured_full_domain_error_all_kept": round(kept_full, 6),
            "measured_standard_error_noncontrol_kept": round(kept_nc_std, 6),
            "control_abstention_rate": round(ctrl_abs_rate, 6),
            "n_controls_total": n_ctrl,
            "expected_controls_abstained": round(exp_ctrl_abs, 6),
        }
    return out


def verify_exact_fractional_coverage_unit_tests() -> dict[str, Any]:
    """Unit test exact `70.00%` & `85.00%` coverage on `n=48` and `n=64` (distinct & tied)."""
    for n_sz, n_ctrl in ((48, 12), (64, 16)):
        errs = np.linspace(0.05, 0.45, n_sz)
        ctrl = np.array([False] * (n_sz - n_ctrl) + [True] * n_ctrl)
        # 1. Distinct monotone risks
        distinct_r = np.linspace(0.01, 0.99, n_sz)
        c_dist = evaluate_exact_fractional_coverage(errs, distinct_r, ctrl)
        assert abs(c_dist["exact_cov_70pct"]["realized_coverage"] - 0.70) < 1e-9
        assert abs(c_dist["exact_cov_85pct"]["realized_coverage"] - 0.85) < 1e-9
        assert abs(c_dist["exact_cov_100pct"]["realized_coverage"] - 1.00) < 1e-9
        # 2. Constant risk ties (must abstain exact 0.30 of controls & 0.0 order diff!)
        const_r = np.full(n_sz, 0.50)
        c_fwd = evaluate_exact_fractional_coverage(errs, const_r, ctrl)
        c_rev = evaluate_exact_fractional_coverage(errs[::-1], const_r[::-1], ctrl[::-1])
        assert abs(c_fwd["exact_cov_70pct"]["realized_coverage"] - 0.70) < 1e-9
        assert abs(c_fwd["exact_cov_70pct"]["control_abstention_rate"] - 0.30) < 1e-9
        assert (
            abs(
                c_fwd["exact_cov_70pct"]["measured_standard_error_all_kept"]
                - c_rev["exact_cov_70pct"]["measured_standard_error_all_kept"]
            )
            < 1e-12
        )
    return {
        "n48_and_n64_exact_70pct_85pct_verified": True,
        "constant_risk_30pct_control_abstention_and_0_order_diff_verified": True,
    }


def compute_pre_open_evaluation_amendments(
    split_name: str,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    ckpt_root: Path,
    c12_pools: dict[str, Any],
    eval_c12_seqs: np.ndarray,
    eval_c2_dark_seqs: np.ndarray,
    device: str = "cuda",
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Compute Astra's 3 narrow pre-scoring extensions without changing fitted weights."""
    assert split_name in ("dev_val", "sealed_test")

    def load_split_model(cname: str, spec: dict[str, Any]) -> torch.nn.Module:
        bl = torch.load(
            ckpt_root / cname / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    x_eval_c12 = torch.from_numpy(eval_c12_seqs).long().to(device)
    penc_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    q_eval = (eval_c12_seqs[:, 0] + eval_c12_seqs[:, 1]) & 3
    m_j_eval = q_eval == 0
    m_u_eval = q_eval == 1
    m_v_eval = q_eval == 2
    m_bg_eval = q_eval == 3

    # =========================================================================
    # Amendment 1 & 3: C1 Applicable Split Bounds + Source-Preserving Direct-192
    # =========================================================================
    src_role = "dev_src" if split_name == "dev_val" else "sealed_source"
    c1_srcs = [
        s
        for s in manifest["cohorts"]["C1"]
        if s["split"] == split_name and s["role"] == src_role
    ]
    c1_by_cl: dict[str, list[dict[str, Any]]] = {}
    for s in c1_srcs:
        c1_by_cl.setdefault(s["twin_cluster_id"], []).append(s)

    # Compute split-exact applicable axes-only analytical floor: (1/|G|) sum (u_t * v_t / 4)
    target_cells = [(float(s["target_u"]), float(s["target_v"])) for s in c1_srcs]
    cell_floors = [0.25 * u_t * v_t for (u_t, v_t) in target_cells]
    has_11_cell = any(u_t == 1.0 and v_t == 1.0 for (u_t, v_t) in target_cells)
    applicable_split_floor = float(np.mean(cell_floors))

    c1_bnd = bundle["c1"]
    sig_mean_c1 = c1_bnd["coord_sig_mean"].numpy()
    uv_mean_c1 = c1_bnd["coord_uv_mean"].numpy()
    w_enc_c1 = c1_bnd["coord_w_enc"].numpy()
    world_packets_raw = c1_bnd["world_calibration_packets"]

    popt_subsets = select_stratified_p_opt_subsets(c12_pools["P_opt_ids"])
    ad_seqs_192 = c12_index_to_sequences(popt_subsets["p_opt_192_stratified_ids"])
    x_ad192 = torch.from_numpy(ad_seqs_192).long().to(device)
    q_ad192 = (ad_seqs_192[:, 0] + ad_seqs_192[:, 1]) & 3

    direct_arms = (
        "joint_1shot_exact_logits_ref",
        "direct_192_source_preserving_adamw",
        "direct_192_source_preserving_merged_lora_r4",
        "direct_192_true_per_source_target_oracle_adamw",
    )
    am_store: dict[str, dict[str, list[Any]]] = {
        a: {
            "corner_j_mae": [],
            "corner_bg_drift": [],
            "single_target_mae": [],
            "single_prot_drift": [],
            "seed_blocks": [],
            "corner_ed_preds": [],
            "single_ed_preds": [],
        }
        for a in direct_arms
    }
    c1_src_pair_preds: list[tuple[np.ndarray, np.ndarray]] = []
    c1_pair_seed_blocks: list[str] = []

    for cl_id, pspecs in sorted(c1_by_cl.items()):
        assert len(pspecs) == 2
        sa, sb = pspecs[0], pspecs[1]
        pair_suffix = cl_id.rsplit("_", 1)[-1]
        seed_block_id = f"c1_{split_name}_{sa['arch_id']}_{pair_suffix}"

        ma, mb = load_split_model("C1", sa), load_split_model("C1", sb)
        with torch.no_grad():
            sea = F.softmax(ma(x_eval_c12), dim=-1).cpu().numpy()
            seb = F.softmax(mb(x_eval_c12), dim=-1).cpu().numpy()
        c1_src_pair_preds.append((sea.argmax(axis=1), seb.argmax(axis=1)))
        c1_pair_seed_blocks.append(seed_block_id)

        hidden_w_key = "Wplus" if sa["world_sign"] > 0 else "Wminus"
        raw_pkt = world_packets_raw[sa["arch_id"]][hidden_w_key]
        opaque_packet = {
            "axes_sigs": raw_pkt["axes_sigs"].numpy(),
            "axes_uv": raw_pkt["axes_uv"].numpy(),
            "oneshot_exact_probs": raw_pkt["oneshot_exact_probs"].numpy(),
            "oneshot_sampled512_probs": raw_pkt["oneshot_sampled512_probs"].numpy(),
            "oneshot_sampled32_probs": raw_pkt["oneshot_sampled32_probs"].numpy(),
            "full_grid_sigs": raw_pkt["full_grid_sigs"].numpy(),
            "full_grid_uv_hat": raw_pkt["full_grid_uv_hat"].numpy(),
        }

        du_corner = float(sa["target_u"]) - float(sa["u"])
        dv_corner = float(sa["target_v"]) - float(sa["v"])
        if float(sa["u"]) == 0.0:
            du_single, dv_single = 0.75, 0.0
            single_hold_is_v = True
        else:
            du_single, dv_single = 0.0, 0.75
            single_hold_is_v = False

        for arm in direct_arms:
            c_top1: list[np.ndarray] = []
            s_top1: list[np.ndarray] = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                gt_ut_c, gt_vt_c = float(sc["target_u"]), float(sc["target_v"])
                gt_ut_s = float(sc["u"]) + du_single
                gt_vt_s = float(sc["v"]) + dv_single

                if arm == "joint_1shot_exact_logits_ref":
                    with torch.no_grad():
                        pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    uh, vh = infer_c1_coords_data_driven(
                        pre, sig_mean_c1, uv_mean_c1, w_enc_c1
                    )
                    pt_c = predict_c1_surface_from_opaque_packet(
                        "joint_1shot_exact_logits",
                        pre,
                        uh,
                        vh,
                        float(np.clip(uh + du_corner, 0.0, 1.0)),
                        float(np.clip(vh + dv_corner, 0.0, 1.0)),
                        opaque_packet,
                    )
                    pt_s = predict_c1_surface_from_opaque_packet(
                        "joint_1shot_exact_logits",
                        pre,
                        uh,
                        vh,
                        float(np.clip(uh + du_single, 0.0, 1.0)),
                        float(np.clip(vh + dv_single, 0.0, 1.0)),
                        opaque_packet,
                    )
                    em_c = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, pt_c
                    )
                    em_s = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, pt_s
                    )
                elif arm in (
                    "direct_192_source_preserving_adamw",
                    "direct_192_source_preserving_merged_lora_r4",
                ):
                    with torch.no_grad():
                        src_ad_np = F.softmax(mc(x_ad192), dim=-1).cpu().numpy()
                    # Command B: target on q_mod in {0,1,2}; measured source on q_mod == 3!
                    tgt_c_np = c1_target_probs(
                        ad_seqs_192, gt_ut_c, gt_vt_c, sc["world_sign"], 0
                    ).copy()
                    m_prot_c = q_ad192 == 3
                    tgt_c_np[m_prot_c] = src_ad_np[m_prot_c]

                    # Command A: target on changed trait + joint; measured source on held + q_mod==3!
                    tgt_s_np = c1_target_probs(
                        ad_seqs_192, gt_ut_s, gt_vt_s, sc["world_sign"], 0
                    ).copy()
                    m_prot_s = (
                        (q_ad192 == 2) | (q_ad192 == 3)
                        if single_hold_is_v
                        else (q_ad192 == 1) | (q_ad192 == 3)
                    )
                    tgt_s_np[m_prot_s] = src_ad_np[m_prot_s]

                    mode_k = (
                        "adamw_full"
                        if arm == "direct_192_source_preserving_adamw"
                        else "merged_lora"
                    )
                    em_c, _ = run_direct_subject_edit_baseline(
                        mc,
                        sc["arch_id"],
                        x_ad192,
                        torch.from_numpy(tgt_c_np).to(device),
                        mode=mode_k,
                        steps=35,
                    )
                    em_s, _ = run_direct_subject_edit_baseline(
                        mc,
                        sc["arch_id"],
                        x_ad192,
                        torch.from_numpy(tgt_s_np).to(device),
                        mode=mode_k,
                        steps=35,
                    )
                else:
                    # Explicit per-source target oracle (`sc["sib_id"]` supplied!)
                    pad_c = torch.from_numpy(
                        c1_target_probs(
                            ad_seqs_192,
                            gt_ut_c,
                            gt_vt_c,
                            sc["world_sign"],
                            int(sc["sib_id"]),
                        )
                    ).to(device)
                    pad_s = torch.from_numpy(
                        c1_target_probs(
                            ad_seqs_192,
                            gt_ut_s,
                            gt_vt_s,
                            sc["world_sign"],
                            int(sc["sib_id"]),
                        )
                    ).to(device)
                    em_c, _ = run_direct_subject_edit_baseline(
                        mc, sc["arch_id"], x_ad192, pad_c, mode="adamw_full", steps=35
                    )
                    em_s, _ = run_direct_subject_edit_baseline(
                        mc, sc["arch_id"], x_ad192, pad_s, mode="adamw_full", steps=35
                    )

                with torch.no_grad():
                    ev_c = F.softmax(em_c(x_eval_c12), dim=-1).cpu().numpy()
                    ev_s = F.softmax(em_s(x_eval_c12), dim=-1).cpu().numpy()
                gt_c = c1_target_probs(
                    eval_c12_seqs, gt_ut_c, gt_vt_c, sc["world_sign"], sc["sib_id"]
                )
                gt_s = c1_target_probs(
                    eval_c12_seqs, gt_ut_s, gt_vt_s, sc["world_sign"], sc["sib_id"]
                )

                am_store[arm]["corner_j_mae"].append(
                    float(np.abs(ev_c[m_j_eval, 1] - gt_c[m_j_eval, 1]).mean())
                )
                am_store[arm]["corner_bg_drift"].append(
                    float(np.abs(ev_c[m_bg_eval] - sev[m_bg_eval]).mean())
                )
                if single_hold_is_v:
                    st_m = float(
                        0.5
                        * (
                            np.abs(ev_s[m_u_eval, 2] - gt_s[m_u_eval, 2]).mean()
                            + np.abs(ev_s[m_j_eval, 1] - gt_s[m_j_eval, 1]).mean()
                        )
                    )
                    sp_d = float(np.abs(ev_s[m_v_eval, 3] - sev[m_v_eval, 3]).mean())
                else:
                    st_m = float(
                        0.5
                        * (
                            np.abs(ev_s[m_v_eval, 3] - gt_s[m_v_eval, 3]).mean()
                            + np.abs(ev_s[m_j_eval, 1] - gt_s[m_j_eval, 1]).mean()
                        )
                    )
                    sp_d = float(np.abs(ev_s[m_u_eval, 2] - sev[m_u_eval, 2]).mean())
                am_store[arm]["single_target_mae"].append(st_m)
                am_store[arm]["single_prot_drift"].append(sp_d)
                am_store[arm]["seed_blocks"].append(seed_block_id)
                c_top1.append(ev_c.argmax(axis=1))
                s_top1.append(ev_s.argmax(axis=1))

            am_store[arm]["corner_ed_preds"].append((c_top1[0], c_top1[1]))
            am_store[arm]["single_ed_preds"].append((s_top1[0], s_top1[1]))

    c1_direct_summary: dict[str, Any] = {}
    for idx_d, arm in enumerate(direct_arms):
        if arm == "joint_1shot_exact_logits_ref":
            continue
        label_acc = (
            "EXPLICIT_PER_SOURCE_SIB_ID_ORACLE"
            if "oracle" in arm
            else "MEASURED_SOURCE_CHECKPOINT_REPLAY_ON_PROTECTED_AND_SIBLING_ROWS"
        )
        c1_direct_summary[arm] = {
            "label_access_scope": label_acc,
            "cmd_corner_extrapolation": {
                "corner_joint_prob_mae": cluster_bootstrap_ci(
                    am_store[arm]["corner_j_mae"],
                    am_store[arm]["seed_blocks"],
                    seed=202901 + idx_d + seed_offset,
                ),
                "protected_bg_and_sib_drift_mae": cluster_bootstrap_ci(
                    am_store[arm]["corner_bg_drift"],
                    am_store[arm]["seed_blocks"],
                    seed=202911 + idx_d + seed_offset,
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    am_store[arm]["corner_ed_preds"],
                    c1_src_pair_preds,
                    c1_pair_seed_blocks,
                    support_floor=100,
                ),
            },
            "cmd_single_trait_flip": {
                "target_changed_trait_and_joint_mae": cluster_bootstrap_ci(
                    am_store[arm]["single_target_mae"],
                    am_store[arm]["seed_blocks"],
                    seed=202921 + idx_d + seed_offset,
                ),
                "protected_held_trait_drift_mae": cluster_bootstrap_ci(
                    am_store[arm]["single_prot_drift"],
                    am_store[arm]["seed_blocks"],
                    seed=202931 + idx_d + seed_offset,
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    am_store[arm]["single_ed_preds"],
                    c1_src_pair_preds,
                    c1_pair_seed_blocks,
                    support_floor=100,
                ),
            },
        }

    c1_amendments = {
        "applicable_axes_only_theoretical_bounds": {
            "split_name": split_name,
            "unique_target_cells_in_split": [
                [float(u_c), float(v_c)] for (u_c, v_c) in sorted(set(target_cells))
            ],
            "applicable_split_equal_weight_cell_floor": round(applicable_split_floor, 8),
            "dev_3cell_non_1_1_exact_fraction": "11/64 = 0.171875",
            "sealed_4cell_withheld_corner_exact_fraction": "49/256 = 0.19140625",
            "at_1_1_cell_present_in_split": has_11_cell,
            "at_1_1_exact_floor": 0.25 if has_11_cell else None,
        },
        "original_direct_192_target_adamw_scope_label": (
            "CLASS_SIB0_LABEL_CONTROL_ONLY__EXCLUDED_FROM_SIBLING_COMPARATIVE_CLAIMS"
        ),
        "matched_source_preserving_and_oracle_direct_192_comparators": c1_direct_summary,
        "tost_joint1shot_vs_direct192_source_preserving_adamw_corner_delta_0p02": (
            paired_cluster_tost(
                am_store["joint_1shot_exact_logits_ref"]["corner_j_mae"],
                am_store["direct_192_source_preserving_adamw"]["corner_j_mae"],
                am_store["joint_1shot_exact_logits_ref"]["seed_blocks"],
                delta=0.02,
                higher_is_better=False,
            )
        ),
        "tost_joint1shot_vs_direct192_source_preserving_lora_corner_delta_0p02": (
            paired_cluster_tost(
                am_store["joint_1shot_exact_logits_ref"]["corner_j_mae"],
                am_store["direct_192_source_preserving_merged_lora_r4"]["corner_j_mae"],
                am_store["joint_1shot_exact_logits_ref"]["seed_blocks"],
                delta=0.02,
                higher_is_better=False,
            )
        ),
    }

    # =========================================================================
    # Amendment 2: C2 Exact Fractional Keep Mass `cov * n` (`70.00%` & `85.00%`)
    # =========================================================================
    ke = CanonicalKeyedSetEncoder(z_dim=6).to(device)
    ke.load_state_dict(bundle["c2"]["keyed_set_encoder"], strict=True)
    ke.eval()
    c2_dec = SharedBlockDiagSkipHyperdecoder(
        build_c_arch("c_tf_30k"), z_dim=6, rank=8, trunk_hidden=64
    ).to(device)
    c2_dec.load_state_dict(bundle["c2"]["native_decoder"], strict=True)
    c2_dec.eval()
    kkrr = KeyedKernelLinearRidgeBaseline()
    kkrr.anchor_seqs = bundle["c2"]["keyed_krr"]["anchor_seqs"].numpy()
    kkrr.w_target = bundle["c2"]["keyed_krr"]["w_target"].numpy()
    kkrr.w_risk = bundle["c2"]["keyed_krr"]["w_risk"].numpy()
    blind_cand_scores = bundle["c2"]["blind_pool_384_prompt_scores"].numpy()

    c2_subs = [s for s in manifest["cohorts"]["C2"] if s["split"] == split_name]
    x_dark = torch.from_numpy(eval_c2_dark_seqs).long().to(device)

    panels = {
        "fixed_192": penc_seqs,
        "panel_128": c12_index_to_sequences(c12_pools["P_panel_128_ids"]),
        "panel_64": c12_index_to_sequences(c12_pools["P_panel_64_ids"]),
        "panel_24": c12_index_to_sequences(c12_pools["P_panel_24_ids"]),
        "unseen_192": c12_index_to_sequences(c12_pools["P_enc_unseen_ids"]),
        "template_shift_192": c12_index_to_sequences(
            c12_pools["P_enc_template_shift_ids"]
        ),
        "blind_pool_384": c12_index_to_sequences(
            c12_pools["P_blind_adaptive_384_ids"]
        ),
    }
    priv_scout_96 = np.concatenate(
        [
            penc_seqs[:72],
            c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][:24]),
        ],
        axis=0,
    )
    priv_zoom_rare_96 = np.concatenate(
        [
            c12_index_to_sequences(c12_pools["rare_strat_probe_ids"][:16]),
            c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][24:104]),
        ],
        axis=0,
    )
    priv_zoom_gen_96 = penc_seqs[72:168]

    def _batched_sm(mdl: torch.nn.Module, xt: torch.Tensor) -> np.ndarray:
        chunks = []
        with torch.no_grad():
            for st_i in range(0, int(xt.shape[0]), 1024):
                chunks.append(F.softmax(mdl(xt[st_i : st_i + 1024]), dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    rng_c2 = np.random.default_rng(202655 + seed_offset)
    c2_regs = [
        ("logit_fixed_192x1", "fixed_192", 1, True, "keyed_muat"),
        ("logit_unseen_192x1", "unseen_192", 1, True, "keyed_muat"),
        ("logit_template_shift_192x1", "template_shift_192", 1, True, "keyed_muat"),
        ("logit_unseen_192x1_krr", "unseen_192", 1, True, "keyed_krr"),
        ("sampled_192x1", "fixed_192", 1, False, "keyed_muat"),
        ("sampled_64x3", "panel_64", 3, False, "keyed_muat"),
        ("sampled_24x8", "panel_24", 8, False, "keyed_muat"),
        ("sampled_512_128x4", "panel_128", 4, False, "keyed_muat"),
        ("blind_uncertainty_adaptive_192_sampled", "blind_adaptive", 1, False, "keyed_muat"),
        ("blind_uncertainty_adaptive_192_logit", "blind_adaptive", 1, True, "keyed_muat"),
        ("privileged_known_locator_adaptive_192_control", "priv_adaptive", 1, True, "keyed_muat"),
    ]

    c2_exact_curves: dict[str, Any] = {}
    for rname, bkey, nr, is_lg, ek in c2_regs:
        std_errs, dark_errs, std_ex_b, dark_ex_b, all_r, all_c = [], [], [], [], [], []
        for s in c2_subs:
            ms = load_split_model("C2", s)
            if bkey == "blind_adaptive":
                bp = panels["blind_pool_384"]
                s1_p = bp[:96]
                with torch.no_grad():
                    ps1 = F.softmax(
                        ms(torch.from_numpy(s1_p).long().to(device)), dim=-1
                    ).cpu().numpy()
                os1 = (
                    ps1
                    if is_lg
                    else np.stack(
                        [rng_c2.multinomial(1, ps1[i]) for i in range(96)], axis=0
                    ).astype(np.float32)
                )
                tail_m = float(os1[:, 6:].sum(axis=1).mean())
                rem_p = bp[96:]
                top96 = (
                    np.argsort(-blind_cand_scores[96:])[:96]
                    if tail_m > 0.055
                    else np.arange(96)
                )
                s2_p = rem_p[top96]
                with torch.no_grad():
                    ps2 = F.softmax(
                        ms(torch.from_numpy(s2_p).long().to(device)), dim=-1
                    ).cpu().numpy()
                os2 = (
                    ps2
                    if is_lg
                    else np.stack(
                        [rng_c2.multinomial(1, ps2[i]) for i in range(96)], axis=0
                    ).astype(np.float32)
                )
                pseqs = np.concatenate([s1_p, s2_p], axis=0)
                obsr = np.concatenate([os1, os2], axis=0)
            elif bkey == "priv_adaptive":
                with torch.no_grad():
                    ps1 = F.softmax(
                        ms(torch.from_numpy(priv_scout_96).long().to(device)), dim=-1
                    ).cpu().numpy()
                fseqs = (
                    priv_zoom_rare_96
                    if float(ps1[72:, 7].mean()) > 0.07
                    else priv_zoom_gen_96
                )
                with torch.no_grad():
                    ps2 = F.softmax(
                        ms(torch.from_numpy(fseqs).long().to(device)), dim=-1
                    ).cpu().numpy()
                pseqs = np.concatenate([priv_scout_96, fseqs], axis=0)
                obsr = np.concatenate([ps1, ps2], axis=0)
            else:
                pseqs = panels[bkey]
                mp = pseqs.shape[0]
                with torch.no_grad():
                    ptr = F.softmax(
                        ms(torch.from_numpy(pseqs).long().to(device)), dim=-1
                    ).cpu().numpy()
                obsr = (
                    ptr
                    if is_lg
                    else np.stack(
                        [
                            rng_c2.multinomial(nr, ptr[i]) / float(nr)
                            for i in range(mp)
                        ],
                        axis=0,
                    ).astype(np.float32)
                )

            if ek == "keyed_muat":
                with torch.no_grad():
                    zp, rkp = ke.forward_sorted_batch(
                        torch.from_numpy(pseqs).unsqueeze(0).long().to(device),
                        torch.from_numpy(obsr).unsqueeze(0).float().to(device),
                        torch.full(
                            (1, pseqs.shape[0], 1),
                            32.0 if is_lg else float(nr),
                            device=device,
                        ),
                        canonicalize=True,
                    )
                    fl2 = c2_dec.raw_field(zp)[0]
                rkv = float(rkp[0].item())
            else:
                znp, rkv = kkrr.predict(pseqs, obsr)
                with torch.no_grad():
                    fl2 = c2_dec.raw_field(
                        torch.from_numpy(znp).float().unsqueeze(0).to(device)
                    )[0]

            cm = load_flat_params_into_fresh_model("c_tf_30k", fl2, device=device)
            pcn = _batched_sm(cm, x_eval_c12)
            pdk = _batched_sm(cm, x_dark)
            pgt_std = c2_target_probs(
                eval_c12_seqs, s["family"], s["variant_id"], s["style_param"]
            )
            pgt_dk = c2_target_probs(
                eval_c2_dark_seqs, s["family"], s["variant_id"], s["style_param"]
            )
            std_errs.append(float(js_divergence_np(pcn, pgt_std).mean()))
            dark_errs.append(float(js_divergence_np(pdk, pgt_dk).mean()))
            std_ex_b.append(float(excess_brier_sq_dist_np(pcn, pgt_std).mean()))
            dark_ex_b.append(float(excess_brier_sq_dist_np(pdk, pgt_dk).mean()))
            all_r.append(rkv)
            all_c.append(bool(s["is_abstention_control"]))

        c2_exact_curves[rname] = {
            "exact_fractional_coverage_curve_js": evaluate_exact_fractional_coverage(
                std_errs, all_r, all_c, off_domain_errors=dark_errs
            ),
            "exact_fractional_coverage_curve_excess_brier_sum8": (
                evaluate_exact_fractional_coverage(
                    std_ex_b, all_r, all_c, off_domain_errors=dark_ex_b
                )
            ),
        }

    return {
        "amendment_schema": "muat_m6_02a_pre_open_eval_amendments_v1",
        "original_f1917cb_endpoints_preserved_untouched": True,
        "c1_pre_open_amendments": c1_amendments,
        "c2_exact_fractional_coverage_amendments": {
            "n_subjects_in_split": len(c2_subs),
            "original_floored_endpoint_note": (
                "Original coverage_curve used floor(cov * n) yielding 33/48=0.6875 on "
                "dev_val and 44/64=0.6875 on sealed_test; retained at its actual "
                "realized_coverage alongside exact fractional keep mass cov * n below."
            ),
            "unit_tests": verify_exact_fractional_coverage_unit_tests(),
            "regimes": c2_exact_curves,
        },
    }
