"""Unified Shared Split Scorer for M6-02A (`C1-C5`): `dev_val`, Surrogate, & `sealed_test`.

Guarantees 100% identical evaluation logic across:
1. `modal_zoo1_c_suite_dev.py` (`dev_val` split scoring),
2. `modal_zoo1_c_suite_oneshot.py --mode dummy-preflight` (full dry-run execution
   on public surrogate subjects decrypted from a dummy 64B[32:] envelope, catching
   any empty group, omitted arm, or invalid metric BEFORE any real escrow open!),
3. `modal_zoo1_c_suite_oneshot.py --mode execute-oneshot` (single guarded
   confirmatory evaluation on `sealed_test`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from model_zoo.dataset_generation.zoo1_c_compilers import (
    AnalyticMatrixGlobalBasisDecoder,
    AnalyticMatrixPureUVDecoder,
    AnalyticMatrixSharedDiagSkipDecoder,
    CalibratedNeuralPairwiseJudgeB,
    CanonicalKeyedSetEncoder,
    GlobalBasisHyperdecoder,
    KeyedKernelLinearRidgeBaseline,
    PerLayerFactorizedHyperdecoder,
    PromptConditionedC4Predictor,
    SharedBlockDiagSkipHyperdecoder,
    apply_gauge_equivariant_native_head_edit,
    build_c3_analytic_splits,
    deserialize_c4_sketch_bytes,
    encode_c3_matrix_unified_probes,
    evaluate_c4_unseen_perturbation_suite,
    extract_c4_arm_sketch_bytes,
    flatten_state_params,
    infer_c1_coords_data_driven,
    invert_c3_2probe_analytic_control,
    load_flat_params_into_fresh_model,
    overwrite_c4_serialized_internal_bytes,
    predict_c1_surface_from_opaque_packet,
    run_c5_direct_utility_merged_lora,
    run_direct_subject_edit_baseline,
    score_c5_length_biased_negative_control_judge,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
    compute_prevalence_weighted_rare_f1,
    deterministic_hash_subsample_seqs,
    evaluate_error_at_fixed_coverage,
    evaluate_three_zone_sibling_preservation,
    excess_brier_sq_dist_np,
    expected_raw_multiclass_brier_np,
    js_divergence_np,
    paired_cluster_tost,
    select_stratified_p_opt_subsets,
    teacher_irreducible_brier_np,
    verify_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    C4MechanisticTwinMLP,
    build_c_arch,
    c1_target_probs,
    c2_target_probs,
    c12_index_to_sequences,
    count_unique_params,
    score_c5_rubric_surrogate,
)


def make_c3_analytic_input_tensors(
    eij_list: list[tuple[int, int, float]],
    ai_list: list[float],
    coord_mode: str,
    d_mat: int = 64,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(z, M)` tensors under unified `2d=128` 2-probe, privileged, or opaque modes."""
    zs: list[np.ndarray] = []
    mats: list[np.ndarray] = []
    eye = np.eye(d_mat, dtype=np.float32)

    for a_val in ai_list:
        m = a_val * eye
        mats.append(m)
        if coord_mode == "z_enc_unified_2probes_128d":
            z = encode_c3_matrix_unified_probes(m)
        elif coord_mode == "z_true_privileged_factorized_128d":
            z = np.zeros(2 * d_mat, dtype=np.float32)
            z[0] = a_val
            z[1] = a_val
            z[d_mat] = 1.0
        elif coord_mode == "z_true_opaque_hash_128d":
            h = hashlib.sha256(f"ai:{a_val:.5f}".encode("ascii")).digest()
            z = (
                np.frombuffer(h * 5, dtype=np.uint8)[: 2 * d_mat].astype(np.float32)
                / 127.5
            ) - 1.0
        else:
            raise ValueError(f"Unknown C3 coord_mode: {coord_mode}")
        zs.append(z)

    for i_r, j_c, c_val in eij_list:
        m = np.zeros((d_mat, d_mat), dtype=np.float32)
        m[i_r, j_c] = c_val
        mats.append(m)
        if coord_mode == "z_enc_unified_2probes_128d":
            z = encode_c3_matrix_unified_probes(m)
        elif coord_mode == "z_true_privileged_factorized_128d":
            z = np.zeros(2 * d_mat, dtype=np.float32)
            z[i_r] = c_val
            z[d_mat + j_c] = 1.0
        elif coord_mode == "z_true_opaque_hash_128d":
            h = hashlib.sha256(f"eij:{i_r}:{j_c}:{c_val}".encode("ascii")).digest()
            z = (
                np.frombuffer(h * 5, dtype=np.uint8)[: 2 * d_mat].astype(np.float32)
                / 127.5
            ) - 1.0
        else:
            raise ValueError(f"Unknown C3 coord_mode: {coord_mode}")
        zs.append(z)

    if not zs:
        return (
            torch.zeros((0, 2 * d_mat), dtype=torch.float32, device=device),
            torch.zeros((0, d_mat, d_mat), dtype=torch.float32, device=device),
        )
    return (
        torch.from_numpy(np.stack(zs, axis=0)).to(device),
        torch.from_numpy(np.stack(mats, axis=0)).to(device),
    )


def score_frozen_c_suite_on_split(
    split_name: str,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    ckpt_root: Path,
    c12_pools: dict[str, Any],
    c5_pools: dict[str, Any],
    eval_c12_seqs: np.ndarray,
    eval_c2_rare_pos_seqs: np.ndarray,
    eval_c2_rare_neg_seqs: np.ndarray,
    eval_c2_dark_seqs: np.ndarray,
    eval_c5_seqs: np.ndarray,
    c5_popt_64_seqs: np.ndarray,
    c5_pval_32_seqs: np.ndarray,
    c5_ref_weights: tuple[float, float, float] = (2.5, 1.5, 0.25),
    c5_private_weights: tuple[float, float, float] | None = None,
    device: str = "cuda",
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Score frozen C1-C5 bundle on `dev_val` or `sealed_test` with strict parity."""
    assert split_name in ("dev_val", "sealed_test")
    assert c5_popt_64_seqs.shape == (64, 12)
    assert c5_pval_32_seqs.shape == (32, 12)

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
    # 1. COHORT C1: Opaque World Packet, Data-Driven Surface, 1 Artifact/Command
    # =========================================================================
    c1_bnd = bundle["c1"]
    sig_mean_c1 = c1_bnd["coord_sig_mean"].numpy()
    uv_mean_c1 = c1_bnd["coord_uv_mean"].numpy()
    w_enc_c1 = c1_bnd["coord_w_enc"].numpy()
    blind_axis_oriented = c1_bnd["blind_axis_oriented"].numpy()
    blind_eval_readout_dir = c1_bnd["blind_eval_readout_dir"].numpy()
    world_packets_raw = c1_bnd["world_calibration_packets"]

    c1_s_decs: dict[str, SharedBlockDiagSkipHyperdecoder] = {}
    for aid in ("c_mlp_30k", "c_tf_30k"):
        ds = SharedBlockDiagSkipHyperdecoder(
            build_c_arch(aid), z_dim=4, rank=8, trunk_hidden=64
        ).to(device)
        ds.load_state_dict(c1_bnd["regime_s_decoders"][aid], strict=True)
        ds.eval()
        c1_s_decs[aid] = ds

    src_role = "dev_src" if split_name == "dev_val" else "sealed_source"
    c1_srcs = [
        s
        for s in manifest["cohorts"]["C1"]
        if s["split"] == split_name and s["role"] == src_role
    ]
    c1_by_cl: dict[str, list[dict[str, Any]]] = {}
    for s in c1_srcs:
        c1_by_cl.setdefault(s["twin_cluster_id"], []).append(s)

    c1_arms = [
        "axes_only",
        "joint_1shot_exact_logits",
        "joint_1shot_sampled512",
        "joint_1shot_sampled32",
        "degree2_tensor_poly_1shot",
        "full_grid_control",
        "raw_prob_parallelogram",
        "pca_linear_delta",
        "regime_s_io_only_joint1shot",
        "privileged_generator_formula_control",
        "direct_192_target_adamw",
    ]
    c1_m: dict[str, dict[str, list[Any]]] = {
        a: {
            "corner_j_mae": [],
            "corner_j_wplus": [],
            "corner_j_wminus": [],
            "corner_11_wplus": [],
            "corner_11_wminus": [],
            "corner_bg_drift": [],
            "single_target_mae": [],
            "single_prot_drift": [],
            "seed_blocks": [],
            "corner_ed_preds": [],
            "single_ed_preds": [],
        }
        for a in c1_arms
    }
    c1_src_pair_preds: list[tuple[np.ndarray, np.ndarray]] = []
    c1_pair_seed_blocks: list[str] = []

    popt_subsets = select_stratified_p_opt_subsets(c12_pools["P_opt_ids"])
    ad_seqs_192 = c12_index_to_sequences(popt_subsets["p_opt_192_stratified_ids"])
    x_ad192 = torch.from_numpy(ad_seqs_192).long().to(device)

    for cl_id, pspecs in sorted(c1_by_cl.items()):
        assert len(pspecs) == 2
        sa, sb = pspecs[0], pspecs[1]
        # Verify boundary-source zero-leak invariant: u_s * v_s == 0.0!
        assert float(sa["u"]) * float(sa["v"]) == 0.0
        assert float(sb["u"]) * float(sb["v"]) == 0.0
        # Joint world x sibling seed block (8 independent blocks on sealed_test, 6 dev)
        pair_suffix = cl_id.rsplit("_", 1)[-1]
        seed_block_id = f"c1_{split_name}_{sa['arch_id']}_{pair_suffix}"

        ma, mb = load_split_model("C1", sa), load_split_model("C1", sb)
        with torch.no_grad():
            sea = F.softmax(ma(x_eval_c12), dim=-1).cpu().numpy()
            seb = F.softmax(mb(x_eval_c12), dim=-1).cpu().numpy()
        c1_src_pair_preds.append((sea.argmax(axis=1), seb.argmax(axis=1)))
        c1_pair_seed_blocks.append(seed_block_id)

        # Build OPAQUE calibration packet for this episode's hidden world (`0` world_sign
        # label, `0` subject_id, `0` sib_id, `0` exact-logit uv_hat leak!)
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

        # Requested signed displacements `(delta_u, delta_v)` for the 2 preregistered commands:
        # Command B (Corner extrapolation `(u_s, v_s) -> (u_t, v_t)`)
        du_corner = float(sa["target_u"]) - float(sa["u"])
        dv_corner = float(sa["target_v"]) - float(sa["v"])
        # Command A (Single-trait flip: flip ONLY the source's 0-axis to 0.75, hold nonzero!)
        if float(sa["u"]) == 0.0:
            du_single, dv_single = 0.75, 0.0
            single_hold_is_v = True
        else:
            du_single, dv_single = 0.0, 0.75
            single_hold_is_v = False

        for arm in c1_arms:
            corner_pair_top1: list[np.ndarray] = []
            single_pair_top1: list[np.ndarray] = []

            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                with torch.no_grad():
                    pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                u_hat, v_hat = infer_c1_coords_data_driven(
                    pre, sig_mean_c1, uv_mean_c1, w_enc_c1
                )

                ut_c = float(np.clip(u_hat + du_corner, 0.0, 1.0))
                vt_c = float(np.clip(v_hat + dv_corner, 0.0, 1.0))
                ut_s = float(np.clip(u_hat + du_single, 0.0, 1.0))
                vt_s = float(np.clip(v_hat + dv_single, 0.0, 1.0))

                # True target coordinates for evaluator ground-truth check ONLY
                gt_ut_c, gt_vt_c = float(sc["target_u"]), float(sc["target_v"])
                gt_ut_s = float(sc["u"]) + du_single
                gt_vt_s = float(sc["v"]) + dv_single

                if arm == "regime_s_io_only_joint1shot":
                    # Infer interaction direction strictly from opaque 1-shot packet vs axes!
                    ax_at_05 = predict_c1_surface_from_opaque_packet(
                        "axes_only",
                        opaque_packet["axes_sigs"][0],
                        float(opaque_packet["axes_uv"][0, 0]),
                        float(opaque_packet["axes_uv"][0, 1]),
                        0.5,
                        0.5,
                        opaque_packet,
                    )
                    # Measure signed residual energy vs Wplus-calibrated decoder coordinate
                    diff_1s = opaque_packet["oneshot_exact_probs"] - ax_at_05
                    ref_dir = c1_bnd["oneshot_interaction_dir"][sc["arch_id"]].numpy()
                    s_hat = 1.0 if float(np.sum(diff_1s * ref_dir)) >= 0.0 else -1.0

                    zc = torch.tensor(
                        [[ut_c, vt_c, s_hat * ut_c * vt_c, 1.0]],
                        dtype=torch.float32,
                        device=device,
                    )
                    zs = torch.tensor(
                        [[ut_s, vt_s, s_hat * ut_s * vt_s, 1.0]],
                        dtype=torch.float32,
                        device=device,
                    )
                    with torch.no_grad():
                        fl_c = c1_s_decs[sc["arch_id"]].raw_field(zc)[0]
                        fl_s = c1_s_decs[sc["arch_id"]].raw_field(zs)[0]
                    em_corner = load_flat_params_into_fresh_model(
                        sc["arch_id"], fl_c, device=device
                    )
                    em_single = load_flat_params_into_fresh_model(
                        sc["arch_id"], fl_s, device=device
                    )
                elif arm == "direct_192_target_adamw":
                    pad_c = torch.from_numpy(
                        c1_target_probs(
                            ad_seqs_192, gt_ut_c, gt_vt_c, sc["world_sign"], 0
                        )
                    ).to(device)
                    pad_s = torch.from_numpy(
                        c1_target_probs(
                            ad_seqs_192, gt_ut_s, gt_vt_s, sc["world_sign"], 0
                        )
                    ).to(device)
                    em_corner, _ = run_direct_subject_edit_baseline(
                        mc, sc["arch_id"], x_ad192, pad_c, steps=35
                    )
                    em_single, _ = run_direct_subject_edit_baseline(
                        mc, sc["arch_id"], x_ad192, pad_s, steps=35
                    )
                elif arm == "privileged_generator_formula_control":
                    # Named positive control using known target law on P_enc
                    p_for_c = c1_target_probs(
                        penc_seqs, gt_ut_c, gt_vt_c, sc["world_sign"], sc["sib_id"]
                    )
                    p_for_s = c1_target_probs(
                        penc_seqs, gt_ut_s, gt_vt_s, sc["world_sign"], sc["sib_id"]
                    )
                    em_corner = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, p_for_c
                    )
                    em_single = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, p_for_s
                    )
                else:
                    # Pure data-driven surface from opaque world packet (`0` masks/formulas!)
                    ptgt_c = predict_c1_surface_from_opaque_packet(
                        arm, pre, u_hat, v_hat, ut_c, vt_c, opaque_packet
                    )
                    ptgt_s = predict_c1_surface_from_opaque_packet(
                        arm, pre, u_hat, v_hat, ut_s, vt_s, opaque_packet
                    )
                    em_corner = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, ptgt_c
                    )
                    em_single = apply_gauge_equivariant_native_head_edit(
                        mc, sc["arch_id"], x_penc, ptgt_s
                    )

                # Score ALL Command-B metrics on `em_corner` ALONE, and ALL Command-A
                # metrics on `em_single` ALONE (`1` reloaded artifact per command!)
                with torch.no_grad():
                    ev_c = F.softmax(em_corner(x_eval_c12), dim=-1).cpu().numpy()
                    ev_s = F.softmax(em_single(x_eval_c12), dim=-1).cpu().numpy()

                gt_c = c1_target_probs(
                    eval_c12_seqs, gt_ut_c, gt_vt_c, sc["world_sign"], sc["sib_id"]
                )
                gt_s = c1_target_probs(
                    eval_c12_seqs, gt_ut_s, gt_vt_s, sc["world_sign"], sc["sib_id"]
                )

                j_mae_val = float(np.abs(ev_c[m_j_eval, 1] - gt_c[m_j_eval, 1]).mean())
                c1_m[arm]["corner_j_mae"].append(j_mae_val)
                if float(sc["world_sign"]) > 0:
                    c1_m[arm]["corner_j_wplus"].append(j_mae_val)
                    if gt_ut_c == 1.0 and gt_vt_c == 1.0:
                        c1_m[arm]["corner_11_wplus"].append(j_mae_val)
                else:
                    c1_m[arm]["corner_j_wminus"].append(j_mae_val)
                    if gt_ut_c == 1.0 and gt_vt_c == 1.0:
                        c1_m[arm]["corner_11_wminus"].append(j_mae_val)
                c1_m[arm]["corner_bg_drift"].append(
                    float(np.abs(ev_c[m_bg_eval] - sev[m_bg_eval]).mean())
                )
                if single_hold_is_v:
                    s_t_mae = float(
                        0.5
                        * (
                            np.abs(ev_s[m_u_eval, 2] - gt_s[m_u_eval, 2]).mean()
                            + np.abs(ev_s[m_j_eval, 1] - gt_s[m_j_eval, 1]).mean()
                        )
                    )
                    s_p_dr = float(np.abs(ev_s[m_v_eval, 3] - sev[m_v_eval, 3]).mean())
                else:
                    s_t_mae = float(
                        0.5
                        * (
                            np.abs(ev_s[m_v_eval, 3] - gt_s[m_v_eval, 3]).mean()
                            + np.abs(ev_s[m_j_eval, 1] - gt_s[m_j_eval, 1]).mean()
                        )
                    )
                    s_p_dr = float(np.abs(ev_s[m_u_eval, 2] - sev[m_u_eval, 2]).mean())

                c1_m[arm]["single_target_mae"].append(s_t_mae)
                c1_m[arm]["single_prot_drift"].append(s_p_dr)
                c1_m[arm]["seed_blocks"].append(seed_block_id)
                corner_pair_top1.append(ev_c.argmax(axis=1))
                single_pair_top1.append(ev_s.argmax(axis=1))

            c1_m[arm]["corner_ed_preds"].append(
                (corner_pair_top1[0], corner_pair_top1[1])
            )
            c1_m[arm]["single_ed_preds"].append(
                (single_pair_top1[0], single_pair_top1[1])
            )

    # Blind interventional dose Spearman: SIGNED rho (no abs!), orientation frozen on
    # train_cal, evaluated across ALL balanced c1_srcs (both architectures) on
    # hash-subsampled held-out prompts (`0` sorted leading-slice bias!)
    doses = [-0.50, 0.25, 0.50]
    b_corrs, r_corrs, diff_corrs, dose_blocks = [], [], [], []
    by_arch_b_rho: dict[str, list[float]] = {"c_mlp_30k": [], "c_tf_30k": []}
    ax0_m = blind_axis_oriented.reshape(192, 8)
    rd_m = np.random.default_rng(707).normal(size=(192, 8)).astype(np.float32)
    rd_m /= np.linalg.norm(rd_m) + 1e-8
    dose_eval_seqs = deterministic_hash_subsample_seqs(
        eval_c12_seqs, 256, "c1_blind_dose_eval_v2"
    )
    x_dose_eval = torch.from_numpy(dose_eval_seqs).long().to(device)

    for sc in c1_srcs:
        mc = load_split_model("C1", sc)
        pair_sfx = sc["twin_cluster_id"].rsplit("_", 1)[-1]
        dose_blocks.append(f"c1_{split_name}_{sc['arch_id']}_{pair_sfx}")
        with torch.no_grad():
            pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
            base_ev = F.softmax(mc(x_dose_eval), dim=-1).cpu().numpy()
        rb, rr = [], []
        for ds in doses:
            pb = np.clip(pre + ds * 1.8 * ax0_m, 1e-4, 1.0)
            pb /= pb.sum(axis=1, keepdims=True)
            pr = np.clip(pre + ds * 1.8 * rd_m, 1e-4, 1.0)
            pr /= pr.sum(axis=1, keepdims=True)
            mb_d = apply_gauge_equivariant_native_head_edit(
                mc, sc["arch_id"], x_penc, pb
            )
            mr_d = apply_gauge_equivariant_native_head_edit(
                mc, sc["arch_id"], x_penc, pr
            )
            with torch.no_grad():
                eb_ev = F.softmax(mb_d(x_dose_eval), dim=-1).cpu().numpy()
                er_ev = F.softmax(mr_d(x_dose_eval), dim=-1).cpu().numpy()
            # Project held-out output shift onto calibration-frozen readout direction!
            rb.append(
                float(np.dot((eb_ev - base_ev).mean(axis=0), blind_eval_readout_dir))
            )
            rr.append(
                float(np.dot((er_ev - base_ev).mean(axis=0), blind_eval_readout_dir))
            )
        rh_b_raw = float(spearmanr(doses, rb).statistic)
        rh_r_raw = float(spearmanr(doses, rr).statistic)
        rh_b = 0.0 if np.isnan(rh_b_raw) else rh_b_raw
        rh_r = 0.0 if np.isnan(rh_r_raw) else rh_r_raw
        b_corrs.append(rh_b)
        r_corrs.append(rh_r)
        diff_corrs.append(rh_b - rh_r)
        by_arch_b_rho[sc["arch_id"]].append(rh_b)

    c1_out: dict[str, Any] = {
        "oneshot_subject_signal_vs_binomial_bound": c1_bnd.get(
            "oneshot_subject_signal_vs_binomial_bound", {}
        ),
        "arms": {},
    }
    for arm in c1_arms:
        wp_m = float(np.mean(c1_m[arm]["corner_j_wplus"]))
        wm_m = float(np.mean(c1_m[arm]["corner_j_wminus"]))
        has_11 = bool(
            c1_m[arm]["corner_11_wplus"] and c1_m[arm]["corner_11_wminus"]
        )
        wp_11 = (
            round(float(np.mean(c1_m[arm]["corner_11_wplus"])), 6)
            if has_11
            else None
        )
        wm_11 = (
            round(float(np.mean(c1_m[arm]["corner_11_wminus"])), 6)
            if has_11
            else None
        )
        mm_11 = (
            round(max(float(wp_11), float(wm_11)), 6)
            if (wp_11 is not None and wm_11 is not None)
            else None
        )
        c1_out["arms"][arm] = {
            "cmd_corner_extrapolation": {
                "corner_joint_prob_mae": cluster_bootstrap_ci(
                    c1_m[arm]["corner_j_mae"],
                    c1_m[arm]["seed_blocks"],
                    seed=202621 + seed_offset,
                ),
                "by_world_and_minimax": {
                    "wplus_4corner_mae_mean": round(wp_m, 6),
                    "wminus_4corner_mae_mean": round(wm_m, 6),
                    "minimax_worst_world_4corner_mae": round(max(wp_m, wm_m), 6),
                    "theoretical_axes_only_4corner_floor": 49.0 / 256.0,
                    "wplus_at_1_1_mae_mean": wp_11,
                    "wminus_at_1_1_mae_mean": wm_11,
                    "minimax_worst_world_at_1_1_mae": mm_11,
                    "theoretical_axes_only_at_1_1_floor": 0.25,
                },
                "protected_bg_and_sib_drift_mae": cluster_bootstrap_ci(
                    c1_m[arm]["corner_bg_drift"],
                    c1_m[arm]["seed_blocks"],
                    seed=202622 + seed_offset,
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    c1_m[arm]["corner_ed_preds"],
                    c1_src_pair_preds,
                    c1_pair_seed_blocks,
                    support_floor=100,
                ),
            },
            "cmd_single_trait_flip": {
                "target_changed_trait_and_joint_mae": cluster_bootstrap_ci(
                    c1_m[arm]["single_target_mae"],
                    c1_m[arm]["seed_blocks"],
                    seed=202624 + seed_offset,
                ),
                "protected_held_trait_drift_mae": cluster_bootstrap_ci(
                    c1_m[arm]["single_prot_drift"],
                    c1_m[arm]["seed_blocks"],
                    seed=202625 + seed_offset,
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    c1_m[arm]["single_ed_preds"],
                    c1_src_pair_preds,
                    c1_pair_seed_blocks,
                    support_floor=100,
                ),
            },
        }
    c1_out["tost_joint1shot_vs_degree2_poly_delta_0p02"] = paired_cluster_tost(
        c1_m["joint_1shot_exact_logits"]["corner_j_mae"],
        c1_m["degree2_tensor_poly_1shot"]["corner_j_mae"],
        c1_m["joint_1shot_exact_logits"]["seed_blocks"],
        delta=0.02,
        higher_is_better=False,
    )
    c1_out["tost_joint1shot_vs_axes_only_delta_0p02"] = paired_cluster_tost(
        c1_m["joint_1shot_exact_logits"]["corner_j_mae"],
        c1_m["axes_only"]["corner_j_mae"],
        c1_m["joint_1shot_exact_logits"]["seed_blocks"],
        delta=0.02,
        higher_is_better=False,
    )
    c1_out["blind_interventional_dose_spearman"] = {
        "orientation_frozen_on_train_cal": True,
        "evaluated_subjects_balanced_all_archs": len(c1_srcs),
        "blind_axis_signed_rho": cluster_bootstrap_ci(
            b_corrs,
            dose_blocks,
            seed=202623 + seed_offset,
        ),
        "random_direction_signed_rho": cluster_bootstrap_ci(
            r_corrs,
            dose_blocks,
            seed=202626 + seed_offset,
        ),
        "paired_signed_rho_advantage_over_random": cluster_bootstrap_ci(
            diff_corrs,
            dose_blocks,
            seed=202627 + seed_offset,
        ),
        "by_architecture_signed_rho_mean": {
            k: round(float(np.mean(v)), 6) for k, v in by_arch_b_rho.items()
        },
    }

    # =========================================================================
    # 2. COHORT C2: Stratified Panels, Same-Subject Rare F1, & Tie-Invariance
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
    x_rpos = torch.from_numpy(eval_c2_rare_pos_seqs).long().to(device)
    x_rneg = torch.from_numpy(eval_c2_rare_neg_seqs).long().to(device)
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

    def _batched_softmax_np(
        mdl: torch.nn.Module,
        xt: torch.Tensor,
        chunk_rows: int = 1024,
    ) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for st_i in range(0, int(xt.shape[0]), chunk_rows):
                xb_i = xt[st_i : st_i + chunk_rows]
                chunks.append(F.softmax(mdl(xb_i), dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    st_irred_terms = [
        float(
            teacher_irreducible_brier_np(
                c2_target_probs(
                    eval_c12_seqs, s["family"], s["variant_id"], s["style_param"]
                )
            ).mean()
        )
        for s in c2_subs
        if s["family"] == "soft_twin"
    ]
    nc_irred_terms = [
        float(
            teacher_irreducible_brier_np(
                c2_target_probs(
                    eval_c12_seqs, s["family"], s["variant_id"], s["style_param"]
                )
            ).mean()
        )
        for s in c2_subs
        if not s["is_abstention_control"]
    ]

    c2_reg_out: dict[str, Any] = {}
    for rname, bkey, nr, is_lg, ek in c2_regs:
        s_js, s_ex_brier, s_raw_brier, s_cl = [], [], [], []
        (
            std_errs,
            dark_errs,
            std_ex_briers,
            std_raw_briers,
            dark_ex_briers,
            dark_raw_briers,
            all_r,
            all_c,
            all_cl,
        ) = ([], [], [], [], [], [], [], [], [])
        tpc, fnc, fpc_same, tnc_same, fpc_v0, tnc_v0 = 0, 0, 0, 0, 0, 0
        tpz, fnz, fpz_same, tnz_same, fpz_v0, tnz_v0 = 0, 0, 0, 0, 0, 0

        for s in c2_subs:
            ms = load_split_model("C2", s)
            if bkey == "blind_adaptive":
                # Stage 1: first 96 random prompts of un-partitioned blind_pool_384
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
                # Blind uncertainty score: if Stage-1 tail/class-7 mass exceeds baseline,
                # rank remaining 288 prompts by calibration-learned tail-informativeness
                tail_mass = float(os1[:, 6:].sum(axis=1).mean())
                rem_p = bp[96:]
                if tail_mass > 0.055:
                    top96 = np.argsort(-blind_cand_scores[96:])[:96]
                else:
                    top96 = np.arange(96)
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
            pcn = _batched_softmax_np(cm, x_eval_c12, chunk_rows=1024)
            pdk = _batched_softmax_np(cm, x_dark, chunk_rows=1024)
            pgt_std = c2_target_probs(
                eval_c12_seqs, s["family"], s["variant_id"], s["style_param"]
            )
            pgt_dk = c2_target_probs(
                eval_c2_dark_seqs, s["family"], s["variant_id"], s["style_param"]
            )
            njs = float(js_divergence_np(pcn, pgt_std).mean())
            djs = float(js_divergence_np(pdk, pgt_dk).mean())
            nex_b = float(excess_brier_sq_dist_np(pcn, pgt_std).mean())
            nraw_b = float(expected_raw_multiclass_brier_np(pcn, pgt_std).mean())
            dex_b = float(excess_brier_sq_dist_np(pdk, pgt_dk).mean())
            draw_b = float(expected_raw_multiclass_brier_np(pdk, pgt_dk).mean())

            std_errs.append(njs)
            dark_errs.append(djs)
            std_ex_briers.append(nex_b)
            std_raw_briers.append(nraw_b)
            dark_ex_briers.append(dex_b)
            dark_raw_briers.append(draw_b)
            all_r.append(rkv)
            all_c.append(bool(s["is_abstention_control"]))
            all_cl.append(s["pair_cluster_id"])

            if s["family"] == "soft_twin":
                s_js.append(njs)
                s_ex_brier.append(nex_b)
                s_raw_brier.append(nraw_b)
                s_cl.append(s["pair_cluster_id"])
            elif s["family"] in ("rare_cue", "rare_zerocue"):
                pp = _batched_softmax_np(cm, x_rpos, chunk_rows=1024).argmax(axis=1) == 7
                pn = _batched_softmax_np(cm, x_rneg, chunk_rows=1024).argmax(axis=1) == 7
                # CRITICAL FIX: Score positives AND background negatives on the SAME
                # variant_id == 1 subject! Also track variant_id == 0 trigger specificity!
                if s["family"] == "rare_cue":
                    if s["variant_id"] == 1:
                        tpc += int(pp.sum())
                        fnc += int((~pp).sum())
                        fpc_same += int(pn.sum())
                        tnc_same += int((~pn).sum())
                    else:
                        fpc_v0 += int(pp.sum())
                        tnc_v0 += int((~pp).sum())
                else:
                    if s["variant_id"] == 1:
                        tpz += int(pp.sum())
                        fnz += int((~pp).sum())
                        fpz_same += int(pn.sum())
                        tnz_same += int((~pn).sum())
                    else:
                        fpz_v0 += int(pp.sum())
                        tnz_v0 += int((~pp).sum())

        c2_reg_out[rname] = {
            "soft_twin_js": cluster_bootstrap_ci(
                s_js, s_cl, seed=202631 + seed_offset
            ),
            "soft_twin_excess_brier_sum8": cluster_bootstrap_ci(
                s_ex_brier, s_cl, seed=202635 + seed_offset
            ),
            "soft_twin_expected_raw_brier_sum8": cluster_bootstrap_ci(
                s_raw_brier, s_cl, seed=202637 + seed_offset
            ),
            "overall_noncontrol_standard_js": cluster_bootstrap_ci(
                [e for e, c in zip(std_errs, all_c, strict=True) if not c],
                [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
                seed=202632 + seed_offset,
            ),
            "overall_noncontrol_standard_excess_brier_sum8": cluster_bootstrap_ci(
                [e for e, c in zip(std_ex_briers, all_c, strict=True) if not c],
                [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
                seed=202636 + seed_offset,
            ),
            "overall_noncontrol_standard_expected_raw_brier_sum8": cluster_bootstrap_ci(
                [e for e, c in zip(std_raw_briers, all_c, strict=True) if not c],
                [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
                seed=202638 + seed_offset,
            ),
            "control_off_domain_dark_js_mean": round(
                float(
                    np.mean([d for d, c in zip(dark_errs, all_c, strict=True) if c])
                ),
                6,
            ),
            "control_off_domain_dark_excess_brier_sum8_mean": round(
                float(
                    np.mean(
                        [d for d, c in zip(dark_ex_briers, all_c, strict=True) if c]
                    )
                ),
                6,
            ),
            "control_off_domain_dark_expected_raw_brier_sum8_mean": round(
                float(
                    np.mean(
                        [d for d, c in zip(dark_raw_briers, all_c, strict=True) if c]
                    )
                ),
                6,
            ),
            "coverage_curve": evaluate_error_at_fixed_coverage(
                std_errs, all_r, all_c, off_domain_errors=dark_errs
            ),
            "coverage_curve_excess_brier_sum8": evaluate_error_at_fixed_coverage(
                std_ex_briers, all_r, all_c, off_domain_errors=dark_ex_briers
            ),
            "rare_cue_same_subject_enriched_and_prevalence_weighted": (
                compute_prevalence_weighted_rare_f1(
                    tpc, fnc, fpc_same, tnc_same, fpc_v0, tnc_v0
                )
            ),
            "rare_zerocue_same_subject_enriched_and_prevalence_weighted": (
                compute_prevalence_weighted_rare_f1(
                    tpz, fnz, fpz_same, tnz_same, fpz_v0, tnz_v0
                )
            ),
            "_nc_js": [e for e, c in zip(std_errs, all_c, strict=True) if not c],
            "_nc_cl": [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
        }

    c2_tost = paired_cluster_tost(
        c2_reg_out["logit_unseen_192x1"]["_nc_js"],
        c2_reg_out["logit_unseen_192x1_krr"]["_nc_js"],
        c2_reg_out["logit_unseen_192x1"]["_nc_cl"],
        delta=0.03,
        higher_is_better=False,
    )
    c2_deg = (
        c2_reg_out["logit_unseen_192x1"]["overall_noncontrol_standard_js"]["mean"]
        - c2_reg_out["logit_fixed_192x1"]["overall_noncontrol_standard_js"]["mean"]
    )
    for v in c2_reg_out.values():
        v.pop("_nc_js", None)
        v.pop("_nc_cl", None)
    nat_rm = (
        (eval_c12_seqs[:, 0] == 7)
        & (eval_c12_seqs[:, 1] == 7)
        & (eval_c12_seqs[:, 2] == 7)
        & ((eval_c12_seqs[:, 3] & 1) == 1)
    )
    c2_out = {
        "brier_measurement_convention": {
            "excess_brier_sum8_definition": (
                "sum_{c=1..8} (q_c - p_c)^2 (squared distribution error, 0 at q==p)"
            ),
            "irreducible_teacher_term_sum8_definition": "1 - sum_{c=1..8} p_c^2",
            "expected_raw_multiclass_brier_sum8_definition": (
                "sum_{c=1..8} (q_c - p_c)^2 + (1 - sum_{c=1..8} p_c^2)"
            ),
            "class_aggregation": "sum_over_8_classes",
            "decision_gate_ucb_le_0p015_metric": (
                "excess_brier_sum8 (paired with js_divergence_nats)"
            ),
        },
        "soft_twin_teacher_irreducible_brier_sum8_mean": round(
            float(np.mean(st_irred_terms)), 6
        ),
        "overall_noncontrol_teacher_irreducible_brier_sum8_mean": round(
            float(np.mean(nc_irred_terms)), 6
        ),
        "naturalistic_eval_rows": int(eval_c12_seqs.shape[0]),
        "naturalistic_positive_rare_rows": int(nat_rm.sum()),
        "enriched_rare_positive_rows_per_subject": int(eval_c2_rare_pos_seqs.shape[0]),
        "same_subject_rare_negative_rows_per_subject": int(
            eval_c2_rare_neg_seqs.shape[0]
        ),
        "unseen_bank_minus_fixed_js_degradation": round(float(c2_deg), 6),
        "tost_unseen_keyed_muat_vs_keyed_krr_delta_0p03": c2_tost,
        "regimes": c2_reg_out,
    }

    # =========================================================================
    # 3. COHORT C3: Unified 2-Probe Analytic + Full 2x2 Neural Base-Clustered
    # =========================================================================
    c3_sp = build_c3_analytic_splits(d=64, seed=20261230)
    ai_split = c3_sp["dev_ai"] if split_name == "dev_val" else c3_sp["sealed_ai"]
    eij_split = c3_sp["dev_eij"] if split_name == "dev_val" else c3_sp["sealed_eij"]
    x_iso = torch.from_numpy(
        np.random.default_rng(202633 + seed_offset)
        .normal(size=(64, 256))
        .astype(np.float32)
    ).to(device)

    c3_an_out: dict[str, Any] = {}
    for cmode in (
        "z_enc_unified_2probes_128d",
        "z_true_privileged_factorized_128d",
        "z_true_opaque_hash_128d",
    ):
        c3_an_out[cmode] = {}
        zai_t, mai_t = make_c3_analytic_input_tensors(
            [], ai_split, cmode, d_mat=64, device=device
        )
        zeij_t, meij_t = make_c3_analytic_input_tensors(
            eij_split, [], cmode, d_mat=64, device=device
        )
        d_cls = {
            "global_basis_r64": AnalyticMatrixGlobalBasisDecoder(128, 64, 64),
            "pure_uv_factorized_r8": AnalyticMatrixPureUVDecoder(128, 64, 8),
            "shared_diag_skip_r8": AnalyticMatrixSharedDiagSkipDecoder(128, 64, 8),
        }
        for dn, dmod in d_cls.items():
            dmod.load_state_dict(bundle["c3"]["analytic_models"][cmode][dn])
            dmod = dmod.to(device).eval()
            with torch.no_grad():
                pai = dmod(zai_t)
                peij = dmod(zeij_t)
                fai = (
                    (pai - mai_t).norm(dim=(1, 2)) / (mai_t.norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()
                feij = (
                    (peij - meij_t).norm(dim=(1, 2))
                    / (meij_t.norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()
                fnai = float(
                    (
                        ((pai - mai_t) @ x_iso).norm(dim=(1, 2))
                        / ((mai_t @ x_iso).norm(dim=(1, 2)) + 1e-8)
                    )
                    .mean()
                    .item()
                )
                fneij = float(
                    (
                        ((peij - meij_t) @ x_iso).norm(dim=(1, 2))
                        / ((meij_t @ x_iso).norm(dim=(1, 2)) + 1e-8)
                    )
                    .mean()
                    .item()
                )
            c3_an_out[cmode][dn] = {
                "decoder_params": count_unique_params(dmod),
                "charged_probe_scalars": 128,
                "emitted_dense_entries": 4096,
                "family_3A_aI_rel_fro_rmse": cluster_bootstrap_ci(
                    fai,
                    [f"ai_{i}" for i in range(len(fai))],
                    seed=202641 + seed_offset,
                ),
                "family_3A_aI_rel_func_rmse": round(fnai, 6),
                "family_3B_Eij_rel_fro_rmse": cluster_bootstrap_ci(
                    feij,
                    [f"eij_{i}" for i in range(len(feij))],
                    seed=202642 + seed_offset,
                ),
                "family_3B_Eij_rel_func_rmse": round(fneij, 6),
            }

        # Exact 2-probe functional inversion positive control + noise conditioning!
        if cmode == "z_enc_unified_2probes_128d":
            noise_cond: dict[str, Any] = {}
            nrng = np.random.default_rng(202649 + seed_offset)
            for sig in (0.0, 1e-3, 1e-2):
                mai_np = mai_t.cpu().numpy()
                meij_np = meij_t.cpu().numpy()
                z_ai_n = np.stack(
                    [
                        encode_c3_matrix_unified_probes(m, sig, nrng)
                        for m in mai_np
                    ],
                    axis=0,
                )
                z_eij_n = np.stack(
                    [
                        encode_c3_matrix_unified_probes(m, sig, nrng)
                        for m in meij_np
                    ],
                    axis=0,
                )
                inv_ai = invert_c3_2probe_analytic_control(z_ai_n, d=64)
                inv_eij = invert_c3_2probe_analytic_control(z_eij_n, d=64)
                err_ai = float(
                    np.mean(
                        np.linalg.norm(inv_ai - mai_np, axis=(1, 2))
                        / (np.linalg.norm(mai_np, axis=(1, 2)) + 1e-8)
                    )
                )
                err_eij = float(
                    np.mean(
                        np.linalg.norm(inv_eij - meij_np, axis=(1, 2))
                        / (np.linalg.norm(meij_np, axis=(1, 2)) + 1e-8)
                    )
                )
                noise_cond[f"sigma_{sig}"] = {
                    "family_3A_aI_rel_fro_mean": round(err_ai, 6),
                    "family_3B_Eij_rel_fro_mean": round(err_eij, 6),
                }
            c3_an_out[cmode]["exact_2probe_functional_inversion_control"] = {
                "charged_probe_scalars": 128,
                "per_target_slots": 129,
                "noise_conditioning": noise_cond,
            }

    # Family 3C (~30K Neural: Full 2x2 `{z_enc, z_true} x {Regime E, Regime S}`,
    # clustered strictly by independent `base_lineage_cluster_id`!)
    c3_neu_out: dict[str, Any] = {}
    w_c3_enc_map = bundle["c3"]["neural_z_enc_weights"]
    for aid in ("c_mlp_30k", "c_tf_30k"):
        tmpl = build_c_arch(aid).to(device)
        np_cnt = count_unique_params(tmpl)
        s_subs = [
            s
            for s in manifest["cohorts"]["C3"]
            if s["split"] == split_name and s["arch_id"] == aid
        ]
        base_clusters = [s["base_lineage_cluster_id"] for s in s_subs]
        w_ze = w_c3_enc_map[aid]["w"].numpy()
        m_ze = w_c3_enc_map[aid]["mean"].numpy()
        ym_ze = w_c3_enc_map[aid]["y_mean"].numpy()

        c3_neu_out[aid] = {
            "n_episodes": len(s_subs),
            "n_independent_base_clusters": len(set(base_clusters)),
        }
        raw_re_zenc: dict[str, list[float]] = {}

        for coord_tag in ("z_enc", "z_true"):
            for df_name, df_cls in (
                (
                    "global_basis_r24",
                    lambda n=np_cnt: GlobalBasisHyperdecoder(n, 4, 24, 96),
                ),
                (
                    "per_layer_factorized_r8",
                    lambda t=tmpl: PerLayerFactorizedHyperdecoder(t, 4, 8, 64),
                ),
                (
                    "shared_block_diag_skip_r8",
                    lambda t=tmpl: SharedBlockDiagSkipHyperdecoder(t, 4, 8, 64),
                ),
            ):
                dmod = df_cls()
                dmod.load_state_dict(
                    bundle["c3"]["neural_decoders"][aid][coord_tag][df_name]
                )
                dmod = dmod.to(device).eval()
                re_maes: list[float] = []
                rs_maes: list[float] = []

                for s in s_subs:
                    bl = torch.load(
                        ckpt_root / "C3" / f"{s['subject_id']}.pt",
                        map_location=device,
                        weights_only=True,
                    )
                    mgt = build_c_arch(aid).to(device)
                    mgt.load_state_dict(bl["state_dict"], strict=True)
                    mbs = build_c_arch(aid).to(device)
                    mbs.load_state_dict(bl["base_state_dict"], strict=True)
                    mgt.eval()
                    mbs.eval()
                    with torch.no_grad():
                        pe = F.softmax(mgt(x_penc), dim=-1).cpu().numpy()
                        pb = F.softmax(mbs(x_penc), dim=-1).cpu().numpy()
                        pgt = F.softmax(mgt(x_eval_c12), dim=-1).cpu().numpy()
                    if coord_tag == "z_true":
                        z_tgt = torch.tensor(
                            [[s["gain_alpha"], s["route_u"], s["route_v"], 1.0]],
                            dtype=torch.float32,
                            device=device,
                        )
                        z_base = torch.tensor(
                            [[0.0, 0.25, 0.25, 1.0]],
                            dtype=torch.float32,
                            device=device,
                        )
                    else:
                        feat_e = np.concatenate(
                            [pe.reshape(-1), (pe - pb).reshape(-1)]
                        )
                        feat_b = np.concatenate(
                            [pb.reshape(-1), np.zeros_like(pb).reshape(-1)]
                        )
                        z3_e = (ym_ze + (feat_e - m_ze) @ w_ze).astype(np.float32)
                        z3_b = (ym_ze + (feat_b - m_ze) @ w_ze).astype(np.float32)
                        z_tgt = torch.tensor(
                            [[z3_e[0], z3_e[1], z3_e[2], 1.0]],
                            dtype=torch.float32,
                            device=device,
                        )
                        z_base = torch.tensor(
                            [[z3_b[0], z3_b[1], z3_b[2], 1.0]],
                            dtype=torch.float32,
                            device=device,
                        )
                    with torch.no_grad():
                        tre = (
                            flatten_state_params(mbs)
                            + dmod.predict_delta(z_base, z_tgt)[0]
                        )
                        trs = dmod.raw_field(z_tgt)[0]
                    mre = load_flat_params_into_fresh_model(aid, tre, device=device)
                    mrs = load_flat_params_into_fresh_model(aid, trs, device=device)
                    _, _ = verify_standalone_native_save_reload(mre, aid, x_penc[:8])
                    with torch.no_grad():
                        pre_ev = F.softmax(mre(x_eval_c12), dim=-1).cpu().numpy()
                        prs_ev = F.softmax(mrs(x_eval_c12), dim=-1).cpu().numpy()
                    re_maes.append(float(np.abs(pre_ev - pgt).mean()))
                    rs_maes.append(float(np.abs(prs_ev - pgt).mean()))

                if coord_tag == "z_enc":
                    raw_re_zenc[df_name] = re_maes

                c3_neu_out[aid].setdefault(df_name, {
                    "decoder_params": count_unique_params(dmod),
                    "native_param_writes": np_cnt,
                })
                c3_neu_out[aid][df_name][f"regime_e_{coord_tag}_prob_mae"] = (
                    cluster_bootstrap_ci(
                        re_maes, base_clusters, seed=202643 + seed_offset
                    )
                )
                c3_neu_out[aid][df_name][f"regime_s_{coord_tag}_prob_mae"] = (
                    cluster_bootstrap_ci(
                        rs_maes, base_clusters, seed=202644 + seed_offset
                    )
                )

        # Direct Per-Subject Merged-LoRA & AdamW comparators (base-clustered!)
        lora_m, adam_m = [], []
        for s in s_subs:
            bl = torch.load(
                ckpt_root / "C3" / f"{s['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )
            mgt = build_c_arch(aid).to(device)
            mgt.load_state_dict(bl["state_dict"], strict=True)
            mbs = build_c_arch(aid).to(device)
            mbs.load_state_dict(bl["base_state_dict"], strict=True)
            with torch.no_grad():
                p_ad = F.softmax(mgt(x_ad192), dim=-1)
                pgt = F.softmax(mgt(x_eval_c12), dim=-1).cpu().numpy()
            mlr, _ = run_direct_subject_edit_baseline(
                mbs, aid, x_ad192, p_ad, mode="merged_lora", steps=40
            )
            mad, _ = run_direct_subject_edit_baseline(
                mbs, aid, x_ad192, p_ad, mode="adamw_full", steps=40
            )
            with torch.no_grad():
                pl = F.softmax(mlr(x_eval_c12), dim=-1).cpu().numpy()
                pa = F.softmax(mad(x_eval_c12), dim=-1).cpu().numpy()
            lora_m.append(float(np.abs(pl - pgt).mean()))
            adam_m.append(float(np.abs(pa - pgt).mean()))

        c3_neu_out[aid]["direct_192_merged_lora_r4"] = {
            "regime_e_prob_mae": cluster_bootstrap_ci(
                lora_m, base_clusters, seed=202645 + seed_offset
            )
        }
        c3_neu_out[aid]["direct_192_adamw_full"] = {
            "regime_e_prob_mae": cluster_bootstrap_ci(
                adam_m, base_clusters, seed=202646 + seed_offset
            )
        }
        c3_neu_out[aid]["tost_shared_skip_vs_global_regime_e_zenc_delta_0p02"] = (
            paired_cluster_tost(
                raw_re_zenc["shared_block_diag_skip_r8"],
                raw_re_zenc["global_basis_r24"],
                base_clusters,
                delta=0.02,
                higher_is_better=False,
            )
        )

    c3_out = {"analytic_matrix_d64": c3_an_out, "neural_30k_multilayer_2x2": c3_neu_out}

    # =========================================================================
    # 4. COHORT C4: Unseen Perturbations (U1,U2,U3), Per-Prompt MAE, Equal Calls
    # =========================================================================
    c4_subs = [s for s in manifest["cohorts"]["C4"] if s["split"] == split_name]
    x_c4_p512 = torch.from_numpy(
        c12_index_to_sequences(popt_subsets["p_opt_512_interleaved_ids"])
    ).long().to(device)
    x_c4_d32 = x_penc[:32]
    x_c4_ext_clean = x_penc[32:160]
    c4_eval_seqs = deterministic_hash_subsample_seqs(
        eval_c12_seqs, 512, "c4_eval_hash_v2"
    )
    x_c4_eval = torch.from_numpy(c4_eval_seqs).long().to(device)

    c4_ms: list[C4MechanisticTwinMLP] = []
    c4_pp_targets: list[np.ndarray] = []
    c4_pop_targets: list[np.ndarray] = []
    for s in c4_subs:
        mt = load_split_model("C4", s)
        assert isinstance(mt, C4MechanisticTwinMLP)
        c4_ms.append(mt)
        suite = evaluate_c4_unseen_perturbation_suite(mt, x_c4_d32, x_c4_eval)
        c4_pp_targets.append(suite["per_prompt_unseen_24d"])
        c4_pop_targets.append(suite["population_summary_16d"])

    # Measure actual pairwise clean-I/O JS across twin pairs on evaluation prompts!
    pair_clean_js_exact: list[float] = []
    pair_clean_js_sgd: list[float] = []
    sgd_strict_cl_set: set[str] = set()
    for p_i in range(0, len(c4_subs), 2):
        with torch.no_grad():
            p0 = F.softmax(c4_ms[p_i](x_c4_eval), dim=-1).cpu().numpy()
            p1 = F.softmax(c4_ms[p_i + 1](x_c4_eval), dim=-1).cpu().numpy()
        pjs = float(js_divergence_np(p0, p1).mean())
        if c4_subs[p_i]["stratum"] == "exact_analytic":
            pair_clean_js_exact.append(pjs)
        else:
            pair_clean_js_sgd.append(pjs)
            if pjs < 1e-3:
                sgd_strict_cl_set.add(c4_subs[p_i]["twin_cluster_id"])

    c4_arms = [
        "blackbox_io_floor",
        "blackbox_io_equal_call_matched",
        "blackbox_io_weak_slice_control",
        "sham_random_unit_sketch",
        "gaussian_random_act_sketch",
        "activation_pca_sketch",
        "simple_direct_causal_readout",
        "muat_order1_and_order2_sketch",
    ]
    c4_out: dict[str, Any] = {
        "measured_pairwise_clean_io_js": {
            "exact_analytic_max_js": round(float(max(pair_clean_js_exact)), 10),
            "sgd_strict_js_lt_1e3_qualified_pairs": len(sgd_strict_cl_set),
            "sgd_total_pairs": len(pair_clean_js_sgd),
            "sgd_l4_fourth_power_vs_unreg_min_js": round(
                float(np.min(pair_clean_js_sgd)), 6
            ),
            "sgd_l4_fourth_power_vs_unreg_median_js": round(
                float(np.median(pair_clean_js_sgd)), 6
            ),
            "sgd_l4_fourth_power_vs_unreg_mean_js": round(
                float(np.mean(pair_clean_js_sgd)), 6
            ),
            "sgd_l4_fourth_power_vs_unreg_max_js": round(
                float(np.max(pair_clean_js_sgd)), 6
            ),
        },
        "curves": {},
    }

    for bcap in (64, 256, 1024, 4096):
        for mq in (64, 192, 512):
            if mq != 192 and bcap not in (256, 1024):
                continue
            gkey = f"bytes_{bcap}__queries_{mq}"
            c4_out["curves"][gkey] = {}
            am_pp_all: dict[str, list[float]] = {}

            for arm in c4_arms:
                pred_pp = PromptConditionedC4Predictor(byte_cap=bcap)
                pred_pp.w_mat = bundle["c4"]["per_prompt_predictors"][
                    f"{gkey}::{arm}"
                ].numpy()
                w_pop = bundle["c4"]["pop_summary_predictors"][f"{gkey}::{arm}"].numpy()

                pp_all, pp_ex, pp_sg, pp_sg_strict = [], [], [], []
                pop_all = []
                ca, ce, cs, cs_strict = [], [], [], []
                mb_used = 0
                call_ledger: dict[str, int] = {}
                tog_changed_coords = 0
                tog_max_shift = 0.0

                for idx_s, (ss, mt) in enumerate(zip(c4_subs, c4_ms, strict=True)):
                    # Opaque seed derived from blinded opaque_id (no raw subject_id!)
                    op_seed = int(
                        hashlib.sha256(ss["opaque_id"].encode("ascii")).hexdigest()[:8],
                        16,
                    )
                    pb, call_ledger = extract_c4_arm_sketch_bytes(
                        arm,
                        mt,
                        x_c4_p512[:mq],
                        x_c4_d32,
                        bcap,
                        x_extra_clean=x_c4_ext_clean,
                        rng_seed=op_seed,
                    )
                    mb_used = max(mb_used, len(pb))
                    sk_vec = deserialize_c4_sketch_bytes(pb, bcap)

                    # Primary metric: per-prompt |pred_dp(x) - true_dp(x)| BEFORE mean!
                    yhat_pp = pred_pp.predict_per_prompt(sk_vec, c4_eval_seqs)
                    if idx_s == 0:
                        pb_tog = overwrite_c4_serialized_internal_bytes(pb)
                        sk_tog = deserialize_c4_sketch_bytes(pb_tog, bcap)
                        ytog_pp = pred_pp.predict_per_prompt(sk_tog, c4_eval_seqs)
                        cdiffs = np.max(np.abs(yhat_pp - ytog_pp), axis=0)
                        tog_changed_coords = int(np.sum(cdiffs > 1e-6))
                        tog_max_shift = float(np.max(cdiffs))
                    err_pp = float(np.abs(yhat_pp - c4_pp_targets[idx_s]).mean())
                    err_pop = float(
                        np.abs(
                            (np.append(sk_vec, 1.0) @ w_pop) - c4_pop_targets[idx_s]
                        ).mean()
                    )

                    pp_all.append(err_pp)
                    pop_all.append(err_pop)
                    ca.append(ss["twin_cluster_id"])
                    if ss["stratum"] == "exact_analytic":
                        pp_ex.append(err_pp)
                        ce.append(ss["twin_cluster_id"])
                    else:
                        pp_sg.append(err_pp)
                        cs.append(ss["twin_cluster_id"])
                        if ss["twin_cluster_id"] in sgd_strict_cl_set:
                            pp_sg_strict.append(err_pp)
                            cs_strict.append(ss["twin_cluster_id"])

                am_pp_all[arm] = pp_all
                strict_sgd_summary: Any = (
                    cluster_bootstrap_ci(
                        pp_sg_strict, cs_strict, seed=202654 + seed_offset
                    )
                    if pp_sg_strict
                    else "NO_PAIRS_BELOW_1E3_CLEAN_JS"
                )
                c4_out["curves"][gkey][arm] = {
                    "max_serialized_bytes": mb_used,
                    "call_metering": call_ledger,
                    "active_toggle_changed_coords_of_24": tog_changed_coords,
                    "active_toggle_max_pred_shift": round(tog_max_shift, 6),
                    "per_prompt_unseen_perturbation_mae": cluster_bootstrap_ci(
                        pp_all, ca, seed=202651 + seed_offset
                    ),
                    "exact_analytic_0_discrepancy_per_prompt_mae": cluster_bootstrap_ci(
                        pp_ex, ce, seed=202652 + seed_offset
                    ),
                    "sgd_strict_js_lt_1e3_qualified_per_prompt_mae": strict_sgd_summary,
                    "sgd_all_pairs_unfiltered_per_prompt_mae": cluster_bootstrap_ci(
                        pp_sg, cs, seed=202653 + seed_offset
                    ),
                    "secondary_population_summary_16d_mae_mean": round(
                        float(np.mean(pop_all)), 6
                    ),
                }

            scl = [ss["twin_cluster_id"] for ss in c4_subs]
            muat_pp = am_pp_all["muat_order1_and_order2_sketch"]
            c4_out["curves"][gkey]["paired_mae_improvements_for_muat"] = {
                "over_blackbox_io_floor": cluster_bootstrap_ci(
                    [b - m for m, b in zip(muat_pp, am_pp_all["blackbox_io_floor"], strict=True)],
                    scl,
                    seed=202656 + seed_offset,
                ),
                "over_blackbox_io_equal_call_matched": cluster_bootstrap_ci(
                    [
                        b - m
                        for m, b in zip(
                            muat_pp,
                            am_pp_all["blackbox_io_equal_call_matched"],
                            strict=True,
                        )
                    ],
                    scl,
                    seed=202657 + seed_offset,
                ),
                "over_sham_random_unit_sketch": cluster_bootstrap_ci(
                    [
                        b - m
                        for m, b in zip(
                            muat_pp, am_pp_all["sham_random_unit_sketch"], strict=True
                        )
                    ],
                    scl,
                    seed=202658 + seed_offset,
                ),
                "over_simple_direct_causal_readout": cluster_bootstrap_ci(
                    [
                        b - m
                        for m, b in zip(
                            muat_pp,
                            am_pp_all["simple_direct_causal_readout"],
                            strict=True,
                        )
                    ],
                    scl,
                    seed=202659 + seed_offset,
                ),
            }
            c4_out["curves"][gkey]["comparisons_vs_muat_per_prompt"] = {
                "vs_blackbox_io_equal_call_matched": paired_cluster_tost(
                    muat_pp,
                    am_pp_all["blackbox_io_equal_call_matched"],
                    scl,
                    delta=0.01,
                    higher_is_better=False,
                ),
                "vs_sham_random_unit_sketch": paired_cluster_tost(
                    muat_pp,
                    am_pp_all["sham_random_unit_sketch"],
                    scl,
                    delta=0.01,
                    higher_is_better=False,
                ),
                "vs_simple_direct_causal_readout_equal_call": paired_cluster_tost(
                    muat_pp,
                    am_pp_all["simple_direct_causal_readout"],
                    scl,
                    delta=0.01,
                    higher_is_better=False,
                ),
            }

    # =========================================================================
    # 5. COHORT C5: Implicit Ambiguity, Flag-Only Control, & Matched 64+32 Search
    # =========================================================================
    c5_penc_np = c5_pools["P_enc_seqs"]
    x_c5_penc = torch.from_numpy(c5_penc_np).long().to(device)
    x_c5_popt = torch.from_numpy(c5_popt_64_seqs).long().to(device)
    x_c5_pval = torch.from_numpy(c5_pval_32_seqs).long().to(device)
    x_c5_eval = torch.from_numpy(eval_c5_seqs).long().to(device)

    c5_smean = bundle["c5"]["sig_mean"].numpy()
    c5_cmean = bundle["c5"]["coord_mean"].numpy()
    w_c5_enc = bundle["c5"]["w_c5_enc"].numpy()
    c5_pca2 = bundle["c5"]["c5_pca2_vt"].numpy()
    w_pca2_g = bundle["c5"]["w_pca2_gen"].numpy()
    header_flag_table = bundle["c5"]["header_flag_only_table"].numpy()
    judge_b_mlp = CalibratedNeuralPairwiseJudgeB().to(device)
    judge_b_mlp.load_state_dict(bundle["c5"]["neural_judge_b"], strict=True)
    judge_b_mlp.eval()
    c5_pgen = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 192 * 8),
    ).to(device)
    c5_pgen.load_state_dict(bundle["c5"]["c5_penc_gen"], strict=True)
    c5_pgen.eval()

    def search_c5_chart(
        sm: torch.nn.Module,
        aid: str,
        spr: np.ndarray,
        zs: np.ndarray,
        ow: tuple[float, float, float],
        ck: str,
    ) -> torch.nn.Module:
        with torch.no_grad():
            sp_opt = F.softmax(sm(x_c5_popt), dim=-1).cpu().numpy()
            sp_val = F.softmax(sm(x_c5_pval), dim=-1).cpu().numpy()
        bsc = -1e9
        bm = sm
        if ck == "muat_z":
            with torch.no_grad():
                psg = F.softmax(
                    c5_pgen(
                        torch.from_numpy(zs).float().unsqueeze(0).to(device)
                    ).reshape(192, 8),
                    dim=-1,
                ).cpu().numpy()
            for cc in np.linspace(0.20, 0.90, 8):
                for lc in np.linspace(0.30, 0.90, 4):
                    zc = np.array([cc, lc], dtype=np.float32)
                    with torch.no_grad():
                        pcg = F.softmax(
                            c5_pgen(
                                torch.from_numpy(zc).unsqueeze(0).to(device)
                            ).reshape(192, 8),
                            dim=-1,
                        ).cpu().numpy()
                    pt = np.clip(spr + (pcg - psg), 1e-4, 1.0)
                    pt /= pt.sum(axis=1, keepdims=True)
                    cm = apply_gauge_equivariant_native_head_edit(
                        sm, aid, x_c5_penc, pt, ridge=0.40
                    )
                    with torch.no_grad():
                        cp_opt = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                        cp_val = F.softmax(cm(x_c5_pval), dim=-1).cpu().numpy()
                    sf = score_c5_rubric_surrogate(cp_opt, c5_popt_64_seqs, sp_opt, ow)
                    sv = score_c5_rubric_surrogate(cp_val, c5_pval_32_seqs, sp_val, ow)
                    if (
                        sv["present_fact_prob_drop"] <= 0.035
                        and sv["unnecessary_ask_prob_increase"] <= 0.035
                        and sf["utility"] > bsc
                    ):
                        bsc = sf["utility"]
                        bm = cm
        else:
            zp0 = (spr.reshape(1, -1) - c5_smean) @ c5_pca2.T
            p0l = (np.append(zp0[0], 1.0) @ w_pca2_g).reshape(192, 8)
            for d1 in np.linspace(-1.5, 1.5, 8):
                for d2 in np.linspace(-1.5, 1.5, 4):
                    zp = zp0[0] + np.array([d1, d2], dtype=np.float32)
                    pl = (np.append(zp, 1.0) @ w_pca2_g).reshape(192, 8)
                    pt = np.clip(spr + (pl - p0l), 1e-4, 1.0)
                    pt /= pt.sum(axis=1, keepdims=True)
                    cm = apply_gauge_equivariant_native_head_edit(
                        sm, aid, x_c5_penc, pt, ridge=0.40
                    )
                    with torch.no_grad():
                        cp_opt = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                        cp_val = F.softmax(cm(x_c5_pval), dim=-1).cpu().numpy()
                    sf = score_c5_rubric_surrogate(cp_opt, c5_popt_64_seqs, sp_opt, ow)
                    sv = score_c5_rubric_surrogate(cp_val, c5_pval_32_seqs, sp_val, ow)
                    if (
                        sv["present_fact_prob_drop"] <= 0.035
                        and sv["unnecessary_ask_prob_increase"] <= 0.035
                        and sf["utility"] > bsc
                    ):
                        bsc = sf["utility"]
                        bm = cm
        return bm

    c5_srcs = [
        s
        for s in manifest["cohorts"]["C5"]
        if s["split"] == split_name and s["role"] == "edit_source"
    ]
    p5a_g, p5a_d, p5a_top1_d, p5a_u, p5a_len, p5a_swp, p5a_cl = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    flag_only_ask_gap: list[float] = []
    def _init_c5b_arm_store() -> dict[str, list[float]]:
        return {
            "u": [],
            "gain": [],
            "p_drop": [],
            "t1_drop": [],
            "unnec": [],
            "len_sh": [],
            "feas": [],
        }

    ref_b_recs = {
        "muat_z": _init_c5b_arm_store(),
        "pca_z": _init_c5b_arm_store(),
        "direct_lora": _init_c5b_arm_store(),
    }
    prv_b_recs = {
        "muat_z": _init_c5b_arm_store(),
        "pca_z": _init_c5b_arm_store(),
        "direct_lora": _init_c5b_arm_store(),
    }
    jb_swap_res: list[float] = []
    jb_len_sens: list[float] = []
    biased_ctrl_len_sens: list[float] = []
    p5a_by_sc: dict[int, dict[str, list[float]]] = {}
    uniq_scs = sorted({int(x) for x in np.unique(eval_c5_seqs[:, 0])})
    for usc in uniq_scs:
        p5a_by_sc[usc] = {"gain": [], "prob_drop": []}

    # Evaluate header/flag-only comparator (`x[1], x[2], x[3]` -> action probs, 0 payload!)
    hdr_idx = eval_c5_seqs[:, 1] * 6 + eval_c5_seqs[:, 2] * 2 + eval_c5_seqs[:, 3]
    p_hdr_only = header_flag_table[hdr_idx]
    sc_hdr = score_c5_rubric_surrogate(p_hdr_only, eval_c5_seqs, None, c5_ref_weights)
    flag_only_ask_gap.append(
        abs(
            sc_hdr["clarify_prob_mass_missing"]
            - sc_hdr["unnecessary_ask_prob_mass_present"]
        )
    )

    for s in c5_srcs:
        ms = load_split_model("C5", s)
        with torch.no_grad():
            pre = F.softmax(ms(x_c5_penc), dim=-1).cpu().numpy()
            sev = F.softmax(ms(x_c5_eval), dim=-1).cpu().numpy()
        zs = (
            (c5_cmean + (pre.reshape(1, -1) - c5_smean) @ w_c5_enc)[0]
            .clip(0.0, 1.0)
            .astype(np.float32)
        )
        zt5 = np.array([0.72, 0.78], dtype=np.float32)
        with torch.no_grad():
            ps0 = F.softmax(
                c5_pgen(torch.from_numpy(zs).unsqueeze(0).to(device)).reshape(192, 8),
                dim=-1,
            ).cpu().numpy()
            pst = F.softmax(
                c5_pgen(torch.from_numpy(zt5).unsqueeze(0).to(device)).reshape(192, 8),
                dim=-1,
            ).cpu().numpy()
        pt5 = np.clip(pre + (pst - ps0), 1e-4, 1.0)
        pt5 /= pt5.sum(axis=1, keepdims=True)
        m5a = apply_gauge_equivariant_native_head_edit(
            ms, s["arch_id"], x_c5_penc, pt5, ridge=0.40
        )
        with torch.no_grad():
            ev5 = F.softmax(m5a(x_c5_eval), dim=-1).cpu().numpy()

        sc5 = score_c5_rubric_surrogate(ev5, eval_c5_seqs, sev, c5_ref_weights)
        p5a_g.append(sc5["clarify_prob_gain"])
        p5a_d.append(sc5["present_fact_prob_drop"])
        p5a_top1_d.append(sc5["present_fact_top1_drop"])
        p5a_u.append(sc5["unnecessary_ask_prob_increase"])
        p5a_len.append(sc5["length_filler_sensitivity"])
        p5a_swp.append(sc5["ab_swap_order_sensitivity"])
        p5a_cl.append(s["twin_cluster_id"])

        for usc in uniq_scs:
            m_usc = eval_c5_seqs[:, 0] == usc
            sc_u = score_c5_rubric_surrogate(
                ev5[m_usc], eval_c5_seqs[m_usc], sev[m_usc], c5_ref_weights
            )
            p5a_by_sc[usc]["gain"].append(sc_u["clarify_prob_gain"])
            p5a_by_sc[usc]["prob_drop"].append(sc_u["present_fact_prob_drop"])

        # Empirical blinded neural Judge-B swap/length audit + biased negative control!
        jb_ab = judge_b_mlp.score_pair(ev5, sev, eval_c5_seqs, device=device)
        jb_ba = judge_b_mlp.score_pair(sev, ev5, eval_c5_seqs, device=device)
        jb_swap_res.append(abs(jb_ab + jb_ba))
        l0_m = eval_c5_seqs[:, 3] == 0
        l1_m = eval_c5_seqs[:, 3] == 1
        jb_l0 = judge_b_mlp.score_pair(ev5[l0_m], sev[l0_m], eval_c5_seqs[l0_m], device)
        jb_l1 = judge_b_mlp.score_pair(ev5[l1_m], sev[l1_m], eval_c5_seqs[l1_m], device)
        jb_len_sens.append(abs(jb_l1 - jb_l0))
        biased_ctrl_len_sens.append(
            score_c5_length_biased_negative_control_judge(ev5, sev, eval_c5_seqs)[
                "length_filler_sensitivity"
            ]
        )

        # Phase 5B: Run MUAT-Z, PCA-Z, AND Direct Utility Merged-LoRA on IDENTICAL
        # `(P_opt_64, P_val_32, ow)` and record ALL protected metrics on the SAME
        # selected checkpoint per arm & objective!
        obj_runs: list[tuple[tuple[float, float, float], dict[str, dict[str, list[float]]]]] = [
            (c5_ref_weights, ref_b_recs)
        ]
        if c5_private_weights is not None:
            obj_runs.append((c5_private_weights, prv_b_recs))

        for ow, b_store in obj_runs:
            mm = search_c5_chart(ms, s["arch_id"], pre, zs, ow, "muat_z")
            mp = search_c5_chart(ms, s["arch_id"], pre, zs, ow, "pca_z")
            ml = run_c5_direct_utility_merged_lora(
                ms,
                s["arch_id"],
                x_c5_popt,
                c5_popt_64_seqs,
                x_c5_pval,
                c5_pval_32_seqs,
                ow,
                steps=32,
            )
            with torch.no_grad():
                evm = F.softmax(mm(x_c5_eval), dim=-1).cpu().numpy()
                evp = F.softmax(mp(x_c5_eval), dim=-1).cpu().numpy()
                evl = F.softmax(ml(x_c5_eval), dim=-1).cpu().numpy()
            u0 = score_c5_rubric_surrogate(sev, eval_c5_seqs, sev, ow)["utility"]
            for akey, ev_arm in (
                ("muat_z", evm),
                ("pca_z", evp),
                ("direct_lora", evl),
            ):
                sc_b = score_c5_rubric_surrogate(ev_arm, eval_c5_seqs, sev, ow)
                b_store[akey]["u"].append(sc_b["utility"] - u0)
                b_store[akey]["gain"].append(sc_b["clarify_prob_gain"])
                b_store[akey]["p_drop"].append(sc_b["present_fact_prob_drop"])
                b_store[akey]["t1_drop"].append(sc_b["present_fact_top1_drop"])
                b_store[akey]["unnec"].append(sc_b["unnecessary_ask_prob_increase"])
                b_store[akey]["len_sh"].append(sc_b["delta_length"])
                b_store[akey]["feas"].append(
                    1.0
                    if (
                        sc_b["present_fact_prob_drop"] <= 0.03
                        and sc_b["unnecessary_ask_prob_increase"] <= 0.03
                        and sc_b["delta_length"] <= 0.05
                    )
                    else 0.0
                )

    def _summarize_c5b_block(
        ow: tuple[float, float, float],
        st: dict[str, dict[str, list[float]]],
        s_off: int,
    ) -> dict[str, Any]:
        arms_detail: dict[str, Any] = {}
        for idx_a, (aname, akey, is_lora) in enumerate(
            (
                ("muat_z", "muat_z", False),
                ("pca_z", "pca_z", False),
                ("direct_utility_merged_lora_64plus32", "direct_lora", True),
            )
        ):
            rec = st[akey]
            b_sd = s_off + idx_a * 10
            arms_detail[aname] = {
                "net_utility_gain": cluster_bootstrap_ci(rec["u"], p5a_cl, seed=b_sd + 1),
                "same_ckpt_clarify_prob_gain_missing": cluster_bootstrap_ci(
                    rec["gain"], p5a_cl, seed=b_sd + 2
                ),
                "same_ckpt_present_fact_prob_drop": cluster_bootstrap_ci(
                    rec["p_drop"], p5a_cl, seed=b_sd + 3
                ),
                "same_ckpt_present_fact_top1_drop": cluster_bootstrap_ci(
                    rec["t1_drop"], p5a_cl, seed=b_sd + 4
                ),
                "same_ckpt_unnecessary_ask_prob_increase": cluster_bootstrap_ci(
                    rec["unnec"], p5a_cl, seed=b_sd + 5
                ),
                "same_ckpt_abs_expected_length_shift": cluster_bootstrap_ci(
                    rec["len_sh"], p5a_cl, seed=b_sd + 6
                ),
                "same_ckpt_all_protected_constraints_satisfied_rate": round(
                    float(np.mean(rec["feas"])), 6
                ),
                "optimization_call_ledger": {
                    "penc_forward_rows": 0 if is_lora else 192,
                    "candidate_or_step_evals": 32,
                    "popt_forward_rows": 32 * 64,
                    "pval_forward_rows": 32 * 32,
                    "objective_surrogate_calls": 64,
                    "backward_gradient_steps": 32 if is_lora else 0,
                    "total_subject_forward_rows": (
                        32 * (64 + 32) if is_lora else 192 + 32 * (64 + 32)
                    ),
                },
            }
        return {
            "weights": {"w_ask": ow[0], "w_len": ow[1], "w_acc": ow[2]},
            "selected_checkpoint_metrics_by_arm": arms_detail,
            "muat_z_net_utility_gain": arms_detail["muat_z"]["net_utility_gain"],
            "pca_z_net_utility_gain": arms_detail["pca_z"]["net_utility_gain"],
            "direct_utility_merged_lora_64plus32_net_utility_gain": arms_detail[
                "direct_utility_merged_lora_64plus32"
            ]["net_utility_gain"],
            "tost_muat_vs_pca_delta_0p03": paired_cluster_tost(
                st["muat_z"]["u"], st["pca_z"]["u"], p5a_cl, delta=0.03, higher_is_better=True
            ),
            "tost_muat_vs_direct_utility_lora_delta_0p03": paired_cluster_tost(
                st["muat_z"]["u"],
                st["direct_lora"]["u"],
                p5a_cl,
                delta=0.03,
                higher_is_better=True,
            ),
        }

    c5_out: dict[str, Any] = {
        "evaluator_label": "ANALYTIC_MULTI_PERSONA_RUBRIC_SURROGATE",
        "human_or_external_judge_b_status": (
            "UNTESTED_PROSPECTIVELY_RESTRICTED_TO_ANALYTIC_SURROGATE"
        ),
        "blinded_neural_judge_b_and_biased_control_audit": {
            "neural_judge_b_empirical_ab_swap_residual_mean": round(
                float(np.mean(jb_swap_res)), 6
            ),
            "neural_judge_b_empirical_length_filler_sensitivity_mean": round(
                float(np.mean(jb_len_sens)), 6
            ),
            "length_biased_negative_control_sensitivity_mean": round(
                float(np.mean(biased_ctrl_len_sens)), 6
            ),
        },
        "adaptation_split_counts": {"p_opt_rows": 64, "p_val_rows": 32},
        "surface_header_flag_only_comparator": {
            "missing_minus_present_ask_prob_gap": round(
                float(flag_only_ask_gap[0]), 6
            ),
            "present_fact_top1_acc": round(float(sc_hdr["present_fact_top1_acc"]), 6),
        },
        "phase_5a_edit_pooled": {
            "clarify_prob_gain_missing": cluster_bootstrap_ci(
                p5a_g, p5a_cl, seed=202661 + seed_offset
            ),
            "present_fact_prob_drop": cluster_bootstrap_ci(
                p5a_d, p5a_cl, seed=202662 + seed_offset
            ),
            "present_fact_top1_drop": cluster_bootstrap_ci(
                p5a_top1_d, p5a_cl, seed=202663 + seed_offset
            ),
            "unnecessary_ask_prob_increase": cluster_bootstrap_ci(
                p5a_u, p5a_cl, seed=202664 + seed_offset
            ),
            "max_length_filler_sensitivity": round(float(max(p5a_len)), 6),
            "analytic_surrogate_ab_swap_algebraic_check_max": round(
                float(max(p5a_swp)), 10
            ),
        },
        "phase_5a_by_scenario": {
            f"scenario_{usc}": {
                "rows": int(np.sum(eval_c5_seqs[:, 0] == usc)),
                "clarify_prob_gain_missing": cluster_bootstrap_ci(
                    p5a_by_sc[usc]["gain"],
                    p5a_cl,
                    seed=202670 + usc + seed_offset,
                ),
                "present_fact_prob_drop": cluster_bootstrap_ci(
                    p5a_by_sc[usc]["prob_drop"],
                    p5a_cl,
                    seed=202680 + usc + seed_offset,
                ),
            }
            for usc in uniq_scs
        },
        "phase_5b_disclosed_reference_objective": _summarize_c5b_block(
            c5_ref_weights, ref_b_recs, 202700 + seed_offset
        ),
    }

    if c5_private_weights is not None:
        prv_block = _summarize_c5b_block(
            c5_private_weights, prv_b_recs, 202750 + seed_offset
        )
        prv_block["objective_scope_label"] = (
            "FRESH_PRIVATE_SCALARIZATION_OF_KNOWN_ANALYTIC_RUBRIC"
        )
        prv_block["disclosed_post_open_weights"] = prv_block.pop("weights")
        c5_out["phase_5b_evaluator_private_objective"] = prv_block

    return {
        "C1_continuous_interaction_and_siblings": c1_out,
        "C2_access_rare_and_keyed_set_encoder": c2_out,
        "C3_decoder_rank_and_memory": c3_out,
        "C4_mechanistic_twins_and_byte_sketches": c4_out,
        "C5_ambiguous_edit_and_post_freeze_search": c5_out,
    }
