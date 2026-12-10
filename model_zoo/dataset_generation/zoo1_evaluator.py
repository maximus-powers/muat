"""Zoo-1 Phase 1: End-to-End Dev Fitting & Split-Agnostic Frozen Evaluator.

Guarantees zero code divergence between `dev_val` validation (`D_eval_dev`) and
the one-shot confirmatory `sealed_test` audit (`P_audit_sealed`):
- `fit_all_zoo1_methods_on_dev`: trains all MUAT encoders/compilers and matched
  baselines strictly on `train_cal` (selecting KRR/RepEng/`#2A`-readout grids on
  `dev_val` ONLY) and returns a serializable `frozen_bundle`.
- `evaluate_frozen_bundle_on_split`: evaluates `frozen_bundle` on either
  `dev_val` or `sealed_test` with zero fitting on the target split, saving and
  reloading every emitted native `state_dict` (`strict=True`).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

from .zoo1_compilers import (
    FactorizedBehavioralEncoder,
    GaussianKRRWeightCompiler,
    LowRankHyperDecoder,
    UnsupervisedBehavioralEncoder,
    align_model_to_anchor_exact_gauge,
    classify_and_reassemble_prototype_signature,
    cluster_bootstrap_ci,
    evaluate_repeng_runtime_hook_non_native,
    fit_per_factor_response_prototypes,
    flatten_model_params,
    js_divergence_probs,
    logits_to_signature,
    paired_tost_decision,
    reload_and_predict_standalone,
    run_exp1_supervised_ft_arms,
    run_exp3_blackbox_kd,
    train_functional_hyperdecoder,
    train_m13_factorized_encoder,
    train_unsupervised_exp2_encoder,
    unflatten_to_state_dict,
)
from .zoo1_phase1 import (
    ARCH_IDS,
    EXP2_ARCH_IDS,
    PREFIX_TOKENS,
    build_arch,
    evaluate_nominal_recipe,
)


def _balanced_binary_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else 0.5
    tnr = float(np.mean(y_pred[neg] == 0)) if np.any(neg) else 0.5
    return 0.5 * (tpr + tnr)


def _score_exp1_preds(
    pr: np.ndarray,
    chg_mask: np.ndarray,
    y_new: np.ndarray,
    m_prot0: np.ndarray,
    m_prot1: np.ndarray,
    src_preds: np.ndarray,
) -> dict[str, float]:
    c_acc = float(np.mean(pr[chg_mask] == y_new[chg_mask]))
    f0 = float(np.mean(pr[m_prot0] != src_preds[m_prot0]))
    f1 = float(np.mean(pr[m_prot1] != src_preds[m_prot1]))
    return {
        "changed_acc": c_acc,
        "prot_flip_max": max(f0, f1),
        "prot_flip_mean": 0.5 * (f0 + f1),
    }


def _score_exp2b_preds(
    pr: np.ndarray,
    m_p8: np.ndarray,
    m_p9: np.ndarray,
    m_p10: np.ndarray,
    y_tgt: np.ndarray,
) -> dict[str, float]:
    ea = float(np.mean(pr[m_p8] == 0))
    kb = float(np.mean(pr[m_p9] == y_tgt[m_p9]))
    gc = float(np.mean(pr[m_p10] == y_tgt[m_p10]))
    return {
        "a_erasure_acc": ea,
        "b_retention_acc": kb,
        "c_acquisition_acc": gc,
        "joint_macro_acc": (ea + kb + gc) / 3.0,
    }


def _score_exp3_logits(
    stu_l: np.ndarray,
    eval_seqs: np.ndarray,
    y_gt: np.ndarray,
    src_eval_pr: np.ndarray,
    src_eval_prob: np.ndarray,
) -> dict[str, float]:
    stu_pr = stu_l.argmax(axis=-1)
    stu_prob = torch.softmax(torch.from_numpy(stu_l), dim=-1).numpy()
    p_accs = [
        float(
            np.mean(
                stu_pr[eval_seqs[:, 0] == pt] == y_gt[eval_seqs[:, 0] == pt]
            )
        )
        for pt in PREFIX_TOKENS
    ]
    return {
        "gt_active_macro_acc": float(np.mean(p_accs)),
        "source_top1_agreement": float(np.mean(stu_pr == src_eval_pr)),
        "source_js_divergence": js_divergence_probs(src_eval_prob, stu_prob),
    }


def _compute_discrete_mig(z_mat: np.ndarray, factors_6: np.ndarray) -> float:
    """Compute Mutual Information Gap across 6 binary behavioral presence factors."""
    z_bin = (z_mat > np.median(z_mat, axis=0, keepdims=True)).astype(np.int64)
    n = float(z_mat.shape[0])
    d_z = z_mat.shape[1]
    migs: list[float] = []
    for f_k in range(factors_6.shape[1]):
        yk = factors_6[:, f_k].astype(np.int64)
        p1 = float(np.mean(yk == 1))
        if p1 <= 1e-6 or p1 >= 1.0 - 1e-6:
            continue
        hy = -(p1 * np.log(p1) + (1.0 - p1) * np.log(1.0 - p1))
        mis: list[float] = []
        for j in range(d_z):
            zj = z_bin[:, j]
            mi = 0.0
            for zv in (0, 1):
                for yv in (0, 1):
                    pxy = float(np.sum((zj == zv) & (yk == yv))) / n
                    if pxy > 1e-9:
                        px = float(np.sum(zj == zv)) / n
                        py = float(np.sum(yk == yv)) / n
                        mi += pxy * np.log(pxy / max(1e-12, px * py))
            mis.append(mi)
        mis_sorted = sorted(mis, reverse=True)
        gap = (mis_sorted[0] - (mis_sorted[1] if len(mis_sorted) > 1 else 0.0)) / hy
        migs.append(float(gap))
    return round(float(np.mean(migs)) if migs else 0.0, 5)


def _load_ckpt_dict(ckpt_root: Path, subj: dict[str, Any]) -> dict[str, torch.Tensor]:
    p = (
        ckpt_root
        / "checkpoints"
        / subj["manifest"]
        / subj["split"]
        / f"{subj['subject_id']}.pt"
    )
    return torch.load(p, map_location="cpu", weights_only=True)


def _batch_eval_checkpoints(
    ckpt_root: Path,
    subjects: list[dict[str, Any]],
    seqs: np.ndarray,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Evaluate a list of subjects on `seqs` returning `{subject_id: (N, 8) logits}`."""
    x_t = torch.from_numpy(seqs).long().to(device)
    out: dict[str, np.ndarray] = {}
    models_by_arch = {a: build_arch(a, 0).to(device) for a in ARCH_IDS}
    for subj in subjects:
        m = models_by_arch[subj["arch_id"]]
        sd = _load_ckpt_dict(ckpt_root, subj)
        m.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
        m.eval()
        with torch.no_grad():
            out[subj["subject_id"]] = (
                m(x_t).detach().cpu().numpy().astype(np.float32)
            )
    return out


def fit_all_zoo1_methods_on_dev(
    manifest: dict[str, Any],
    dev_root: Path,
    banks: dict[str, np.ndarray],
    device: str = "cuda",
    seed: int = 202612,
) -> dict[str, Any]:
    """Train all MUAT encoders, native hypernetwork compilers, and matched baseline
    hyperparameters strictly on `muat-zoo1-dev` (`train_cal` + `dev_val` selection).
    """
    t0 = time.perf_counter()
    penc_seqs = banks["P_enc"]
    palign_seqs = banks["P_align"]
    xcal_seqs = banks["X_cal_pool"]
    deval_dev_seqs = banks["D_eval_dev"]

    # 1. Partition M-13 and M-2 train_cal & dev_val subjects
    m13_cal = [s for s in manifest["subjects_M13"] if s["split"] == "train_cal"]
    m13_dev = [s for s in manifest["subjects_M13"] if s["split"] == "dev_val"]
    m2_cal = [s for s in manifest["subjects_M2"] if s["split"] == "train_cal"]
    m2_dev = [s for s in manifest["subjects_M2"] if s["split"] == "dev_val"]

    # Precompute P_enc and X_cal_pool teacher logits on train_cal ONLY
    t_xcal0 = time.perf_counter()
    m13_cal_penc_map = _batch_eval_checkpoints(
        dev_root, m13_cal, penc_seqs, device=device
    )
    m13_cal_xcal_map = _batch_eval_checkpoints(
        dev_root, m13_cal, xcal_seqs, device=device
    )
    m2_cal_penc_map = _batch_eval_checkpoints(
        dev_root, m2_cal, penc_seqs, device=device
    )
    m2_cal_xcal_map = _batch_eval_checkpoints(
        dev_root, m2_cal, xcal_seqs, device=device
    )
    m13_dev_penc_map = _batch_eval_checkpoints(
        dev_root, m13_dev, penc_seqs, device=device
    )
    m2_dev_penc_map = _batch_eval_checkpoints(
        dev_root, m2_dev, penc_seqs, device=device
    )
    xcal_teacher_sec = round(time.perf_counter() - t_xcal0, 3)

    # ------------------------------------------------------------------
    # 2. M-13 Shared Factorized Encoder + Native Compilers + Falsifiers
    # ------------------------------------------------------------------
    t_m13_0 = time.perf_counter()
    m13_cal_penc = np.stack(
        [m13_cal_penc_map[s["subject_id"]] for s in m13_cal], axis=0
    )
    m13_p_flat, m13_full_sig = logits_to_signature(m13_cal_penc)
    m13_probs_3d = m13_p_flat.reshape(-1, 192, 8)
    m13_recipes = np.array([s["recipe"] for s in m13_cal], dtype=np.int64)

    m13_enc, m13_slot_centroids = train_m13_factorized_encoder(
        m13_full_sig, m13_recipes, d_slot=8, steps=900, seed=seed, device=device
    )
    with torch.no_grad():
        m13_z_cal = (
            m13_enc(torch.from_numpy(m13_full_sig).float().to(device))
            .cpu()
            .numpy()
        )

    m13_proto_bank = fit_per_factor_response_prototypes(m13_probs_3d, m13_recipes)

    m13_muat_decoders: dict[str, dict[str, torch.Tensor]] = {}
    m13_rawprob_decoders: dict[str, dict[str, torch.Tensor]] = {}

    for arch_id in ARCH_IDS:
        idx_a = [
            i for i, s in enumerate(m13_cal) if s["arch_id"] == arch_id
        ]
        probs_xcal_a = np.stack(
            [
                torch.softmax(
                    torch.from_numpy(
                        m13_cal_xcal_map[m13_cal[i]["subject_id"]]
                    ),
                    dim=-1,
                ).numpy()
                for i in idx_a
            ],
            axis=0,
        )
        base_sd_a = _load_ckpt_dict(dev_root, m13_cal[idx_a[0]])

        dec_z = train_functional_hyperdecoder(
            arch_id=arch_id,
            cond_vectors=m13_z_cal[idx_a],
            teacher_xcal_probs=probs_xcal_a,
            xcal_seqs=xcal_seqs,
            penc_probs_for_virt=m13_probs_3d[idx_a],
            init_base_state=base_sd_a,
            rank=32,
            hidden_dim=192,
            steps=2200,
            lr=3e-3,
            seed=seed + 10,
            device=device,
        )
        m13_muat_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in dec_z.state_dict().items()
        }

        # Equivalently trained Raw-Probability -> Native Decoder falsifier!
        dec_raw = train_functional_hyperdecoder(
            arch_id=arch_id,
            cond_vectors=m13_p_flat[idx_a],
            teacher_xcal_probs=probs_xcal_a,
            xcal_seqs=xcal_seqs,
            penc_probs_for_virt=m13_probs_3d[idx_a],
            init_base_state=base_sd_a,
            rank=32,
            hidden_dim=192,
            steps=2200,
            lr=3e-3,
            seed=seed + 20,
            device=device,
        )
        m13_rawprob_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in dec_raw.state_dict().items()
        }
    m13_train_sec = round(time.perf_counter() - t_m13_0, 3)

    # 3. Pre-align M-13 train_cal weights & select KRR + RepEng hyperparams on dev_val
    t_krr0 = time.perf_counter()
    krr_models: dict[str, dict[str, Any]] = {}
    repeng_best_alpha: dict[str, float] = {}
    tmp_eval_dir = Path("/tmp/zoo1_fit_eval")

    for arch_id in ("tiny_mlp", "tiny_transformer"):
        idx_a = [i for i, s in enumerate(m13_cal) if s["arch_id"] == arch_id]
        anchor_m = build_arch(arch_id, 0)
        anchor_m.load_state_dict(_load_ckpt_dict(dev_root, m13_cal[idx_a[0]]))
        unaligned_w: list[np.ndarray] = []
        aligned_w: list[np.ndarray] = []
        fallback_cnt = 0
        for i in idx_a:
            m_i = build_arch(arch_id, 0)
            m_i.load_state_dict(_load_ckpt_dict(dev_root, m13_cal[i]))
            unaligned_w.append(flatten_model_params(m_i))
            m_al, st = align_model_to_anchor_exact_gauge(
                arch_id, anchor_m, m_i, palign_seqs
            )
            if st.get("used_fallback"):
                fallback_cnt += 1
            aligned_w.append(flatten_model_params(m_al))

        x_krr = m13_p_flat[idx_a]
        y_unal = np.stack(unaligned_w, axis=0)
        y_al = np.stack(aligned_w, axis=0)

        # Select (sigma_mult, ridge_lambda) strictly on dev_val episodes!
        dev_eps_a = manifest["exp1_episodes"]["dev_val"][arch_id]
        best_al_cfg = (1.0, 1e-2)
        best_al_score = -1.0
        best_un_cfg = (1.0, 1e-2)
        best_un_score = -1.0

        for sm in (0.5, 1.0, 2.0):
            for rl in (1e-4, 1e-2, 1e-1):
                c_al = GaussianKRRWeightCompiler(arch_id, x_krr, y_al, sm, rl)
                c_un = GaussianKRRWeightCompiler(arch_id, x_krr, y_unal, sm, rl)
                sc_al: list[float] = []
                sc_un: list[float] = []
                for ep in dev_eps_a[:8]:
                    p_src, _ = logits_to_signature(
                        m13_dev_penc_map[ep["source_subject_id"]][None, ...]
                    )
                    ax_i = {"A": 0, "B": 1, "C": 2}[ep["edit_axis"]]
                    q_p = classify_and_reassemble_prototype_signature(
                        m13_proto_bank,
                        p_src[0].reshape(192, 8),
                        override_axis=ax_i,
                        override_variant=int(ep["new_variant"]),
                    )
                    y_tgt = evaluate_nominal_recipe(
                        tuple(ep["target_recipe"]), deval_dev_seqs
                    )
                    pr_al = reload_and_predict_standalone(
                        arch_id,
                        c_al.predict_state_dict(q_p),
                        deval_dev_seqs,
                        tmp_eval_dir,
                        device=device,
                    ).argmax(axis=-1)
                    pr_un = reload_and_predict_standalone(
                        arch_id,
                        c_un.predict_state_dict(q_p),
                        deval_dev_seqs,
                        tmp_eval_dir,
                        device=device,
                    ).argmax(axis=-1)
                    sc_al.append(float(np.mean(pr_al == y_tgt)))
                    sc_un.append(float(np.mean(pr_un == y_tgt)))
                if float(np.mean(sc_al)) > best_al_score:
                    best_al_score = float(np.mean(sc_al))
                    best_al_cfg = (sm, rl)
                if float(np.mean(sc_un)) > best_un_score:
                    best_un_score = float(np.mean(sc_un))
                    best_un_cfg = (sm, rl)

        krr_models[arch_id] = {
            "x_krr": x_krr,
            "y_aligned": y_al,
            "y_unaligned": y_unal,
            "aligned_cfg": best_al_cfg,
            "unaligned_cfg": best_un_cfg,
            "alignment_fallbacks_in_cal": fallback_cnt,
        }

        # Select RepEng alpha in {0.5, 1.0, 2.0} strictly on dev_val
        dev_subj_map = {s["subject_id"]: s for s in m13_dev}
        best_a_val = 1.0
        best_a_sc = -1.0
        for a_cand in (0.5, 1.0, 2.0):
            r_scores: list[float] = []
            for ep in dev_eps_a[:8]:
                s_sd = _load_ckpt_dict(
                    dev_root, dev_subj_map[ep["source_subject_id"]]
                )
                dm_sd = _load_ckpt_dict(
                    dev_root, dev_subj_map[ep["donor_minus_id"]]
                )
                dp_sd = _load_ckpt_dict(
                    dev_root, dev_subj_map[ep["donor_plus_id"]]
                )
                y_tgt = evaluate_nominal_recipe(
                    tuple(ep["target_recipe"]), deval_dev_seqs
                )
                r_pr = evaluate_repeng_runtime_hook_non_native(
                    arch_id,
                    s_sd,
                    dm_sd,
                    dp_sd,
                    penc_seqs,
                    deval_dev_seqs,
                    alpha=a_cand,
                    device=device,
                ).argmax(axis=-1)
                r_scores.append(float(np.mean(r_pr == y_tgt)))
            if float(np.mean(r_scores)) > best_a_sc:
                best_a_sc = float(np.mean(r_scores))
                best_a_val = a_cand
        repeng_best_alpha[arch_id] = best_a_val
    krr_sec = round(time.perf_counter() - t_krr0, 3)

    # ------------------------------------------------------------------
    # 4. M-2 Unsupervised Encoder (`0` Labels!) + PCA-6 + 3 Matched Decoders
    # ------------------------------------------------------------------
    t_m2_0 = time.perf_counter()
    m2_cal_penc = np.stack(
        [m2_cal_penc_map[s["subject_id"]] for s in m2_cal], axis=0
    )
    m2_p_flat, m2_full_sig = logits_to_signature(m2_cal_penc)
    m2_probs_3d = m2_p_flat.reshape(-1, 192, 8)

    # Unsupervised MUAT encoder (sees ONLY m2_probs_3d & m2_full_sig — 0 labels!)
    m2_unsup_enc, m2_p_null = train_unsupervised_exp2_encoder(
        m2_probs_3d, m2_full_sig, d_z=6, steps=1400, seed=seed + 30, device=device
    )
    with torch.no_grad():
        m2_z_cal = (
            m2_unsup_enc(torch.from_numpy(m2_full_sig).float().to(device))
            .cpu()
            .numpy()
        )

    # Linear PCA-6 centered around unlabeled inferred P_null so PCA(A+B)-PCA(A)+PCA(C)
    # has zero constant-offset bias!
    p_null_flat = m2_p_null.reshape(1, -1)
    dp_cal = m2_p_flat - p_null_flat
    _u_svd, _s_svd, vt_svd = np.linalg.svd(dp_cal, full_matrices=False)
    pca6_basis = vt_svd[:6].astype(np.float32)  # (6, 1536)
    m2_pca6_cal = dp_cal @ pca6_basis.T  # (128, 6)

    m2_muat_decoders: dict[str, dict[str, torch.Tensor]] = {}
    m2_rawprob_decoders: dict[str, dict[str, torch.Tensor]] = {}
    m2_pca6_decoders: dict[str, dict[str, torch.Tensor]] = {}

    for arch_id in EXP2_ARCH_IDS:
        idx_a = [i for i, s in enumerate(m2_cal) if s["arch_id"] == arch_id]
        probs_xcal_a = np.stack(
            [
                torch.softmax(
                    torch.from_numpy(
                        m2_cal_xcal_map[m2_cal[i]["subject_id"]]
                    ),
                    dim=-1,
                ).numpy()
                for i in idx_a
            ],
            axis=0,
        )
        base_sd_a = _load_ckpt_dict(dev_root, m2_cal[idx_a[0]])

        d_muat = train_functional_hyperdecoder(
            arch_id=arch_id,
            cond_vectors=m2_z_cal[idx_a],
            teacher_xcal_probs=probs_xcal_a,
            xcal_seqs=xcal_seqs,
            penc_probs_for_virt=m2_probs_3d[idx_a],
            init_base_state=base_sd_a,
            rank=32,
            hidden_dim=192,
            steps=2200,
            lr=3e-3,
            seed=seed + 40,
            device=device,
        )
        m2_muat_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in d_muat.state_dict().items()
        }

        # Equivalently trained Raw-Prob displacement (P - P_null) -> Native Decoder!
        d_raw = train_functional_hyperdecoder(
            arch_id=arch_id,
            cond_vectors=dp_cal[idx_a],
            teacher_xcal_probs=probs_xcal_a,
            xcal_seqs=xcal_seqs,
            penc_probs_for_virt=m2_probs_3d[idx_a],
            init_base_state=base_sd_a,
            rank=32,
            hidden_dim=192,
            steps=2200,
            lr=3e-3,
            seed=seed + 50,
            device=device,
        )
        m2_rawprob_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in d_raw.state_dict().items()
        }

        # Equivalently trained PCA-6 -> Native Decoder!
        d_pca = train_functional_hyperdecoder(
            arch_id=arch_id,
            cond_vectors=m2_pca6_cal[idx_a],
            teacher_xcal_probs=probs_xcal_a,
            xcal_seqs=xcal_seqs,
            penc_probs_for_virt=m2_probs_3d[idx_a],
            init_base_state=base_sd_a,
            rank=32,
            hidden_dim=192,
            steps=2200,
            lr=3e-3,
            seed=seed + 60,
            device=device,
        )
        m2_pca6_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in d_pca.state_dict().items()
        }
    m2_train_sec = round(time.perf_counter() - t_m2_0, 3)

    # 5. Fit frozen post-hoc Exp #2A axis matching & linear probes on M-2 dev_val ONLY
    m2_dev_penc = np.stack(
        [m2_dev_penc_map[s["subject_id"]] for s in m2_dev], axis=0
    )
    m2_dev_p_flat, m2_dev_full_sig = logits_to_signature(m2_dev_penc)
    with torch.no_grad():
        m2_z_dev = (
            m2_unsup_enc(torch.from_numpy(m2_dev_full_sig).float().to(device))
            .cpu()
            .numpy()
        )
    m2_pca6_dev = (m2_dev_p_flat - p_null_flat) @ pca6_basis.T
    exp2a_frozen_probes = _fit_exp2a_probes_on_dev(
        m2_dev, m2_z_dev, m2_pca6_dev, m2_dev_p_flat
    )

    # Also cache train_cal NN lookup tables for Exp #2B and Exp #3
    m13_cal_nn_bank = {
        a: [
            (s["subject_id"], m13_p_flat[i], _load_ckpt_dict(dev_root, s))
            for i, s in enumerate(m13_cal)
            if s["arch_id"] == a
        ]
        for a in ARCH_IDS
    }
    m2_cal_nn_bank = {
        a: [
            (s["subject_id"], m2_p_flat[i], _load_ckpt_dict(dev_root, s))
            for i, s in enumerate(m2_cal)
            if s["arch_id"] == a
        ]
        for a in EXP2_ARCH_IDS
    }

    total_setup_sec = round(time.perf_counter() - t0, 3)
    return {
        "schema_version": "frozen_zoo1_methods_v1",
        "setup_ledger": {
            "m13_train_cal_models": len(m13_cal),
            "m2_train_cal_models": len(m2_cal),
            "x_cal_pool_rows": int(xcal_seqs.shape[0]),
            "x_cal_pool_teacher_sequence_forwards": int(
                (len(m13_cal) + len(m2_cal)) * xcal_seqs.shape[0]
            ),
            "xcal_teacher_precompute_sec": xcal_teacher_sec,
            "m13_encoder_and_6_decoders_train_sec": m13_train_sec,
            "m13_krr_and_repeng_dev_selection_sec": krr_sec,
            "m2_unsup_encoder_and_6_decoders_train_sec": m2_train_sec,
            "total_setup_wall_sec": total_setup_sec,
        },
        "m13_encoder_state": {
            k: v.detach().cpu() for k, v in m13_enc.state_dict().items()
        },
        "m13_slot_centroids": m13_slot_centroids,
        "m13_proto_bank": m13_proto_bank,
        "m13_muat_decoders": m13_muat_decoders,
        "m13_rawprob_decoders": m13_rawprob_decoders,
        "krr_models": krr_models,
        "repeng_best_alpha": repeng_best_alpha,
        "m2_unsup_encoder_state": {
            k: v.detach().cpu() for k, v in m2_unsup_enc.state_dict().items()
        },
        "m2_p_null": m2_p_null,
        "m2_pca6_basis": pca6_basis,
        "m2_muat_decoders": m2_muat_decoders,
        "m2_rawprob_decoders": m2_rawprob_decoders,
        "m2_pca6_decoders": m2_pca6_decoders,
        "exp2a_frozen_probes": exp2a_frozen_probes,
        "m13_cal_nn_bank": m13_cal_nn_bank,
        "m2_cal_nn_bank": m2_cal_nn_bank,
    }


def _extract_m2_labels(subjects: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    rec = np.array([s["recipe"] for s in subjects], dtype=np.int64)
    f6 = np.stack(
        [
            (rec[:, 0] == 1).astype(np.int64),
            (rec[:, 0] == 3).astype(np.int64),
            (rec[:, 1] == 1).astype(np.int64),
            (rec[:, 1] == 2).astype(np.int64),
            (rec[:, 2] == 1).astype(np.int64),
            (rec[:, 2] == 2).astype(np.int64),
        ],
        axis=1,
    )
    wd = np.array(
        [1 if float(s["weight_decay"]) > 1e-3 else 0 for s in subjects],
        dtype=np.int64,
    )
    ep = np.array(
        [1 if int(s["epochs"]) == 150 else 0 for s in subjects],
        dtype=np.int64,
    )
    return {"recipes": rec, "factors_6": f6, "wd": wd, "ep": ep}


def _fit_exp2a_probes_on_dev(
    dev_subjects: list[dict[str, Any]],
    z_dev: np.ndarray,
    pca_dev: np.ndarray,
    raw_dev: np.ndarray,
) -> dict[str, Any]:
    """Fit frozen post-hoc linear probes & 1-to-1 Hungarian axis assignment on dev."""
    lbl = _extract_m2_labels(dev_subjects)
    rec = lbl["recipes"]
    f6 = lbl["factors_6"]

    # 1-to-1 Hungarian matching between 6 coordinates of z and 6 binary primitives
    corr = np.zeros((6, 6), dtype=np.float64)
    for f_i in range(6):
        yf = f6[:, f_i].astype(np.float64)
        yf_c = yf - yf.mean()
        for z_j in range(z_dev.shape[1]):
            zj_c = z_dev[:, z_j] - z_dev[:, z_j].mean()
            denom = max(
                1e-8, float(np.linalg.norm(yf_c) * np.linalg.norm(zj_c))
            )
            corr[f_i, z_j] = float(np.dot(yf_c, zj_c)) / denom
    _, col_ind = linear_sum_assignment(-corr)

    def fit_rep_probes(feat: np.ndarray) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        # Active-variant probes: A (1 vs 3), B (1 vs 2), C (1 vs 2)
        for ax_name, ax_i, pos_v in (("A", 0, 3), ("B", 1, 2), ("C", 2, 2)):
            m_act = rec[:, ax_i] != 0
            y_bin = (rec[m_act, ax_i] == pos_v).astype(np.int64)
            clf = LogisticRegression(class_weight="balanced", max_iter=500)
            clf.fit(feat[m_act], y_bin)
            out_p[f"var_{ax_name}"] = (
                clf.coef_.astype(np.float64),
                clf.intercept_.astype(np.float64),
            )
            y_on = (rec[:, ax_i] != 0).astype(np.int64)
            clf_on = LogisticRegression(class_weight="balanced", max_iter=500)
            clf_on.fit(feat, y_on)
            out_p[f"act_{ax_name}"] = (
                clf_on.coef_.astype(np.float64),
                clf_on.intercept_.astype(np.float64),
            )

        for n_name, y_n in (("wd", lbl["wd"]), ("ep", lbl["ep"])):
            clf_n = LogisticRegression(class_weight="balanced", max_iter=500)
            clf_n.fit(feat, y_n)
            out_p[f"nuis_{n_name}"] = (
                clf_n.coef_.astype(np.float64),
                clf_n.intercept_.astype(np.float64),
            )
            # Within-recipe residualized nuisance probe
            feat_res = feat.copy()
            for r_u in {tuple(r) for r in rec.tolist()}:
                m_r = np.all(rec == np.array(r_u)[None, :], axis=1)
                if np.any(m_r):
                    feat_res[m_r] -= feat_res[m_r].mean(axis=0, keepdims=True)
            clf_nr = LogisticRegression(class_weight="balanced", max_iter=500)
            clf_nr.fit(feat_res, y_n)
            out_p[f"nuis_within_recipe_{n_name}"] = (
                clf_nr.coef_.astype(np.float64),
                clf_nr.intercept_.astype(np.float64),
            )
        return out_p

    return {
        "hungarian_col_for_factor6": col_ind.tolist(),
        "dev_factor_z_corr_matrix": np.round(corr, 4).tolist(),
        "dev_features_for_perm_ctrl": z_dev.astype(np.float32),
        "dev_recipes_for_perm_ctrl": rec.astype(np.int64),
        "dev_wd_for_perm_ctrl": lbl["wd"],
        "dev_ep_for_perm_ctrl": lbl["ep"],
        "muat_z": fit_rep_probes(z_dev),
        "pca6": fit_rep_probes(pca_dev),
        "raw_prob": fit_rep_probes(raw_dev),
    }


def _apply_linear_binary(
    feat: np.ndarray, coef_inter: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    coef, inter = coef_inter
    scores = feat @ coef.T + inter[None, :]
    return (scores[:, 0] > 0.0).astype(np.int64)


def score_exp2a_on_split(
    split_name: str,
    subjects_m2_split: list[dict[str, Any]],
    z_split: np.ndarray,
    pca_split: np.ndarray,
    raw_split: np.ndarray,
    frozen_probes: dict[str, Any],
    seed: int = 202612,
) -> dict[str, Any]:
    """Score `Exp #2A` blind axis alignment & nuisance bounds (2-fold stratified
    out-of-fold CV when `split_name == 'dev_val'`; 100% frozen `dev_val` probes
    when `split_name == 'sealed_test'`).
    """
    lbl = _extract_m2_labels(subjects_m2_split)
    rec = lbl["recipes"]
    f6 = lbl["factors_6"]
    n_subj = len(subjects_m2_split)

    # Residualize within recipe for residualized nuisance check
    def residualize(feat: np.ndarray) -> np.ndarray:
        out = feat.copy()
        for r_u in {tuple(r) for r in rec.tolist()}:
            m_r = np.all(rec == np.array(r_u)[None, :], axis=1)
            if np.any(m_r):
                out[m_r] -= out[m_r].mean(axis=0, keepdims=True)
        return out

    def eval_one_representation(
        rep_key: str, feat: np.ndarray
    ) -> dict[str, Any]:
        feat_res = residualize(feat)
        preds_var: dict[str, np.ndarray] = {}
        preds_act: dict[str, np.ndarray] = {}
        preds_nuis: dict[str, np.ndarray] = {}
        preds_nuis_res: dict[str, np.ndarray] = {}

        if split_name == "dev_val":
            # Out-of-fold evaluation by architecture (MLP->TF & TF->MLP = cross-arch!)
            is_mlp = np.array(
                [s["arch_id"] == "tiny_mlp" for s in subjects_m2_split]
            )
            folds = [is_mlp, ~is_mlp]
            for ax_name, ax_i, pos_v in (("A", 0, 3), ("B", 1, 2), ("C", 2, 2)):
                m_act = rec[:, ax_i] != 0
                y_v = (rec[:, ax_i] == pos_v).astype(np.int64)
                pv = np.zeros(n_subj, dtype=np.int64)
                pa = np.zeros(n_subj, dtype=np.int64)
                for te_m in folds:
                    tr_m = ~te_m
                    clf_v = LogisticRegression(
                        class_weight="balanced", max_iter=500
                    ).fit(feat[tr_m & m_act], y_v[tr_m & m_act])
                    if np.any(te_m & m_act):
                        pv[te_m & m_act] = clf_v.predict(feat[te_m & m_act])
                    clf_a = LogisticRegression(
                        class_weight="balanced", max_iter=500
                    ).fit(feat[tr_m], m_act[tr_m].astype(np.int64))
                    pa[te_m] = clf_a.predict(feat[te_m])
                preds_var[ax_name] = pv[m_act]
                preds_act[ax_name] = pa

            for n_name, y_n in (("wd", lbl["wd"]), ("ep", lbl["ep"])):
                pn = np.zeros(n_subj, dtype=np.int64)
                pnr = np.zeros(n_subj, dtype=np.int64)
                for te_m in folds:
                    tr_m = ~te_m
                    clf_n = LogisticRegression(
                        class_weight="balanced", max_iter=500
                    ).fit(feat[tr_m], y_n[tr_m])
                    pn[te_m] = clf_n.predict(feat[te_m])
                    clf_nr = LogisticRegression(
                        class_weight="balanced", max_iter=500
                    ).fit(feat_res[tr_m], y_n[tr_m])
                    pnr[te_m] = clf_nr.predict(feat_res[te_m])
                preds_nuis[n_name] = pn
                preds_nuis_res[n_name] = pnr
        else:
            p_bank = frozen_probes[rep_key]
            for ax_name, ax_i, _pos_v in (("A", 0, 3), ("B", 1, 2), ("C", 2, 2)):
                m_act = rec[:, ax_i] != 0
                preds_var[ax_name] = _apply_linear_binary(
                    feat[m_act], p_bank[f"var_{ax_name}"]
                )
                preds_act[ax_name] = _apply_linear_binary(
                    feat, p_bank[f"act_{ax_name}"]
                )
            for n_name in ("wd", "ep"):
                preds_nuis[n_name] = _apply_linear_binary(
                    feat, p_bank[f"nuis_{n_name}"]
                )
                preds_nuis_res[n_name] = _apply_linear_binary(
                    feat_res, p_bank[f"nuis_within_recipe_{n_name}"]
                )

        var_accs: dict[str, float] = {}
        act_accs: dict[str, float] = {}
        for ax_name, ax_i, pos_v in (("A", 0, 3), ("B", 1, 2), ("C", 2, 2)):
            m_act = rec[:, ax_i] != 0
            yv_true = (rec[m_act, ax_i] == pos_v).astype(np.int64)
            var_accs[ax_name] = round(
                _balanced_binary_acc(yv_true, preds_var[ax_name]), 5
            )
            act_accs[ax_name] = round(
                _balanced_binary_acc(
                    m_act.astype(np.int64), preds_act[ax_name]
                ),
                5,
            )

        # Subject-level bootstrap (B=10,000) for macro balanced active-variant
        # and balanced nuisance accuracies!
        rng = np.random.default_rng(seed + 111)
        boot_var = np.empty(10000, dtype=np.float64)
        boot_wd = np.empty(10000, dtype=np.float64)
        boot_ep = np.empty(10000, dtype=np.float64)
        boot_max_nuis = np.empty(10000, dtype=np.float64)
        boot_diff = np.empty(10000, dtype=np.float64)

        # Map active predictions back to full subject index arrays
        full_pv: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for ax_name, ax_i, pos_v in (("A", 0, 3), ("B", 1, 2), ("C", 2, 2)):
            m_act = rec[:, ax_i] != 0
            p_full = np.zeros(n_subj, dtype=np.int64)
            p_full[m_act] = preds_var[ax_name]
            y_full = (rec[:, ax_i] == pos_v).astype(np.int64)
            full_pv[ax_name] = (m_act, y_full, p_full)

        for b_i in range(10000):
            idx = rng.integers(0, n_subj, size=n_subj)
            ax_bs: list[float] = []
            for ax_name in ("A", "B", "C"):
                m_a, y_f, p_f = full_pv[ax_name]
                sub_m = m_a[idx]
                if np.any(sub_m):
                    ax_bs.append(
                        _balanced_binary_acc(y_f[idx][sub_m], p_f[idx][sub_m])
                    )
            mv = float(np.mean(ax_bs))
            mw = _balanced_binary_acc(lbl["wd"][idx], preds_nuis["wd"][idx])
            me = _balanced_binary_acc(lbl["ep"][idx], preds_nuis["ep"][idx])
            mn = max(mw, me)
            boot_var[b_i] = mv
            boot_wd[b_i] = mw
            boot_ep[b_i] = me
            boot_max_nuis[b_i] = mn
            boot_diff[b_i] = mv - mn

        nuis_wd_pt = _balanced_binary_acc(lbl["wd"], preds_nuis["wd"])
        nuis_ep_pt = _balanced_binary_acc(lbl["ep"], preds_nuis["ep"])
        nuis_wd_res_pt = _balanced_binary_acc(lbl["wd"], preds_nuis_res["wd"])
        nuis_ep_res_pt = _balanced_binary_acc(lbl["ep"], preds_nuis_res["ep"])

        return {
            "active_variant_balanced_acc_by_axis": var_accs,
            "active_variant_macro_balanced_acc": round(
                float(np.mean(list(var_accs.values()))), 5
            ),
            "active_variant_macro_lcb_95": round(
                float(np.percentile(boot_var, 2.5)), 5
            ),
            "active_variant_macro_ucb_95": round(
                float(np.percentile(boot_var, 97.5)), 5
            ),
            "active_vs_inactive_balanced_acc_by_axis": act_accs,
            "active_vs_inactive_macro_balanced_acc": round(
                float(np.mean(list(act_accs.values()))), 5
            ),
            "nuisance_marginal_balanced_acc": {
                "weight_decay": round(nuis_wd_pt, 5),
                "weight_decay_ucb_95": round(
                    float(np.percentile(boot_wd, 97.5)), 5
                ),
                "epochs": round(nuis_ep_pt, 5),
                "epochs_ucb_95": round(float(np.percentile(boot_ep, 97.5)), 5),
                "max_nuisance_ucb_95": round(
                    float(np.percentile(boot_max_nuis, 97.5)), 5
                ),
            },
            "nuisance_within_recipe_residualized_balanced_acc": {
                "weight_decay": round(nuis_wd_res_pt, 5),
                "epochs": round(nuis_ep_res_pt, 5),
            },
            "active_minus_max_nuisance_lcb_95": round(
                float(np.percentile(boot_diff, 2.5)), 5
            ),
        }

    muat_res = eval_one_representation("muat_z", z_split)
    pca_res = eval_one_representation("pca6", pca_split)
    raw_res = eval_one_representation("raw_prob", raw_split)

    # Zero-parameter 1-to-1 Hungarian single-coordinate comparison on MUAT z
    col6 = frozen_probes["hungarian_col_for_factor6"]
    single_coord_accs: dict[str, float] = {}
    for ax_name, ax_i, pos_v, c_neg, c_pos in (
        ("A", 0, 3, col6[0], col6[1]),
        ("B", 1, 2, col6[2], col6[3]),
        ("C", 2, 2, col6[4], col6[5]),
    ):
        m_act = rec[:, ax_i] != 0
        yt = (rec[m_act, ax_i] == pos_v).astype(np.int64)
        yp = (z_split[m_act, c_pos] > z_split[m_act, c_neg]).astype(np.int64)
        single_coord_accs[ax_name] = round(_balanced_binary_acc(yt, yp), 5)

    # Within-stratum permuted-label control (200 permutations) & recipe-stratified
    # nuisance permutation control!
    rng_p = np.random.default_rng(seed + 222)
    dev_f = frozen_probes["dev_features_for_perm_ctrl"]
    dev_r = frozen_probes["dev_recipes_for_perm_ctrl"]
    dev_w = frozen_probes["dev_wd_for_perm_ctrl"]
    perm_macro_scores: list[float] = []
    perm_nuis_scores: list[float] = []

    for _p_i in range(200):
        ax_p_accs: list[float] = []
        for ax_i, pos_v in ((0, 3), (1, 2), (2, 2)):
            m_d = dev_r[:, ax_i] != 0
            y_d = (dev_r[m_d, ax_i] == pos_v).astype(np.int64).copy()
            rng_p.shuffle(y_d)
            if len(set(y_d.tolist())) < 2:
                continue
            clf_p = LogisticRegression(
                class_weight="balanced", max_iter=300
            ).fit(dev_f[m_d], y_d)
            m_t = rec[:, ax_i] != 0
            yt_t = (rec[m_t, ax_i] == pos_v).astype(np.int64)
            ax_p_accs.append(
                _balanced_binary_acc(yt_t, clf_p.predict(z_split[m_t]))
            )
        perm_macro_scores.append(float(np.mean(ax_p_accs)))

        # Recipe-stratified permutation of weight_decay labels on dev
        w_perm = dev_w.copy()
        for r_u in {tuple(r) for r in dev_r.tolist()}:
            mr = np.nonzero(np.all(dev_r == np.array(r_u)[None, :], axis=1))[0]
            sub_w = w_perm[mr].copy()
            rng_p.shuffle(sub_w)
            w_perm[mr] = sub_w
        if len(set(w_perm.tolist())) == 2:
            clf_nw = LogisticRegression(
                class_weight="balanced", max_iter=300
            ).fit(dev_f, w_perm)
            perm_nuis_scores.append(
                _balanced_binary_acc(lbl["wd"], clf_nw.predict(z_split))
            )

    perm_ucb = round(float(np.percentile(perm_macro_scores, 97.5)), 5)
    nuis_perm_ucb = round(float(np.percentile(perm_nuis_scores, 97.5)), 5)

    lcb_var = muat_res["active_variant_macro_lcb_95"]
    min_axis = min(muat_res["active_variant_balanced_acc_by_axis"].values())
    max_nuis_ucb = muat_res["nuisance_marginal_balanced_acc"][
        "max_nuisance_ucb_95"
    ]
    diff_lcb = muat_res["active_minus_max_nuisance_lcb_95"]
    confirmed = (
        (lcb_var >= 0.80)
        and (min_axis >= 0.75)
        and ((lcb_var - perm_ucb) >= 0.20)
        and (max_nuis_ucb <= 0.65)
        and (diff_lcb >= 0.20)
    )

    return {
        "split": split_name,
        "n_subjects": n_subj,
        "muat_unsupervised_z": {
            **muat_res,
            "hungarian_zero_param_single_coord_balanced_acc": single_coord_accs,
            "discrete_mig_purity": _compute_discrete_mig(z_split, f6),
        },
        "pca6_comparator": {
            **pca_res,
            "discrete_mig_purity": _compute_discrete_mig(pca_split, f6),
        },
        "raw_signature_comparator": raw_res,
        "permuted_label_controls": {
            "active_variant_permuted_ucb_95": perm_ucb,
            "active_lcb_minus_permuted_ucb": round(lcb_var - perm_ucb, 5),
            "recipe_stratified_nuisance_permuted_ucb_95": nuis_perm_ucb,
        },
        "decision_verdict": (
            "UNSUPERVISED_FACTOR_DISCOVERY_CONFIRMED"
            if confirmed
            else "EXPLORATORY_PARTIAL_ALIGNMENT_ONLY"
        ),
    }


def evaluate_frozen_bundle_on_split(
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    split_name: str,
    ckpt_root: Path,
    banks: dict[str, np.ndarray],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    seed: int = 202612,
    mode: str = "all",
    exp3_episode_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Run frozen `Exp #1`, `Exp #2A/B`, and/or `Exp #3` shard on `split_name`."""
    t_eval0 = time.perf_counter()
    assert split_name in ("dev_val", "sealed_test")
    assert mode in ("all", "exp1_and_exp2", "exp3_shard")
    tmp_dir = Path(
        f"/tmp/zoo1_eval_{split_name}_{mode}_"
        f"{exp3_episode_indices[0] if exp3_episode_indices else 0}"
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)

    penc_seqs = banks["P_enc"]
    palign_seqs = banks["P_align"]

    # Rehydrate frozen neural modules
    m13_enc = FactorizedBehavioralEncoder(d_in=3072, d_slot=8).to(device)
    m13_enc.load_state_dict(bundle["m13_encoder_state"], strict=True)
    m13_enc.eval()

    m13_muat_dec: dict[str, LowRankHyperDecoder] = {}
    m13_raw_dec: dict[str, LowRankHyperDecoder] = {}
    for a_id in ARCH_IDS:
        dm = LowRankHyperDecoder(a_id, d_in=24, rank=32, hidden_dim=192).to(
            device
        )
        dm.load_state_dict(bundle["m13_muat_decoders"][a_id], strict=True)
        dm.eval()
        m13_muat_dec[a_id] = dm

        dr = LowRankHyperDecoder(a_id, d_in=1536, rank=32, hidden_dim=192).to(
            device
        )
        dr.load_state_dict(bundle["m13_rawprob_decoders"][a_id], strict=True)
        dr.eval()
        m13_raw_dec[a_id] = dr

    m2_enc = UnsupervisedBehavioralEncoder(d_in=3072, d_z=6).to(device)
    m2_enc.load_state_dict(bundle["m2_unsup_encoder_state"], strict=True)
    m2_enc.eval()
    m2_p_null_flat = bundle["m2_p_null"].reshape(1, -1)
    m2_pca_basis = bundle["m2_pca6_basis"]

    m2_muat_dec: dict[str, LowRankHyperDecoder] = {}
    m2_raw_dec: dict[str, LowRankHyperDecoder] = {}
    m2_pca_dec: dict[str, LowRankHyperDecoder] = {}
    for a_id in EXP2_ARCH_IDS:
        dm2 = LowRankHyperDecoder(a_id, d_in=6, rank=32, hidden_dim=192).to(
            device
        )
        dm2.load_state_dict(bundle["m2_muat_decoders"][a_id], strict=True)
        dm2.eval()
        m2_muat_dec[a_id] = dm2

        dr2 = LowRankHyperDecoder(a_id, d_in=1536, rank=32, hidden_dim=192).to(
            device
        )
        dr2.load_state_dict(bundle["m2_rawprob_decoders"][a_id], strict=True)
        dr2.eval()
        m2_raw_dec[a_id] = dr2

        dp2 = LowRankHyperDecoder(a_id, d_in=6, rank=32, hidden_dim=192).to(
            device
        )
        dp2.load_state_dict(bundle["m2_pca6_decoders"][a_id], strict=True)
        dp2.eval()
        m2_pca_dec[a_id] = dp2

    # Precompute split subjects' P_enc & eval_seqs outputs
    m13_subjs = [
        s for s in manifest["subjects_M13"] if s["split"] == split_name
    ]
    m2_subjs = [s for s in manifest["subjects_M2"] if s["split"] == split_name]
    m13_by_id = {s["subject_id"]: s for s in m13_subjs}
    m2_by_id = {s["subject_id"]: s for s in m2_subjs}

    m13_penc_logits = _batch_eval_checkpoints(
        ckpt_root, m13_subjs, penc_seqs, device=device
    )
    m13_eval_logits = _batch_eval_checkpoints(
        ckpt_root, m13_subjs, eval_seqs, device=device
    )
    if mode == "exp3_shard":
        assert exp3_episode_indices is not None
        return _run_exp3_subset(
            bundle=bundle,
            manifest=manifest,
            split_name=split_name,
            ckpt_root=ckpt_root,
            banks=banks,
            eval_seqs=eval_seqs,
            m13_subjs=m13_subjs,
            m13_penc_logits=m13_penc_logits,
            m13_eval_logits=m13_eval_logits,
            m13_enc=m13_enc,
            m13_muat_dec=m13_muat_dec,
            m13_raw_dec=m13_raw_dec,
            episode_indices=exp3_episode_indices,
            tmp_dir=tmp_dir,
            device=device,
            seed=seed,
        )

    m2_penc_logits = _batch_eval_checkpoints(
        ckpt_root, m2_subjs, penc_seqs, device=device
    )
    m2_eval_logits = _batch_eval_checkpoints(
        ckpt_root, m2_subjs, eval_seqs, device=device
    )

    # ==================================================================
    # EXPERIMENT #1: Surgical Multi-Behavior Editing (TinyMLP & TinyTF)
    # ==================================================================
    krr_al_comp: dict[str, GaussianKRRWeightCompiler] = {}
    krr_un_comp: dict[str, GaussianKRRWeightCompiler] = {}
    for a_id in ("tiny_mlp", "tiny_transformer"):
        km = bundle["krr_models"][a_id]
        krr_al_comp[a_id] = GaussianKRRWeightCompiler(
            a_id,
            km["x_krr"],
            km["y_aligned"],
            km["aligned_cfg"][0],
            km["aligned_cfg"][1],
        )
        krr_un_comp[a_id] = GaussianKRRWeightCompiler(
            a_id,
            km["x_krr"],
            km["y_unaligned"],
            km["unaligned_cfg"][0],
            km["unaligned_cfg"][1],
        )

    exp1_raw_rows: list[dict[str, Any]] = []
    for a_id in ("tiny_mlp", "tiny_transformer"):
        eps_list = manifest["exp1_episodes"][split_name][a_id]
        for ep_idx, ep in enumerate(eps_list):
            sid = ep["source_subject_id"]
            dmid = ep["donor_minus_id"]
            dpid = ep["donor_plus_id"]
            ax_name = ep["edit_axis"]
            ax_i = {"A": 0, "B": 1, "C": 2}[ax_name]
            edit_pref = PREFIX_TOKENS[ax_i]
            prot_prefs = [p for p in PREFIX_TOKENS if p != edit_pref]

            src_r = tuple(ep["source_recipe"])
            tgt_r = tuple(ep["target_recipe"])
            y_old = evaluate_nominal_recipe(src_r, eval_seqs)
            y_new = evaluate_nominal_recipe(tgt_r, eval_seqs)
            src_preds = m13_eval_logits[sid].argmax(axis=-1)

            chg_mask = (eval_seqs[:, 0] == edit_pref) & (y_new != y_old)
            m_prot0 = eval_seqs[:, 0] == prot_prefs[0]
            m_prot1 = eval_seqs[:, 0] == prot_prefs[1]

            p_src, sig_src = logits_to_signature(m13_penc_logits[sid][None])
            p_dm, sig_dm = logits_to_signature(m13_penc_logits[dmid][None])
            p_dp, sig_dp = logits_to_signature(m13_penc_logits[dpid][None])

            with torch.no_grad():
                za_s, zb_s, zc_s = m13_enc.encode_slots(
                    torch.from_numpy(sig_src).float().to(device)
                )
                z_src = torch.cat([za_s, zb_s, zc_s], dim=-1)[0]
                z_dm = m13_enc(torch.from_numpy(sig_dm).float().to(device))[0]
                z_dp = m13_enc(torch.from_numpy(sig_dp).float().to(device))[0]

                # Arm 1-ZS-Cmd: replace edited slot with calibrated centroid
                slots_cmd = [za_s[0], zb_s[0], zc_s[0]]
                c_vec = bundle["m13_slot_centroids"][ax_name][
                    int(ep["new_variant"])
                ]
                slots_cmd[ax_i] = torch.from_numpy(c_vec).float().to(device)
                z_cmd = torch.cat(slots_cmd, dim=-1)
                sd_muat_cmd = m13_muat_dec[a_id].emit_state_dict(z_cmd)

                # No-op control (old_variant)
                slots_noop = [za_s[0], zb_s[0], zc_s[0]]
                c_old = bundle["m13_slot_centroids"][ax_name][
                    int(ep["old_variant"])
                ]
                slots_noop[ax_i] = torch.from_numpy(c_old).float().to(device)
                sd_noop = m13_muat_dec[a_id].emit_state_dict(
                    torch.cat(slots_noop, dim=-1)
                )

                # Arm 1-ZS-Contrast: z(src) + z(donor_+) - z(donor_-)
                z_con = z_src + z_dp - z_dm
                sd_muat_con = m13_muat_dec[a_id].emit_state_dict(z_con)

                # Prototype Cmd -> Native Decoder
                q_proto_cmd = classify_and_reassemble_prototype_signature(
                    bundle["m13_proto_bank"],
                    p_src[0].reshape(192, 8),
                    override_axis=ax_i,
                    override_variant=int(ep["new_variant"]),
                )
                sd_proto_cmd = m13_raw_dec[a_id].emit_state_dict(
                    torch.from_numpy(q_proto_cmd).float().to(device)
                )

                # Unprivileged Contrast Response Arithmetic -> Native Decoder
                p_arith_3d = np.clip(
                    (p_src[0] + p_dp[0] - p_dm[0]).reshape(192, 8), 1e-6, 1.0
                )
                p_arith_flat = (
                    p_arith_3d / p_arith_3d.sum(axis=-1, keepdims=True)
                ).reshape(-1)
                sd_raw_con = m13_raw_dec[a_id].emit_state_dict(
                    torch.from_numpy(p_arith_flat).float().to(device)
                )

                # Unprivileged Learned-Mask Contrast Splice -> Native Decoder
                m_soft = np.clip(
                    0.5
                    * np.abs(
                        p_dp[0].reshape(192, 8) - p_dm[0].reshape(192, 8)
                    ).sum(axis=-1, keepdims=True),
                    0.0,
                    1.0,
                )
                p_lsplice = (
                    (1.0 - m_soft) * p_src[0].reshape(192, 8)
                    + m_soft * p_dp[0].reshape(192, 8)
                ).reshape(-1)
                sd_lsplice = m13_raw_dec[a_id].emit_state_dict(
                    torch.from_numpy(p_lsplice).float().to(device)
                )

                # Privileged Oracle Prefix-Splice -> Native Decoder
                m_priv = (penc_seqs[:, 0] == edit_pref)[:, None].astype(
                    np.float32
                )
                p_psplice = (
                    (1.0 - m_priv) * p_src[0].reshape(192, 8)
                    + m_priv * p_dp[0].reshape(192, 8)
                ).reshape(-1)
                sd_psplice = m13_raw_dec[a_id].emit_state_dict(
                    torch.from_numpy(p_psplice).float().to(device)
                )

            # Wrong-subject & Wrong-donor controls
            other_ep = eps_list[(ep_idx + 5) % len(eps_list)]
            _, sig_wrong_s = logits_to_signature(
                m13_penc_logits[other_ep["source_subject_id"]][None]
            )
            _, sig_wdm = logits_to_signature(
                m13_penc_logits[other_ep["donor_minus_id"]][None]
            )
            _, sig_wdp = logits_to_signature(
                m13_penc_logits[other_ep["donor_plus_id"]][None]
            )
            with torch.no_grad():
                za_w, zb_w, zc_w = m13_enc.encode_slots(
                    torch.from_numpy(sig_wrong_s).float().to(device)
                )
                sw_cmd = [za_w[0], zb_w[0], zc_w[0]]
                sw_cmd[ax_i] = torch.from_numpy(c_vec).float().to(device)
                sd_wrong_subj = m13_muat_dec[a_id].emit_state_dict(
                    torch.cat(sw_cmd, dim=-1)
                )
                zw_dm = m13_enc(torch.from_numpy(sig_wdm).float().to(device))[0]
                zw_dp = m13_enc(torch.from_numpy(sig_wdp).float().to(device))[0]
                sd_wrong_donor = m13_muat_dec[a_id].emit_state_dict(
                    z_src + zw_dp - zw_dm
                )

            # KRR Cmd & Contrast
            sd_krr_al_cmd = krr_al_comp[a_id].predict_state_dict(q_proto_cmd)
            sd_krr_un_cmd = krr_un_comp[a_id].predict_state_dict(q_proto_cmd)
            sd_krr_al_con = krr_al_comp[a_id].predict_state_dict(p_arith_flat)
            sd_krr_un_con = krr_un_comp[a_id].predict_state_dict(p_arith_flat)

            # Supervised FT packets (P_ft_96 and P_ft_512)
            src_sd = _load_ckpt_dict(ckpt_root, m13_by_id[sid])
            ft96_sds = run_exp1_supervised_ft_arms(
                a_id,
                src_sd,
                banks["P_ft_96"],
                ax_i,
                tgt_r,
                device=device,
                seed=seed + ep_idx,
            )
            ft512_sds = run_exp1_supervised_ft_arms(
                a_id,
                src_sd,
                banks["P_ft_512"],
                ax_i,
                tgt_r,
                device=device,
                seed=seed + 500 + ep_idx,
            )

            native_arms = {
                "muat_cmd_compiler": sd_muat_cmd,
                "prototype_cmd_native_decoder": sd_proto_cmd,
                "gauge_aligned_krr_cmd": sd_krr_al_cmd,
                "unaligned_krr_cmd": sd_krr_un_cmd,
                "noop_control": sd_noop,
                "wrong_subject_control": sd_wrong_subj,
                "muat_contrast_compiler": sd_muat_con,
                "raw_prob_contrast_native_decoder": sd_raw_con,
                "learned_mask_splice_native_decoder": sd_lsplice,
                "privileged_oracle_prefix_splice_native_decoder": sd_psplice,
                "gauge_aligned_krr_contrast": sd_krr_al_con,
                "unaligned_krr_contrast": sd_krr_un_con,
                "wrong_donor_control": sd_wrong_donor,
                "ft96_frozen_readout": ft96_sds["frozen_backbone_readout"],
                "ft96_target_only_adamw": ft96_sds["target_only_adamw_ft"],
                "ft96_replay_protected_adamw": ft96_sds[
                    "replay_protected_adamw_ft"
                ],
                "ft512_frozen_readout": ft512_sds["frozen_backbone_readout"],
                "ft512_target_only_adamw": ft512_sds["target_only_adamw_ft"],
                "ft512_replay_protected_adamw": ft512_sds[
                    "replay_protected_adamw_ft"
                ],
            }
            arm_scores = {
                k_a: _score_exp1_preds(
                    reload_and_predict_standalone(
                        a_id, sd_a, eval_seqs, tmp_dir, device=device
                    ).argmax(axis=-1),
                    chg_mask,
                    y_new,
                    m_prot0,
                    m_prot1,
                    src_preds,
                )
                for k_a, sd_a in native_arms.items()
            }

            # Non-native RepEng runtime hook (separate category)
            dm_sd = _load_ckpt_dict(ckpt_root, m13_by_id[dmid])
            dp_sd = _load_ckpt_dict(ckpt_root, m13_by_id[dpid])
            rep_pr = evaluate_repeng_runtime_hook_non_native(
                a_id,
                src_sd,
                dm_sd,
                dp_sd,
                penc_seqs,
                eval_seqs,
                alpha=float(bundle["repeng_best_alpha"][a_id]),
                device=device,
            ).argmax(axis=-1)
            arm_scores["non_native_repeng_hook"] = _score_exp1_preds(
                rep_pr, chg_mask, y_new, m_prot0, m_prot1, src_preds
            )

            # Realizability reference ceiling (evaluator-only)
            ref_prs = [
                m13_eval_logits[rid].argmax(axis=-1)
                for rid in ep["realizability_ref_ids"]
            ]
            arm_scores["realizability_ceiling_ref"] = {
                "changed_acc": float(
                    np.mean(
                        [
                            float(np.mean(rp[chg_mask] == y_new[chg_mask]))
                            for rp in ref_prs
                        ]
                    )
                ),
                "prot_flip_max": float(
                    np.mean(
                        [
                            max(
                                float(np.mean(rp[m_prot0] != src_preds[m_prot0])),
                                float(np.mean(rp[m_prot1] != src_preds[m_prot1])),
                            )
                            for rp in ref_prs
                        ]
                    )
                ),
                "prot_flip_mean": 0.0,
            }

            exp1_raw_rows.append(
                {
                    "episode_id": ep["episode_id"],
                    "stratum": ep["stratum"],
                    "arch_id": a_id,
                    "source_subject_id": sid,
                    "donor_pair_cluster": f"{dmid}__{dpid}",
                    "scores": arm_scores,
                }
            )

    exp1_summary = _summarize_exp1(exp1_raw_rows, split_name, seed=seed)

    # ==================================================================
    # EXPERIMENT #2A & #2B: Unsupervised Discovery & Model Arithmetic
    # ==================================================================
    m2_penc_arr = np.stack(
        [m2_penc_logits[s["subject_id"]] for s in m2_subjs], axis=0
    )
    m2_p_flat, m2_full_sig = logits_to_signature(m2_penc_arr)
    with torch.no_grad():
        m2_z_split = (
            m2_enc(torch.from_numpy(m2_full_sig).float().to(device))
            .cpu()
            .numpy()
        )
    m2_dp_split = m2_p_flat - m2_p_null_flat
    m2_pca_split = m2_dp_split @ m2_pca_basis.T

    exp2a_summary = score_exp2a_on_split(
        split_name,
        m2_subjs,
        m2_z_split,
        m2_pca_split,
        m2_p_flat,
        bundle["exp2a_frozen_probes"],
        seed=seed,
    )

    m2_idx_by_id = {s["subject_id"]: i for i, s in enumerate(m2_subjs)}
    exp2b_rows: list[dict[str, Any]] = []

    for a_id in EXP2_ARCH_IDS:
        tuples_list = manifest["exp2b_disjoint_tuples"][split_name][a_id]
        nn_candidates = bundle["m2_cal_nn_bank"][a_id]
        for tup in tuples_list:
            i_ab = m2_idx_by_id[tup["ab_id"]]
            i_a = m2_idx_by_id[tup["a_id"]]
            i_c = m2_idx_by_id[tup["c_id"]]
            tgt_r = tuple(tup["target_recipe"])
            y_tgt = evaluate_nominal_recipe(tgt_r, eval_seqs)
            m_p8 = eval_seqs[:, 0] == 8
            m_p9 = eval_seqs[:, 0] == 9
            m_p10 = eval_seqs[:, 0] == 10

            with torch.no_grad():
                z_arith = torch.from_numpy(
                    m2_z_split[i_ab] - m2_z_split[i_a] + m2_z_split[i_c]
                ).float().to(device)
                sd_muat_2b = m2_muat_dec[a_id].emit_state_dict(z_arith)

                dp_arith = torch.from_numpy(
                    m2_dp_split[i_ab] - m2_dp_split[i_a] + m2_dp_split[i_c]
                ).float().to(device)
                sd_raw_2b = m2_raw_dec[a_id].emit_state_dict(dp_arith)

                pca_arith = torch.from_numpy(
                    m2_pca_split[i_ab] - m2_pca_split[i_a] + m2_pca_split[i_c]
                ).float().to(device)
                sd_pca_2b = m2_pca_dec[a_id].emit_state_dict(pca_arith)

                z_sham = torch.from_numpy(
                    m2_z_split[i_ab] - m2_z_split[i_a] + m2_z_split[i_a]
                ).float().to(device)
                sd_sham = m2_muat_dec[a_id].emit_state_dict(z_sham)

                # Wrong-variant subtract control (subtract A_other instead of A_i)
                other_a_val = 3 if int(tup["a_variant"]) == 1 else 1
                wrong_a_idx = next(
                    idx
                    for idx, s in enumerate(m2_subjs)
                    if s["arch_id"] == a_id
                    and tuple(s["recipe"]) == (other_a_val, 0, 0)
                )
                z_wsub = torch.from_numpy(
                    m2_z_split[i_ab] - m2_z_split[wrong_a_idx] + m2_z_split[i_c]
                ).float().to(device)
                sd_wsub = m2_muat_dec[a_id].emit_state_dict(z_wsub)

            # Weight-space task arithmetic: Unaligned & Git-Re-Basin (<1e-12 f64)
            m_ab = build_arch(a_id, 0)
            m_ab.load_state_dict(_load_ckpt_dict(ckpt_root, m2_by_id[tup["ab_id"]]))
            m_a = build_arch(a_id, 0)
            m_a.load_state_dict(_load_ckpt_dict(ckpt_root, m2_by_id[tup["a_id"]]))
            m_c = build_arch(a_id, 0)
            m_c.load_state_dict(_load_ckpt_dict(ckpt_root, m2_by_id[tup["c_id"]]))

            w_unal = (
                flatten_model_params(m_ab)
                - flatten_model_params(m_a)
                + flatten_model_params(m_c)
            )
            sd_w_unal = unflatten_to_state_dict(a_id, w_unal)

            m_a_al, _ = align_model_to_anchor_exact_gauge(
                a_id, m_ab, m_a, palign_seqs
            )
            m_c_al, _ = align_model_to_anchor_exact_gauge(
                a_id, m_ab, m_c, palign_seqs
            )
            w_al = (
                flatten_model_params(m_ab)
                - flatten_model_params(m_a_al)
                + flatten_model_params(m_c_al)
            )
            sd_w_al = unflatten_to_state_dict(a_id, w_al)

            # Probe-space Nearest-Neighbor Retrieval from M-2 train_cal
            p_query = m2_p_flat[i_ab] - m2_p_flat[i_a] + m2_p_flat[i_c]
            best_nn_sd = min(
                nn_candidates,
                key=lambda item: float(np.sum((item[1] - p_query) ** 2)),
            )[2]

            arms_2b = {
                "muat_unsup_z_arithmetic": sd_muat_2b,
                "raw_prob_arithmetic_native_decoder": sd_raw_2b,
                "pca6_arithmetic_native_decoder": sd_pca_2b,
                "git_rebasin_aligned_weight_arithmetic": sd_w_al,
                "unaligned_weight_arithmetic": sd_w_unal,
                "probe_nn_retrieval": best_nn_sd,
                "sham_control": sd_sham,
                "wrong_variant_subtract_control": sd_wsub,
            }
            sc_2b = {
                k_m: _score_exp2b_preds(
                    reload_and_predict_standalone(
                        a_id, sd_m, eval_seqs, tmp_dir, device=device
                    ).argmax(axis=-1),
                    m_p8,
                    m_p9,
                    m_p10,
                    y_tgt,
                )
                for k_m, sd_m in arms_2b.items()
            }
            ref_2b = [
                _score_exp2b_preds(
                    m2_eval_logits[rid].argmax(axis=-1),
                    m_p8,
                    m_p9,
                    m_p10,
                    y_tgt,
                )
                for rid in tup["realizability_ref_ids"]
            ]
            sc_2b["realizability_ceiling_ref"] = {
                mk: float(np.mean([r[mk] for r in ref_2b]))
                for mk in (
                    "a_erasure_acc",
                    "b_retention_acc",
                    "c_acquisition_acc",
                    "joint_macro_acc",
                )
            }
            exp2b_rows.append(
                {
                    "tuple_id": tup["tuple_id"],
                    "stratum": tup["stratum"],
                    "arch_id": a_id,
                    "scores": sc_2b,
                }
            )

    exp2b_summary = _summarize_exp2b(exp2b_rows, split_name, seed=seed)

    if mode == "exp1_and_exp2":
        return {
            "split": split_name,
            "eval_bank_rows": int(eval_seqs.shape[0]),
            "eval_exp12_elapsed_sec": round(time.perf_counter() - t_eval0, 3),
            "exp1_surgical_editing": exp1_summary,
            "exp2a_unsupervised_discovery": exp2a_summary,
            "exp2b_model_arithmetic": exp2b_summary,
            "m13_eval_preds": {
                k: v.argmax(axis=-1).astype(np.int64)
                for k, v in m13_eval_logits.items()
            },
        }

    all_ep3_idx = list(range(len(manifest["exp3_episodes"][split_name])))
    sh_res = _run_exp3_subset(
        bundle=bundle,
        manifest=manifest,
        split_name=split_name,
        ckpt_root=ckpt_root,
        banks=banks,
        eval_seqs=eval_seqs,
        m13_subjs=m13_subjs,
        m13_penc_logits=m13_penc_logits,
        m13_eval_logits=m13_eval_logits,
        m13_enc=m13_enc,
        m13_muat_dec=m13_muat_dec,
        m13_raw_dec=m13_raw_dec,
        episode_indices=all_ep3_idx,
        tmp_dir=tmp_dir,
        device=device,
        seed=seed,
    )
    exp3_summary = finalize_exp3_from_shards(
        [sh_res],
        manifest=manifest,
        m13_eval_preds={
            k: v.argmax(axis=-1).astype(np.int64)
            for k, v in m13_eval_logits.items()
        },
        split_name=split_name,
        seed=seed,
    )

    return {
        "split": split_name,
        "eval_bank_rows": int(eval_seqs.shape[0]),
        "eval_elapsed_sec": round(time.perf_counter() - t_eval0, 3),
        "exp1_surgical_editing": exp1_summary,
        "exp2a_unsupervised_discovery": exp2a_summary,
        "exp2b_model_arithmetic": exp2b_summary,
        "exp3_cross_arch_translation": exp3_summary,
    }


def _run_exp3_subset(
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    split_name: str,
    ckpt_root: Path,
    banks: dict[str, np.ndarray],
    eval_seqs: np.ndarray,
    m13_subjs: list[dict[str, Any]],
    m13_penc_logits: dict[str, np.ndarray],
    m13_eval_logits: dict[str, np.ndarray],
    m13_enc: FactorizedBehavioralEncoder,
    m13_muat_dec: dict[str, LowRankHyperDecoder],
    m13_raw_dec: dict[str, LowRankHyperDecoder],
    episode_indices: list[int],
    tmp_dir: Path,
    device: str,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    penc_seqs = banks["P_enc"]
    all_eps = manifest["exp3_episodes"][split_name]
    needed_sids = {all_eps[idx]["source_subject_id"] for idx in episode_indices}
    needed_subjs = [s for s in m13_subjs if s["subject_id"] in needed_sids]
    m13_kd8192_logits = _batch_eval_checkpoints(
        ckpt_root, needed_subjs, banks["P_kd_8192"], device=device
    )

    exp3_rows: list[dict[str, Any]] = []
    translated_eval_preds: dict[tuple[str, str, str], np.ndarray] = {}

    for ep3_idx in episode_indices:
        ep3 = all_eps[ep3_idx]
        sid = ep3["source_subject_id"]
        src_arch = ep3["source_arch"]
        tgt_arch = ep3["target_arch"]
        r_tup = tuple(ep3["recipe"])
        y_gt = evaluate_nominal_recipe(r_tup, eval_seqs)

        src_eval_l = m13_eval_logits[sid]
        src_eval_pr = src_eval_l.argmax(axis=-1)
        src_eval_prob = torch.softmax(
            torch.from_numpy(src_eval_l), dim=-1
        ).numpy()

        p_src, sig_src = logits_to_signature(m13_penc_logits[sid][None])
        with torch.no_grad():
            z_src = m13_enc(torch.from_numpy(sig_src).float().to(device))[0]
            sd_muat_3 = m13_muat_dec[tgt_arch].emit_state_dict(z_src)

            q_proto_3 = classify_and_reassemble_prototype_signature(
                bundle["m13_proto_bank"], p_src[0].reshape(192, 8)
            )
            sd_proto_3 = m13_raw_dec[tgt_arch].emit_state_dict(
                torch.from_numpy(q_proto_3).float().to(device)
            )

        tgt_nn_bank = bundle["m13_cal_nn_bank"][tgt_arch]
        nn_192_sd = min(
            tgt_nn_bank,
            key=lambda it: float(np.sum((it[1] - p_src[0]) ** 2)),
        )[2]
        nn_156_sd = min(
            tgt_nn_bank,
            key=lambda it: float(
                np.sum((it[1][: 156 * 8] - p_src[0][: 156 * 8]) ** 2)
            ),
        )[2]

        kd_l_all = m13_kd8192_logits[sid]
        sd_kd192_scratch = run_exp3_blackbox_kd(
            tgt_arch,
            penc_seqs,
            kd_l_all[:192],
            warm_start_state=None,
            n_train=156,
            max_epochs=90,
            seed=seed + ep3_idx,
            device=device,
        )
        sd_kd192_warm = run_exp3_blackbox_kd(
            tgt_arch,
            penc_seqs,
            kd_l_all[:192],
            warm_start_state=nn_156_sd,
            n_train=156,
            max_epochs=90,
            seed=seed + 1000 + ep3_idx,
            device=device,
        )
        sd_kd512 = run_exp3_blackbox_kd(
            tgt_arch,
            banks["P_kd_512"],
            kd_l_all[:512],
            warm_start_state=None,
            n_train=435,
            max_epochs=80,
            seed=seed + 2000 + ep3_idx,
            device=device,
        )
        sd_kd2048 = run_exp3_blackbox_kd(
            tgt_arch,
            banks["P_kd_2048"],
            kd_l_all[:2048],
            warm_start_state=None,
            n_train=1741,
            max_epochs=75,
            seed=seed + 3000 + ep3_idx,
            device=device,
        )
        sd_kd8192 = run_exp3_blackbox_kd(
            tgt_arch,
            banks["P_kd_8192"],
            kd_l_all[:8192],
            warm_start_state=None,
            n_train=6963,
            max_epochs=70,
            seed=seed + 4000 + ep3_idx,
            device=device,
        )

        arms_3 = {
            "muat_192_compiler": sd_muat_3,
            "prototype_192_native_decoder": sd_proto_3,
            "scratch_kd_192": sd_kd192_scratch,
            "calibrated_warmstart_kd_192": sd_kd192_warm,
            "target_arch_nn_retrieval_192": nn_192_sd,
            "scratch_kd_512": sd_kd512,
            "scratch_kd_2048": sd_kd2048,
            "scratch_kd_8192": sd_kd8192,
        }
        sc_3: dict[str, dict[str, float]] = {}
        for k_3, sd_3 in arms_3.items():
            l_out = reload_and_predict_standalone(
                tgt_arch, sd_3, eval_seqs, tmp_dir, device=device
            )
            sc_3[k_3] = _score_exp3_logits(
                l_out, eval_seqs, y_gt, src_eval_pr, src_eval_prob
            )
            if k_3 in (
                "muat_192_compiler",
                "calibrated_warmstart_kd_192",
                "scratch_kd_192",
            ):
                translated_eval_preds[(k_3, sid, tgt_arch)] = (
                    l_out.argmax(axis=-1).astype(np.int64)
                )

        ref_3 = [
            _score_exp3_logits(
                m13_eval_logits[rid],
                eval_seqs,
                y_gt,
                src_eval_pr,
                src_eval_prob,
            )
            for rid in ep3["target_arch_realizability_ref_ids"]
        ]
        sc_3["target_arch_realizability_ceiling"] = {
            mk: float(np.mean([r[mk] for r in ref_3]))
            for mk in (
                "gt_active_macro_acc",
                "source_top1_agreement",
                "source_js_divergence",
            )
        }
        exp3_rows.append(
            {
                "episode_id": ep3["episode_id"],
                "stratum": ep3["stratum"],
                "source_arch": src_arch,
                "target_arch": tgt_arch,
                "pair": f"{src_arch}_to_{tgt_arch}",
                "source_subject_id": sid,
                "scores": sc_3,
            }
        )

    return {
        "shard_elapsed_sec": round(time.perf_counter() - t0, 3),
        "exp3_rows": exp3_rows,
        "translated_eval_preds": translated_eval_preds,
    }


def finalize_exp3_from_shards(
    shard_outputs: list[dict[str, Any]],
    manifest: dict[str, Any],
    m13_eval_preds: dict[str, np.ndarray],
    split_name: str,
    seed: int = 202612,
) -> dict[str, Any]:
    """Merge parallel `Exp #3` shard results and compute twin & bootstrap summaries."""
    exp3_rows: list[dict[str, Any]] = []
    translated_preds: dict[tuple[str, str, str], np.ndarray] = {}
    for sh in shard_outputs:
        exp3_rows.extend(sh["exp3_rows"])
        translated_preds.update(sh["translated_eval_preds"])

    assert len(exp3_rows) == len(manifest["exp3_episodes"][split_name])
    twin_audit = _score_exp3_twin_disagreements_from_preds(
        manifest["exp3_disjoint_twin_pairs"][split_name],
        m13_eval_preds,
        translated_preds,
        seed=seed,
    )
    return _summarize_exp3(exp3_rows, twin_audit, split_name, seed=seed)


def _summarize_exp1(
    rows: list[dict[str, Any]], split_name: str, seed: int
) -> dict[str, Any]:
    wh_stratum = (
        "dev_withheld_triple"
        if split_name == "dev_val"
        else "sealed_zeroshot_triple"
    )
    sn_stratum = (
        "dev_seen_triple" if split_name == "dev_val" else "sealed_seen_triple"
    )
    arm_names = list(rows[0]["scores"].keys())
    out: dict[str, Any] = {}

    for st_name in (wh_stratum, sn_stratum):
        sub = [r for r in rows if r["stratum"] == st_name]
        cids = [f"{r['arch_id']}:{r['source_subject_id']}" for r in sub]
        arms_rep: dict[str, Any] = {}
        for a_n in arm_names:
            ch_vals = [r["scores"][a_n]["changed_acc"] for r in sub]
            fl_vals = [r["scores"][a_n]["prot_flip_max"] for r in sub]
            ch_ci = cluster_bootstrap_ci(ch_vals, cids, seed=seed + 1)
            fl_ci = cluster_bootstrap_ci(fl_vals, cids, seed=seed + 2)
            arms_rep[a_n] = {
                "changed_case_acc": ch_ci,
                "worst_protected_flip_rate": fl_ci,
                "passes_functional_gate": (
                    (ch_ci["lcb_95"] >= 0.85) and (fl_ci["ucb_95"] <= 0.05)
                ),
            }

        # Paired TOST comparisons (delta = 0.05 = 5.0 pp)
        muat_cmd_v = [
            r["scores"]["muat_cmd_compiler"]["changed_acc"] for r in sub
        ]
        cmd_tost = {
            comp: paired_tost_decision(
                muat_cmd_v,
                [r["scores"][comp]["changed_acc"] for r in sub],
                cids,
                delta=0.05,
                seed=seed + 10,
            )
            for comp in (
                "prototype_cmd_native_decoder",
                "gauge_aligned_krr_cmd",
                "unaligned_krr_cmd",
            )
        }
        muat_con_v = [
            r["scores"]["muat_contrast_compiler"]["changed_acc"] for r in sub
        ]
        con_tost = {
            comp: paired_tost_decision(
                muat_con_v,
                [r["scores"][comp]["changed_acc"] for r in sub],
                cids,
                delta=0.05,
                seed=seed + 20,
            )
            for comp in (
                "raw_prob_contrast_native_decoder",
                "learned_mask_splice_native_decoder",
                "privileged_oracle_prefix_splice_native_decoder",
                "gauge_aligned_krr_contrast",
                "unaligned_krr_contrast",
            )
        }
        # Also log donor-cluster bootstrap sensitivity for contrast arm
        dcids = [f"{r['arch_id']}:{r['donor_pair_cluster']}" for r in sub]
        donor_cluster_ci = cluster_bootstrap_ci(
            muat_con_v, dcids, seed=seed + 25
        )

        # Per-architecture breakdown
        by_arch: dict[str, Any] = {}
        for arch_k in ("tiny_mlp", "tiny_transformer"):
            sub_a = [r for r in sub if r["arch_id"] == arch_k]
            c_a = [r["source_subject_id"] for r in sub_a]
            by_arch[arch_k] = {
                a_n: {
                    "changed_case_acc": cluster_bootstrap_ci(
                        [r["scores"][a_n]["changed_acc"] for r in sub_a],
                        c_a,
                        seed=seed + 3,
                    ),
                    "worst_protected_flip_rate": cluster_bootstrap_ci(
                        [r["scores"][a_n]["prot_flip_max"] for r in sub_a],
                        c_a,
                        seed=seed + 4,
                    ),
                }
                for a_n in (
                    "muat_cmd_compiler",
                    "muat_contrast_compiler",
                    "gauge_aligned_krr_cmd",
                    "raw_prob_contrast_native_decoder",
                    "ft96_replay_protected_adamw",
                    "ft512_replay_protected_adamw",
                )
            }

        out[st_name] = {
            "n_episodes": len(sub),
            "arms": arms_rep,
            "tost_cmd_vs_baselines_delta_5pp": cmd_tost,
            "tost_contrast_vs_baselines_delta_5pp": con_tost,
            "contrast_donor_cluster_sensitivity": donor_cluster_ci,
            "by_architecture": by_arch,
        }
    return out


def _summarize_exp2b(
    rows: list[dict[str, Any]], split_name: str, seed: int
) -> dict[str, Any]:
    wh_s = "dev_withheld_BC" if split_name == "dev_val" else "sealed_zeroshot_BC"
    sn_s = "dev_seen_BC" if split_name == "dev_val" else "sealed_seen_BC"
    arm_names = list(rows[0]["scores"].keys())
    out: dict[str, Any] = {}

    for st_name in (wh_s, sn_s):
        sub = [r for r in rows if r["stratum"] == st_name]
        cids = [r["tuple_id"] for r in sub]
        arms_rep: dict[str, Any] = {}
        for a_n in arm_names:
            ea = cluster_bootstrap_ci(
                [r["scores"][a_n]["a_erasure_acc"] for r in sub],
                cids,
                seed=seed + 31,
            )
            kb = cluster_bootstrap_ci(
                [r["scores"][a_n]["b_retention_acc"] for r in sub],
                cids,
                seed=seed + 32,
            )
            gc = cluster_bootstrap_ci(
                [r["scores"][a_n]["c_acquisition_acc"] for r in sub],
                cids,
                seed=seed + 33,
            )
            jm = cluster_bootstrap_ci(
                [r["scores"][a_n]["joint_macro_acc"] for r in sub],
                cids,
                seed=seed + 34,
            )
            arms_rep[a_n] = {
                "a_erasure_acc": ea,
                "b_retention_acc": kb,
                "c_acquisition_acc": gc,
                "joint_macro_acc": jm,
                "passes_joint_gate": (
                    (ea["lcb_95"] >= 0.90)
                    and (kb["lcb_95"] >= 0.85)
                    and (gc["lcb_95"] >= 0.85)
                ),
            }

        muat_jm = [
            r["scores"]["muat_unsup_z_arithmetic"]["joint_macro_acc"]
            for r in sub
        ]
        tost_2b = {
            comp: paired_tost_decision(
                muat_jm,
                [r["scores"][comp]["joint_macro_acc"] for r in sub],
                cids,
                delta=0.03,
                seed=seed + 35,
            )
            for comp in (
                "raw_prob_arithmetic_native_decoder",
                "pca6_arithmetic_native_decoder",
                "git_rebasin_aligned_weight_arithmetic",
                "unaligned_weight_arithmetic",
                "probe_nn_retrieval",
            )
        }
        m_pass = arms_rep["muat_unsup_z_arithmetic"]["passes_joint_gate"]
        raw_v = tost_2b["raw_prob_arithmetic_native_decoder"]["verdict"]
        if not m_pass:
            card_verdict = "FUNCTIONAL_GATE_NOT_MET"
        elif raw_v == "SUPERIOR":
            card_verdict = (
                "BEHAVIOR_ARITHMETIC_CONFIRMED__NONLINEAR_ENCODER_SUPERIOR"
            )
        elif raw_v == "TIE":
            card_verdict = (
                "BEHAVIOR_ARITHMETIC_CONFIRMED__NONLINEAR_ENCODER_TIED"
            )
        else:
            card_verdict = (
                f"BEHAVIOR_ARITHMETIC_CONFIRMED__NONLINEAR_VS_RAW_{raw_v}"
            )

        out[st_name] = {
            "n_disjoint_tuples": len(sub),
            "arms": arms_rep,
            "tost_vs_baselines_delta_3pp": tost_2b,
            "decision_verdict": card_verdict,
        }
    return out


def _score_exp3_twin_disagreements_from_preds(
    twin_pairs: list[dict[str, Any]],
    m13_eval_preds: dict[str, np.ndarray],
    translated_eval_preds: dict[tuple[str, str, str], np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Audit paired symmetric own-vs-swapped disagreement advantage across unique
    `source_twin_cluster_id` clusters (`|D_{12}| >= 25` support floor).
    """
    out_by_method: dict[str, Any] = {}
    for m_key in (
        "muat_192_compiler",
        "calibrated_warmstart_kd_192",
        "scratch_kd_192",
    ):
        qualifying_vals: list[float] = []
        qualifying_clusters: list[str] = []
        support_counts: list[int] = []

        for tp in twin_pairs:
            s1 = tp["source_1_id"]
            s2 = tp["source_2_id"]
            t_arch = tp["target_arch"]
            pr_s1 = m13_eval_preds[s1]
            pr_s2 = m13_eval_preds[s2]
            d_mask = pr_s1 != pr_s2
            n_dis = int(np.sum(d_mask))
            support_counts.append(n_dis)
            if n_dis < 25:
                continue

            pr_t1 = translated_eval_preds[(m_key, s1, t_arch)]
            pr_t2 = translated_eval_preds[(m_key, s2, t_arch)]
            adv_1 = float(np.mean(pr_t1[d_mask] == pr_s1[d_mask])) - float(
                np.mean(pr_t1[d_mask] == pr_s2[d_mask])
            )
            adv_2 = float(np.mean(pr_t2[d_mask] == pr_s2[d_mask])) - float(
                np.mean(pr_t2[d_mask] == pr_s1[d_mask])
            )
            qualifying_vals.append(0.5 * (adv_1 + adv_2))
            qualifying_clusters.append(tp["source_twin_cluster_id"])

        n_unique_qual = len(set(qualifying_clusters))
        if n_unique_qual >= 4:
            ci = cluster_bootstrap_ci(
                qualifying_vals, qualifying_clusters, seed=seed + 77
            )
            indiv_ok = ci["lcb_95"] > 0.0
        else:
            ci = {
                "mean": (
                    round(float(np.mean(qualifying_vals)), 5)
                    if qualifying_vals
                    else 0.0
                ),
                "lcb_95": 0.0,
                "ucb_95": 0.0,
                "n_episodes": len(qualifying_vals),
                "n_clusters": n_unique_qual,
            }
            indiv_ok = False

        out_by_method[m_key] = {
            "total_directed_twin_evals": len(twin_pairs),
            "median_disagreement_rows": (
                int(np.median(support_counts)) if support_counts else 0
            ),
            "max_disagreement_rows": (
                int(np.max(support_counts)) if support_counts else 0
            ),
            "qualifying_directed_evals_ge25": len(qualifying_vals),
            "qualifying_unique_source_twin_clusters_ge25": n_unique_qual,
            "paired_own_minus_swapped_advantage": ci,
            "verdict": (
                "INDIVIDUAL_IDIOSYNCRASY_TRANSLATION_CONFIRMED"
                if indiv_ok
                else "CLASS_LEVEL_TRANSLATION_ONLY"
            ),
        }
    return out_by_method


def _summarize_exp3(
    rows: list[dict[str, Any]],
    twin_audit: dict[str, Any],
    split_name: str,
    seed: int,
) -> dict[str, Any]:
    wh_s = (
        "dev_withheld_triple"
        if split_name == "dev_val"
        else "sealed_zeroshot_triple"
    )
    sn_s = "dev_seen_triple" if split_name == "dev_val" else "sealed_seen_triple"
    arm_names = list(rows[0]["scores"].keys())
    out: dict[str, Any] = {"twin_disagreement_audit": twin_audit}

    for st_name in (wh_s, sn_s):
        sub = [r for r in rows if r["stratum"] == st_name]
        cids = [r["source_subject_id"] for r in sub]
        arms_rep: dict[str, Any] = {}
        for a_n in arm_names:
            gt_ci = cluster_bootstrap_ci(
                [r["scores"][a_n]["gt_active_macro_acc"] for r in sub],
                cids,
                seed=seed + 41,
            )
            ag_ci = cluster_bootstrap_ci(
                [r["scores"][a_n]["source_top1_agreement"] for r in sub],
                cids,
                seed=seed + 42,
            )
            js_ci = cluster_bootstrap_ci(
                [r["scores"][a_n]["source_js_divergence"] for r in sub],
                cids,
                seed=seed + 43,
            )
            arms_rep[a_n] = {
                "gt_active_macro_acc": gt_ci,
                "source_top1_agreement": ag_ci,
                "source_js_divergence": js_ci,
                "passes_functional_gate": (
                    (gt_ci["lcb_95"] >= 0.85) and (ag_ci["lcb_95"] >= 0.85)
                ),
            }

        muat_gt = [
            r["scores"]["muat_192_compiler"]["gt_active_macro_acc"]
            for r in sub
        ]
        tost_3 = {
            comp: paired_tost_decision(
                muat_gt,
                [r["scores"][comp]["gt_active_macro_acc"] for r in sub],
                cids,
                delta=0.05,
                seed=seed + 44,
            )
            for comp in (
                "scratch_kd_192",
                "calibrated_warmstart_kd_192",
                "prototype_192_native_decoder",
                "target_arch_nn_retrieval_192",
                "scratch_kd_512",
                "scratch_kd_2048",
                "scratch_kd_8192",
            )
        }

        # Per directed architecture pair (6 pairs)
        pairs = sorted({r["pair"] for r in sub})
        by_pair: dict[str, Any] = {}
        for p_k in pairs:
            sub_p = [r for r in sub if r["pair"] == p_k]
            c_p = [r["source_subject_id"] for r in sub_p]
            by_pair[p_k] = {
                a_n: cluster_bootstrap_ci(
                    [r["scores"][a_n]["gt_active_macro_acc"] for r in sub_p],
                    c_p,
                    seed=seed + 45,
                )
                for a_n in (
                    "muat_192_compiler",
                    "scratch_kd_192",
                    "calibrated_warmstart_kd_192",
                    "target_arch_nn_retrieval_192",
                    "scratch_kd_512",
                    "scratch_kd_2048",
                    "scratch_kd_8192",
                )
            }

        equal_q_win = (
            arms_rep["muat_192_compiler"]["passes_functional_gate"]
            and tost_3["scratch_kd_192"]["verdict"] == "SUPERIOR"
            and tost_3["calibrated_warmstart_kd_192"]["verdict"] == "SUPERIOR"
        )
        out[st_name] = {
            "n_episodes": len(sub),
            "arms": arms_rep,
            "tost_vs_baselines_delta_5pp": tost_3,
            "equal_192_query_superiority_pass": equal_q_win,
            "by_directed_pair": by_pair,
        }
    return out
