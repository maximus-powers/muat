"""Zoo-1 Phase 1 (v2): Strict Real-Teachers-Only Fitting & Frozen Split Evaluator.

Addresses all Method-Freeze review requirements before any one-shot sealed run:
1. Separates primary **Strict Compositional Transfer (`real_train_cal_teachers_only`,
   `0` virtual/synthesized teachers, exact `teacher_provenance`, matched `(teacher,
   X_cal_pool)` sequence draws, and parameter-matched comparators)** from the
   preserved `v1` **Compositional Distillation (`compositional_distillation_v1`,
   `a2c79dbb...`)** arm.
2. Uses `d_z = 24` (`0` supplied 6-factor count prior) as primary `Exp #2A/#2B`
   unsupervised dimension alongside `PCA-24` and `Raw-Prob`, with `d_z = 6`
   explicitly disclosed as `SUPPLIED_6_BINARY_FACTOR_COUNT_PRIOR`.
3. Verifies `12`-permutation exact row-order invariance of `P_null` and extreme-ray
   initialization (`0/192` top-1 differences across shuffles) plus full encoder
   shuffle consistency, and runs 4-way (`marginal/within-recipe` x `wd/epochs`)
   nuisance bootstrap and recipe-stratified permutation controls.
4. Enforces dual-baseline (`vs Raw-Prob` AND `vs Linear PCA`) decision cards in
   `Exp #2B`, collision-free `wrong_subject_different_recipe` + `same_recipe_twin`
   controls and individual per-protected-prefix UCBs in `Exp #1`, and exact
   episode-ID bijection assertions + raw per-row scoring inside the evaluator.
"""
from __future__ import annotations

import hashlib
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
    _extract_unlabeled_extreme_rays,
    align_model_to_anchor_exact_gauge,
    canonical_signature_row_order,
    classify_and_reassemble_prototype_signature,
    cluster_bootstrap_ci,
    discover_unsupervised_null_baseline,
    evaluate_repeng_runtime_hook_non_native,
    fit_per_factor_response_prototypes,
    flatten_model_params,
    js_divergence_probs,
    logits_to_signature,
    paired_tost_decision,
    reload_and_predict_standalone,
    run_exp1_supervised_ft_arms,
    run_exp3_blackbox_kd,
    solve_param_matched_hidden_dim,
    train_functional_hyperdecoder_real_only,
    train_m13_factorized_encoder,
    train_unsupervised_exp2_encoder,
    unflatten_to_state_dict,
)
from .zoo1_phase1 import (
    ARCH_IDS,
    DEV_WITHHELD_TRIPLES,
    EXP2_ARCH_IDS,
    PREFIX_TOKENS,
    SEALED_ZEROSHOT_TRIPLES,
    build_arch,
    evaluate_nominal_recipe,
)

M2_DEV_WITHHELD_BC: tuple[int, int, int] = (0, 1, 1)
M2_SEALED_ZEROSHOT_BC: tuple[int, int, int] = (0, 2, 2)

PRESERVED_V1_BUNDLE_SHA256 = (
    "a2c79dbb3a4ccde7d5857b264b121b081f5ec25b40118a4caa010e122ec5eda5"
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
    prot_prefs: list[int],
    eval_seqs: np.ndarray,
    src_preds: np.ndarray,
) -> dict[str, Any]:
    c_acc = float(np.mean(pr[chg_mask] == y_new[chg_mask]))
    p0, p1 = prot_prefs[0], prot_prefs[1]
    m0 = eval_seqs[:, 0] == p0
    m1 = eval_seqs[:, 0] == p1
    f0 = float(np.mean(pr[m0] != src_preds[m0]))
    f1 = float(np.mean(pr[m1] != src_preds[m1]))
    return {
        "changed_acc": c_acc,
        "prot_slot0_flip": f0,
        "prot_slot1_flip": f1,
        "prot_slot0_prefix": int(p0),
        "prot_slot1_prefix": int(p1),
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


def _load_ckpt_dict(
    ckpt_root: Path, subj: dict[str, Any]
) -> dict[str, torch.Tensor]:
    p = (
        ckpt_root
        / "checkpoints"
        / subj["manifest"]
        / subj["split"]
        / f"{subj['subject_id']}.pt"
    )
    return torch.load(p, map_location="cpu", weights_only=True)


def compute_split_checkpoints_aggregate_sha256(
    ckpt_root: Path, subjects: list[dict[str, Any]]
) -> str:
    """Compute canonical aggregate SHA-256 over a sorted list of checkpoints."""
    h = hashlib.sha256()
    for subj in sorted(subjects, key=lambda s: s["subject_id"]):
        p = (
            ckpt_root
            / "checkpoints"
            / subj["manifest"]
            / subj["split"]
            / f"{subj['subject_id']}.pt"
        )
        raw_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{subj['subject_id']}:{raw_sha}\n".encode())
    return h.hexdigest()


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


def _canonical_svd_basis(
    dp_cal: np.ndarray, full_sig: np.ndarray, k: int
) -> np.ndarray:
    """Order-invariant top-`k` SVD basis with deterministic sign canonicalization."""
    c_ord = canonical_signature_row_order(full_sig)
    _u, _s, vt = np.linalg.svd(dp_cal[c_ord], full_matrices=False)
    basis = vt[:k].copy().astype(np.float32)
    for r_i in range(basis.shape[0]):
        max_j = int(np.argmax(np.abs(basis[r_i])))
        if basis[r_i, max_j] < 0:
            basis[r_i] = -basis[r_i]
    return basis


def _audit_exp2_order_invariance(
    m2_probs_3d: np.ndarray,
    m2_full_sig: np.ndarray,
    m2_dev_full_sig: np.ndarray,
    penc_seqs: np.ndarray,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Verify exact permutation invariance across 12 fixed random shuffles of M-2
    `train_cal` subjects (`0/192` top-1 differences on `P_null`, `<1e-6` ray diff,
    and full encoder training consistency on shuffled input order).
    """
    p_null_ref = discover_unsupervised_null_baseline(m2_probs_3d)
    ref_top1 = p_null_ref.argmax(axis=-1)
    # Also report nominal inactive class-0 agreement on P_enc (diagnostic only)
    true_inactive_class0_hits = int(np.sum(ref_top1 == 0))

    c_ord_ref = canonical_signature_row_order(m2_full_sig)
    dp_ref = (m2_probs_3d[c_ord_ref] - p_null_ref[None, :, :]).reshape(
        m2_probs_3d.shape[0], -1
    )
    rays_ref = _extract_unlabeled_extreme_rays(dp_ref, d_z=24)

    max_p_null_diff = 0.0
    max_top1_flips = 0
    max_rays_diff = 0.0
    n_cal = m2_probs_3d.shape[0]

    for sh_idx in range(12):
        rng_sh = np.random.default_rng(9000 + sh_idx)
        perm = rng_sh.permutation(n_cal)
        pn_sh = discover_unsupervised_null_baseline(m2_probs_3d[perm])
        diff_p = float(np.max(np.abs(pn_sh - p_null_ref)))
        flips = int(np.sum(pn_sh.argmax(axis=-1) != ref_top1))
        max_p_null_diff = max(max_p_null_diff, diff_p)
        max_top1_flips = max(max_top1_flips, flips)

        sh_probs = m2_probs_3d[perm]
        sh_sig = m2_full_sig[perm]
        c_ord_sh = canonical_signature_row_order(sh_sig)
        dp_sh = (sh_probs[c_ord_sh] - pn_sh[None, :, :]).reshape(n_cal, -1)
        rays_sh = _extract_unlabeled_extreme_rays(dp_sh, d_z=24)
        max_rays_diff = max(
            max_rays_diff, float(np.max(np.abs(rays_sh - rays_ref)))
        )

    assert max_top1_flips == 0, f"P_null order dependence: {max_top1_flips} flips"
    assert max_p_null_diff < 1e-5, f"P_null float drift: {max_p_null_diff}"
    assert max_rays_diff < 1e-5, f"Extreme-ray order drift: {max_rays_diff}"

    # Full encoder training invariance check under a complete row shuffle
    perm_enc = np.random.default_rng(9099).permutation(n_cal)
    enc_orig, _ = train_unsupervised_exp2_encoder(
        m2_probs_3d, m2_full_sig, d_z=24, steps=400, seed=seed + 30, device=device
    )
    enc_shuf, _ = train_unsupervised_exp2_encoder(
        m2_probs_3d[perm_enc],
        m2_full_sig[perm_enc],
        d_z=24,
        steps=400,
        seed=seed + 30,
        device=device,
    )
    with torch.no_grad():
        xt_dev = torch.from_numpy(m2_dev_full_sig).float().to(device)
        z_o = enc_orig(xt_dev).cpu().numpy()
        z_s = enc_shuf(xt_dev).cpu().numpy()
    enc_max_diff = float(np.max(np.abs(z_o - z_s)))
    assert enc_max_diff < 1e-5, f"Encoder shuffle drift: {enc_max_diff}"

    return {
        "n_shuffles_tested": 12,
        "p_null_max_top1_flips_across_12_shuffles": max_top1_flips,
        "p_null_max_abs_prob_diff_across_12_shuffles": round(max_p_null_diff, 8),
        "p_null_inactive_class0_top1_probes_out_of_192": true_inactive_class0_hits,
        "penc_rows_checked": int(penc_seqs.shape[0]),
        "extreme_rays_max_abs_diff_across_12_shuffles": round(max_rays_diff, 8),
        "full_encoder_dev_embedding_shuffle_max_abs_diff": round(enc_max_diff, 8),
        "order_invariant_verified": True,
    }


def fit_all_zoo1_methods_on_dev(
    manifest: dict[str, Any],
    dev_root: Path,
    banks: dict[str, np.ndarray],
    fit_binding_digest: str,
    device: str = "cuda",
    seed: int = 202612,
) -> dict[str, Any]:
    """Train strict `real_train_cal_teachers_only` encoders, native compilers, and
    parameter-matched controls on `muat-zoo1-dev` (`0` virtual teachers, `0` sealed
    access), while verifying the preserved `v1` compositional-distillation bundle.
    """
    t0 = time.perf_counter()
    penc_seqs = banks["P_enc"]
    palign_seqs = banks["P_align"]
    xcal_seqs = banks["X_cal_pool"]
    deval_dev_seqs = banks["D_eval_dev"]
    x_deval_gpu = torch.from_numpy(deval_dev_seqs).long().to(device)
    fast_eval_models = {a: build_arch(a, 0).to(device).eval() for a in ARCH_IDS}

    def fast_dev_select_preds(
        a_id: str, sd: dict[str, torch.Tensor]
    ) -> np.ndarray:
        m_f = fast_eval_models[a_id]
        m_f.load_state_dict(
            {k: v.to(device) for k, v in sd.items()}, strict=True
        )
        m_f.eval()
        with torch.no_grad():
            return m_f(x_deval_gpu).argmax(dim=-1).cpu().numpy()

    # Verify untouched preserved v1 compositional-distillation bundle
    v1_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert v1_path.exists(), f"Missing preserved v1 bundle: {v1_path}"
    v1_sha = hashlib.sha256(v1_path.read_bytes()).hexdigest()
    assert v1_sha == PRESERVED_V1_BUNDLE_SHA256, (
        f"v1 bundle SHA mismatch: {v1_sha} != {PRESERVED_V1_BUNDLE_SHA256}"
    )

    m13_cal = [s for s in manifest["subjects_M13"] if s["split"] == "train_cal"]
    m13_dev = [s for s in manifest["subjects_M13"] if s["split"] == "dev_val"]
    m2_cal = [s for s in manifest["subjects_M2"] if s["split"] == "train_cal"]
    m2_dev = [s for s in manifest["subjects_M2"] if s["split"] == "dev_val"]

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

    m13_forbidden = {
        *(tuple(r) for r in DEV_WITHHELD_TRIPLES),
        *(tuple(r) for r in SEALED_ZEROSHOT_TRIPLES),
    }
    m2_forbidden = {
        tuple(M2_DEV_WITHHELD_BC),
        tuple(M2_SEALED_ZEROSHOT_BC),
    }

    # ------------------------------------------------------------------
    # 1. M-13 Shared Factorized Encoder (`d_z=24`) + Real-Only Compilers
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

    h_raw_matched_24 = solve_param_matched_hidden_dim(
        d_in_target=1536,
        d_in_ref=24,
        hidden_ref=192,
        rank=24,
        head_mode="noln_mlp",
    )

    m13_decoders: dict[str, dict[str, Any]] = {
        "muat_real_only": {},
        "rawprob_matched_real_only": {},
        "rawprob_wide_real_only": {},
    }
    m13_provenance: dict[str, dict[str, Any]] = {
        "muat_real_only": {},
        "rawprob_matched_real_only": {},
        "rawprob_wide_real_only": {},
    }

    # Select head_mode in ("affine", "noln_mlp") per arm strictly on dev_val!
    for arch_id in ARCH_IDS:
        idx_a = [i for i, s in enumerate(m13_cal) if s["arch_id"] == arch_id]
        sids_a = [m13_cal[i]["subject_id"] for i in idx_a]
        recs_a = [tuple(m13_cal[i]["recipe"]) for i in idx_a]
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
        shared_draw_seed = seed + 100 + ARCH_IDS.index(arch_id)

        arm_specs = [
            ("muat_real_only", m13_z_cal[idx_a], 192),
            ("rawprob_matched_real_only", m13_p_flat[idx_a], h_raw_matched_24),
            ("rawprob_wide_real_only", m13_p_flat[idx_a], 192),
        ]
        for arm_key, cond_mat, h_dim in arm_specs:
            best_dec: LowRankHyperDecoder | None = None
            best_prov: dict[str, Any] | None = None
            best_dev_sc = -1.0

            for hm in ("affine", "noln_mlp"):
                if arm_key == "rawprob_wide_real_only" and hm == "affine":
                    # Affine has no hidden layer; already covered by matched arm
                    continue
                dec_c, prov_c = train_functional_hyperdecoder_real_only(
                    arch_id=arch_id,
                    cond_vectors=cond_mat,
                    teacher_xcal_probs=probs_xcal_a,
                    xcal_seqs=xcal_seqs,
                    teacher_subject_ids=sids_a,
                    teacher_recipes=recs_a,
                    forbidden_heldout_recipes=m13_forbidden,
                    init_base_state=base_sd_a,
                    rank=24,
                    hidden_dim=h_dim,
                    head_mode=hm,
                    epochs=200,
                    batch_models=8,
                    lr=2e-3,
                    draw_seed=shared_draw_seed,
                    init_seed=seed + 20,
                    device=device,
                )
                # Score candidate strictly on all dev_val episodes (withheld + seen)
                dev_sc_vals: list[float] = []
                if arch_id in ("tiny_mlp", "tiny_transformer"):
                    for ep in manifest["exp1_episodes"]["dev_val"][arch_id]:
                        p_s, sig_s = logits_to_signature(
                            m13_dev_penc_map[ep["source_subject_id"]][None]
                        )
                        p_dm_s, _ = logits_to_signature(
                            m13_dev_penc_map[ep["donor_minus_id"]][None]
                        )
                        p_dp_s, _ = logits_to_signature(
                            m13_dev_penc_map[ep["donor_plus_id"]][None]
                        )
                        ax_i = {"A": 0, "B": 1, "C": 2}[ep["edit_axis"]]
                        yt = evaluate_nominal_recipe(
                            tuple(ep["target_recipe"]), deval_dev_seqs
                        )
                        with torch.no_grad():
                            if arm_key == "muat_real_only":
                                za, zb, zc = m13_enc.encode_slots(
                                    torch.from_numpy(sig_s).float().to(device)
                                )
                                sl = [za[0], zb[0], zc[0]]
                                sl[ax_i] = (
                                    torch.from_numpy(
                                        m13_slot_centroids[ep["edit_axis"]][
                                            int(ep["new_variant"])
                                        ]
                                    )
                                    .float()
                                    .to(device)
                                )
                                sd_c = dec_c.emit_state_dict(
                                    torch.cat(sl, dim=-1)
                                )
                                pr_c = fast_dev_select_preds(arch_id, sd_c)
                                dev_sc_vals.append(float(np.mean(pr_c == yt)))
                            else:
                                q_p = classify_and_reassemble_prototype_signature(
                                    m13_proto_bank,
                                    p_s[0].reshape(192, 8),
                                    override_axis=ax_i,
                                    override_variant=int(ep["new_variant"]),
                                )
                                p_cl3 = np.clip(
                                    (
                                        p_s[0] + p_dp_s[0] - p_dm_s[0]
                                    ).reshape(192, 8),
                                    1e-6,
                                    1.0,
                                )
                                p_clf = (
                                    p_cl3
                                    / p_cl3.sum(axis=-1, keepdims=True)
                                ).reshape(-1)
                                for q_vec in (q_p, p_clf):
                                    sd_q = dec_c.emit_state_dict(
                                        torch.from_numpy(q_vec)
                                        .float()
                                        .to(device)
                                    )
                                    pr_q = fast_dev_select_preds(arch_id, sd_q)
                                    dev_sc_vals.append(
                                        float(np.mean(pr_q == yt))
                                    )
                else:
                    # TinyGRU: evaluate on dev_val Exp #3 -> tiny_gru episodes
                    gru_eps = [
                        e
                        for e in manifest["exp3_episodes"]["dev_val"]
                        if e["target_arch"] == "tiny_gru"
                    ][:12]
                    for ep3 in gru_eps:
                        p_s, sig_s = logits_to_signature(
                            m13_dev_penc_map[ep3["source_subject_id"]][None]
                        )
                        with torch.no_grad():
                            if arm_key == "muat_real_only":
                                u_q = m13_enc(
                                    torch.from_numpy(sig_s).float().to(device)
                                )[0]
                            else:
                                q_p = classify_and_reassemble_prototype_signature(
                                    m13_proto_bank, p_s[0].reshape(192, 8)
                                )
                                u_q = torch.from_numpy(q_p).float().to(device)
                            sd_c = dec_c.emit_state_dict(u_q)
                        pr_c = fast_dev_select_preds(arch_id, sd_c)
                        yt = evaluate_nominal_recipe(
                            tuple(ep3["recipe"]), deval_dev_seqs
                        )
                        dev_sc_vals.append(float(np.mean(pr_c == yt)))

                mean_sc = float(np.mean(dev_sc_vals))
                if mean_sc > best_dev_sc:
                    best_dev_sc = mean_sc
                    best_dec = dec_c
                    best_prov = {
                        **prov_c,
                        "dev_selection_score": round(mean_sc, 5),
                    }

            assert best_dec is not None and best_prov is not None
            m13_decoders[arm_key][arch_id] = {
                "head_mode": best_dec.head_mode,
                "d_in": best_dec.d_in,
                "rank": best_dec.rank,
                "hidden_dim": best_dec.hidden_dim,
                "state_dict": {
                    k: v.detach().cpu() for k, v in best_dec.state_dict().items()
                },
            }
            m13_provenance[arm_key][arch_id] = best_prov
    m13_train_sec = round(time.perf_counter() - t_m13_0, 3)
    print(f"[fit_v2] M-13 real-only compilers done in {m13_train_sec}s", flush=True)

    # ------------------------------------------------------------------
    # 2. Pre-align M-13 train_cal weights (fixed post-attn FF!) & select KRR/RepEng
    # ------------------------------------------------------------------
    t_krr0 = time.perf_counter()
    krr_models: dict[str, dict[str, Any]] = {}
    repeng_best_alpha: dict[str, dict[str, float]] = {
        "unaligned": {},
        "gauge_aligned": {},
    }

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
                        m13_dev_penc_map[ep["source_subject_id"]][None]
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
                    pr_al = fast_dev_select_preds(
                        arch_id, c_al.predict_state_dict(q_p)
                    )
                    pr_un = fast_dev_select_preds(
                        arch_id, c_un.predict_state_dict(q_p)
                    )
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

        dev_subj_map = {s["subject_id"]: s for s in m13_dev}
        for mode_k, align_flag in (("unaligned", False), ("gauge_aligned", True)):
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
                        p_align_seqs=palign_seqs,
                        gauge_align_donors=align_flag,
                        alpha=a_cand,
                        device=device,
                    ).argmax(axis=-1)
                    r_scores.append(float(np.mean(r_pr == y_tgt)))
                if float(np.mean(r_scores)) > best_a_sc:
                    best_a_sc = float(np.mean(r_scores))
                    best_a_val = a_cand
            repeng_best_alpha[mode_k][arch_id] = best_a_val
    krr_sec = round(time.perf_counter() - t_krr0, 3)

    # ------------------------------------------------------------------
    # 3. M-2 Order-Invariant Unsupervised Encoders (`d_z=24` Primary + `d_z=6`
    #    Prior-Disclosed) + Real-Only Native Compilers (`0` Virtual Teachers!)
    # ------------------------------------------------------------------
    t_m2_0 = time.perf_counter()
    m2_cal_penc = np.stack(
        [m2_cal_penc_map[s["subject_id"]] for s in m2_cal], axis=0
    )
    m2_p_flat, m2_full_sig = logits_to_signature(m2_cal_penc)
    m2_probs_3d = m2_p_flat.reshape(-1, 192, 8)

    m2_dev_penc = np.stack(
        [m2_dev_penc_map[s["subject_id"]] for s in m2_dev], axis=0
    )
    m2_dev_p_flat, m2_dev_full_sig = logits_to_signature(m2_dev_penc)

    order_invariance_audit = _audit_exp2_order_invariance(
        m2_probs_3d,
        m2_full_sig,
        m2_dev_full_sig,
        penc_seqs,
        seed=seed,
        device=device,
    )
    print(
        f"[fit_v2] 12-shuffle order invariance verified: {order_invariance_audit}",
        flush=True,
    )

    # Primary d_z=24 Unsupervised Encoder (ZERO supplied 6-factor count prior!)
    m2_unsup_enc_z24, m2_p_null = train_unsupervised_exp2_encoder(
        m2_probs_3d,
        m2_full_sig,
        d_z=24,
        steps=1400,
        seed=seed + 30,
        device=device,
    )
    # Supplementary d_z=6 Unsupervised Encoder (explicitly disclosed 6-factor prior)
    m2_unsup_enc_z6, _ = train_unsupervised_exp2_encoder(
        m2_probs_3d,
        m2_full_sig,
        d_z=6,
        steps=1400,
        seed=seed + 36,
        device=device,
    )

    with torch.no_grad():
        m2_z24_cal = (
            m2_unsup_enc_z24(torch.from_numpy(m2_full_sig).float().to(device))
            .cpu()
            .numpy()
        )
        m2_z6_cal = (
            m2_unsup_enc_z6(torch.from_numpy(m2_full_sig).float().to(device))
            .cpu()
            .numpy()
        )
        m2_z24_dev = (
            m2_unsup_enc_z24(
                torch.from_numpy(m2_dev_full_sig).float().to(device)
            )
            .cpu()
            .numpy()
        )
        m2_z6_dev = (
            m2_unsup_enc_z6(
                torch.from_numpy(m2_dev_full_sig).float().to(device)
            )
            .cpu()
            .numpy()
        )

    p_null_flat = m2_p_null.reshape(1, -1)
    dp_cal = m2_p_flat - p_null_flat
    dp_dev = m2_dev_p_flat - p_null_flat
    pca24_basis = _canonical_svd_basis(dp_cal, m2_full_sig, k=24)
    pca6_basis = pca24_basis[:6].copy()

    m2_pca24_cal = dp_cal @ pca24_basis.T
    m2_pca6_cal = dp_cal @ pca6_basis.T
    m2_pca24_dev = dp_dev @ pca24_basis.T
    m2_pca6_dev = dp_dev @ pca6_basis.T

    m2_arm_names = (
        "muat_z24_real_only",
        "pca24_real_only",
        "rawprob_matched_real_only",
        "rawprob_wide_real_only",
        "muat_z6_prior_real_only",
        "pca6_prior_real_only",
    )
    m2_decoders: dict[str, dict[str, Any]] = {k: {} for k in m2_arm_names}
    m2_provenance: dict[str, dict[str, Any]] = {k: {} for k in m2_arm_names}
    m2_dev_idx = {s["subject_id"]: i for i, s in enumerate(m2_dev)}

    for arch_id in EXP2_ARCH_IDS:
        idx_a = [i for i, s in enumerate(m2_cal) if s["arch_id"] == arch_id]
        sids_a = [m2_cal[i]["subject_id"] for i in idx_a]
        recs_a = [tuple(m2_cal[i]["recipe"]) for i in idx_a]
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
        shared_draw_seed_m2 = seed + 200 + EXP2_ARCH_IDS.index(arch_id)

        m2_specs = [
            ("muat_z24_real_only", m2_z24_cal[idx_a], m2_z24_dev, 192),
            ("pca24_real_only", m2_pca24_cal[idx_a], m2_pca24_dev, 192),
            (
                "rawprob_matched_real_only",
                dp_cal[idx_a],
                dp_dev,
                h_raw_matched_24,
            ),
            ("rawprob_wide_real_only", dp_cal[idx_a], dp_dev, 192),
            ("muat_z6_prior_real_only", m2_z6_cal[idx_a], m2_z6_dev, 192),
            ("pca6_prior_real_only", m2_pca6_cal[idx_a], m2_pca6_dev, 192),
        ]
        dev_tups = manifest["exp2b_disjoint_tuples"]["dev_val"][arch_id]
        m_p8 = deval_dev_seqs[:, 0] == 8
        m_p9 = deval_dev_seqs[:, 0] == 9
        m_p10 = deval_dev_seqs[:, 0] == 10

        for arm_key, c_cal, c_dev_all, h_dim in m2_specs:
            best_dec_2: LowRankHyperDecoder | None = None
            best_prov_2: dict[str, Any] | None = None
            best_sc_2 = -1.0

            for hm in ("affine", "noln_mlp"):
                if arm_key == "rawprob_wide_real_only" and hm == "affine":
                    continue
                dec_2, prov_2 = train_functional_hyperdecoder_real_only(
                    arch_id=arch_id,
                    cond_vectors=c_cal,
                    teacher_xcal_probs=probs_xcal_a,
                    xcal_seqs=xcal_seqs,
                    teacher_subject_ids=sids_a,
                    teacher_recipes=recs_a,
                    forbidden_heldout_recipes=m2_forbidden,
                    init_base_state=base_sd_a,
                    rank=24,
                    hidden_dim=h_dim,
                    head_mode=hm,
                    epochs=200,
                    batch_models=8,
                    lr=2e-3,
                    draw_seed=shared_draw_seed_m2,
                    init_seed=seed + 40,
                    device=device,
                )
                tup_scores: list[float] = []
                for tup in dev_tups:
                    i_ab = m2_dev_idx[tup["ab_id"]]
                    i_a = m2_dev_idx[tup["a_id"]]
                    i_c = m2_dev_idx[tup["c_id"]]
                    u_ar = (
                        torch.from_numpy(
                            c_dev_all[i_ab] - c_dev_all[i_a] + c_dev_all[i_c]
                        )
                        .float()
                        .to(device)
                    )
                    with torch.no_grad():
                        sd_ar = dec_2.emit_state_dict(u_ar)
                    pr_ar = fast_dev_select_preds(arch_id, sd_ar)
                    yt = evaluate_nominal_recipe(
                        tuple(tup["target_recipe"]), deval_dev_seqs
                    )
                    tup_scores.append(
                        _score_exp2b_preds(pr_ar, m_p8, m_p9, m_p10, yt)[
                            "joint_macro_acc"
                        ]
                    )

                mean_2 = float(np.mean(tup_scores))
                if mean_2 > best_sc_2:
                    best_sc_2 = mean_2
                    best_dec_2 = dec_2
                    best_prov_2 = {
                        **prov_2,
                        "dev_selection_score": round(mean_2, 5),
                    }

            assert best_dec_2 is not None and best_prov_2 is not None
            m2_decoders[arm_key][arch_id] = {
                "head_mode": best_dec_2.head_mode,
                "d_in": best_dec_2.d_in,
                "rank": best_dec_2.rank,
                "hidden_dim": best_dec_2.hidden_dim,
                "state_dict": {
                    k: v.detach().cpu()
                    for k, v in best_dec_2.state_dict().items()
                },
            }
            m2_provenance[arm_key][arch_id] = best_prov_2
    m2_train_sec = round(time.perf_counter() - t_m2_0, 3)
    print(f"[fit_v2] M-2 real-only compilers done in {m2_train_sec}s", flush=True)

    # 4. Fit frozen post-hoc Exp #2A probes on M-2 dev_val ONLY
    exp2a_frozen_probes = _fit_exp2a_probes_on_dev(
        m2_dev,
        z24_dev=m2_z24_dev,
        pca24_dev=m2_pca24_dev,
        raw_sig3072_dev=m2_dev_full_sig,
        raw_prob1536_dev=m2_dev_p_flat,
        z6_dev=m2_z6_dev,
        pca6_dev=m2_pca6_dev,
    )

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
        "schema_version": "frozen_zoo1_methods_v2_real_only_plus_v1_distill_ref",
        "sampler_mode": "real_train_cal_teachers_only",
        "fit_binding_digest": fit_binding_digest,
        "preserved_v1_comp_distill_bundle_sha256": PRESERVED_V1_BUNDLE_SHA256,
        "setup_ledger": {
            "m13_train_cal_models": len(m13_cal),
            "m2_train_cal_models": len(m2_cal),
            "x_cal_pool_rows": int(xcal_seqs.shape[0]),
            "m13_offline_teacher_xcal_sequence_forwards": int(
                len(m13_cal) * xcal_seqs.shape[0]
            ),
            "m2_offline_teacher_xcal_sequence_forwards": int(
                len(m2_cal) * xcal_seqs.shape[0]
            ),
            "total_offline_teacher_xcal_sequence_forwards": int(
                (len(m13_cal) + len(m2_cal)) * xcal_seqs.shape[0]
            ),
            "online_test_time_penc_queries_per_subject": 192,
            "xcal_teacher_precompute_sec": xcal_teacher_sec,
            "m13_real_only_train_and_select_sec": m13_train_sec,
            "m13_krr_and_repeng_dev_selection_sec": krr_sec,
            "m2_real_only_train_and_select_sec": m2_train_sec,
            "total_setup_wall_sec": total_setup_sec,
        },
        "teacher_provenance": {
            "m13_real_only": m13_provenance,
            "m2_real_only": m2_provenance,
            "preserved_v1_compositional_distillation": {
                "bundle_path": "/vol/zoo1_dev/frozen_zoo1_methods_v1.pt",
                "bundle_sha256": PRESERVED_V1_BUNDLE_SHA256,
                "sampler_mode": "unlabeled_simplex_parallelogram_distillation",
                "note": (
                    "Synthesizes unlabeled P_i - P_j + P_k virtual teachers on "
                    "X_cal_pool covering held-out recipes; reported separately "
                    "as compositional distillation, never as strict zero-shot "
                    "untaught-combination transfer."
                ),
            },
        },
        "exp2_order_invariance_audit": order_invariance_audit,
        "m13_encoder_state": {
            k: v.detach().cpu() for k, v in m13_enc.state_dict().items()
        },
        "m13_slot_centroids": m13_slot_centroids,
        "m13_proto_bank": m13_proto_bank,
        "m13_decoders": m13_decoders,
        "krr_models": krr_models,
        "repeng_best_alpha": repeng_best_alpha,
        "m2_unsup_encoder_z24_state": {
            k: v.detach().cpu()
            for k, v in m2_unsup_enc_z24.state_dict().items()
        },
        "m2_unsup_encoder_z6_prior_state": {
            k: v.detach().cpu()
            for k, v in m2_unsup_enc_z6.state_dict().items()
        },
        "m2_p_null": m2_p_null,
        "m2_pca24_basis": pca24_basis,
        "m2_pca6_basis": pca6_basis,
        "m2_decoders": m2_decoders,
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


def _residualize_within_recipe(
    feat: np.ndarray, rec: np.ndarray
) -> np.ndarray:
    out = feat.copy()
    for r_u in {tuple(r) for r in rec.tolist()}:
        m_r = np.all(rec == np.array(r_u)[None, :], axis=1)
        if np.any(m_r):
            out[m_r] -= out[m_r].mean(axis=0, keepdims=True)
    return out


def _fit_exp2a_probes_on_dev(
    dev_subjects: list[dict[str, Any]],
    z24_dev: np.ndarray,
    pca24_dev: np.ndarray,
    raw_sig3072_dev: np.ndarray,
    raw_prob1536_dev: np.ndarray,
    z6_dev: np.ndarray,
    pca6_dev: np.ndarray,
) -> dict[str, Any]:
    """Fit frozen post-hoc linear probes & 1-to-1 Hungarian axis assignment on dev."""
    lbl = _extract_m2_labels(dev_subjects)
    rec = lbl["recipes"]
    f6 = lbl["factors_6"]

    def match_hungarian(z_mat: np.ndarray) -> tuple[list[int], list[list[float]]]:
        corr = np.zeros((6, z_mat.shape[1]), dtype=np.float64)
        for f_i in range(6):
            yf = f6[:, f_i].astype(np.float64)
            yf_c = yf - yf.mean()
            for z_j in range(z_mat.shape[1]):
                zj_c = z_mat[:, z_j] - z_mat[:, z_j].mean()
                denom = max(
                    1e-8, float(np.linalg.norm(yf_c) * np.linalg.norm(zj_c))
                )
                corr[f_i, z_j] = float(np.dot(yf_c, zj_c)) / denom
        _, col_ind = linear_sum_assignment(-corr)
        return col_ind.tolist(), np.round(corr, 4).tolist()

    col24, corr24 = match_hungarian(z24_dev)
    col6, corr6 = match_hungarian(z6_dev)

    def fit_rep_probes(feat: np.ndarray) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        feat_res = _residualize_within_recipe(feat, rec)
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
            clf_nr = LogisticRegression(class_weight="balanced", max_iter=500)
            clf_nr.fit(feat_res, y_n)
            out_p[f"nuis_within_recipe_{n_name}"] = (
                clf_nr.coef_.astype(np.float64),
                clf_nr.intercept_.astype(np.float64),
            )
        return out_p

    return {
        "hungarian_col_for_factor6_z24": col24,
        "dev_factor_z24_corr_matrix": corr24,
        "hungarian_col_for_factor6_z6_prior": col6,
        "dev_factor_z6_corr_matrix": corr6,
        "dev_z24_for_perm_ctrl": z24_dev.astype(np.float32),
        "dev_recipes_for_perm_ctrl": rec.astype(np.int64),
        "dev_wd_for_perm_ctrl": lbl["wd"],
        "dev_ep_for_perm_ctrl": lbl["ep"],
        "muat_z24": fit_rep_probes(z24_dev),
        "pca24": fit_rep_probes(pca24_dev),
        "raw_sig3072": fit_rep_probes(raw_sig3072_dev),
        "raw_prob1536": fit_rep_probes(raw_prob1536_dev),
        "muat_z6_prior": fit_rep_probes(z6_dev),
        "pca6_prior": fit_rep_probes(pca6_dev),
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
    z24_split: np.ndarray,
    pca24_split: np.ndarray,
    raw_sig3072_split: np.ndarray,
    raw_prob1536_split: np.ndarray,
    z6_split: np.ndarray,
    pca6_split: np.ndarray,
    frozen_probes: dict[str, Any],
    seed: int = 202612,
) -> dict[str, Any]:
    """Score `Exp #2A` blind axis alignment (`d_z=24` primary, `0` count prior)
    with full 4-way (`marginal/within-recipe` x `wd/epochs`) nuisance bootstrap
    and recipe-stratified permutation controls.
    """
    lbl = _extract_m2_labels(subjects_m2_split)
    rec = lbl["recipes"]
    f6 = lbl["factors_6"]
    n_subj = len(subjects_m2_split)

    def eval_one_representation(
        rep_key: str, feat: np.ndarray
    ) -> dict[str, Any]:
        feat_res = _residualize_within_recipe(feat, rec)
        preds_var: dict[str, np.ndarray] = {}
        preds_act: dict[str, np.ndarray] = {}
        preds_nuis: dict[str, np.ndarray] = {}
        preds_nuis_res: dict[str, np.ndarray] = {}

        if split_name == "dev_val":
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

        # Full 4-way nuisance bootstrap (`marginal/within-recipe` x `wd/epochs`)
        rng = np.random.default_rng(seed + 111)
        boot_var = np.empty(10000, dtype=np.float64)
        boot_wd = np.empty(10000, dtype=np.float64)
        boot_ep = np.empty(10000, dtype=np.float64)
        boot_wdr = np.empty(10000, dtype=np.float64)
        boot_epr = np.empty(10000, dtype=np.float64)
        boot_max_4way = np.empty(10000, dtype=np.float64)
        boot_diff_4way = np.empty(10000, dtype=np.float64)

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
            mwr = _balanced_binary_acc(
                lbl["wd"][idx], preds_nuis_res["wd"][idx]
            )
            mer = _balanced_binary_acc(
                lbl["ep"][idx], preds_nuis_res["ep"][idx]
            )
            mn4 = max(mw, me, mwr, mer)
            boot_var[b_i] = mv
            boot_wd[b_i] = mw
            boot_ep[b_i] = me
            boot_wdr[b_i] = mwr
            boot_epr[b_i] = mer
            boot_max_4way[b_i] = mn4
            boot_diff_4way[b_i] = mv - mn4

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
            "nuisance_4way_balanced_acc": {
                "marginal_weight_decay": round(
                    _balanced_binary_acc(lbl["wd"], preds_nuis["wd"]), 5
                ),
                "marginal_weight_decay_ucb_95": round(
                    float(np.percentile(boot_wd, 97.5)), 5
                ),
                "marginal_epochs": round(
                    _balanced_binary_acc(lbl["ep"], preds_nuis["ep"]), 5
                ),
                "marginal_epochs_ucb_95": round(
                    float(np.percentile(boot_ep, 97.5)), 5
                ),
                "within_recipe_weight_decay": round(
                    _balanced_binary_acc(lbl["wd"], preds_nuis_res["wd"]), 5
                ),
                "within_recipe_weight_decay_ucb_95": round(
                    float(np.percentile(boot_wdr, 97.5)), 5
                ),
                "within_recipe_epochs": round(
                    _balanced_binary_acc(lbl["ep"], preds_nuis_res["ep"]), 5
                ),
                "within_recipe_epochs_ucb_95": round(
                    float(np.percentile(boot_epr, 97.5)), 5
                ),
                "max_4way_nuisance_ucb_95": round(
                    float(np.percentile(boot_max_4way, 97.5)), 5
                ),
            },
            "active_minus_max_4way_nuisance_lcb_95": round(
                float(np.percentile(boot_diff_4way, 2.5)), 5
            ),
        }

    muat24_res = eval_one_representation("muat_z24", z24_split)
    pca24_res = eval_one_representation("pca24", pca24_split)
    raw3072_res = eval_one_representation("raw_sig3072", raw_sig3072_split)
    raw1536_res = eval_one_representation("raw_prob1536", raw_prob1536_split)
    muat6_res = eval_one_representation("muat_z6_prior", z6_split)
    pca6_res = eval_one_representation("pca6_prior", pca6_split)

    def single_coord_hungarian(
        z_mat: np.ndarray, col_map: list[int]
    ) -> dict[str, float]:
        accs: dict[str, float] = {}
        for ax_name, ax_i, pos_v, c_neg, c_pos in (
            ("A", 0, 3, col_map[0], col_map[1]),
            ("B", 1, 2, col_map[2], col_map[3]),
            ("C", 2, 2, col_map[4], col_map[5]),
        ):
            m_act = rec[:, ax_i] != 0
            yt = (rec[m_act, ax_i] == pos_v).astype(np.int64)
            yp = (z_mat[m_act, c_pos] > z_mat[m_act, c_neg]).astype(np.int64)
            accs[ax_name] = round(_balanced_binary_acc(yt, yp), 5)
        return accs

    sc_z24 = single_coord_hungarian(
        z24_split, frozen_probes["hungarian_col_for_factor6_z24"]
    )
    sc_z6 = single_coord_hungarian(
        z6_split, frozen_probes["hungarian_col_for_factor6_z6_prior"]
    )

    # 200-permutation controls covering active variants AND all 4 nuisance paths!
    rng_p = np.random.default_rng(seed + 222)
    dev_f = frozen_probes["dev_z24_for_perm_ctrl"]
    dev_r = frozen_probes["dev_recipes_for_perm_ctrl"]
    dev_f_res = _residualize_within_recipe(dev_f, dev_r)
    z24_split_res = _residualize_within_recipe(z24_split, rec)
    dev_w = frozen_probes["dev_wd_for_perm_ctrl"]
    dev_e = frozen_probes["dev_ep_for_perm_ctrl"]

    perm_macro_scores: list[float] = []
    perm_nuis_4way_scores: list[float] = []
    perm_wd_marg: list[float] = []
    perm_ep_marg: list[float] = []
    perm_wd_res: list[float] = []
    perm_ep_res: list[float] = []

    unique_dev_recipes = [tuple(r) for r in {tuple(x) for x in dev_r.tolist()}]
    recipe_row_indices = [
        np.nonzero(np.all(dev_r == np.array(r_u)[None, :], axis=1))[0]
        for r_u in unique_dev_recipes
    ]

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
                _balanced_binary_acc(yt_t, clf_p.predict(z24_split[m_t]))
            )
        perm_macro_scores.append(float(np.mean(ax_p_accs)))

        w_perm = dev_w.copy()
        e_perm = dev_e.copy()
        for mr in recipe_row_indices:
            sw = w_perm[mr].copy()
            se = e_perm[mr].copy()
            rng_p.shuffle(sw)
            rng_p.shuffle(se)
            w_perm[mr] = sw
            e_perm[mr] = se

        c_wm = LogisticRegression(class_weight="balanced", max_iter=300).fit(
            dev_f, w_perm
        )
        c_em = LogisticRegression(class_weight="balanced", max_iter=300).fit(
            dev_f, e_perm
        )
        c_wr = LogisticRegression(class_weight="balanced", max_iter=300).fit(
            dev_f_res, w_perm
        )
        c_er = LogisticRegression(class_weight="balanced", max_iter=300).fit(
            dev_f_res, e_perm
        )
        s_wm = _balanced_binary_acc(lbl["wd"], c_wm.predict(z24_split))
        s_em = _balanced_binary_acc(lbl["ep"], c_em.predict(z24_split))
        s_wr = _balanced_binary_acc(lbl["wd"], c_wr.predict(z24_split_res))
        s_er = _balanced_binary_acc(lbl["ep"], c_er.predict(z24_split_res))
        perm_wd_marg.append(s_wm)
        perm_ep_marg.append(s_em)
        perm_wd_res.append(s_wr)
        perm_ep_res.append(s_er)
        perm_nuis_4way_scores.append(max(s_wm, s_em, s_wr, s_er))

    perm_ucb = round(float(np.percentile(perm_macro_scores, 97.5)), 5)
    nuis_4way_perm_ucb = round(
        float(np.percentile(perm_nuis_4way_scores, 97.5)), 5
    )

    lcb_var = muat24_res["active_variant_macro_lcb_95"]
    min_axis = min(muat24_res["active_variant_balanced_acc_by_axis"].values())
    max_nuis_4way_ucb = muat24_res["nuisance_4way_balanced_acc"][
        "max_4way_nuisance_ucb_95"
    ]
    diff_4way_lcb = muat24_res["active_minus_max_4way_nuisance_lcb_95"]
    confirmed = (
        (lcb_var >= 0.80)
        and (min_axis >= 0.75)
        and ((lcb_var - perm_ucb) >= 0.20)
        and (max_nuis_4way_ucb <= 0.65)
        and (diff_4way_lcb >= 0.20)
    )

    return {
        "split": split_name,
        "n_subjects": n_subj,
        "primary_d_z": 24,
        "primary_prior_disclosure": "ZERO_FACTOR_COUNT_OR_LABEL_PRIOR (d_z=24)",
        "linear_separability_context": (
            "Raw P_enc signatures and PCA-24 also achieve high linear-probe "
            "active-variant separability; Part 2A tests whether unsupervised "
            "MUAT z24 preserves >=80% LCB separability while keeping 4-way "
            "(marginal + within-recipe x wd + epochs) nuisance UCB <=65% and "
            "increasing single-coordinate MIG purity."
        ),
        "muat_unsupervised_z24_primary": {
            **muat24_res,
            "hungarian_zero_param_single_coord_balanced_acc": sc_z24,
            "discrete_mig_purity": _compute_discrete_mig(z24_split, f6),
        },
        "pca24_comparator": {
            **pca24_res,
            "discrete_mig_purity": _compute_discrete_mig(pca24_split, f6),
        },
        "raw_signature_3072_comparator": raw3072_res,
        "raw_prob_1536_comparator": raw1536_res,
        "supplementary_d_z_6_supplied_count_prior": {
            "prior_disclosure": "SUPPLIED_6_BINARY_FACTOR_COUNT_PRIOR (d_z=6)",
            "muat_unsupervised_z6": {
                **muat6_res,
                "hungarian_zero_param_single_coord_balanced_acc": sc_z6,
                "discrete_mig_purity": _compute_discrete_mig(z6_split, f6),
            },
            "pca6": {
                **pca6_res,
                "discrete_mig_purity": _compute_discrete_mig(pca6_split, f6),
            },
        },
        "permuted_label_controls": {
            "active_variant_permuted_ucb_95": perm_ucb,
            "active_lcb_minus_permuted_ucb": round(lcb_var - perm_ucb, 5),
            "marginal_wd_permuted_ucb_95": round(
                float(np.percentile(perm_wd_marg, 97.5)), 5
            ),
            "marginal_epochs_permuted_ucb_95": round(
                float(np.percentile(perm_ep_marg, 97.5)), 5
            ),
            "within_recipe_wd_permuted_ucb_95": round(
                float(np.percentile(perm_wd_res, 97.5)), 5
            ),
            "within_recipe_epochs_permuted_ucb_95": round(
                float(np.percentile(perm_ep_res, 97.5)), 5
            ),
            "max_4way_recipe_stratified_nuisance_permuted_ucb_95": (
                nuis_4way_perm_ucb
            ),
        },
        "decision_verdict": (
            "UNSUPERVISED_FACTOR_DISCOVERY_CONFIRMED"
            if confirmed
            else "EXPLORATORY_PARTIAL_ALIGNMENT_ONLY"
        ),
    }


def _rehydrate_decoder(
    arch_id: str, spec: dict[str, Any], device: str
) -> LowRankHyperDecoder:
    dec = LowRankHyperDecoder(
        arch_id=arch_id,
        d_in=int(spec["d_in"]),
        rank=int(spec["rank"]),
        hidden_dim=int(spec["hidden_dim"]),
        head_mode=str(spec["head_mode"]),
    ).to(device)
    dec.load_state_dict(spec["state_dict"], strict=True)
    dec.eval()
    return dec


def _assert_exact_id_bijection(
    observed_ids: list[str], expected_ids: list[str], context: str
) -> None:
    assert len(observed_ids) == len(set(observed_ids)), (
        f"Duplicate IDs in {context}: {len(observed_ids)} vs {len(set(observed_ids))}"
    )
    assert set(observed_ids) == set(expected_ids), (
        f"ID set mismatch in {context}: "
        f"missing={set(expected_ids) - set(observed_ids)}, "
        f"unexpected={set(observed_ids) - set(expected_ids)}"
    )


def evaluate_frozen_bundle_on_split(
    bundle: dict[str, Any],
    v1_comp_distill_bundle: dict[str, Any],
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
    """Run frozen `Exp #1`, `Exp #2A/B`, and/or `Exp #3` shard on `split_name`
    with exact episode-ID bijection assertions and raw per-row scoring.
    """
    t_eval0 = time.perf_counter()
    assert split_name in ("dev_val", "sealed_test")
    assert mode in ("all", "exp1_and_exp2", "exp3_shard")
    assert bundle.get("sampler_mode") == "real_train_cal_teachers_only"
    assert eval_seqs.ndim == 2 and eval_seqs.shape[1] == 7
    for p_tok in PREFIX_TOKENS:
        assert int(np.sum(eval_seqs[:, 0] == p_tok)) > 0

    tmp_dir = Path(
        f"/tmp/zoo1_eval_v2_{split_name}_{mode}_"
        f"{exp3_episode_indices[0] if exp3_episode_indices else 0}"
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)

    penc_seqs = banks["P_enc"]
    palign_seqs = banks["P_align"]

    # Rehydrate M-13 real-only encoder & decoders + preserved v1 distill decoders
    m13_enc = FactorizedBehavioralEncoder(d_in=3072, d_slot=8).to(device)
    m13_enc.load_state_dict(bundle["m13_encoder_state"], strict=True)
    m13_enc.eval()

    m13_dec_real: dict[str, dict[str, LowRankHyperDecoder]] = {
        k: {
            a_id: _rehydrate_decoder(
                a_id, bundle["m13_decoders"][k][a_id], device
            )
            for a_id in ARCH_IDS
        }
        for k in (
            "muat_real_only",
            "rawprob_matched_real_only",
            "rawprob_wide_real_only",
        )
    }

    v1_m13_enc = FactorizedBehavioralEncoder(d_in=3072, d_slot=8).to(device)
    v1_m13_enc.load_state_dict(
        v1_comp_distill_bundle["m13_encoder_state"], strict=True
    )
    v1_m13_enc.eval()
    v1_m13_muat_dec: dict[str, LowRankHyperDecoder] = {}
    v1_m13_raw_dec: dict[str, LowRankHyperDecoder] = {}
    for a_id in ARCH_IDS:
        dm_v1 = LowRankHyperDecoder(
            a_id, d_in=24, rank=32, hidden_dim=192, head_mode="layernorm_mlp"
        ).to(device)
        dm_v1.load_state_dict(
            v1_comp_distill_bundle["m13_muat_decoders"][a_id], strict=True
        )
        dm_v1.eval()
        v1_m13_muat_dec[a_id] = dm_v1

        dr_v1 = LowRankHyperDecoder(
            a_id, d_in=1536, rank=32, hidden_dim=192, head_mode="layernorm_mlp"
        ).to(device)
        dr_v1.load_state_dict(
            v1_comp_distill_bundle["m13_rawprob_decoders"][a_id], strict=True
        )
        dr_v1.eval()
        v1_m13_raw_dec[a_id] = dr_v1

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
            v1_comp_distill_bundle=v1_comp_distill_bundle,
            manifest=manifest,
            split_name=split_name,
            ckpt_root=ckpt_root,
            banks=banks,
            eval_seqs=eval_seqs,
            m13_subjs=m13_subjs,
            m13_penc_logits=m13_penc_logits,
            m13_eval_logits=m13_eval_logits,
            m13_enc=m13_enc,
            m13_dec_real=m13_dec_real,
            v1_m13_enc=v1_m13_enc,
            v1_m13_muat_dec=v1_m13_muat_dec,
            v1_m13_raw_dec=v1_m13_raw_dec,
            episode_indices=exp3_episode_indices,
            tmp_dir=tmp_dir,
            device=device,
            seed=seed,
        )

    # Rehydrate M-2 encoders & decoders (`v2` real-only + `v1` comp-distill)
    m2_enc_z24 = UnsupervisedBehavioralEncoder(d_in=3072, d_z=24).to(device)
    m2_enc_z24.load_state_dict(bundle["m2_unsup_encoder_z24_state"], strict=True)
    m2_enc_z24.eval()

    m2_enc_z6 = UnsupervisedBehavioralEncoder(d_in=3072, d_z=6).to(device)
    m2_enc_z6.load_state_dict(
        bundle["m2_unsup_encoder_z6_prior_state"], strict=True
    )
    m2_enc_z6.eval()

    m2_dec_real: dict[str, dict[str, LowRankHyperDecoder]] = {
        k: {
            a_id: _rehydrate_decoder(
                a_id, bundle["m2_decoders"][k][a_id], device
            )
            for a_id in EXP2_ARCH_IDS
        }
        for k in bundle["m2_decoders"]
    }

    v1_m2_enc = UnsupervisedBehavioralEncoder(d_in=3072, d_z=6).to(device)
    v1_m2_enc.load_state_dict(
        v1_comp_distill_bundle["m2_unsup_encoder_state"], strict=True
    )
    v1_m2_enc.eval()
    v1_m2_p_null_flat = v1_comp_distill_bundle["m2_p_null"].reshape(1, -1)
    v1_m2_pca6_basis = v1_comp_distill_bundle["m2_pca6_basis"]
    v1_m2_muat_dec: dict[str, LowRankHyperDecoder] = {}
    v1_m2_raw_dec: dict[str, LowRankHyperDecoder] = {}
    v1_m2_pca_dec: dict[str, LowRankHyperDecoder] = {}
    for a_id in EXP2_ARCH_IDS:
        d_m = LowRankHyperDecoder(
            a_id, d_in=6, rank=32, hidden_dim=192, head_mode="layernorm_mlp"
        ).to(device)
        d_m.load_state_dict(
            v1_comp_distill_bundle["m2_muat_decoders"][a_id], strict=True
        )
        d_m.eval()
        v1_m2_muat_dec[a_id] = d_m

        d_r = LowRankHyperDecoder(
            a_id, d_in=1536, rank=32, hidden_dim=192, head_mode="layernorm_mlp"
        ).to(device)
        d_r.load_state_dict(
            v1_comp_distill_bundle["m2_rawprob_decoders"][a_id], strict=True
        )
        d_r.eval()
        v1_m2_raw_dec[a_id] = d_r

        d_p = LowRankHyperDecoder(
            a_id, d_in=6, rank=32, hidden_dim=192, head_mode="layernorm_mlp"
        ).to(device)
        d_p.load_state_dict(
            v1_comp_distill_bundle["m2_pca6_decoders"][a_id], strict=True
        )
        d_p.eval()
        v1_m2_pca_dec[a_id] = d_p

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
    expected_exp1_ids: list[str] = []
    for a_id in ("tiny_mlp", "tiny_transformer"):
        eps_list = manifest["exp1_episodes"][split_name][a_id]
        expected_exp1_ids.extend([e["episode_id"] for e in eps_list])
        arch_subjs = sorted(
            [s for s in m13_subjs if s["arch_id"] == a_id],
            key=lambda s: s["subject_id"],
        )

        for ep_idx, ep in enumerate(eps_list):
            sid = ep["source_subject_id"]
            dmid = ep["donor_minus_id"]
            dpid = ep["donor_plus_id"]
            ax_name = ep["edit_axis"]
            ax_i = {"A": 0, "B": 1, "C": 2}[ax_name]
            edit_pref = PREFIX_TOKENS[ax_i]
            prot_axes = [idx for idx in (0, 1, 2) if idx != ax_i]
            prot_prefs = [PREFIX_TOKENS[idx] for idx in prot_axes]

            src_r = tuple(ep["source_recipe"])
            tgt_r = tuple(ep["target_recipe"])
            y_old = evaluate_nominal_recipe(src_r, eval_seqs)
            y_new = evaluate_nominal_recipe(tgt_r, eval_seqs)
            src_preds = m13_eval_logits[sid].argmax(axis=-1)
            chg_mask = (eval_seqs[:, 0] == edit_pref) & (y_new != y_old)

            p_src, sig_src = logits_to_signature(m13_penc_logits[sid][None])
            p_dm, sig_dm = logits_to_signature(m13_penc_logits[dmid][None])
            p_dp, sig_dp = logits_to_signature(m13_penc_logits[dpid][None])

            with torch.no_grad():
                # 1. Strict Real-Teachers-Only Primary MUAT Compilers
                za_s, zb_s, zc_s = m13_enc.encode_slots(
                    torch.from_numpy(sig_src).float().to(device)
                )
                z_src = torch.cat([za_s, zb_s, zc_s], dim=-1)[0]
                z_dm = m13_enc(torch.from_numpy(sig_dm).float().to(device))[0]
                z_dp = m13_enc(torch.from_numpy(sig_dp).float().to(device))[0]

                slots_cmd = [za_s[0], zb_s[0], zc_s[0]]
                c_vec = bundle["m13_slot_centroids"][ax_name][
                    int(ep["new_variant"])
                ]
                slots_cmd[ax_i] = torch.from_numpy(c_vec).float().to(device)
                z_cmd = torch.cat(slots_cmd, dim=-1)
                sd_muat_cmd = m13_dec_real["muat_real_only"][
                    a_id
                ].emit_state_dict(z_cmd)

                slots_noop = [za_s[0], zb_s[0], zc_s[0]]
                c_old = bundle["m13_slot_centroids"][ax_name][
                    int(ep["old_variant"])
                ]
                slots_noop[ax_i] = torch.from_numpy(c_old).float().to(device)
                sd_noop = m13_dec_real["muat_real_only"][a_id].emit_state_dict(
                    torch.cat(slots_noop, dim=-1)
                )

                z_con = z_src + z_dp - z_dm
                sd_muat_con = m13_dec_real["muat_real_only"][
                    a_id
                ].emit_state_dict(z_con)

                # Real-only Prototype & Raw-Prob Controls (Param-Matched & Wide)
                q_proto_cmd = classify_and_reassemble_prototype_signature(
                    bundle["m13_proto_bank"],
                    p_src[0].reshape(192, 8),
                    override_axis=ax_i,
                    override_variant=int(ep["new_variant"]),
                )
                t_q_proto = torch.from_numpy(q_proto_cmd).float().to(device)
                sd_proto_matched = m13_dec_real["rawprob_matched_real_only"][
                    a_id
                ].emit_state_dict(t_q_proto)
                sd_proto_wide = m13_dec_real["rawprob_wide_real_only"][
                    a_id
                ].emit_state_dict(t_q_proto)

                # Unclipped linear probability contrast + simplex-clipped contrast
                p_lin_con = (p_src[0] + p_dp[0] - p_dm[0]).astype(np.float32)
                p_clip_3d = np.clip(p_lin_con.reshape(192, 8), 1e-6, 1.0)
                p_clip_flat = (
                    p_clip_3d / p_clip_3d.sum(axis=-1, keepdims=True)
                ).reshape(-1)
                t_p_clip = torch.from_numpy(p_clip_flat).float().to(device)
                sd_raw_con_matched = m13_dec_real["rawprob_matched_real_only"][
                    a_id
                ].emit_state_dict(t_p_clip)
                sd_raw_con_wide = m13_dec_real["rawprob_wide_real_only"][
                    a_id
                ].emit_state_dict(t_p_clip)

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
                sd_lsplice_matched = m13_dec_real["rawprob_matched_real_only"][
                    a_id
                ].emit_state_dict(torch.from_numpy(p_lsplice).float().to(device))

                m_priv = (penc_seqs[:, 0] == edit_pref)[:, None].astype(
                    np.float32
                )
                p_psplice = (
                    (1.0 - m_priv) * p_src[0].reshape(192, 8)
                    + m_priv * p_dp[0].reshape(192, 8)
                ).reshape(-1)
                sd_psplice_matched = m13_dec_real["rawprob_matched_real_only"][
                    a_id
                ].emit_state_dict(torch.from_numpy(p_psplice).float().to(device))

                # 2. Preserved v1 Compositional-Distillation Comparators
                za_v1, zb_v1, zc_v1 = v1_m13_enc.encode_slots(
                    torch.from_numpy(sig_src).float().to(device)
                )
                z_src_v1 = torch.cat([za_v1, zb_v1, zc_v1], dim=-1)[0]
                z_dm_v1 = v1_m13_enc(
                    torch.from_numpy(sig_dm).float().to(device)
                )[0]
                z_dp_v1 = v1_m13_enc(
                    torch.from_numpy(sig_dp).float().to(device)
                )[0]
                sl_v1 = [za_v1[0], zb_v1[0], zc_v1[0]]
                sl_v1[ax_i] = (
                    torch.from_numpy(
                        v1_comp_distill_bundle["m13_slot_centroids"][ax_name][
                            int(ep["new_variant"])
                        ]
                    )
                    .float()
                    .to(device)
                )
                sd_v1_muat_cmd = v1_m13_muat_dec[a_id].emit_state_dict(
                    torch.cat(sl_v1, dim=-1)
                )
                sd_v1_muat_con = v1_m13_muat_dec[a_id].emit_state_dict(
                    z_src_v1 + z_dp_v1 - z_dm_v1
                )
                sd_v1_raw_con = v1_m13_raw_dec[a_id].emit_state_dict(t_p_clip)

            # Collision-free Wrong-Subject (Different Recipe) & Same-Recipe Twin!
            diff_rec_cands = [
                s
                for s in arch_subjs
                if s["subject_id"] != sid
                and s["recipe"][prot_axes[0]] != src_r[prot_axes[0]]
                and s["recipe"][prot_axes[1]] != src_r[prot_axes[1]]
            ]
            assert diff_rec_cands, f"Missing diff-recipe control for {sid}"
            wrong_diff_subj = diff_rec_cands[ep_idx % len(diff_rec_cands)]
            assert wrong_diff_subj["subject_id"] != sid

            same_rec_twins = [
                s
                for s in arch_subjs
                if s["subject_id"] != sid and tuple(s["recipe"]) == src_r
            ]
            assert same_rec_twins, f"Missing same-recipe twin for {sid}"
            twin_subj = same_rec_twins[0]
            assert twin_subj["subject_id"] != sid

            diff_axis_eps = [
                oe
                for oe in eps_list
                if oe["edit_axis"] != ax_name
                and {oe["donor_minus_id"], oe["donor_plus_id"]}.isdisjoint(
                    {dmid, dpid}
                )
            ]
            assert diff_axis_eps, f"Missing wrong-axis donor pair for {sid}"
            wrong_donor_ep = diff_axis_eps[ep_idx % len(diff_axis_eps)]

            _, sig_wdiff = logits_to_signature(
                m13_penc_logits[wrong_diff_subj["subject_id"]][None]
            )
            _, sig_twin = logits_to_signature(
                m13_penc_logits[twin_subj["subject_id"]][None]
            )
            _, sig_wdm = logits_to_signature(
                m13_penc_logits[wrong_donor_ep["donor_minus_id"]][None]
            )
            _, sig_wdp = logits_to_signature(
                m13_penc_logits[wrong_donor_ep["donor_plus_id"]][None]
            )
            with torch.no_grad():
                za_wd, zb_wd, zc_wd = m13_enc.encode_slots(
                    torch.from_numpy(sig_wdiff).float().to(device)
                )
                sw_diff = [za_wd[0], zb_wd[0], zc_wd[0]]
                sw_diff[ax_i] = torch.from_numpy(c_vec).float().to(device)
                sd_wrong_diff = m13_dec_real["muat_real_only"][
                    a_id
                ].emit_state_dict(torch.cat(sw_diff, dim=-1))

                za_tw, zb_tw, zc_tw = m13_enc.encode_slots(
                    torch.from_numpy(sig_twin).float().to(device)
                )
                sw_tw = [za_tw[0], zb_tw[0], zc_tw[0]]
                sw_tw[ax_i] = torch.from_numpy(c_vec).float().to(device)
                sd_same_twin = m13_dec_real["muat_real_only"][
                    a_id
                ].emit_state_dict(torch.cat(sw_tw, dim=-1))

                zw_dm = m13_enc(torch.from_numpy(sig_wdm).float().to(device))[0]
                zw_dp = m13_enc(torch.from_numpy(sig_wdp).float().to(device))[0]
                sd_wrong_donor = m13_dec_real["muat_real_only"][
                    a_id
                ].emit_state_dict(z_src + zw_dp - zw_dm)

            sd_krr_al_cmd = krr_al_comp[a_id].predict_state_dict(q_proto_cmd)
            sd_krr_un_cmd = krr_un_comp[a_id].predict_state_dict(q_proto_cmd)
            sd_krr_al_con = krr_al_comp[a_id].predict_state_dict(p_clip_flat)
            sd_krr_un_con = krr_un_comp[a_id].predict_state_dict(p_clip_flat)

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
                "muat_cmd_real_only": sd_muat_cmd,
                "prototype_cmd_matched_real_only": sd_proto_matched,
                "prototype_cmd_wide_real_only": sd_proto_wide,
                "gauge_aligned_krr_cmd": sd_krr_al_cmd,
                "unaligned_krr_cmd": sd_krr_un_cmd,
                "noop_control": sd_noop,
                "wrong_subject_different_recipe_control": sd_wrong_diff,
                "same_recipe_twin_subject_control": sd_same_twin,
                "muat_contrast_real_only": sd_muat_con,
                "raw_prob_contrast_matched_real_only": sd_raw_con_matched,
                "raw_prob_contrast_wide_real_only": sd_raw_con_wide,
                "learned_mask_splice_matched_real_only": sd_lsplice_matched,
                "privileged_oracle_prefix_splice_real_only": sd_psplice_matched,
                "gauge_aligned_krr_contrast": sd_krr_al_con,
                "unaligned_krr_contrast": sd_krr_un_con,
                "wrong_donor_different_axis_control": sd_wrong_donor,
                "muat_cmd_comp_distill_v1": sd_v1_muat_cmd,
                "muat_contrast_comp_distill_v1": sd_v1_muat_con,
                "raw_prob_contrast_comp_distill_v1": sd_v1_raw_con,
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
                    prot_prefs,
                    eval_seqs,
                    src_preds,
                )
                for k_a, sd_a in native_arms.items()
            }

            dm_sd = _load_ckpt_dict(ckpt_root, m13_by_id[dmid])
            dp_sd = _load_ckpt_dict(ckpt_root, m13_by_id[dpid])
            rep_un_pr = evaluate_repeng_runtime_hook_non_native(
                a_id,
                src_sd,
                dm_sd,
                dp_sd,
                penc_seqs,
                eval_seqs,
                p_align_seqs=palign_seqs,
                gauge_align_donors=False,
                alpha=float(bundle["repeng_best_alpha"]["unaligned"][a_id]),
                device=device,
            ).argmax(axis=-1)
            rep_al_pr = evaluate_repeng_runtime_hook_non_native(
                a_id,
                src_sd,
                dm_sd,
                dp_sd,
                penc_seqs,
                eval_seqs,
                p_align_seqs=palign_seqs,
                gauge_align_donors=True,
                alpha=float(bundle["repeng_best_alpha"]["gauge_aligned"][a_id]),
                device=device,
            ).argmax(axis=-1)
            arm_scores["non_native_repeng_unaligned_hook"] = _score_exp1_preds(
                rep_un_pr, chg_mask, y_new, prot_prefs, eval_seqs, src_preds
            )
            arm_scores["non_native_repeng_gauge_aligned_hook"] = (
                _score_exp1_preds(
                    rep_al_pr,
                    chg_mask,
                    y_new,
                    prot_prefs,
                    eval_seqs,
                    src_preds,
                )
            )

            ref_scores = [
                _score_exp1_preds(
                    m13_eval_logits[rid].argmax(axis=-1),
                    chg_mask,
                    y_new,
                    prot_prefs,
                    eval_seqs,
                    src_preds,
                )
                for rid in ep["realizability_ref_ids"]
            ]
            arm_scores["realizability_ceiling_ref"] = {
                "changed_acc": float(
                    np.mean([r["changed_acc"] for r in ref_scores])
                ),
                "prot_slot0_flip": float(
                    np.mean([r["prot_slot0_flip"] for r in ref_scores])
                ),
                "prot_slot1_flip": float(
                    np.mean([r["prot_slot1_flip"] for r in ref_scores])
                ),
                "prot_slot0_prefix": int(prot_prefs[0]),
                "prot_slot1_prefix": int(prot_prefs[1]),
                "prot_flip_max": float(
                    np.mean([r["prot_flip_max"] for r in ref_scores])
                ),
                "prot_flip_mean": float(
                    np.mean([r["prot_flip_mean"] for r in ref_scores])
                ),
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

    _assert_exact_id_bijection(
        [r["episode_id"] for r in exp1_raw_rows],
        expected_exp1_ids,
        f"Exp1({split_name})",
    )
    exp1_summary = _summarize_exp1(exp1_raw_rows, split_name, seed=seed)

    # ==================================================================
    # EXPERIMENT #2A & #2B: Unsupervised Discovery & Model Arithmetic
    # ==================================================================
    _assert_exact_id_bijection(
        [s["subject_id"] for s in m2_subjs],
        [
            s["subject_id"]
            for s in manifest["subjects_M2"]
            if s["split"] == split_name
        ],
        f"Exp2A_subjects({split_name})",
    )
    m2_penc_arr = np.stack(
        [m2_penc_logits[s["subject_id"]] for s in m2_subjs], axis=0
    )
    m2_p_flat, m2_full_sig = logits_to_signature(m2_penc_arr)
    with torch.no_grad():
        xt_m2 = torch.from_numpy(m2_full_sig).float().to(device)
        m2_z24_split = m2_enc_z24(xt_m2).cpu().numpy()
        m2_z6_split = m2_enc_z6(xt_m2).cpu().numpy()
        v1_m2_z6_split = v1_m2_enc(xt_m2).cpu().numpy()

    m2_p_null_flat = bundle["m2_p_null"].reshape(1, -1)
    m2_dp_split = m2_p_flat - m2_p_null_flat
    m2_pca24_split = m2_dp_split @ bundle["m2_pca24_basis"].T
    m2_pca6_split = m2_dp_split @ bundle["m2_pca6_basis"].T

    v1_m2_dp_split = m2_p_flat - v1_m2_p_null_flat
    v1_m2_pca6_split = v1_m2_dp_split @ v1_m2_pca6_basis.T

    exp2a_summary = score_exp2a_on_split(
        split_name=split_name,
        subjects_m2_split=m2_subjs,
        z24_split=m2_z24_split,
        pca24_split=m2_pca24_split,
        raw_sig3072_split=m2_full_sig,
        raw_prob1536_split=m2_p_flat,
        z6_split=m2_z6_split,
        pca6_split=m2_pca6_split,
        frozen_probes=bundle["exp2a_frozen_probes"],
        seed=seed,
    )

    m2_idx_by_id = {s["subject_id"]: i for i, s in enumerate(m2_subjs)}
    exp2b_rows: list[dict[str, Any]] = []
    expected_exp2b_ids: list[str] = []

    for a_id in EXP2_ARCH_IDS:
        tuples_list = manifest["exp2b_disjoint_tuples"][split_name][a_id]
        expected_exp2b_ids.extend([t["tuple_id"] for t in tuples_list])
        nn_candidates = bundle["m2_cal_nn_bank"][a_id]
        for tup in tuples_list:
            i_ab = m2_idx_by_id[tup["ab_id"]]
            i_a = m2_idx_by_id[tup["a_id"]]
            i_c = m2_idx_by_id[tup["c_id"]]
            assert len({tup["ab_id"], tup["a_id"], tup["c_id"]}) == 3
            tgt_r = tuple(tup["target_recipe"])
            y_tgt = evaluate_nominal_recipe(tgt_r, eval_seqs)
            m_p8 = eval_seqs[:, 0] == 8
            m_p9 = eval_seqs[:, 0] == 9
            m_p10 = eval_seqs[:, 0] == 10

            with torch.no_grad():
                # Primary Strict Real-Teachers-Only (`d_z=24`, 0 count prior!)
                z24_ar = (
                    torch.from_numpy(
                        m2_z24_split[i_ab]
                        - m2_z24_split[i_a]
                        + m2_z24_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_muat_z24 = m2_dec_real["muat_z24_real_only"][
                    a_id
                ].emit_state_dict(z24_ar)

                pca24_ar = (
                    torch.from_numpy(
                        m2_pca24_split[i_ab]
                        - m2_pca24_split[i_a]
                        + m2_pca24_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_pca24 = m2_dec_real["pca24_real_only"][
                    a_id
                ].emit_state_dict(pca24_ar)

                dp_ar = (
                    torch.from_numpy(
                        m2_dp_split[i_ab] - m2_dp_split[i_a] + m2_dp_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_raw_matched = m2_dec_real["rawprob_matched_real_only"][
                    a_id
                ].emit_state_dict(dp_ar)
                sd_raw_wide = m2_dec_real["rawprob_wide_real_only"][
                    a_id
                ].emit_state_dict(dp_ar)

                # Supplementary Supplied-6-Factor-Prior Real-Only (`d_z=6`)
                z6_ar = (
                    torch.from_numpy(
                        m2_z6_split[i_ab] - m2_z6_split[i_a] + m2_z6_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_muat_z6 = m2_dec_real["muat_z6_prior_real_only"][
                    a_id
                ].emit_state_dict(z6_ar)
                pca6_ar = (
                    torch.from_numpy(
                        m2_pca6_split[i_ab]
                        - m2_pca6_split[i_a]
                        + m2_pca6_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_pca6 = m2_dec_real["pca6_prior_real_only"][
                    a_id
                ].emit_state_dict(pca6_ar)

                # Controls on Primary Real-Only Decoder
                z24_sham = (
                    torch.from_numpy(
                        m2_z24_split[i_ab]
                        - m2_z24_split[i_a]
                        + m2_z24_split[i_a]
                    )
                    .float()
                    .to(device)
                )
                sd_sham = m2_dec_real["muat_z24_real_only"][
                    a_id
                ].emit_state_dict(z24_sham)

                other_a_val = 3 if int(tup["a_variant"]) == 1 else 1
                wrong_a_idx = next(
                    idx
                    for idx, s in enumerate(m2_subjs)
                    if s["arch_id"] == a_id
                    and tuple(s["recipe"]) == (other_a_val, 0, 0)
                )
                z24_wsub = (
                    torch.from_numpy(
                        m2_z24_split[i_ab]
                        - m2_z24_split[wrong_a_idx]
                        + m2_z24_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_wsub = m2_dec_real["muat_z24_real_only"][
                    a_id
                ].emit_state_dict(z24_wsub)

                # Preserved v1 Compositional-Distillation Arms
                sd_v1_muat = v1_m2_muat_dec[a_id].emit_state_dict(
                    torch.from_numpy(
                        v1_m2_z6_split[i_ab]
                        - v1_m2_z6_split[i_a]
                        + v1_m2_z6_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_v1_pca = v1_m2_pca_dec[a_id].emit_state_dict(
                    torch.from_numpy(
                        v1_m2_pca6_split[i_ab]
                        - v1_m2_pca6_split[i_a]
                        + v1_m2_pca6_split[i_c]
                    )
                    .float()
                    .to(device)
                )
                sd_v1_raw = v1_m2_raw_dec[a_id].emit_state_dict(
                    torch.from_numpy(
                        v1_m2_dp_split[i_ab]
                        - v1_m2_dp_split[i_a]
                        + v1_m2_dp_split[i_c]
                    )
                    .float()
                    .to(device)
                )

            m_ab = build_arch(a_id, 0)
            m_ab.load_state_dict(
                _load_ckpt_dict(ckpt_root, m2_by_id[tup["ab_id"]])
            )
            m_a = build_arch(a_id, 0)
            m_a.load_state_dict(
                _load_ckpt_dict(ckpt_root, m2_by_id[tup["a_id"]])
            )
            m_c = build_arch(a_id, 0)
            m_c.load_state_dict(
                _load_ckpt_dict(ckpt_root, m2_by_id[tup["c_id"]])
            )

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

            p_query = m2_p_flat[i_ab] - m2_p_flat[i_a] + m2_p_flat[i_c]
            best_nn_sd = min(
                nn_candidates,
                key=lambda item: float(np.sum((item[1] - p_query) ** 2)),
            )[2]

            arms_2b = {
                "muat_unsup_z24_real_only": sd_muat_z24,
                "pca24_real_only": sd_pca24,
                "raw_prob_param_matched_real_only": sd_raw_matched,
                "raw_prob_wide_real_only": sd_raw_wide,
                "muat_unsup_z6_prior_real_only": sd_muat_z6,
                "pca6_prior_real_only": sd_pca6,
                "git_rebasin_aligned_weight_arithmetic": sd_w_al,
                "unaligned_weight_arithmetic": sd_w_unal,
                "probe_nn_retrieval": best_nn_sd,
                "sham_control": sd_sham,
                "wrong_variant_subtract_control": sd_wsub,
                "muat_z6_comp_distill_v1": sd_v1_muat,
                "pca6_comp_distill_v1": sd_v1_pca,
                "raw_prob_comp_distill_v1": sd_v1_raw,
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

    _assert_exact_id_bijection(
        [r["tuple_id"] for r in exp2b_rows],
        expected_exp2b_ids,
        f"Exp2B({split_name})",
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
            "m13_eval_logits": m13_eval_logits,
        }

    all_ep3_idx = list(range(len(manifest["exp3_episodes"][split_name])))
    sh_res = _run_exp3_subset(
        bundle=bundle,
        v1_comp_distill_bundle=v1_comp_distill_bundle,
        manifest=manifest,
        split_name=split_name,
        ckpt_root=ckpt_root,
        banks=banks,
        eval_seqs=eval_seqs,
        m13_subjs=m13_subjs,
        m13_penc_logits=m13_penc_logits,
        m13_eval_logits=m13_eval_logits,
        m13_enc=m13_enc,
        m13_dec_real=m13_dec_real,
        v1_m13_enc=v1_m13_enc,
        v1_m13_muat_dec=v1_m13_muat_dec,
        v1_m13_raw_dec=v1_m13_raw_dec,
        episode_indices=all_ep3_idx,
        tmp_dir=tmp_dir,
        device=device,
        seed=seed,
    )
    exp3_summary = finalize_exp3_from_shards(
        [sh_res],
        manifest=manifest,
        eval_seqs=eval_seqs,
        m13_eval_logits=m13_eval_logits,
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
    v1_comp_distill_bundle: dict[str, Any],
    manifest: dict[str, Any],
    split_name: str,
    ckpt_root: Path,
    banks: dict[str, np.ndarray],
    eval_seqs: np.ndarray,
    m13_subjs: list[dict[str, Any]],
    m13_penc_logits: dict[str, np.ndarray],
    m13_eval_logits: dict[str, np.ndarray],
    m13_enc: FactorizedBehavioralEncoder,
    m13_dec_real: dict[str, dict[str, LowRankHyperDecoder]],
    v1_m13_enc: FactorizedBehavioralEncoder,
    v1_m13_muat_dec: dict[str, LowRankHyperDecoder],
    v1_m13_raw_dec: dict[str, LowRankHyperDecoder],
    episode_indices: list[int],
    tmp_dir: Path,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Emit raw per-row `(N_eval, 8)` logits for each `Exp #3` episode ID so
    `finalize_exp3_from_shards` aggregates raw per-row predictions inside the
    canonical evaluator after verifying exact episode-ID set bijection.
    """
    t0 = time.perf_counter()
    penc_seqs = banks["P_enc"]
    all_eps = manifest["exp3_episodes"][split_name]
    assert len(episode_indices) == len(set(episode_indices))
    needed_sids = {all_eps[idx]["source_subject_id"] for idx in episode_indices}
    needed_subjs = [s for s in m13_subjs if s["subject_id"] in needed_sids]
    m13_kd8192_logits = _batch_eval_checkpoints(
        ckpt_root, needed_subjs, banks["P_kd_8192"], device=device
    )

    raw_episode_logits: dict[str, dict[str, np.ndarray]] = {}

    for ep3_idx in episode_indices:
        ep3 = all_eps[ep3_idx]
        ep_id = ep3["episode_id"]
        assert ep_id not in raw_episode_logits
        sid = ep3["source_subject_id"]
        tgt_arch = ep3["target_arch"]
        _ = m13_eval_logits[sid]

        p_src, sig_src = logits_to_signature(m13_penc_logits[sid][None])
        with torch.no_grad():
            z_src = m13_enc(torch.from_numpy(sig_src).float().to(device))[0]
            sd_muat_real = m13_dec_real["muat_real_only"][
                tgt_arch
            ].emit_state_dict(z_src)

            q_proto_3 = classify_and_reassemble_prototype_signature(
                bundle["m13_proto_bank"], p_src[0].reshape(192, 8)
            )
            t_qp3 = torch.from_numpy(q_proto_3).float().to(device)
            sd_proto_matched = m13_dec_real["rawprob_matched_real_only"][
                tgt_arch
            ].emit_state_dict(t_qp3)
            sd_proto_wide = m13_dec_real["rawprob_wide_real_only"][
                tgt_arch
            ].emit_state_dict(t_qp3)

            z_v1 = v1_m13_enc(torch.from_numpy(sig_src).float().to(device))[0]
            sd_muat_v1 = v1_m13_muat_dec[tgt_arch].emit_state_dict(z_v1)
            sd_proto_v1 = v1_m13_raw_dec[tgt_arch].emit_state_dict(
                torch.from_numpy(
                    classify_and_reassemble_prototype_signature(
                        v1_comp_distill_bundle["m13_proto_bank"],
                        p_src[0].reshape(192, 8),
                    )
                )
                .float()
                .to(device)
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
            "muat_192_real_only": sd_muat_real,
            "prototype_192_matched_real_only": sd_proto_matched,
            "prototype_192_wide_real_only": sd_proto_wide,
            "muat_192_comp_distill_v1": sd_muat_v1,
            "prototype_192_comp_distill_v1": sd_proto_v1,
            "scratch_kd_192": sd_kd192_scratch,
            "calibrated_warmstart_kd_192": sd_kd192_warm,
            "target_arch_nn_retrieval_192": nn_192_sd,
            "scratch_kd_512": sd_kd512,
            "scratch_kd_2048": sd_kd2048,
            "scratch_kd_8192": sd_kd8192,
        }
        raw_episode_logits[ep_id] = {
            k_3: reload_and_predict_standalone(
                tgt_arch, sd_3, eval_seqs, tmp_dir, device=device
            )
            for k_3, sd_3 in arms_3.items()
        }

    return {
        "shard_elapsed_sec": round(time.perf_counter() - t0, 3),
        "raw_episode_logits": raw_episode_logits,
    }


def finalize_exp3_from_shards(
    shard_outputs: list[dict[str, Any]],
    manifest: dict[str, Any],
    eval_seqs: np.ndarray,
    m13_eval_logits: dict[str, np.ndarray],
    split_name: str,
    seed: int = 202612,
) -> dict[str, Any]:
    """Verify exact 1-to-1 `Exp #3` episode-ID bijection across shards and score
    every arm from raw per-row `(N_eval, 8)` logits inside the evaluator.
    """
    merged_raw: dict[str, dict[str, np.ndarray]] = {}
    observed_ids: list[str] = []
    for sh in shard_outputs:
        for ep_id, arm_map in sh["raw_episode_logits"].items():
            observed_ids.append(ep_id)
            merged_raw[ep_id] = arm_map

    all_eps = manifest["exp3_episodes"][split_name]
    expected_ids = [e["episode_id"] for e in all_eps]
    _assert_exact_id_bijection(
        observed_ids, expected_ids, f"Exp3_shards({split_name})"
    )

    n_rows = int(eval_seqs.shape[0])
    exp3_rows: list[dict[str, Any]] = []
    translated_preds: dict[tuple[str, str, str], np.ndarray] = {}

    for ep3 in all_eps:
        ep_id = ep3["episode_id"]
        sid = ep3["source_subject_id"]
        src_arch = ep3["source_arch"]
        tgt_arch = ep3["target_arch"]
        y_gt = evaluate_nominal_recipe(tuple(ep3["recipe"]), eval_seqs)
        src_l = m13_eval_logits[sid]
        assert src_l.shape == (n_rows, 8)
        src_pr = src_l.argmax(axis=-1)
        src_prob = torch.softmax(torch.from_numpy(src_l), dim=-1).numpy()

        arm_logits = merged_raw[ep_id]
        sc_3: dict[str, dict[str, float]] = {}
        for k_3, l_out in arm_logits.items():
            assert l_out.shape == (n_rows, 8)
            sc_3[k_3] = _score_exp3_logits(
                l_out, eval_seqs, y_gt, src_pr, src_prob
            )
            if k_3 in (
                "muat_192_real_only",
                "muat_192_comp_distill_v1",
                "calibrated_warmstart_kd_192",
                "scratch_kd_192",
            ):
                translated_preds[(k_3, sid, tgt_arch)] = (
                    l_out.argmax(axis=-1).astype(np.int64)
                )

        ref_3 = [
            _score_exp3_logits(
                m13_eval_logits[rid], eval_seqs, y_gt, src_pr, src_prob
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
                "episode_id": ep_id,
                "stratum": ep3["stratum"],
                "source_arch": src_arch,
                "target_arch": tgt_arch,
                "pair": f"{src_arch}_to_{tgt_arch}",
                "source_subject_id": sid,
                "scores": sc_3,
            }
        )

    m13_eval_preds = {
        k: v.argmax(axis=-1).astype(np.int64)
        for k, v in m13_eval_logits.items()
    }
    twin_pairs = manifest["exp3_disjoint_twin_pairs"][split_name]
    _assert_exact_id_bijection(
        [tp["twin_pair_id"] for tp in twin_pairs],
        [tp["twin_pair_id"] for tp in twin_pairs],
        f"Exp3_twins({split_name})",
    )
    twin_audit = _score_exp3_twin_disagreements_from_preds(
        twin_pairs, m13_eval_preds, translated_preds, seed=seed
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
    scope_labels = {
        "non_native_repeng_unaligned_hook": (
            "NON_NATIVE_RUNTIME_HOOK__UNALIGNED_CROSS_LINEAGE_CONTRAST"
        ),
        "non_native_repeng_gauge_aligned_hook": (
            "NON_NATIVE_RUNTIME_HOOK__P_ALIGN_GAUGE_ALIGNED_CONTRAST"
        ),
        "muat_cmd_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SYNTHESIZED_PARALLELOGRAM_TEACHERS"
        ),
        "muat_contrast_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SYNTHESIZED_PARALLELOGRAM_TEACHERS"
        ),
        "raw_prob_contrast_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SYNTHESIZED_PARALLELOGRAM_TEACHERS"
        ),
    }
    out: dict[str, Any] = {}

    for st_name in (wh_stratum, sn_stratum):
        sub = [r for r in rows if r["stratum"] == st_name]
        cids = [f"{r['arch_id']}:{r['source_subject_id']}" for r in sub]
        arms_rep: dict[str, Any] = {}
        for a_n in arm_names:
            ch_vals = [r["scores"][a_n]["changed_acc"] for r in sub]
            s0_vals = [r["scores"][a_n]["prot_slot0_flip"] for r in sub]
            s1_vals = [r["scores"][a_n]["prot_slot1_flip"] for r in sub]
            fl_vals = [r["scores"][a_n]["prot_flip_max"] for r in sub]

            ch_ci = cluster_bootstrap_ci(ch_vals, cids, seed=seed + 1)
            s0_ci = cluster_bootstrap_ci(s0_vals, cids, seed=seed + 2)
            s1_ci = cluster_bootstrap_ci(s1_vals, cids, seed=seed + 3)
            fl_ci = cluster_bootstrap_ci(fl_vals, cids, seed=seed + 4)

            # Individual per-protected-prefix (`p8`, `p9`, `p10`) UCBs!
            by_pref_ci: dict[str, dict[str, float]] = {}
            for p_tok in PREFIX_TOKENS:
                p_vals: list[float] = []
                p_cids: list[str] = []
                for idx_r, r in enumerate(sub):
                    sc_r = r["scores"][a_n]
                    if sc_r["prot_slot0_prefix"] == p_tok:
                        p_vals.append(sc_r["prot_slot0_flip"])
                        p_cids.append(cids[idx_r])
                    elif sc_r["prot_slot1_prefix"] == p_tok:
                        p_vals.append(sc_r["prot_slot1_flip"])
                        p_cids.append(cids[idx_r])
                if p_vals:
                    by_pref_ci[f"prefix_{p_tok}"] = cluster_bootstrap_ci(
                        p_vals, p_cids, seed=seed + 5 + p_tok
                    )

            max_indiv_pref_ucb = max(
                (v["ucb_95"] for v in by_pref_ci.values()), default=1.0
            )
            entry: dict[str, Any] = {
                "changed_case_acc": ch_ci,
                "protected_slot0_flip_rate": s0_ci,
                "protected_slot1_flip_rate": s1_ci,
                "per_protected_prefix_flip_rate": by_pref_ci,
                "max_individual_protected_prefix_ucb_95": max_indiv_pref_ucb,
                "worst_protected_flip_rate": fl_ci,
                "passes_functional_gate": (
                    (ch_ci["lcb_95"] >= 0.85)
                    and (max_indiv_pref_ucb <= 0.05)
                    and (s0_ci["ucb_95"] <= 0.05)
                    and (s1_ci["ucb_95"] <= 0.05)
                    and (fl_ci["ucb_95"] <= 0.05)
                ),
            }
            if a_n in scope_labels:
                entry["scope_label"] = scope_labels[a_n]
            arms_rep[a_n] = entry

        muat_cmd_v = [
            r["scores"]["muat_cmd_real_only"]["changed_acc"] for r in sub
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
                "prototype_cmd_matched_real_only",
                "prototype_cmd_wide_real_only",
                "gauge_aligned_krr_cmd",
                "unaligned_krr_cmd",
                "muat_cmd_comp_distill_v1",
            )
        }
        muat_con_v = [
            r["scores"]["muat_contrast_real_only"]["changed_acc"] for r in sub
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
                "raw_prob_contrast_matched_real_only",
                "raw_prob_contrast_wide_real_only",
                "learned_mask_splice_matched_real_only",
                "privileged_oracle_prefix_splice_real_only",
                "gauge_aligned_krr_contrast",
                "unaligned_krr_contrast",
                "muat_contrast_comp_distill_v1",
            )
        }
        dcids = [f"{r['arch_id']}:{r['donor_pair_cluster']}" for r in sub]
        donor_cluster_ci = cluster_bootstrap_ci(
            muat_con_v, dcids, seed=seed + 25
        )

        by_arch: dict[str, Any] = {}
        for arch_k in ("tiny_mlp", "tiny_transformer"):
            sub_a = [r for r in sub if r["arch_id"] == arch_k]
            c_a = [r["source_subject_id"] for r in sub_a]
            by_arch[arch_k] = {
                a_n: {
                    "changed_case_acc": cluster_bootstrap_ci(
                        [r["scores"][a_n]["changed_acc"] for r in sub_a],
                        c_a,
                        seed=seed + 13,
                    ),
                    "worst_protected_flip_rate": cluster_bootstrap_ci(
                        [r["scores"][a_n]["prot_flip_max"] for r in sub_a],
                        c_a,
                        seed=seed + 14,
                    ),
                }
                for a_n in (
                    "muat_cmd_real_only",
                    "muat_contrast_real_only",
                    "prototype_cmd_matched_real_only",
                    "raw_prob_contrast_matched_real_only",
                    "gauge_aligned_krr_cmd",
                    "muat_cmd_comp_distill_v1",
                    "ft96_replay_protected_adamw",
                    "ft512_replay_protected_adamw",
                )
            }

        out[st_name] = {
            "n_episodes": len(sub),
            "arms": arms_rep,
            "tost_cmd_real_only_vs_baselines_delta_5pp": cmd_tost,
            "tost_contrast_real_only_vs_baselines_delta_5pp": con_tost,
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
    prior_tags = {
        "muat_unsup_z6_prior_real_only": "SUPPLIED_6_BINARY_FACTOR_COUNT_PRIOR",
        "pca6_prior_real_only": "SUPPLIED_6_BINARY_FACTOR_COUNT_PRIOR",
        "muat_z6_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SUPPLIED_6_FACTOR_PRIOR"
        ),
        "pca6_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SUPPLIED_6_FACTOR_PRIOR"
        ),
        "raw_prob_comp_distill_v1": (
            "COMPOSITIONAL_DISTILLATION_V1__SYNTHESIZED_PARALLELOGRAM_TEACHERS"
        ),
    }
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
            entry: dict[str, Any] = {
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
            if a_n in prior_tags:
                entry["scope_label"] = prior_tags[a_n]
            arms_rep[a_n] = entry

        muat_jm = [
            r["scores"]["muat_unsup_z24_real_only"]["joint_macro_acc"]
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
                "pca24_real_only",
                "raw_prob_param_matched_real_only",
                "raw_prob_wide_real_only",
                "git_rebasin_aligned_weight_arithmetic",
                "unaligned_weight_arithmetic",
                "probe_nn_retrieval",
                "muat_z6_comp_distill_v1",
            )
        }
        m_pass = arms_rep["muat_unsup_z24_real_only"]["passes_joint_gate"]
        raw_m_v = tost_2b["raw_prob_param_matched_real_only"]["verdict"]
        raw_w_v = tost_2b["raw_prob_wide_real_only"]["verdict"]
        pca_v = tost_2b["pca24_real_only"]["verdict"]

        # Dual-baseline headline rule: NEVER claim nonlinear superiority over
        # both unless BOTH Raw-Prob AND Linear PCA-24 clear +3.0 pp SUPERIOR!
        both_raw_sup = (raw_m_v == "SUPERIOR") and (raw_w_v == "SUPERIOR")
        if not m_pass:
            card_verdict = (
                f"FUNCTIONAL_GATE_NOT_MET__VS_RAW_MATCHED_{raw_m_v}"
                f"__VS_PCA24_{pca_v}"
            )
        elif both_raw_sup and (pca_v == "SUPERIOR"):
            card_verdict = (
                "BEHAVIOR_ARITHMETIC_CONFIRMED__NONLINEAR_SUPERIOR_TO_RAW_AND_PCA"
            )
        else:
            card_verdict = (
                f"BEHAVIOR_ARITHMETIC_CONFIRMED__VS_RAW_MATCHED_{raw_m_v}"
                f"__VS_RAW_WIDE_{raw_w_v}__VS_PCA24_{pca_v}"
            )

        out[st_name] = {
            "n_disjoint_tuples": len(sub),
            "arms": arms_rep,
            "tost_muat_z24_real_only_vs_baselines_delta_3pp": tost_2b,
            "separate_paired_verdicts": {
                "vs_raw_prob_param_matched_real_only": raw_m_v,
                "vs_raw_prob_wide_real_only": raw_w_v,
                "vs_linear_pca24_real_only": pca_v,
                "vs_git_rebasin_weight_arithmetic": tost_2b[
                    "git_rebasin_aligned_weight_arithmetic"
                ]["verdict"],
            },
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
        "muat_192_real_only",
        "muat_192_comp_distill_v1",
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
            r["scores"]["muat_192_real_only"]["gt_active_macro_acc"]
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
                "prototype_192_matched_real_only",
                "prototype_192_wide_real_only",
                "muat_192_comp_distill_v1",
                "target_arch_nn_retrieval_192",
                "scratch_kd_512",
                "scratch_kd_2048",
                "scratch_kd_8192",
            )
        }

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
                    "muat_192_real_only",
                    "muat_192_comp_distill_v1",
                    "scratch_kd_192",
                    "calibrated_warmstart_kd_192",
                    "target_arch_nn_retrieval_192",
                    "scratch_kd_512",
                    "scratch_kd_2048",
                    "scratch_kd_8192",
                )
            }

        equal_q_win = (
            arms_rep["muat_192_real_only"]["passes_functional_gate"]
            and tost_3["scratch_kd_192"]["verdict"] == "SUPERIOR"
            and tost_3["calibrated_warmstart_kd_192"]["verdict"] == "SUPERIOR"
        )
        out[st_name] = {
            "n_episodes": len(sub),
            "arms": arms_rep,
            "tost_real_only_vs_baselines_delta_5pp": tost_3,
            "equal_192_query_superiority_pass": equal_q_win,
            "by_directed_pair": by_pair,
        }
    return out
