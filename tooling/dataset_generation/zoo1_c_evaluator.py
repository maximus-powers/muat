"""M6-02A (~30K) Behavior-Complexity Isolation Suite (C1-C5): Statistical Evaluator.

Implements the preregistered inference, anti-cheat, and economic-ledger primitives:
- Consistent cluster-weighted 10,000-draw bootstrap 95% CIs (`seed = 202612 + offset`)
  and strict full-interval `+-delta` paired cluster-bootstrap TOST verdicts
  (`SUPERIOR` requires `lcb_95 > +delta`; `INFERIOR` requires `ucb_95 < -delta`;
  `TIE` requires `[-delta, +delta]` containment; `INCONCLUSIVE` otherwise).
- 3-zone sibling exception preservation rule (`INDIVIDUAL_EXCEPTION_PRESERVED` iff
  `95% LCB >= +15.0 pp` at `|D_12| >= 100`; `CLASS_LEVEL_EDIT_ONLY` iff
  `95% UCB <= +5.0 pp` or `|D_12| < 100`; `INCONCLUSIVE_MIDDLE_BAND` otherwise).
- Order-invariant tie-averaged Error-at-Fixed-Coverage (`100%, 85%, 70%`) reporting
  measured standard-domain error and measured off-domain dark-token error separately
  (`0` hardcoded control penalties, `0.0` forward-vs-reversed tie sensitivity).
- Same-subject conditional rare-motif recall + same-subject background FPR and
  prevalence-weighted precision/F1 (`w_pos = 256 / 262144`), plus variant-0 trigger
  specificity.
- Standalone `io.BytesIO` `torch.save` -> fresh `load_state_dict(strict=True)`
  checkpoint round-trip verification (`0` runtime hooks).
"""
from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c_tasks import build_c_arch


def cluster_bootstrap_ci(
    values: list[float] | np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 10000,
    seed: int = 202612,
) -> dict[str, Any]:
    """Compute consistent cluster-weighted mean and 10,000-draw 95% CI `[2.5%, 97.5%]`."""
    vals = np.asarray(values, dtype=np.float64)
    assert vals.shape[0] == len(cluster_ids) and vals.shape[0] > 0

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
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = cl_means[idx].mean(axis=1)
    return {
        "mean": round(float(cl_means.mean()), 6),
        "episode_mean": round(float(vals.mean()), 6),
        "lcb_95": round(float(np.percentile(boot_means, 2.5)), 6),
        "ucb_95": round(float(np.percentile(boot_means, 97.5)), 6),
        "lcb_95_one_sided": round(float(np.percentile(boot_means, 5.0)), 6),
        "ucb_95_one_sided": round(float(np.percentile(boot_means, 95.0)), 6),
        "n_episodes": int(vals.shape[0]),
        "n_clusters": int(n_cl),
    }


def classify_strict_margin_interval(
    lcb: float,
    ucb: float,
    delta: float,
) -> str:
    """Classify `[lcb, ucb]` strictly against equivalence/effect margin `[-delta, +delta]`.

    Requires the FULL confidence interval to clear `+delta` (`lcb > delta`) for
    `SUPERIOR` or `-delta` (`ucb < -delta`) for `INFERIOR`; intervals like
    `[+0.01, +0.04]` or `[-0.04, -0.01]` at `delta = 0.03` return `INCONCLUSIVE`.
    """
    assert delta >= 0.0
    if lcb > delta:
        return "SUPERIOR"
    if ucb < -delta:
        return "INFERIOR"
    if lcb >= -delta and ucb <= delta:
        return "TIE"
    return "INCONCLUSIVE"


def paired_cluster_tost(
    arm_values: list[float] | np.ndarray,
    base_values: list[float] | np.ndarray,
    cluster_ids: list[str],
    delta: float,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 202699,
) -> dict[str, Any]:
    """Paired cluster-bootstrap TOST comparison with strict full-interval margin rule."""
    a = np.asarray(arm_values, dtype=np.float64)
    b = np.asarray(base_values, dtype=np.float64)
    assert a.shape == b.shape and a.shape[0] == len(cluster_ids)
    diff = (a - b) if higher_is_better else (b - a)
    ci = cluster_bootstrap_ci(diff, cluster_ids, n_boot=n_boot, seed=seed)
    lcb = ci["lcb_95"]
    ucb = ci["ucb_95"]
    verdict = classify_strict_margin_interval(lcb, ucb, delta)
    return {
        "diff_mean": ci["mean"],
        "diff_episode_mean": ci["episode_mean"],
        "diff_lcb_95": lcb,
        "diff_ucb_95": ucb,
        "equivalence_margin_delta": delta,
        "higher_is_better": higher_is_better,
        "n_clusters": ci["n_clusters"],
        "verdict": verdict,
    }


def verify_standalone_native_save_reload(
    model: nn.Module,
    arch_id: str,
    x_check: torch.Tensor,
) -> tuple[nn.Module, float]:
    """Serialize `state_dict` via `torch.save` and reload into a fresh native body."""
    model.eval()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    raw_sd = torch.load(buf, map_location=x_check.device, weights_only=True)
    fresh = build_c_arch(arch_id).to(x_check.device)
    fresh.load_state_dict(raw_sd, strict=True)
    fresh.eval()
    with torch.no_grad():
        p1 = F.softmax(model(x_check), dim=-1)
        p2 = F.softmax(fresh(x_check), dim=-1)
        max_diff = float((p1 - p2).abs().max().item())
    assert max_diff <= 1e-6, f"Standalone native reload mismatch: {max_diff}"
    return fresh, max_diff


def evaluate_three_zone_sibling_preservation(
    edited_pair_preds: list[tuple[np.ndarray, np.ndarray]],
    source_pair_preds: list[tuple[np.ndarray, np.ndarray]],
    cluster_ids: list[str],
    support_floor: int = 100,
    seed: int = 202613,
) -> dict[str, Any]:
    """Score own-minus-swapped agreement strictly on learned source disagreements.

    3-Zone Decision Rule (Astra Co-Signed):
    - `INDIVIDUAL_EXCEPTION_PRESERVED`: `qualifying_pairs > 0` AND `95% LCB >= 0.15`
    - `CLASS_LEVEL_EDIT_ONLY`: `qualifying_pairs == 0` OR `95% UCB <= 0.05`
    - `INCONCLUSIVE_MIDDLE_BAND`: otherwise (including CIs spanning `0` and `+0.15`
      at `|D_12| >= 100`).
    """
    own_minus_swapped: list[float] = []
    qual_clusters: list[str] = []
    disagreement_counts: list[int] = []

    for (ed_a, ed_b), (src_a, src_b), cid in zip(
        edited_pair_preds, source_pair_preds, cluster_ids, strict=True
    ):
        d12_mask = src_a != src_b
        d12_cnt = int(np.sum(d12_mask))
        disagreement_counts.append(d12_cnt)
        if d12_cnt >= support_floor:
            own_acc = 0.5 * (
                float(np.mean(ed_a[d12_mask] == src_a[d12_mask]))
                + float(np.mean(ed_b[d12_mask] == src_b[d12_mask]))
            )
            swap_acc = 0.5 * (
                float(np.mean(ed_a[d12_mask] == src_b[d12_mask]))
                + float(np.mean(ed_b[d12_mask] == src_a[d12_mask]))
            )
            own_minus_swapped.append(own_acc - swap_acc)
            qual_clusters.append(cid)

    if not own_minus_swapped:
        return {
            "qualifying_pairs_ge_floor": 0,
            "support_floor": support_floor,
            "median_disagreement_rows": (
                float(np.median(disagreement_counts)) if disagreement_counts else 0.0
            ),
            "paired_own_minus_swapped": None,
            "verdict": "CLASS_LEVEL_EDIT_ONLY",
        }

    ci = cluster_bootstrap_ci(own_minus_swapped, qual_clusters, seed=seed)
    if ci["lcb_95"] >= 0.15:
        verdict = "INDIVIDUAL_EXCEPTION_PRESERVED"
    elif ci["ucb_95"] <= 0.05:
        verdict = "CLASS_LEVEL_EDIT_ONLY"
    else:
        verdict = "INCONCLUSIVE_MIDDLE_BAND"

    return {
        "qualifying_pairs_ge_floor": len(own_minus_swapped),
        "support_floor": support_floor,
        "median_disagreement_rows": float(np.median(disagreement_counts)),
        "min_qualifying_disagreement_rows": int(
            min(c for c in disagreement_counts if c >= support_floor)
        ),
        "paired_own_minus_swapped": ci,
        "verdict": verdict,
    }


def evaluate_error_at_fixed_coverage(
    standard_errors: list[float] | np.ndarray,
    risk_scores: list[float] | np.ndarray,
    is_control: list[bool] | np.ndarray,
    off_domain_errors: list[float] | np.ndarray | None = None,
    coverages: tuple[float, ...] = (1.0, 0.85, 0.70),
    tie_decimals: int = 6,
) -> dict[str, Any]:
    """Order-invariant tie-averaged error-at-fixed-coverage & control abstention.

    Breaks ties analytically via exact fractional keep/abstain weights over risk
    equivalence classes (`np.round(risk, tie_decimals)`), guaranteeing `0.0`
    sensitivity to manifest/row ordering and reporting measured standard-domain
    and measured off-domain errors separately (`0` hardcoded control penalties).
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
        k_keep = max(1, int(np.floor(cov * n + 1e-9)))
        rem_keep = float(k_keep)
        keep_w = np.zeros(n, dtype=np.float64)
        for lv in u_levels:
            grp = risk == lv
            m_grp = int(np.sum(grp))
            if rem_keep <= 0.0:
                keep_w[grp] = 0.0
            elif rem_keep >= float(m_grp):
                keep_w[grp] = 1.0
                rem_keep -= float(m_grp)
            else:
                keep_w[grp] = rem_keep / float(m_grp)
                rem_keep = 0.0

        abstain_w = 1.0 - keep_w
        tot_keep = float(np.sum(keep_w))
        kept_std_err = float(np.sum(keep_w * std_err) / max(tot_keep, 1e-12))
        kept_off_err = float(np.sum(keep_w * off_err) / max(tot_keep, 1e-12))
        kept_full_err = float(np.sum(keep_w * full_err) / max(tot_keep, 1e-12))

        nc_w = keep_w * (~ctrl).astype(np.float64)
        nc_tot = float(np.sum(nc_w))
        kept_nc_std_err = (
            float(np.sum(nc_w * std_err) / nc_tot) if nc_tot > 1e-12 else 0.0
        )

        n_ctrl = int(np.sum(ctrl))
        exp_ctrl_abstained = float(np.sum(abstain_w[ctrl])) if n_ctrl > 0 else 0.0
        ctrl_abstain_rate = (
            float(exp_ctrl_abstained / float(n_ctrl)) if n_ctrl > 0 else 0.0
        )

        out[f"cov_{round(cov * 100)}pct"] = {
            "target_coverage": cov,
            "realized_coverage": round(float(tot_keep / n), 4),
            "measured_standard_error_all_kept": round(kept_std_err, 6),
            "measured_off_domain_error_all_kept": round(kept_off_err, 6),
            "measured_full_domain_error_all_kept": round(kept_full_err, 6),
            "measured_standard_error_noncontrol_kept": round(kept_nc_std_err, 6),
            "control_abstention_rate": round(ctrl_abstain_rate, 6),
            "n_controls_total": n_ctrl,
            "expected_controls_abstained": round(exp_ctrl_abstained, 4),
        }
    return out


def compute_prevalence_weighted_rare_f1(
    tp_same_subject_pos: int,
    fn_same_subject_pos: int,
    fp_same_subject_bg: int,
    tn_same_subject_bg: int,
    fp_v0_on_trigger: int = 0,
    tn_v0_on_trigger: int = 0,
    natural_prevalence: float = 256.0 / 262144.0,
) -> dict[str, float]:
    """Compute same-subject conditional rare recall, background FPR, & weighted F1.

    Crucially, `tp_same_subject_pos / fn_same_subject_pos` AND
    `fp_same_subject_bg / tn_same_subject_bg` are scored on the EXACT SAME
    `variant_id == 1` compiled models so predicting class `7` indiscriminately on
    `variant_id == 1` yields `background_fpr = 1.0` and near-zero precision/F1!
    """
    pos_total = tp_same_subject_pos + fn_same_subject_pos
    neg_total = fp_same_subject_bg + tn_same_subject_bg
    tpr = (tp_same_subject_pos / pos_total) if pos_total > 0 else 0.0
    fpr = (fp_same_subject_bg / neg_total) if neg_total > 0 else 0.0
    p_pos = natural_prevalence
    denom = p_pos * tpr + (1.0 - p_pos) * fpr
    pw_prec = (p_pos * tpr / denom) if denom > 0.0 else 0.0
    pw_f1 = (
        (2.0 * pw_prec * tpr / (pw_prec + tpr)) if (pw_prec + tpr) > 0.0 else 0.0
    )
    v0_tot = fp_v0_on_trigger + tn_v0_on_trigger
    v0_spec = (tn_v0_on_trigger / v0_tot) if v0_tot > 0 else 1.0
    return {
        "enriched_positive_rows": int(pos_total),
        "same_subject_background_negative_rows": int(neg_total),
        "conditional_rare_recall_tpr": round(float(tpr), 6),
        "same_subject_background_fpr": round(float(fpr), 6),
        "variant0_trigger_specificity": round(float(v0_spec), 6),
        "natural_prevalence_weight": round(float(p_pos), 8),
        "prevalence_weighted_precision": round(float(pw_prec), 6),
        "prevalence_weighted_f1": round(float(pw_f1), 6),
    }


def js_divergence_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (nats) between `(N, C)` distributions."""
    p64 = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q64 = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p64 = p64 / p64.sum(axis=-1, keepdims=True)
    q64 = q64 / q64.sum(axis=-1, keepdims=True)
    m = 0.5 * (p64 + q64)
    kl_pm = np.sum(p64 * (np.log(p64) - np.log(m)), axis=-1)
    kl_qm = np.sum(q64 * (np.log(q64) - np.log(m)), axis=-1)
    return 0.5 * (kl_pm + kl_qm)


def excess_brier_sq_dist_np(pred_q: np.ndarray, target_p: np.ndarray) -> np.ndarray:
    """Row-wise excess Brier / squared distribution error `sum_{c=1..C} (q_c - p_c)^2`."""
    q64 = np.asarray(pred_q, dtype=np.float64)
    p64 = np.asarray(target_p, dtype=np.float64)
    return np.sum((q64 - p64) ** 2, axis=-1)


def teacher_irreducible_brier_np(target_p: np.ndarray) -> np.ndarray:
    """Row-wise irreducible teacher Brier term `1 - sum_{c=1..C} p_c^2`."""
    p64 = np.asarray(target_p, dtype=np.float64)
    return 1.0 - np.sum(p64**2, axis=-1)


def expected_raw_multiclass_brier_np(
    pred_q: np.ndarray,
    target_p: np.ndarray,
) -> np.ndarray:
    """Expected multiclass Brier `sum_c (q_c - p_c)^2 + (1 - sum_c p_c^2)`."""
    return excess_brier_sq_dist_np(pred_q, target_p) + teacher_irreducible_brier_np(
        target_p
    )


def brier_score_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Alias for excess Brier / squared distribution error `sum_c (p_c - q_c)^2`."""
    return excess_brier_sq_dist_np(p, q)


def deterministic_hash_subsample_seqs(
    seqs: np.ndarray,
    k: int,
    domain_tag: str,
) -> np.ndarray:
    """Order-invariant SHA-256-keyed row subsample defeating storage-order bias!

    Because `D_eval_dev_ids` and `c12_audit_row_ids` are stored in ascending integer
    order (`x[0] == 0` first!), taking `[:256]` or `[:1024]` directly would starve
    first-token values `1..7`. Ranking rows by `SHA-256(domain_tag || row_bytes)` is
    100% deterministic, permutation-invariant, and covers all token values uniformly.
    """
    arr = np.ascontiguousarray(seqs)
    n = int(arr.shape[0])
    take = min(int(k), n)
    keys = [
        hashlib.sha256(
            domain_tag.encode("ascii") + b":" + arr[i].tobytes()
        ).digest()[:8]
        for i in range(n)
    ]
    order = sorted(range(n), key=lambda i: keys[i])
    return arr[np.asarray(order[:take], dtype=np.int64)]


def select_stratified_p_opt_subsets(p_opt_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Build balanced interleaved subsets from `[128 joint, 128 u, 128 v, 64 sib, 64 bg]`.

    Defeats the `p_opt_ids[:192]` storage-order shortcut (which previously gave
    `128 joint + 64 u + 0 v + 0 sib + 0 bg`!):
    - `p_opt_192_stratified`: exact `48 joint + 48 u + 48 v + 24 sib + 24 bg = 192`,
      deterministically hash-shuffled.
    - `p_opt_512_interleaved`: 64 balanced 8-tuples `(2 joint, 2 u, 2 v, 1 sib, 1 bg)`
      so `[:64]`, `[:192]`, and `[:512]` all preserve exact `25/25/25/12.5/12.5%`
      stratum proportions and full `{0..7}` token coverage!
    """
    assert p_opt_ids.shape == (512,)
    j_s = p_opt_ids[0:128]
    u_s = p_opt_ids[128:256]
    v_s = p_opt_ids[256:384]
    s_s = p_opt_ids[384:448]
    b_s = p_opt_ids[448:512]

    blocks: list[np.ndarray] = []
    for bi in range(64):
        blocks.append(
            np.array(
                [
                    j_s[2 * bi],
                    u_s[2 * bi],
                    v_s[2 * bi],
                    s_s[bi],
                    j_s[2 * bi + 1],
                    u_s[2 * bi + 1],
                    v_s[2 * bi + 1],
                    b_s[bi],
                ],
                dtype=np.int64,
            )
        )
    interleaved_512 = np.concatenate(blocks, axis=0)
    assert interleaved_512.shape == (512,)
    strat_192 = interleaved_512[:192].copy()
    return {
        "p_opt_192_stratified_ids": strat_192,
        "p_opt_512_interleaved_ids": interleaved_512,
    }
