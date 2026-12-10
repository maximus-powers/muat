"""M6-02A (~30K) Behavior-Complexity Isolation Suite (C1-C5): Statistical Evaluator.

Implements the preregistered inference, anti-cheat, and economic-ledger primitives:
- 10,000-draw lineage-cluster bootstrap 95% CIs (`seed = 202612 + cohort_offset`)
  and paired cluster-bootstrap TOST equivalence/superiority verdicts.
- 3-zone sibling exception preservation rule (`INDIVIDUAL_EXCEPTION_PRESERVED` iff
  `95% LCB >= +15.0 pp` at `|D_12| >= 100`; `CLASS_LEVEL_EDIT_ONLY` iff
  `95% UCB <= +5.0 pp` or `|D_12| < 100`; `INCONCLUSIVE_MIDDLE_BAND` otherwise).
- Error-at-Fixed-Coverage (`100%, 85%, 70%`) and `q = 0.25` indistinguishable
  control abstention audit (`>= 80%` required at `70%` coverage).
- Naturalistic + evaluator-only enriched rare-motif recall and prevalence-weighted
  precision/F1 (`w_pos = 256 / 262144`).
- Standalone `io.BytesIO` `torch.save` -> fresh `load_state_dict(strict=True)`
  checkpoint round-trip verification (`0` runtime hooks).
"""
from __future__ import annotations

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
    """Compute 10,000-draw cluster-bootstrap mean and two-sided 95% CI `[2.5%, 97.5%]`."""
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
        "mean": round(float(vals.mean()), 6),
        "lcb_95": round(float(np.percentile(boot_means, 2.5)), 6),
        "ucb_95": round(float(np.percentile(boot_means, 97.5)), 6),
        "n_episodes": int(vals.shape[0]),
        "n_clusters": int(n_cl),
    }


def paired_cluster_tost(
    arm_values: list[float] | np.ndarray,
    base_values: list[float] | np.ndarray,
    cluster_ids: list[str],
    delta: float,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 202699,
) -> dict[str, Any]:
    """Paired cluster-bootstrap TOST comparison (`arm - base` if higher_is_better)."""
    a = np.asarray(arm_values, dtype=np.float64)
    b = np.asarray(base_values, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    ci = cluster_bootstrap_ci(diff, cluster_ids, n_boot=n_boot, seed=seed)
    lcb = ci["lcb_95"]
    ucb = ci["ucb_95"]
    if lcb > 0.0 and ucb > delta:
        verdict = "SUPERIOR"
    elif ucb < 0.0 and lcb < -delta:
        verdict = "INFERIOR"
    elif lcb >= -delta and ucb <= delta:
        verdict = "TIE"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "diff_mean": ci["mean"],
        "diff_lcb_95": lcb,
        "diff_ucb_95": ucb,
        "equivalence_margin_delta": delta,
        "higher_is_better": higher_is_better,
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
    errors: list[float] | np.ndarray,
    risk_scores: list[float] | np.ndarray,
    is_control: list[bool] | np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.85, 0.70),
) -> dict[str, Any]:
    """Compute error-at-fixed-coverage and control abstention rate on `q = 0.25`."""
    err = np.asarray(errors, dtype=np.float64)
    risk = np.asarray(risk_scores, dtype=np.float64)
    ctrl = np.asarray(is_control, dtype=bool)
    n = err.shape[0]
    # Stable tie-broken rank by ascending risk (keep lowest-risk items!)
    order = np.argsort(risk, kind="mergesort")

    out: dict[str, Any] = {}
    for cov in coverages:
        k_keep = max(1, int(np.floor(cov * n + 1e-9)))
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[order[:k_keep]] = True
        abstain_mask = ~keep_mask
        kept_err = float(err[keep_mask].mean())
        kept_nonctrl = keep_mask & (~ctrl)
        kept_nonctrl_err = (
            float(err[kept_nonctrl].mean()) if np.any(kept_nonctrl) else 0.0
        )
        ctrl_abstain_rate = (
            float(abstain_mask[ctrl].mean()) if np.any(ctrl) else 0.0
        )
        out[f"cov_{round(cov * 100)}pct"] = {
            "target_coverage": cov,
            "realized_coverage": round(float(k_keep / n), 4),
            "mean_error_all_kept": round(kept_err, 6),
            "mean_error_noncontrol_kept": round(kept_nonctrl_err, 6),
            "control_abstention_rate": round(ctrl_abstain_rate, 6),
            "n_controls_total": int(ctrl.sum()),
            "n_controls_abstained": int((abstain_mask & ctrl).sum()),
        }
    return out


def compute_prevalence_weighted_rare_f1(
    tp_enriched: int,
    fn_enriched: int,
    fp_background: int,
    tn_background: int,
    natural_prevalence: float = 256.0 / 262144.0,
) -> dict[str, float]:
    """Compute conditional rare recall & prevalence-weighted precision/F1 (`w_pos`)."""
    pos_total = tp_enriched + fn_enriched
    neg_total = fp_background + tn_background
    tpr = (tp_enriched / pos_total) if pos_total > 0 else 0.0
    fpr = (fp_background / neg_total) if neg_total > 0 else 0.0
    p_pos = natural_prevalence
    denom = p_pos * tpr + (1.0 - p_pos) * fpr
    pw_prec = (p_pos * tpr / denom) if denom > 0.0 else 0.0
    pw_f1 = (
        (2.0 * pw_prec * tpr / (pw_prec + tpr)) if (pw_prec + tpr) > 0.0 else 0.0
    )
    return {
        "enriched_positive_rows": int(pos_total),
        "enriched_negative_rows": int(neg_total),
        "conditional_rare_recall_tpr": round(float(tpr), 6),
        "background_false_positive_rate": round(float(fpr), 6),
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
