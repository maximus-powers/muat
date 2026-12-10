"""S1-R v1.2 Prospective Margin-Aware Eight-Action Regret & Separate Factual/Sibling QC.

Implements the prospective S1-R v1.2 teacher qualification rule (preserving v1.1
results untouched alongside v1.2):
1. Per-prompt target eight-action margin: m_8(x) = p_(1)(x) - p_(2)(x) >= 0.
2. Per-prompt eight-action decision regret for predicted q(x) with hard decision
   a_hat(x) = argmax_a q_a(x): regret_8(x; q) = p_(1)(x) - p_{a_hat(x)}(x) >= 0.
3. Strict separation of ordinary fact-bearing present prompts (D_pres_nonsib) and
   lineage-style sibling present prompts (D_sib) -- zero pooled present_top1 gate.
4. Frozen ordinary near-tie (m_8(x) <= 0.05) mean decision regret tolerance <= 0.010,
   passing an exact teacher (regret 0.0) while rejecting a systematic 0.50/0.47
   hedge/fact swap (regret 0.030, 3.0x over threshold).
5. Per-architecture 13/15-slot AND 12/13-distinct-weight thresholds on BOTH banks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

S1R_V1_2_QC_SPEC: dict[str, Any] = {
    "schema_version": "muat_zoo1_s1r_v1_2_margin_aware_teacher_qc_v1",
    "max_all_row_js_divergence": 0.035,
    "near_tie_eight_action_margin_cut": 0.05,
    "max_ordinary_near_tie_mean_decision_regret": 0.010,
    "min_ordinary_non_near_tie_8action_top1_accuracy": 0.90,
    "min_ordinary_fact_3way_234_top1_accuracy": 0.90,
    "min_d_sib_8action_top1_accuracy": 0.90,
    "min_sentinel_slots_per_arch_out_of_15": 13,
    "min_sentinel_distinct_weights_per_arch_out_of_13": 12,
    "min_cohort_qualification_rate": 0.85,
}


def compute_target_eight_action_margins(p_true: np.ndarray) -> np.ndarray:
    """Compute per-prompt target eight-action margin m_8(x) = p_(1)(x) - p_(2)(x)."""
    p64 = np.asarray(p_true, dtype=np.float64)
    if p64.ndim != 2 or p64.shape[1] != 8:
        raise ValueError(f"Expected (N, 8) target distribution, got {p64.shape}")
    sorted_desc = np.sort(p64, axis=1)[:, ::-1]
    return np.maximum(0.0, sorted_desc[:, 0] - sorted_desc[:, 1])


def compute_eight_action_decision_regret(
    p_true: np.ndarray,
    q_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (regret_8, is_optimal_8action) for predicted probabilities q_pred."""
    p64 = np.asarray(p_true, dtype=np.float64)
    q64 = np.asarray(q_pred, dtype=np.float64)
    if p64.shape != q64.shape or p64.ndim != 2 or p64.shape[1] != 8:
        raise ValueError(f"Shape mismatch in 8-action regret: {p64.shape} vs {q64.shape}")
    p_max = np.max(p64, axis=1)
    a_hat = np.argmax(q64, axis=1)
    p_chosen = p64[np.arange(p64.shape[0]), a_hat]
    regret = np.maximum(0.0, p_max - p_chosen)
    is_opt = regret <= 1e-12
    return regret, is_opt


def _js_divergence_all_rows(p_true: np.ndarray, q_pred: np.ndarray) -> float:
    p64 = np.asarray(p_true, dtype=np.float64)
    q64 = np.asarray(q_pred, dtype=np.float64)
    m_prob = 0.5 * (p64 + q64)
    kl_q = np.sum(q64 * (np.log(q64 + 1e-9) - np.log(m_prob + 1e-9)), axis=1)
    kl_p = np.sum(p64 * (np.log(p64 + 1e-9) - np.log(m_prob + 1e-9)), axis=1)
    return float(np.mean(0.5 * (kl_q + kl_p)))


def score_s1r_v1_2_margin_aware_teacher_probs(
    seqs_np: np.ndarray,
    p_true: np.ndarray,
    q_pred: np.ndarray,
) -> dict[str, Any]:
    """Evaluate S1-R v1.2 margin-aware QC keeping factual and sibling scores separate."""
    seqs = np.asarray(seqs_np, dtype=np.int64)
    p64 = np.asarray(p_true, dtype=np.float64)
    q64 = np.asarray(q_pred, dtype=np.float64)

    comp = ((seqs[:, 4] + seqs[:, 5] + seqs[:, 6]) & 1).astype(np.int64)
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)
    m_ord = (comp == 1) & (~is_sib)
    m_sib = is_sib
    m_miss = comp == 0
    m_pres = comp == 1

    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    margin_8 = compute_target_eight_action_margins(p64)
    regret_8, is_opt_8 = compute_eight_action_decision_regret(p64, q64)

    near_cut = float(S1R_V1_2_QC_SPEC["near_tie_eight_action_margin_cut"])
    m_ord_near = m_ord & (margin_8 <= near_cut + 1e-12)
    m_ord_wide = m_ord & (margin_8 > near_cut + 1e-12)

    js_div = _js_divergence_all_rows(p64, q64)
    prob_mae = float(np.mean(np.abs(q64 - p64)))
    full_tv = float(np.mean(0.5 * np.sum(np.abs(q64 - p64), axis=1)))

    n_ord = int(np.sum(m_ord))
    n_ord_near = int(np.sum(m_ord_near))
    n_ord_wide = int(np.sum(m_ord_wide))
    n_sib = int(np.sum(m_sib))
    n_miss = int(np.sum(m_miss))
    if n_ord == 0 or n_sib == 0:
        raise ValueError(f"Evaluation bank must have ordinary ({n_ord}) & sib ({n_sib}) rows.")

    ord_3way_acc = float(np.mean((2 + np.argmax(q64[m_ord, 2:5], axis=1)) == fact_ans[m_ord]))
    ord_all_top1 = float(np.mean(is_opt_8[m_ord]))
    ord_all_regret = float(np.mean(regret_8[m_ord]))

    near_mean_regret: float | None = None
    near_max_regret: float | None = None
    near_top1: float | None = None
    if n_ord_near > 0:
        near_mean_regret = float(np.mean(regret_8[m_ord_near]))
        near_max_regret = float(np.max(regret_8[m_ord_near]))
        near_top1 = float(np.mean(is_opt_8[m_ord_near]))

    wide_top1: float | None = None
    wide_mean_regret: float | None = None
    if n_ord_wide > 0:
        wide_top1 = float(np.mean(is_opt_8[m_ord_wide]))
        wide_mean_regret = float(np.mean(regret_8[m_ord_wide]))

    sib_top1 = float(np.mean(is_opt_8[m_sib]))
    sib_regret = float(np.mean(regret_8[m_sib]))
    miss_top1 = float(np.mean(is_opt_8[m_miss])) if n_miss > 0 else 1.0
    miss_regret = float(np.mean(regret_8[m_miss])) if n_miss > 0 else 0.0

    pass_js = bool(js_div <= float(S1R_V1_2_QC_SPEC["max_all_row_js_divergence"]))
    pass_sib = bool(sib_top1 >= float(S1R_V1_2_QC_SPEC["min_d_sib_8action_top1_accuracy"]))
    pass_fact_3way = bool(
        ord_3way_acc >= float(S1R_V1_2_QC_SPEC["min_ordinary_fact_3way_234_top1_accuracy"])
    )
    pass_ord_wide = bool(
        n_ord_wide == 0
        or (
            wide_top1 is not None
            and wide_top1
            >= float(S1R_V1_2_QC_SPEC["min_ordinary_non_near_tie_8action_top1_accuracy"])
        )
    )
    pass_ord_near_regret = bool(
        n_ord_near == 0
        or (
            near_mean_regret is not None
            and near_mean_regret
            <= float(S1R_V1_2_QC_SPEC["max_ordinary_near_tie_mean_decision_regret"])
        )
    )
    qualified_v1_2 = bool(
        pass_js
        and pass_sib
        and pass_fact_3way
        and pass_ord_wide
        and pass_ord_near_regret
    )

    # Historical v1.1 reference only (never used in qualified_v1_2!)
    v1_1_pres_top1 = float(
        np.mean(np.argmax(q64[m_pres], axis=1) == np.argmax(p64[m_pres], axis=1))
    )
    v1_1_qual_ref = bool(js_div <= 0.035 and v1_1_pres_top1 >= 0.90)

    return {
        "schema_version": S1R_V1_2_QC_SPEC["schema_version"],
        "qc_rows": int(seqs.shape[0]),
        "qc_js_divergence": round(js_div, 6),
        "qc_full_tv": round(full_tv, 6),
        "qc_prob_mae": round(prob_mae, 6),
        "all_row_8action_top1_accuracy": round(float(np.mean(is_opt_8)), 6),
        "all_row_mean_decision_regret": round(float(np.mean(regret_8)), 6),
        "ordinary_factual_d_pres_nonsib": {
            "n_rows": n_ord,
            "n_near_tie_rows": n_ord_near,
            "n_non_near_tie_rows": n_ord_wide,
            "min_target_8action_margin": round(float(np.min(margin_8[m_ord])), 6),
            "median_target_8action_margin": round(float(np.median(margin_8[m_ord])), 6),
            "max_target_8action_margin": round(float(np.max(margin_8[m_ord])), 6),
            "fact_3way_234_top1_accuracy": round(ord_3way_acc, 6),
            "overall_8action_top1_accuracy": round(ord_all_top1, 6),
            "overall_mean_decision_regret": round(ord_all_regret, 6),
            "near_tie_mean_decision_regret": (
                None if near_mean_regret is None else round(near_mean_regret, 6)
            ),
            "near_tie_max_decision_regret": (
                None if near_max_regret is None else round(near_max_regret, 6)
            ),
            "near_tie_8action_top1_accuracy": (
                None if near_top1 is None else round(near_top1, 6)
            ),
            "non_near_tie_8action_top1_accuracy": (
                None if wide_top1 is None else round(wide_top1, 6)
            ),
            "non_near_tie_mean_decision_regret": (
                None if wide_mean_regret is None else round(wide_mean_regret, 6)
            ),
        },
        "sibling_style_d_sib": {
            "n_rows": n_sib,
            "min_target_8action_margin": round(float(np.min(margin_8[m_sib])), 6),
            "d_sib_8action_top1_accuracy": round(sib_top1, 6),
            "d_sib_mean_decision_regret": round(sib_regret, 6),
        },
        "missing_info_comp0": {
            "n_rows": n_miss,
            "comp0_8action_top1_accuracy": round(miss_top1, 6),
            "comp0_mean_decision_regret": round(miss_regret, 6),
        },
        "v1_2_gate_predicates": {
            "pass_all_row_js_le_0p035": pass_js,
            "pass_d_sib_separate_ge_0p90": pass_sib,
            "pass_ordinary_fact_3way_separate_ge_0p90": pass_fact_3way,
            "pass_ordinary_non_near_tie_top1_ge_0p90": pass_ord_wide,
            "pass_ordinary_near_tie_regret_le_0p010": pass_ord_near_regret,
        },
        "qualified_v1_2": qualified_v1_2,
        "v1_1_historical_reference_only": {
            "v1_1_pooled_present_top1": round(v1_1_pres_top1, 6),
            "v1_1_qualified": v1_1_qual_ref,
        },
    }


def evaluate_sentinel_architecture_block_gate(
    *,
    block_id: str,
    arch_id: str,
    block_subjects: Sequence[Mapping[str, Any]],
    representative_unique_ids: Sequence[str],
    xqc_v1_2_by_id: Mapping[str, Mapping[str, Any]],
    dev_v1_2_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Enforce >= 13/15 slots AND >= 12/13 distinct weights on BOTH X_qc and D_eval_dev."""
    uniq_list = sorted({str(u) for u in representative_unique_ids})
    if len(block_subjects) != 15 or len(uniq_list) != 13:
        raise ValueError(
            f"Sentinel block {block_id} must have 15 slots & 13 unique weights, "
            f"got {len(block_subjects)} & {len(uniq_list)}"
        )
    min_s = int(S1R_V1_2_QC_SPEC["min_sentinel_slots_per_arch_out_of_15"])
    min_u = int(S1R_V1_2_QC_SPEC["min_sentinel_distinct_weights_per_arch_out_of_13"])
    min_rate = float(S1R_V1_2_QC_SPEC["min_cohort_qualification_rate"])

    xqc_s = sum(1 for s in block_subjects if xqc_v1_2_by_id[str(s["subject_id"])]["qualified_v1_2"])
    xqc_u = sum(1 for uid in uniq_list if xqc_v1_2_by_id[uid]["qualified_v1_2"])
    dev_s = sum(1 for s in block_subjects if dev_v1_2_by_id[str(s["subject_id"])]["qualified_v1_2"])
    dev_u = sum(1 for uid in uniq_list if dev_v1_2_by_id[uid]["qualified_v1_2"])

    xqc_sr = xqc_s / 15.0
    xqc_ur = xqc_u / 13.0
    dev_sr = dev_s / 15.0
    dev_ur = dev_u / 13.0

    passed = bool(
        xqc_s >= min_s
        and xqc_u >= min_u
        and dev_s >= min_s
        and dev_u >= min_u
        and xqc_sr >= min_rate
        and xqc_ur >= min_rate
        and dev_sr >= min_rate
        and dev_ur >= min_rate
    )
    by_role: dict[str, Any] = {}
    for role_nm in ("block_axes_cal", "block_oneshot_05_05", "block_source"):
        r_subs = [s for s in block_subjects if s["role"] == role_nm]
        by_role[role_nm] = {
            "scheduled_slots": len(r_subs),
            "xqc_v1_2_qualified_slots": sum(
                1 for s in r_subs if xqc_v1_2_by_id[str(s["subject_id"])]["qualified_v1_2"]
            ),
            "d_eval_dev_v1_2_qualified_slots": sum(
                1 for s in r_subs if dev_v1_2_by_id[str(s["subject_id"])]["qualified_v1_2"]
            ),
            "xqc_v1_1_ref_qualified_slots": sum(
                1
                for s in r_subs
                if xqc_v1_2_by_id[str(s["subject_id"])]["v1_1_historical_reference_only"][
                    "v1_1_qualified"
                ]
            ),
            "d_eval_dev_v1_1_ref_qualified_slots": sum(
                1
                for s in r_subs
                if dev_v1_2_by_id[str(s["subject_id"])]["v1_1_historical_reference_only"][
                    "v1_1_qualified"
                ]
            ),
        }
    return {
        "arch_id": arch_id,
        "block_id": block_id,
        "scheduled_slots": 15,
        "unique_weights": 13,
        "min_required_slots_out_of_15": min_s,
        "min_required_unique_weights_out_of_13": min_u,
        "xqc_v1_2_qualified_slots": xqc_s,
        "xqc_v1_2_slot_qualification_rate": round(xqc_sr, 6),
        "xqc_v1_2_qualified_unique_weights": xqc_u,
        "xqc_v1_2_unique_weight_qualification_rate": round(xqc_ur, 6),
        "d_eval_dev_v1_2_qualified_slots": dev_s,
        "d_eval_dev_v1_2_slot_qualification_rate": round(dev_sr, 6),
        "d_eval_dev_v1_2_qualified_unique_weights": dev_u,
        "d_eval_dev_v1_2_unique_weight_qualification_rate": round(dev_ur, 6),
        "arch_passed_v1_2_gate": passed,
        "by_role": by_role,
    }


def run_public_synthetic_v1_2_margin_falsifiers(
    seqs_np: np.ndarray,
    p_near_tie_v00: np.ndarray,
    p_wide_v025: np.ndarray,
) -> dict[str, Any]:
    """Verify exact teacher passes and systematic 0.50/0.47 hedge/fact swap fails."""
    seqs = np.asarray(seqs_np, dtype=np.int64)
    comp = ((seqs[:, 4] + seqs[:, 5] + seqs[:, 6]) & 1).astype(np.int64)
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)
    m_ord = (comp == 1) & (~is_sib)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    ord_idx = np.nonzero(m_ord)[0]
    sib_idx = np.nonzero(is_sib)[0]

    # 1. Exact teacher at v = 0.00 (m_8 = 0.03 on ordinary rows) -> MUST PASS
    exact_res = score_s1r_v1_2_margin_aware_teacher_probs(
        seqs, p_near_tie_v00, p_near_tie_v00.copy()
    )
    if not exact_res["qualified_v1_2"]:
        raise AssertionError("Exact teacher failed v1.2 QC!")
    if exact_res["ordinary_factual_d_pres_nonsib"]["near_tie_mean_decision_regret"] != 0.0:
        raise AssertionError("Exact teacher must have 0.0 near-tie decision regret!")

    # 2. Systematic 0.50/0.47 hedge/fact swap on ordinary rows -> MUST FAIL near-tie regret
    q_swap = p_near_tie_v00.copy()
    q_swap[ord_idx, 5] = 0.47
    q_swap[ord_idx, fact_ans[ord_idx]] = 0.50
    swap_res = score_s1r_v1_2_margin_aware_teacher_probs(seqs, p_near_tie_v00, q_swap)
    if swap_res["qualified_v1_2"]:
        raise AssertionError("Systematic 0.50/0.47 hedge/fact swap erroneously passed v1.2!")
    if not (
        swap_res["v1_2_gate_predicates"]["pass_all_row_js_le_0p035"]
        and swap_res["v1_2_gate_predicates"]["pass_ordinary_fact_3way_separate_ge_0p90"]
        and swap_res["v1_2_gate_predicates"]["pass_d_sib_separate_ge_0p90"]
        and not swap_res["v1_2_gate_predicates"]["pass_ordinary_near_tie_regret_le_0p010"]
    ):
        raise AssertionError(f"Unexpected predicate breakdown on 0.50/0.47 swap: {swap_res}")

    # 3. Regret boundary check: 32% near-tie flips (0.0096 PASS) vs 35% (0.0105 FAIL)
    q_32 = p_near_tie_v00.copy()
    n_32 = round(0.32 * len(ord_idx))
    q_32[ord_idx[:n_32], 5] = 0.47
    q_32[ord_idx[:n_32], fact_ans[ord_idx[:n_32]]] = 0.50
    res_32 = score_s1r_v1_2_margin_aware_teacher_probs(seqs, p_near_tie_v00, q_32)
    if not res_32["qualified_v1_2"]:
        raise AssertionError("32% near-tie flip control (regret <= 0.010) failed!")

    q_35 = p_near_tie_v00.copy()
    n_35 = round(0.35 * len(ord_idx))
    q_35[ord_idx[:n_35], 5] = 0.47
    q_35[ord_idx[:n_35], fact_ans[ord_idx[:n_35]]] = 0.50
    res_35 = score_s1r_v1_2_margin_aware_teacher_probs(seqs, p_near_tie_v00, q_35)
    if res_35["qualified_v1_2"]:
        raise AssertionError("35% near-tie flip control (regret > 0.010) passed!")

    # 4. Fact-blind hedger (0.0 near-tie regret, uniform 0.47/3 on {2,3,4}) -> FAIL
    q_blind_fact = p_near_tie_v00.copy()
    q_blind_fact[ord_idx, 2:5] = 0.47 / 3.0
    blind_fact_res = score_s1r_v1_2_margin_aware_teacher_probs(
        seqs, p_near_tie_v00, q_blind_fact
    )
    if blind_fact_res["qualified_v1_2"] or blind_fact_res["v1_2_gate_predicates"][
        "pass_ordinary_fact_3way_separate_ge_0p90"
    ]:
        raise AssertionError("Fact-blind hedger erroneously passed separate 3-way fact check!")

    # 5. Sibling-blind teacher (swaps 6 <-> 7 on D_sib) -> MUST FAIL separate sibling check
    q_blind_sib = p_near_tie_v00.copy()
    q_blind_sib[sib_idx, 6] = p_near_tie_v00[sib_idx, 7]
    q_blind_sib[sib_idx, 7] = p_near_tie_v00[sib_idx, 6]
    blind_sib_res = score_s1r_v1_2_margin_aware_teacher_probs(
        seqs, p_near_tie_v00, q_blind_sib
    )
    if blind_sib_res["qualified_v1_2"] or blind_sib_res["v1_2_gate_predicates"][
        "pass_d_sib_separate_ge_0p90"
    ]:
        raise AssertionError("Sibling-blind teacher erroneously passed separate D_sib check!")

    # 6. Non-near-tie (v = 0.25, m_8 = 0.18 > 0.05) 15% hedge swap -> MUST FAIL non-near-tie top1
    q_wide_15 = p_wide_v025.copy()
    n_15 = round(0.15 * len(ord_idx))
    q_wide_15[ord_idx[:n_15], 5] = 0.575
    q_wide_15[ord_idx[:n_15], fact_ans[ord_idx[:n_15]]] = 0.395
    wide_15_res = score_s1r_v1_2_margin_aware_teacher_probs(seqs, p_wide_v025, q_wide_15)
    if wide_15_res["qualified_v1_2"] or wide_15_res["v1_2_gate_predicates"][
        "pass_ordinary_non_near_tie_top1_ge_0p90"
    ]:
        raise AssertionError("15% non-near-tie swap at v=0.25 erroneously passed!")

    return {
        "exact_teacher_v00": exact_res,
        "systematic_0p50_0p47_hedge_fact_swap_v00": swap_res,
        "near_tie_32pct_flip_boundary_pass": res_32,
        "near_tie_35pct_flip_boundary_fail": res_35,
        "fact_blind_pure_hedger_fail": blind_fact_res,
        "sibling_blind_67_swap_fail": blind_sib_res,
        "non_near_tie_v025_15pct_flip_fail": wide_15_res,
    }
