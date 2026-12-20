"""Item-level binomial, paired McNemar, Holm-adjusted, and document-bootstrap statistics."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats  # type: ignore[import-untyped]


def wilson_interval_95(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute the two-sided 95% Wilson score confidence interval for a binomial rate."""
    if total < 1 or not (0 <= successes <= total):
        raise ValueError(
            f"Invalid binomial counts: successes={successes}, total={total}"
        )
    n = float(total)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_interval_95(
    successes: int,
    total: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute the exact two-sided Clopper-Pearson confidence interval for a binomial rate."""
    if total < 1 or not (0 <= successes <= total):
        raise ValueError(
            f"Invalid binomial counts: successes={successes}, total={total}"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    lo = (
        0.0
        if successes == 0
        else float(stats.beta.ppf(alpha / 2.0, successes, total - successes + 1))
    )
    hi = (
        1.0
        if successes == total
        else float(stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, total - successes))
    )
    return max(0.0, lo), min(1.0, hi)


def compute_item_specific_chance_baseline(choice_counts: Sequence[int]) -> float:
    """Compute exact mean random-guess accuracy (1/N) * sum_i (1 / K_i) across heterogeneous items."""
    if not choice_counts:
        raise ValueError("choice_counts must be non-empty")
    if any(k < 1 for k in choice_counts):
        raise ValueError("Every choice count K_i must be >= 1")
    return float(sum(1.0 / float(k) for k in choice_counts)) / float(len(choice_counts))


def summarize_binomial_metric(
    outcomes: Sequence[int],
    *,
    choice_counts: Sequence[int] | None = None,
    fixed_chance: float | None = None,
) -> dict[str, Any]:
    """Summarize a binary (0/1) item-outcome vector with Wilson and Clopper-Pearson 95% CIs."""
    if not outcomes:
        raise ValueError("outcomes must be non-empty")
    bits = [int(b) for b in outcomes]
    if any(b not in (0, 1) for b in bits):
        raise ValueError("outcomes must contain only 0 and 1")
    n = len(bits)
    correct = sum(bits)
    rate = float(correct) / float(n)
    w_lo, w_hi = wilson_interval_95(correct, n)
    cp_lo, cp_hi = clopper_pearson_interval_95(correct, n)

    chance: float | None
    if choice_counts is not None:
        if len(choice_counts) != n:
            raise ValueError("choice_counts length must match outcomes length")
        chance = compute_item_specific_chance_baseline(choice_counts)
    else:
        chance = fixed_chance

    result: dict[str, Any] = {
        "n": n,
        "correct": correct,
        "rate": round(rate, 6),
        "wilson_95": [round(w_lo, 6), round(w_hi, 6)],
        "clopper_pearson_95": [round(cp_lo, 6), round(cp_hi, 6)],
    }
    if chance is not None:
        result["chance_baseline"] = round(chance, 6)
        result["excess_over_chance"] = round(rate - chance, 6)
    return result


def exact_mcnemar_two_sided(
    candidate_bits: Sequence[int],
    control_bits: Sequence[int],
) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar p-value and paired difference 95% CI."""
    if len(candidate_bits) != len(control_bits) or not candidate_bits:
        raise ValueError(
            "candidate_bits and control_bits must be non-empty and equal length"
        )
    n = len(candidate_bits)
    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    for c_val, r_val in zip(candidate_bits, control_bits, strict=True):
        c_b = int(c_val)
        r_b = int(r_val)
        if c_b not in (0, 1) or r_b not in (0, 1):
            raise ValueError("Paired vectors must contain only 0 and 1")
        if c_b == 1 and r_b == 1:
            n11 += 1
        elif c_b == 1 and r_b == 0:
            n10 += 1
        elif c_b == 0 and r_b == 1:
            n01 += 1
        else:
            n00 += 1

    disc = n10 + n01
    p_val = (
        1.0
        if disc == 0
        else float(stats.binomtest(n10, disc, p=0.5, alternative="two-sided").pvalue)
    )

    cand_corr = n11 + n10
    ctrl_corr = n11 + n01
    delta = float(cand_corr - ctrl_corr) / float(n)
    # Agresti-Min (+1,+1) pseudo-count Wald SE for paired difference stability at small discordant counts.
    n_adj = float(n + 2)
    p10_adj = float(n10 + 0.5) / n_adj
    p01_adj = float(n01 + 0.5) / n_adj
    diff_adj = p10_adj - p01_adj
    se = math.sqrt(max(0.0, (p10_adj + p01_adj - diff_adj * diff_adj) / n_adj))
    z = 1.959963984540054
    ci_lo = max(-1.0, delta - z * se)
    ci_hi = min(1.0, delta + z * se)

    return {
        "n": n,
        "candidate_correct": cand_corr,
        "control_correct": ctrl_corr,
        "candidate_rate": round(float(cand_corr) / float(n), 6),
        "control_rate": round(float(ctrl_corr) / float(n), 6),
        "delta_rate": round(delta, 6),
        "paired_delta_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "discordant": disc,
        "p_two_sided": p_val,
    }


def holm_step_down_adjust(raw_p_values: Mapping[str, float]) -> dict[str, float]:
    """Apply Holm step-down familywise multiplicity correction across named hypotheses."""
    if not raw_p_values:
        return {}
    ordered = sorted(raw_p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(ordered):
        if not (0.0 <= raw_p <= 1.0) or not math.isfinite(raw_p):
            raise ValueError(f"Invalid p-value for {key}: {raw_p}")
        scaled = float(m - idx) * raw_p
        running_max = max(running_max, scaled)
        adjusted[key] = min(1.0, running_max)
    return adjusted


def bootstrap_document_perplexity_ci(
    doc_loglikelihoods: Sequence[float],
    doc_denominators: Sequence[int],
    *,
    num_resamples: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Compute corpus perplexity and nonparametric document-level bootstrap 95% CI."""
    if len(doc_loglikelihoods) != len(doc_denominators) or not doc_loglikelihoods:
        raise ValueError(
            "Document loglikelihoods and denominators must be non-empty and match"
        )
    if num_resamples < 100:
        raise ValueError("num_resamples must be >= 100")

    lls = np.asarray(doc_loglikelihoods, dtype=np.float64)
    den = np.asarray(doc_denominators, dtype=np.float64)
    valid = den > 0
    lls = lls[valid]
    den = den[valid]
    if lls.size == 0:
        raise ValueError("No non-empty documents in perplexity bootstrap")

    tot_ll = float(lls.sum())
    tot_den = float(den.sum())
    mean_nll = -tot_ll / tot_den
    point_ppl = math.exp(min(mean_nll, 50.0))
    point_bits = mean_nll / math.log(2.0)

    rng = np.random.default_rng(seed)
    n_docs = int(lls.size)
    idx = rng.integers(0, n_docs, size=(num_resamples, n_docs))
    boot_nll = -lls[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)
    boot_ppl = np.exp(np.minimum(boot_nll, 50.0))
    boot_bits = boot_nll / math.log(2.0)

    ppl_lo, ppl_hi = np.percentile(boot_ppl, [2.5, 97.5]).tolist()
    bits_lo, bits_hi = np.percentile(boot_bits, [2.5, 97.5]).tolist()
    return {
        "num_nonempty_docs": n_docs,
        "total_units": round(tot_den),
        "total_loglikelihood_nats": round(tot_ll, 4),
        "nll_per_unit": round(mean_nll, 6),
        "bits_per_unit": round(point_bits, 6),
        "bits_per_unit_ci95": [round(float(bits_lo), 6), round(float(bits_hi), 6)],
        "perplexity": round(point_ppl, 4),
        "perplexity_ci95": [round(float(ppl_lo), 4), round(float(ppl_hi), 4)],
        "bootstrap_resamples": num_resamples,
    }


def bootstrap_paired_perplexity_ratio_ci(
    candidate_lls: Sequence[float],
    candidate_denoms: Sequence[int],
    control_lls: Sequence[float],
    control_denoms: Sequence[int],
    *,
    num_resamples: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Bootstrap paired document-level byte/word perplexity ratio (ppl_candidate / ppl_control)."""
    if (
        not (
            len(candidate_lls)
            == len(candidate_denoms)
            == len(control_lls)
            == len(control_denoms)
        )
        or not candidate_lls
    ):
        raise ValueError(
            "Paired document vectors must be non-empty and match in length"
        )

    c_ll = np.asarray(candidate_lls, dtype=np.float64)
    c_dn = np.asarray(candidate_denoms, dtype=np.float64)
    r_ll = np.asarray(control_lls, dtype=np.float64)
    r_dn = np.asarray(control_denoms, dtype=np.float64)
    valid = (c_dn > 0) & (r_dn > 0)
    c_ll, c_dn, r_ll, r_dn = c_ll[valid], c_dn[valid], r_ll[valid], r_dn[valid]
    if c_ll.size == 0:
        raise ValueError("No jointly non-empty documents")

    c_nll = -float(c_ll.sum()) / float(c_dn.sum())
    r_nll = -float(r_ll.sum()) / float(r_dn.sum())
    delta_nll = c_nll - r_nll
    ratio = math.exp(max(-50.0, min(50.0, delta_nll)))

    rng = np.random.default_rng(seed)
    n_docs = int(c_ll.size)
    idx = rng.integers(0, n_docs, size=(num_resamples, n_docs))
    b_cnll = -c_ll[idx].sum(axis=1) / np.maximum(c_dn[idx].sum(axis=1), 1.0)
    b_rnll = -r_ll[idx].sum(axis=1) / np.maximum(r_dn[idx].sum(axis=1), 1.0)
    b_delta = b_cnll - b_rnll
    b_ratio = np.exp(np.clip(b_delta, -50.0, 50.0))

    d_lo, d_hi = np.percentile(b_delta, [2.5, 97.5]).tolist()
    r_lo, r_hi = np.percentile(b_ratio, [2.5, 97.5]).tolist()
    return {
        "num_paired_docs": n_docs,
        "candidate_nll_per_unit": round(c_nll, 6),
        "control_nll_per_unit": round(r_nll, 6),
        "delta_nll_per_unit": round(delta_nll, 6),
        "delta_nll_ci95": [round(float(d_lo), 6), round(float(d_hi), 6)],
        "perplexity_ratio_cand_over_ctrl": round(ratio, 6),
        "perplexity_ratio_ci95": [round(float(r_lo), 6), round(float(r_hi), 6)],
    }


def _unpack_bitstring(bitstring: str) -> list[int]:
    return [1 if ch == "1" else 0 for ch in bitstring.strip()]


def aggregate_stage2_statistical_summary(
    evidence_dir: Path,
    preregistration_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Aggregate all per-model Stage-2 receipts and compute Holm-corrected paired contrasts."""
    prereg = json.loads(preregistration_path.read_text(encoding="utf-8"))
    models_dir = evidence_dir / "models"
    receipts: dict[str, dict[str, Any]] = {}
    for p in sorted(models_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        receipts[str(rec["model_id"])] = rec

    binary_suites = (
        "arc_challenge",
        "arc_easy",
        "piqa",
        "hellaswag",
        "gsm8k",
        "variable_offset_induction_256",
        "open_ended_non_degenerate_64",
    )

    raw_p_family: dict[str, float] = {}
    contrast_records: dict[str, dict[str, Any]] = {}

    for c_spec in prereg["primary_hypothesis_contrasts"]:
        cid = str(c_spec["contrast_id"])
        cand_id = str(c_spec["candidate"])
        ctrl_id = str(c_spec["control"])
        if cand_id not in receipts or ctrl_id not in receipts:
            contrast_records[cid] = {
                "status": "SKIPPED_MISSING_MODEL",
                "candidate": cand_id,
                "control": ctrl_id,
            }
            continue

        cand_rec = receipts[cand_id]
        ctrl_rec = receipts[ctrl_id]
        per_task: dict[str, Any] = {}

        # Paired WikiText byte-perplexity document bootstrap
        wt_cand = cand_rec.get("wikitext_documents")
        wt_ctrl = ctrl_rec.get("wikitext_documents")
        if isinstance(wt_cand, dict) and isinstance(wt_ctrl, dict):
            per_task["wikitext_byte_perplexity"] = bootstrap_paired_perplexity_ratio_ci(
                wt_cand["doc_loglikelihoods"],
                wt_cand["doc_bytes"],
                wt_ctrl["doc_loglikelihoods"],
                wt_ctrl["doc_bytes"],
                num_resamples=int(
                    prereg["statistical_plan"]["wikitext_document_bootstrap_resamples"]
                ),
                seed=int(prereg["statistical_plan"]["wikitext_bootstrap_seed"]),
            )

        for t_name in binary_suites:
            c_bits_s = cand_rec.get("item_bitvectors", {}).get(t_name)
            r_bits_s = ctrl_rec.get("item_bitvectors", {}).get(t_name)
            if not isinstance(c_bits_s, str) or not isinstance(r_bits_s, str):
                continue
            if len(c_bits_s) != len(r_bits_s) or not c_bits_s:
                continue
            mc = exact_mcnemar_two_sided(
                _unpack_bitstring(c_bits_s), _unpack_bitstring(r_bits_s)
            )
            fkey = f"{cid}::{t_name}"
            raw_p_family[fkey] = float(mc["p_two_sided"])
            per_task[t_name] = mc

        contrast_records[cid] = {
            "status": "EVALUATED",
            "candidate": cand_id,
            "control": ctrl_id,
            "tasks": per_task,
        }

    holm_map = holm_step_down_adjust(raw_p_family)
    alpha = float(prereg["statistical_plan"]["familywise_alpha"])
    for cid, c_entry in contrast_records.items():
        if c_entry.get("status") != "EVALUATED":
            continue
        for t_name, t_entry in c_entry["tasks"].items():
            fkey = f"{cid}::{t_name}"
            if fkey in holm_map:
                hp = holm_map[fkey]
                t_entry["p_holm_familywise"] = hp
                t_entry["significant_holm_0p05_superior"] = bool(
                    hp < alpha and float(t_entry["delta_rate"]) > 0.0
                )

    summary = {
        "protocol_version": prereg["protocol_version"],
        "study_id": prereg["study_id"],
        "evaluated_model_count": len(receipts),
        "evaluated_models": sorted(receipts.keys()),
        "familywise_hypothesis_count": len(raw_p_family),
        "familywise_alpha": alpha,
        "primary_contrasts": contrast_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage-2 statistical analysis and Holm correction."
    )
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aggregate_stage2_statistical_summary(
        args.evidence_dir, args.preregistration, args.output
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
