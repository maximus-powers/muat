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


STAGE1_OVERLAPPING_WIKITEXT2_SIGNATURES: tuple[dict[str, Any], ...] = (
    {
        "expected_doc_id": 1,
        "title": "Du Fu",
        "doc_bytes": 24540,
        "doc_words": 4751,
        "stage1_passage_indices": [0, 1, 2, 3, 4, 5, 6, 7],
    },
    {
        "expected_doc_id": 2,
        "title": "Kiss You (One Direction song)",
        "doc_bytes": 12300,
        "doc_words": 2434,
        "stage1_passage_indices": [8, 9, 10],
    },
)


def identify_stage1_overlapping_wikitext_docs(
    doc_bytes: Sequence[int],
    doc_words: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Programmatically identify the 2 Stage-1 overlapping documents in 62-doc WikiText-2 test vectors."""
    if len(doc_bytes) != 62:
        raise ValueError(f"Expected 62 WikiText-2 test documents, got {len(doc_bytes)}")
    if doc_words is not None and len(doc_words) != 62:
        raise ValueError(
            f"Expected 62 WikiText-2 word denominators, got {len(doc_words)}"
        )

    matched_indices: list[int] = []
    matched_records: list[dict[str, Any]] = []
    for sig in STAGE1_OVERLAPPING_WIKITEXT2_SIGNATURES:
        target_b = int(sig["doc_bytes"])
        target_w = int(sig["doc_words"])
        hits = [
            idx
            for idx, b_val in enumerate(doc_bytes)
            if int(b_val) == target_b
            and (doc_words is None or int(doc_words[idx]) == target_w)
        ]
        if len(hits) != 1:
            raise ValueError(
                f"Expected unique WikiText-2 overlap match for {sig['title']} "
                f"(bytes={target_b}, words={target_w}), found indices={hits}"
            )
        doc_idx = hits[0]
        matched_indices.append(doc_idx)
        matched_records.append(
            {
                "doc_id": doc_idx,
                "title": sig["title"],
                "doc_bytes": int(doc_bytes[doc_idx]),
                "doc_words": int(doc_words[doc_idx])
                if doc_words is not None
                else target_w,
                "stage1_passage_count": len(sig["stage1_passage_indices"]),
                "stage1_passage_indices": list(sig["stage1_passage_indices"]),
            }
        )

    overlap_set = set(matched_indices)
    disjoint_indices = [idx for idx in range(62) if idx not in overlap_set]
    total_bytes = sum(int(x) for x in doc_bytes)
    overlap_bytes = sum(int(doc_bytes[i]) for i in matched_indices)
    disjoint_bytes = sum(int(doc_bytes[i]) for i in disjoint_indices)
    return {
        "total_doc_count": 62,
        "overlapping_doc_count": len(matched_indices),
        "disjoint_unseen_doc_count": len(disjoint_indices),
        "overlapping_doc_indices": sorted(matched_indices),
        "disjoint_unseen_doc_indices": disjoint_indices,
        "overlapping_documents": matched_records,
        "total_62doc_bytes": total_bytes,
        "overlapping_2doc_bytes": overlap_bytes,
        "disjoint_60doc_bytes": disjoint_bytes,
        "overlapping_byte_fraction": round(
            float(overlap_bytes) / float(total_bytes), 6
        ),
        "disjoint_unseen_byte_fraction": round(
            float(disjoint_bytes) / float(total_bytes), 6
        ),
    }


def compute_wikitext_60doc_disjoint_sensitivity(
    receipts: Mapping[str, Mapping[str, Any]],
    contrast_specs: Sequence[Mapping[str, Any]],
    *,
    num_resamples: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Compute strictly unseen 60-document WikiText-2 metrics and paired bootstrap ratios alongside 62-doc scores."""
    if not receipts:
        raise ValueError("receipts must be non-empty")

    first_wt = next(iter(receipts.values()))["wikitext_documents"]
    overlap_info = identify_stage1_overlapping_wikitext_docs(
        first_wt["doc_bytes"], first_wt.get("doc_words")
    )
    keep_idx: list[int] = overlap_info["disjoint_unseen_doc_indices"]
    drop_idx: list[int] = overlap_info["overlapping_doc_indices"]

    per_model: dict[str, dict[str, Any]] = {}
    disjoint_lls_by_model: dict[str, list[float]] = {}
    disjoint_bytes_by_model: dict[str, list[int]] = {}

    for mid in sorted(receipts.keys()):
        wt = receipts[mid]["wikitext_documents"]
        info_m = identify_stage1_overlapping_wikitext_docs(
            wt["doc_bytes"], wt.get("doc_words")
        )
        if info_m["overlapping_doc_indices"] != drop_idx:
            raise ValueError(f"Inconsistent WikiText-2 document ordering in {mid}")
        lls_62 = [float(x) for x in wt["doc_loglikelihoods"]]
        bytes_62 = [int(x) for x in wt["doc_bytes"]]
        words_62 = [int(x) for x in wt["doc_words"]]

        lls_60 = [lls_62[i] for i in keep_idx]
        bytes_60 = [bytes_62[i] for i in keep_idx]
        words_60 = [words_62[i] for i in keep_idx]
        disjoint_lls_by_model[mid] = lls_60
        disjoint_bytes_by_model[mid] = bytes_60

        boot_62_byte = bootstrap_document_perplexity_ci(
            lls_62, bytes_62, num_resamples=num_resamples, seed=seed
        )
        boot_60_byte = bootstrap_document_perplexity_ci(
            lls_60, bytes_60, num_resamples=num_resamples, seed=seed
        )
        boot_60_word = bootstrap_document_perplexity_ci(
            lls_60, words_60, num_resamples=num_resamples, seed=seed
        )

        lls_2 = [lls_62[i] for i in drop_idx]
        bytes_2 = [bytes_62[i] for i in drop_idx]
        overlap_2doc_byte_ppl = math.exp(-sum(lls_2) / float(sum(bytes_2)))

        per_model[mid] = {
            "full_62doc_byte_perplexity": boot_62_byte["perplexity"],
            "full_62doc_byte_perplexity_ci95": boot_62_byte["perplexity_ci95"],
            "disjoint_60doc_byte_perplexity": boot_60_byte["perplexity"],
            "disjoint_60doc_byte_perplexity_ci95": boot_60_byte["perplexity_ci95"],
            "disjoint_60doc_bits_per_byte": boot_60_byte["bits_per_unit"],
            "disjoint_60doc_bits_per_byte_ci95": boot_60_byte["bits_per_unit_ci95"],
            "disjoint_60doc_word_perplexity": boot_60_word["perplexity"],
            "disjoint_60doc_word_perplexity_ci95": boot_60_word["perplexity_ci95"],
            "overlapping_2doc_byte_perplexity": round(overlap_2doc_byte_ppl, 4),
            "delta_byte_ppl_60doc_minus_62doc": round(
                float(boot_60_byte["perplexity"]) - float(boot_62_byte["perplexity"]),
                4,
            ),
            "disjoint_60doc_total_loglikelihood_nats": boot_60_byte[
                "total_loglikelihood_nats"
            ],
            "disjoint_60doc_total_bytes": boot_60_byte["total_units"],
        }

    per_contrast: dict[str, dict[str, Any]] = {}
    for c_spec in contrast_specs:
        cid = str(c_spec["contrast_id"])
        cand_id = str(c_spec["candidate"])
        ctrl_id = str(c_spec["control"])
        if cand_id not in receipts or ctrl_id not in receipts:
            continue
        wt_cand_62 = receipts[cand_id]["wikitext_documents"]
        wt_ctrl_62 = receipts[ctrl_id]["wikitext_documents"]
        ratio_62 = bootstrap_paired_perplexity_ratio_ci(
            wt_cand_62["doc_loglikelihoods"],
            wt_cand_62["doc_bytes"],
            wt_ctrl_62["doc_loglikelihoods"],
            wt_ctrl_62["doc_bytes"],
            num_resamples=num_resamples,
            seed=seed,
        )
        ratio_60 = bootstrap_paired_perplexity_ratio_ci(
            disjoint_lls_by_model[cand_id],
            disjoint_bytes_by_model[cand_id],
            disjoint_lls_by_model[ctrl_id],
            disjoint_bytes_by_model[ctrl_id],
            num_resamples=num_resamples,
            seed=seed,
        )
        per_contrast[cid] = {
            "candidate": cand_id,
            "control": ctrl_id,
            "family": str(c_spec.get("family", "primary_preregistered")),
            "direction": str(c_spec.get("direction", "candidate_superior_to_control")),
            "full_62doc": ratio_62,
            "disjoint_60doc": ratio_60,
            "delta_ratio_60doc_minus_62doc": round(
                float(ratio_60["perplexity_ratio_cand_over_ctrl"])
                - float(ratio_62["perplexity_ratio_cand_over_ctrl"]),
                6,
            ),
        }

    return {
        "study_id": "zero_gradient_circuit_synthesis_and_seams",
        "bootstrap_resamples": num_resamples,
        "bootstrap_seed": seed,
        "overlap_audit": overlap_info,
        "models": per_model,
        "contrasts": per_contrast,
    }


def aggregate_stage2_statistical_summary(
    evidence_dir: Path,
    preregistration_path: Path,
    output_path: Path,
    *,
    sensitivity_output_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate per-model Stage-2 receipts, 60-doc disjoint WikiText sensitivity, and dual-family Holm tests."""
    prereg = json.loads(preregistration_path.read_text(encoding="utf-8"))
    initial_rel = prereg.get("initial_preregistration_archive")
    if isinstance(initial_rel, str):
        init_path = preregistration_path.parent.parent / initial_rel
        if init_path.is_file():
            init_doc = json.loads(init_path.read_text(encoding="utf-8"))
            init_pairs = [
                (c["contrast_id"], c["candidate"], c["control"])
                for c in init_doc["primary_hypothesis_contrasts"]
            ]
            cur_primary_pairs = [
                (c["contrast_id"], c["candidate"], c["control"])
                for c in prereg["primary_preregistered_contrasts"]
            ]
            if init_pairs != cur_primary_pairs:
                raise ValueError(
                    "primary_preregistered_contrasts does not match archived initial preregistration dea2dae0"
                )

    models_dir = evidence_dir / "models"
    receipts: dict[str, dict[str, Any]] = {}
    for p in sorted(models_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        receipts[str(rec["model_id"])] = rec

    # Load unconfounded twin-swap exchangeable bigram induction bitvectors if present.
    exch_path = evidence_dir / "exchangeable_bigram_induction_receipt.json"
    exch_models: dict[str, dict[str, Any]] = {}
    if exch_path.is_file():
        exch_doc = json.loads(exch_path.read_text(encoding="utf-8"))
        exch_models = dict(exch_doc.get("models", {}))

    primary_specs: list[dict[str, Any]] = list(
        prereg["primary_preregistered_contrasts"]
    )
    amended_specs: list[dict[str, Any]] = list(prereg["amended_exploratory_contrasts"])
    all_specs: list[dict[str, Any]] = primary_specs + amended_specs
    primary_ids = {str(c["contrast_id"]) for c in primary_specs}

    num_boot = int(prereg["statistical_plan"]["wikitext_document_bootstrap_resamples"])
    boot_seed = int(prereg["statistical_plan"]["wikitext_bootstrap_seed"])
    wikitext_sensitivity = compute_wikitext_60doc_disjoint_sensitivity(
        receipts, all_specs, num_resamples=num_boot, seed=boot_seed
    )
    sens_out = (
        sensitivity_output_path
        if sensitivity_output_path is not None
        else (evidence_dir / "wikitext_60doc_disjoint_sensitivity.json")
    )
    sens_out.parent.mkdir(parents=True, exist_ok=True)
    sens_out.write_text(
        json.dumps(wikitext_sensitivity, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    unconfounded_binary_suites: tuple[str, ...] = (
        "arc_challenge",
        "arc_easy",
        "piqa",
        "hellaswag",
        "gsm8k",
        "exchangeable_bigram_induction_256",
        "open_ended_non_degenerate_64",
    )

    raw_p_strict_primary: dict[str, float] = {}
    raw_p_reconciled_all: dict[str, float] = {}
    raw_p_legacy_confounded_primary: dict[str, float] = {}
    contrast_records: dict[str, dict[str, Any]] = {}

    def _get_model_bitstring(mid: str, suite_name: str) -> str | None:
        if suite_name == "exchangeable_bigram_induction_256":
            entry = exch_models.get(mid)
            if isinstance(entry, dict):
                bv = entry.get("target_hit_bitstring")
                return str(bv) if isinstance(bv, str) else None
            return None
        if suite_name == "induction_positional_confounded_256":
            bv_old = (
                receipts[mid]
                .get("item_bitvectors", {})
                .get("variable_offset_induction_256")
            )
            return str(bv_old) if isinstance(bv_old, str) else None
        bv_std = receipts[mid].get("item_bitvectors", {}).get(suite_name)
        return str(bv_std) if isinstance(bv_std, str) else None

    for c_spec in all_specs:
        cid = str(c_spec["contrast_id"])
        cand_id = str(c_spec["candidate"])
        ctrl_id = str(c_spec["control"])
        family = str(c_spec.get("family", "primary_preregistered"))
        direction = str(c_spec.get("direction", "candidate_superior_to_control"))
        if cand_id not in receipts or ctrl_id not in receipts:
            contrast_records[cid] = {
                "status": "SKIPPED_MISSING_MODEL",
                "candidate": cand_id,
                "control": ctrl_id,
                "family": family,
                "direction": direction,
            }
            continue

        per_task: dict[str, Any] = {}
        sens_c = wikitext_sensitivity["contrasts"][cid]
        per_task["wikitext_byte_perplexity"] = sens_c["full_62doc"]
        per_task["wikitext_60doc_disjoint_byte_perplexity"] = sens_c["disjoint_60doc"]

        for t_name in unconfounded_binary_suites:
            c_bits_s = _get_model_bitstring(cand_id, t_name)
            r_bits_s = _get_model_bitstring(ctrl_id, t_name)
            if not isinstance(c_bits_s, str) or not isinstance(r_bits_s, str):
                continue
            if len(c_bits_s) != len(r_bits_s) or not c_bits_s:
                continue
            mc = exact_mcnemar_two_sided(
                _unpack_bitstring(c_bits_s), _unpack_bitstring(r_bits_s)
            )
            fkey = f"{cid}::{t_name}"
            raw_p_reconciled_all[fkey] = float(mc["p_two_sided"])
            if cid in primary_ids:
                raw_p_strict_primary[fkey] = float(mc["p_two_sided"])
                if t_name != "exchangeable_bigram_induction_256":
                    raw_p_legacy_confounded_primary[fkey] = float(mc["p_two_sided"])
            per_task[t_name] = mc

        # Also preserve disclosed position-confounded diagnostic McNemar table separately.
        c_conf = _get_model_bitstring(cand_id, "induction_positional_confounded_256")
        r_conf = _get_model_bitstring(ctrl_id, "induction_positional_confounded_256")
        if (
            isinstance(c_conf, str)
            and isinstance(r_conf, str)
            and len(c_conf) == len(r_conf) > 0
        ):
            mc_conf = exact_mcnemar_two_sided(
                _unpack_bitstring(c_conf), _unpack_bitstring(r_conf)
            )
            mc_conf["diagnostic_status"] = "position_confounded_diagnostic"
            per_task["induction_positional_confounded_256"] = mc_conf
            if cid in primary_ids:
                raw_p_legacy_confounded_primary[
                    f"{cid}::induction_positional_confounded_256"
                ] = float(mc_conf["p_two_sided"])

        contrast_records[cid] = {
            "status": "EVALUATED",
            "candidate": cand_id,
            "control": ctrl_id,
            "family": family,
            "direction": direction,
            "tasks": per_task,
        }

    holm_strict_primary = holm_step_down_adjust(raw_p_strict_primary)
    holm_reconciled_all = holm_step_down_adjust(raw_p_reconciled_all)
    holm_legacy_confounded = holm_step_down_adjust(raw_p_legacy_confounded_primary)
    alpha = float(prereg["statistical_plan"]["familywise_alpha"])

    for cid, c_entry in contrast_records.items():
        if c_entry.get("status") != "EVALUATED":
            continue
        is_sup_dir = c_entry.get("direction") == "candidate_superior_to_control"
        for t_name, t_entry in c_entry["tasks"].items():
            fkey = f"{cid}::{t_name}"
            if fkey in holm_reconciled_all:
                hp_all = holm_reconciled_all[fkey]
                t_entry["p_holm_reconciled_family"] = hp_all
                t_entry["significant_holm_0p05_reconciled_superior"] = bool(
                    is_sup_dir and hp_all < alpha and float(t_entry["delta_rate"]) > 0.0
                )
            if fkey in holm_strict_primary:
                hp_pri = holm_strict_primary[fkey]
                t_entry["p_holm_strict_primary_family"] = hp_pri
                t_entry["significant_holm_0p05_strict_primary_superior"] = bool(
                    is_sup_dir and hp_pri < alpha and float(t_entry["delta_rate"]) > 0.0
                )
            else:
                t_entry["p_holm_strict_primary_family"] = None
                t_entry["significant_holm_0p05_strict_primary_superior"] = None
            if fkey in holm_legacy_confounded:
                t_entry["p_holm_legacy_dea2dae0_confounded_family"] = (
                    holm_legacy_confounded[fkey]
                )

    primary_contrast_ids = [str(c["contrast_id"]) for c in primary_specs]
    amended_contrast_ids = [str(c["contrast_id"]) for c in amended_specs]

    summary = {
        "protocol_version": prereg["protocol_version"],
        "study_id": prereg["study_id"],
        "initial_preregistration_commit": prereg.get("initial_preregistration_commit"),
        "initial_preregistration_sha256": prereg.get("initial_preregistration_sha256"),
        "evaluated_model_count": len(receipts),
        "evaluated_models": sorted(receipts.keys()),
        "familywise_alpha": alpha,
        "primary_preregistered_contrast_ids": primary_contrast_ids,
        "amended_exploratory_contrast_ids": amended_contrast_ids,
        "reconciled_contrast_ids": primary_contrast_ids + amended_contrast_ids,
        "strict_primary_family_hypothesis_count": len(raw_p_strict_primary),
        "reconciled_family_hypothesis_count": len(raw_p_reconciled_all),
        "legacy_dea2dae0_confounded_family_hypothesis_count": len(
            raw_p_legacy_confounded_primary
        ),
        "wikitext_60doc_disjoint_overview": {
            "overlapping_doc_indices": wikitext_sensitivity["overlap_audit"][
                "overlapping_doc_indices"
            ],
            "overlapping_documents": wikitext_sensitivity["overlap_audit"][
                "overlapping_documents"
            ],
            "disjoint_unseen_doc_count": wikitext_sensitivity["overlap_audit"][
                "disjoint_unseen_doc_count"
            ],
            "disjoint_60doc_bytes": wikitext_sensitivity["overlap_audit"][
                "disjoint_60doc_bytes"
            ],
            "sensitivity_receipt": "evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json",
        },
        "primary_preregistered_contrasts": {
            cid: contrast_records[cid] for cid in primary_contrast_ids
        },
        "amended_exploratory_contrasts": {
            cid: contrast_records[cid] for cid in amended_contrast_ids
        },
        "all_reconciled_contrasts": contrast_records,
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
