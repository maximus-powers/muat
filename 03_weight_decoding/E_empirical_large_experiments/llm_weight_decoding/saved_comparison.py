"""Compare frozen raw fits with the development evidence archived in 0.1.0."""

from __future__ import annotations

import math

from .saved_artifacts import dictionary_name

TOLERANCE = 1e-10


def _summary(diffs):
    values = list(diffs)
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("missing or non-finite baseline difference")
    maximum = max(values)
    return {"max_abs_diff": maximum, "within_tolerance": maximum <= TOLERANCE}


def _compare_selection(current, reference):
    rows = []
    for now, old in zip(current["trials"], reference["trials"], strict=True):
        same_groups = now["per_group"].keys() == old["per_group"].keys()
        if now["lambda"] != old["lambda"] or not same_groups:
            raise ValueError("baseline ridge grid or lineage mismatch")
        errors = {
            k: abs(value - old["per_group"][k])
            for k, value in now["per_group"].items()
        }
        mean = abs(now["mean_m_ii"] - old["mean_m_ii"])
        rows.append({
            "lambda": now["lambda"], "mean_m_ii_abs_diff": mean,
            "per_group_abs_diff": errors, **_summary([mean, *errors.values()]),
        })
    penalty = abs(current["lambda"] - reference["lambda"])
    score = abs(current["inner_cv_mean_m_ii"] - reference["inner_cv_mean_m_ii"])
    return {
        "lambda": current["lambda"], "baseline_lambda": reference["lambda"],
        "lambda_abs_diff": penalty, "inner_cv_mean_m_ii_abs_diff": score,
        "trials": rows,
        **_summary([penalty, score, *(r["max_abs_diff"] for r in rows)]),
    }


def _compare_val(raw, gate):
    if gate is None:
        return {"status": "unavailable_in_baseline_report"}
    old = gate["heldout"]
    matrix = _summary(
        abs(a - b) for row, ref in zip(raw["m"], old["m"], strict=True)
        for a, b in zip(row, ref, strict=True)
    )
    error = abs(raw["action_error"]["row_mean"] - old["action_error"]["decoder"])
    return {
        "status": "compared", "m": matrix, "action_error": _summary([error]),
        **_summary([matrix["max_abs_diff"], error]),
    }


def compare_baseline(report: dict, baseline: dict) -> dict:
    selections = {
        dictionary_name(k): v for k, v in baseline["inner_cv_selection"].items()
    }
    gates = {
        dictionary_name(k.removeprefix("decoded_")): v
        for k, v in baseline["gates"].items()
        if k == "decoded_dense" or k.startswith("decoded_protected_tau")
    }
    results = {}
    for kind, current in report["raw_inner_cv_selection"].items():
        if kind not in selections:
            results[kind] = {"status": "unavailable_in_baseline_report"}
            continue
        raw = report["factorial_ablation"][kind]["val"]["raw_unscaled"]
        cv = _compare_selection(current, selections[kind])
        val = _compare_val(raw, gates.get(kind))
        results[kind] = {
            "inner_cv": cv, "val": val,
            **_summary([cv["max_abs_diff"], val.get("max_abs_diff", 0.0)]),
        }
    return {
        "tolerance": TOLERANCE, "dictionaries": results,
        **_summary(v["max_abs_diff"] for v in results.values() if "max_abs_diff" in v),
    }
