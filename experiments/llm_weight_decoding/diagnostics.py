"""Separate changes to the action direction from changes to its magnitude."""

from __future__ import annotations

import torch

from .calibration import oracle_bounds, summarize
from .decoder import (
    action_errors,
    cosine_matrix,
    fit_ridge_decoder,
    prediction_sq,
    target_norms,
)
from .selection import oof_predictions, span_diagnostics


def delta_m_vs_raw(unit, raw, labels):
    delta = unit - raw
    summary = summarize(delta.diagonal().tolist(), labels)
    return {
        "mean_m_ii": summary["row_mean"],
        "lineage_mean_m_ii": summary["lineage_mean"],
        "frobenius": float(torch.linalg.matrix_norm(delta)),
        "max_abs": float(delta.abs().max()),
        "per_lineage_diagonal": summary["per_group"],
    }


def _variant(bank, alpha, m, idx, train, labels, gain, lam):
    scaled = gain * alpha
    errors = action_errors(bank, scaled, idx, train)["decoder"]
    # Positive gains cancel analytically. Check the independently recomputed
    # matrix before reporting the canonical direction without roundoff drift.
    actual = cosine_matrix(bank, scaled, idx)
    if gain > 0:
        torch.testing.assert_close(actual, m, atol=1e-10, rtol=1e-10)
    else:
        m = actual
    diag = summarize(m.diagonal().tolist(), labels)
    return {
        "lambda": lam,
        "output_gain": gain,
        "action_error": summarize(errors.tolist(), labels),
        "mean_m_ii": diag["row_mean"],
        "lineage_mean_m_ii": diag["lineage_mean"],
        "per_lineage_diagonal": diag["per_group"],
        "m": m.tolist(),
        "max_abs_recomputation_error": float((actual - m).abs().max()),
    }


def _split_report(bank, predictions, idx, train, groups, selections, *, training):
    labels = [groups[i] for i in idx]
    matrices = {
        mode: cosine_matrix(bank, alpha, idx) for mode, alpha in predictions.items()
    }
    out = {
        "indices": idx,
        "lineages": labels,
        "delta_m_vs_raw": delta_m_vs_raw(matrices["unit"], matrices["raw"], labels),
    }
    for mode, alpha in predictions.items():
        choice = selections[mode]
        base = "raw_unscaled" if mode == "raw" else "unit_direction_only"
        restore = 1.0 if mode == "raw" else choice["rms_gain"]
        gains = {base: restore, mode + "_calibrated": choice["output_gain"]}
        for name, gain in gains.items():
            out[name] = _variant(
                bank, alpha, matrices[mode], idx, train, labels, gain, choice["lambda"]
            )
        if training:
            norms = target_norms(bank, train)
            ratios = prediction_sq(bank, alpha).clamp_min(0).sqrt() / norms
            cosines = matrices[mode].diagonal().tolist()
            bounds = oracle_bounds(ratios.tolist(), cosines)
            out.setdefault("oracle_bound", {})[mode] = {
                **summarize(bounds, labels),
                "rows": bounds,
                "unscaled_norm_ratios": ratios.tolist(),
                "unscaled_cosines": cosines,
            }
    if selections["raw"]["output_gain"] > 0:
        raw = out["raw_unscaled"]["m"]
        calibrated = out["raw_calibrated"]["m"]
        out["raw_scale_max_abs_delta_m"] = max(
            abs(a - b) for x, y in zip(raw, calibrated, strict=True)
            for a, b in zip(x, y, strict=True)
        )
    else:
        out["raw_scale_max_abs_delta_m"] = None
    return out


def _fixed_contrasts(bank, b_all, train, val, groups):
    """Compare directions at the same penalty, dictionary and unit gain."""
    labels = [groups[i] for i in train]
    dev_labels = [groups[i] for i in val]
    oof, dev = {}, {}
    for lam in (0.01, 0.1, 1.0, 10.0):
        train_m, val_m = {}, {}
        for mode in ("raw", "unit"):
            for weighted in (False, True):
                args = dict(lam=lam, target_mode=mode, lineage_weighted=weighted)
                alpha = oof_predictions(bank, b_all, train, groups, labels, **args)
                dec = fit_ridge_decoder(
                    bank, b_all[train], train, groups=groups, **args
                )
                train_m[mode, weighted] = cosine_matrix(bank, alpha, train)
                val_m[mode, weighted] = cosine_matrix(bank, dec(b_all[val]), val)
        for result, matrices, names in (
            (oof, train_m, labels), (dev, val_m, dev_labels)
        ):
            result[str(lam)] = {
                "target_norm_only_unweighted": delta_m_vs_raw(
                    matrices["unit", False], matrices["raw", False], names
                ),
                "target_norm_only_lineage_weighted": delta_m_vs_raw(
                    matrices["unit", True], matrices["raw", True], names
                ),
                "lineage_weight_only_unit_target": delta_m_vs_raw(
                    matrices["unit", True], matrices["unit", False], names
                ),
            }
    return oof, dev


@torch.no_grad()
def factorial_report(bank, b_all, train, val, groups, raw, unit):
    """Evaluate four frozen variants. Development rows never enter calibration."""
    selections = {"raw": raw, "unit": unit}
    labels = [groups[i] for i in train]
    oof, dev = {}, {}
    for mode, choice in selections.items():
        lam = choice["lambda"]
        oof[mode] = oof_predictions(bank, b_all, train, groups, labels, lam, mode)
        dec = fit_ridge_decoder(
            bank, b_all[train], train, lam=lam, groups=groups, target_mode=mode
        )
        dev[mode] = dec(b_all[val])
    training = _split_report(bank, oof, train, train, groups, selections, training=True)
    training["dictionary_span"] = span_diagnostics(bank, train, groups)
    validation = _split_report(
        bank, dev, val, train, groups, selections, training=False
    )
    key = "single_factor_attribution"
    training[key], validation[key] = _fixed_contrasts(bank, b_all, train, val, groups)
    return {"training_lolo": training, "val": validation}
