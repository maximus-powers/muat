"""Deterministic Gram-space regression, projection and calibration witnesses."""

from __future__ import annotations

import json
from math import isclose

import torch

from llm_weight_decoding import decoder as dc
from llm_weight_decoding.calibration import lineage_weights, row_losses, shared_gain
from llm_weight_decoding.diagnostics import factorial_report
from llm_weight_decoding.selection import (
    RAW_GRID,
    RIDGE_GRID,
    choose_protected,
    oof_predictions,
    select_lambda,
    span_diagnostics,
)
from llm_weight_decoding.smoke import synthetic_bank


def _bank(atoms, targets):
    e = torch.tensor(atoms, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    return dc.GramBank(["x"], (e @ e.T)[None], (e @ y.T)[None], (y @ y.T)[None])


def test_atom_rescaling_cancels_but_unit_targets_rotate_the_prediction():
    y = [[1, 0], [0, 100], [1, 1]]
    raw = _bank(y[:2], y)
    normalized_atoms = _bank([[1, 0], [0, 1]], y)
    train = [0, 1]
    # Disable the numerical stabilizer for an exact change-of-basis witness.
    for bank, atoms in [(raw, y[:2]), (normalized_atoms, [[1, 0], [0, 1]])]:
        projected = dc.coefficient_targets(bank, train, eps_rel=0)[0].T
        restored = projected @ torch.tensor(atoms, dtype=torch.float64)
        torch.testing.assert_close(restored, torch.tensor(y[:2], dtype=torch.float64))

    b = torch.eye(2, dtype=torch.float64)
    query = b.sum(0, keepdim=True)

    def matrix(mode):
        dec = dc.fit_ridge_decoder(
            normalized_atoms, b, train, groups=["a", "b"], target_mode=mode
        )
        return dc.cosine_matrix(normalized_atoms, dec(query), [0, 1, 2])

    before, after = matrix("raw"), matrix("unit")
    assert before[0, 0] < 0.011 and after[0, 0] > 0.7
    assert before[0, 2] < 0.72 and after[0, 2] > 0.999999


def test_global_unit_norm_and_weighted_dual_equal_explicit_primal():
    bank, b, groups = synthetic_bank(n=12, p=4)
    groups[1] = groups[2] = groups[0]
    train = [5, 1, 2, 0, 4, 3]
    lam = 0.7
    dec = dc.fit_ridge_decoder(
        bank, b[train], train, lam=lam, target_mode="unit", groups=groups,
        output_gain=2.5,
    )
    assert "output_gain" in dict(dec.named_buffers())
    assert torch.count_nonzero(dec(torch.zeros_like(b))) == 0
    z = dec.scale(b[train])
    weights = torch.tensor([1.5, 0.5, 0.5, 0.5, 1.5, 1.5], dtype=z.dtype)
    gram = z.T @ torch.diag(weights) @ z + lam * torch.eye(4, dtype=z.dtype)
    primal = torch.linalg.solve(gram, z.T @ torch.diag(weights))
    dual = dc.ridge_dual(z, lam, weights)
    torch.testing.assert_close(dual.T, primal, atol=1e-10, rtol=0)
    norms = bank.T.sum(0).diagonal()[train].sqrt()
    y = dc.coefficient_targets(bank, train) / norms
    torch.testing.assert_close(dec.A, y @ primal.T, atol=1e-10, rtol=0)


def test_training_oof_identity_optimality_and_all_held_atoms_removed():
    bank, b, groups = synthetic_bank(n=20, p=3)
    train = [2, 5, 4, 6, 0, 1, 3, 7, 8, 9]
    groups[1] = groups[0]
    labels = [groups[i] for i in train]
    # The synthetic bank's atoms are ordered independently of the target rows.
    atoms = groups[:10]
    alpha = oof_predictions(bank, b, train, groups, atoms, 0.1, "unit")
    for row, held in enumerate(labels):
        removed = [k for k, label in enumerate(atoms) if label == held]
        assert torch.count_nonzero(alpha[row][:, removed]) == 0
    r = dc.prediction_sq(bank, alpha).sqrt() / dc.target_norms(bank, train)
    c = dc.cosine_matrix(bank, alpha, train).diagonal()
    gain = shared_gain(r.tolist(), c.tolist(), labels)
    assert gain > 0
    weights = torch.tensor(lineage_weights(labels), dtype=r.dtype)

    def loss(s):
        errors = dc.action_errors(bank, s * alpha, train, train)["decoder"]
        values = row_losses(r.tolist(), c.tolist(), s)
        analytic = torch.tensor(values, dtype=r.dtype)
        torch.testing.assert_close(errors, analytic, atol=1e-12, rtol=0)
        assert abs(float(weights @ errors - weights @ analytic)) < 1e-12
        return float(weights @ errors)

    assert loss(gain) < min(loss(0), loss(0.9 * gain), loss(1.1 * gain))


def test_fold_span_is_exact_for_in_span_and_orthogonal_targets():
    y = [[1, 0], [2, 0], [0, 1]]
    bank = _bank(y, y)
    result = span_diagnostics(bank, [0, 1, 2], ["a", "b", "c"])
    for row, residual in zip(result["rows"], [0, 0, 1], strict=True):
        assert abs(row["geometric_span_residual"] - residual) < 1e-12
        assert abs(row["geometric_max_cosine"] - (1 - residual)) < 1e-12
    # Removing both collinear atoms together leaves only the orthogonal axis.
    result = span_diagnostics(bank, [0, 1, 2], ["a", "a", "c"])
    assert result["geometric_span_residual"]["lineage_mean"] == 1


def test_zero_gain_explicitly_fails_both_nonzero_checks():
    bank, b, groups = synthetic_bank(n=12)
    train, val = list(range(6)), list(range(6, 12))
    dec = dc.fit_ridge_decoder(bank, b[train], train, output_gain=0)
    report = dc.anti_collapse_gate(
        bank, dec, b, train_idx=train, heldout_idx=val, groups=groups
    )
    assert torch.count_nonzero(dec(b)) == 0
    for split in ["in_sample", "heldout"]:
        assert report["checks"][split + "_nonzero_edit"] is False
        assert report[split]["action_error"]["decoder"] == 1
    assert not report["passed"]


def test_frozen_choices_ignore_poisoned_heldout_norms_and_features():
    bank, b, groups = synthetic_bank(n=16, p=3)
    train = list(range(8))
    val = list(range(8, 14))
    raw = select_lambda(bank, b, train, groups, RAW_GRID, target_mode="raw")
    unit = select_lambda(bank, b, train, groups)
    assert len(unit["trials"]) == len(RIDGE_GRID) == 7
    assert unit["calibrated_error"] == min(
        t["calibrated_error"] for t in unit["trials"]
    )
    assert raw["mean_m_ii"] == max(t["mean_m_ii"] for t in raw["trials"])
    assert raw["output_gain"] > 0
    report = factorial_report(bank, b, train, val, groups, raw, unit)
    json.dumps(report, allow_nan=False)
    for split in ("training_lolo", "val"):
        data = report[split]
        assert data["raw_scale_max_abs_delta_m"] == 0
        assert data["raw_unscaled"]["m"] == data["raw_calibrated"]["m"]
        assert data["unit_direction_only"]["m"] == data["unit_calibrated"]["m"]
        assert data["delta_m_vs_raw"]["frobenius"] > 0
        assert len(data["delta_m_vs_raw"]["per_lineage_diagonal"]) == len(
            data["indices"]
        )
    assert "oracle_bound" not in report["val"]
    assert "dictionary_span" not in report["val"]
    oof = report["training_lolo"]
    assert isclose(
        oof["unit_calibrated"]["action_error"]["lineage_mean"],
        unit["calibrated_error"], abs_tol=1e-12,
    )
    b[8:] = float("nan")
    bank.T[:, 8:, :] = bank.T[:, :, 8:] = float("nan")
    bank.H[:, :, 8:] = float("nan")
    assert select_lambda(bank, b, train, groups) == unit


def test_protected_selection_prefers_calibrated_loss():
    candidates = {
        "dense": {"calibrated_error": 0, "inner_cv_mean_m_ii": 1},
        "protected_tau1.0": {"calibrated_error": 0.98, "inner_cv_mean_m_ii": 0.8},
        "protected_tau0.1": {"calibrated_error": 0.90, "inner_cv_mean_m_ii": 0.5},
    }
    assert choose_protected(candidates) == "protected_tau0.1"


def test_equilibration_preserves_small_in_span_atom():
    y = [[100000, 0], [0, 1], [0, 1]]
    report = span_diagnostics(_bank(y, y), [0, 1, 2], ["a", "b", "c"])
    row = report["rows"][2]
    assert isclose(row["regularized_reconstruction_error"], 0.961169, abs_tol=1e-6)
    assert row["geometric_span_residual"] < 1e-12
    assert abs(row["geometric_max_cosine"] - 1) < 1e-12
    assert row["numerical_rank"] == 2


def test_fixed_contrasts_separate_equal_norm_targets_from_group_weights():
    y = [[2, 0], [2, 0], [0, 2], [2, 0], [0, 2], [2, 0], [0, 2]]
    train = list(range(5))
    groups = ["a", "a", "b", "c", "d", "e", "f"]
    bank = _bank(y[:5], y)
    b = torch.ones((len(y), 1), dtype=torch.float64)
    raw = select_lambda(bank, b, train, groups, RAW_GRID, target_mode="raw")
    unit = select_lambda(bank, b, train, groups)
    report = factorial_report(bank, b, train, [5, 6], groups, raw, unit)
    for split in ("training_lolo", "val"):
        contrasts = report[split]["single_factor_attribution"]
        assert set(contrasts) == {"0.01", "0.1", "1.0", "10.0"}
        for trial in contrasts.values():
            assert trial["target_norm_only_unweighted"]["max_abs"] < 1e-12
            assert trial["target_norm_only_lineage_weighted"]["max_abs"] < 1e-12
            assert trial["lineage_weight_only_unit_target"]["max_abs"] > 0.01
