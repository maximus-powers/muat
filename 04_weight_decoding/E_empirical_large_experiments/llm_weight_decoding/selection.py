"""Training-only leave-one-lineage-out direction selection and calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .calibration import oracle_bounds, rms_gain, row_losses, shared_gain, summarize
from .decoder import (
    GramBank,
    action_errors,
    anti_collapse_gate,
    coefficient_targets,
    cosine_matrix,
    fit_ridge_decoder,
    prediction_sq,
    subset_atoms,
    target_norms,
)

RAW_GRID = (0.001, 0.01, 0.1, 1.0)
RIDGE_GRID = (*RAW_GRID, 10.0, 100.0, 500.0)


def training_folds(train_idx, groups, atom_groups):
    """Yield fit indices, held row positions and surviving atom positions."""
    labels = [groups[i] for i in train_idx]
    if len(set(labels)) < 2:
        raise ValueError("inner CV needs at least two training lineage groups")
    if not set(atom_groups) <= set(labels):
        raise ValueError("dictionary contains non-training atoms")
    for held in sorted(set(labels)):
        fit = [i for i in train_idx if groups[i] != held]
        rows = [j for j, label in enumerate(labels) if label == held]
        keep = [k for k, label in enumerate(atom_groups) if label != held]
        yield fit, rows, keep


@torch.no_grad()
def oof_predictions(
    bank: GramBank,
    b_all: torch.Tensor,
    train_idx: list[int],
    groups: list[str],
    atom_groups: list[str],
    lam: float,
    target_mode: str,
    *,
    lineage_weighted: bool | None = None,
) -> torch.Tensor:
    """Zero-pad removed atoms so all OOF rows share the same Gram basis."""
    if len(atom_groups) != bank.G.shape[1]:
        raise ValueError("one lineage is required for each atom")
    alpha = bank.G.new_zeros((len(train_idx), *bank.G.shape[:2]))
    for fit, rows, keep in training_folds(train_idx, groups, atom_groups):
        if not keep:
            continue  # Empty matched roster predicts the zero edit for this fold.
        sub = subset_atoms(bank, keep)
        dec = fit_ridge_decoder(
            sub, b_all[fit], fit, lam=lam, groups=groups, target_mode=target_mode,
            lineage_weighted=lineage_weighted,
        )
        pred = dec(b_all[[train_idx[j] for j in rows]])
        for row, values in zip(rows, pred, strict=True):
            alpha[row][:, keep] = values
    return alpha


def _geometric_projection(sub: GramBank, out: list[int], rcond: float = 1e-10):
    """Equilibrate atoms before resolving each tensor's numerical span."""
    g = sub.G.double()
    g = 0.5 * (g + g.mT)
    h = sub.H[:, :, out].double()
    alpha = torch.zeros_like(h)
    ranks = []
    for gram, cross, coeff in zip(g, h, alpha, strict=True):
        diag = gram.diagonal()
        active = diag > 1e-30
        if not active.any():
            ranks.append(0)
            continue
        inv = diag[active].rsqrt()
        eq = gram[active][:, active] * inv[:, None] * inv[None, :]
        rhs = inv[:, None] * cross[active]
        values, vectors = torch.linalg.eigh(0.5 * (eq + eq.T))
        mask = values > rcond * max(float(values.max()), 0.0)
        ranks.append(int(mask.sum()))
        basis = vectors[:, mask]
        solution = basis @ ((basis.T @ rhs) / values[mask, None])
        coeff[active] = inv[:, None] * solution

    length_sq = (alpha * (g @ alpha)).sum((0, 1))
    inner = (alpha * h).sum((0, 1))
    true_sq = sub.T[:, out, out].double().sum(0).clamp_min(1e-300)
    residual = ((length_sq - 2 * inner + true_sq) / true_sq).clamp_min(0)
    cosine = inner / (length_sq.clamp_min(1e-300).sqrt() * true_sq.sqrt())
    return residual, cosine, ranks


@torch.no_grad()
def span_diagnostics(bank: GramBank, train_idx: list[int], groups: list[str]):
    """Separate decoder regularization from geometric span on training folds."""
    labels = [groups[i] for i in train_idx]
    results = [{"index": i} for i in train_idx]
    fold_ranks = {}
    for fit, rows, keep in training_folds(train_idx, groups, labels):
        out = [train_idx[j] for j in rows]
        sub = subset_atoms(bank, keep)
        proj = coefficient_targets(sub, out).permute(2, 0, 1)
        errors = action_errors(sub, proj, out, fit)["decoder"]
        cosines = cosine_matrix(sub, proj, out).diagonal()
        residual, cosine, ranks = _geometric_projection(sub, out)
        fold_ranks[labels[rows[0]]] = dict(zip(sub.names, ranks, strict=True))
        for j, row in enumerate(rows):
            results[row].update({
                "regularized_reconstruction_error": float(errors[j]),
                "regularized_cosine": float(cosines[j]),
                "geometric_span_residual": float(residual[j]),
                "geometric_max_cosine": float(cosine[j]),
                "numerical_rank": sum(ranks),
            })
    return {
        "rows": results,
        "numerical_rank_by_tensor": fold_ranks,
        **{
            key: summarize([row[key] for row in results], labels)
            for key in results[0] if key != "index"
        },
    }


def select_lambda(
    bank: GramBank,
    b_all: torch.Tensor,
    train_idx: list[int],
    groups: list[str],
    ridge: Sequence[float] = RIDGE_GRID,
    *,
    target_mode: str = "unit",
    atom_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Choose unit fits by calibrated loss and raw controls by original cosine."""
    labels = [groups[i] for i in train_idx]
    atoms = labels if atom_groups is None else atom_groups
    norms = target_norms(bank, train_idx)
    trials = []
    for lam in ridge:
        pred = oof_predictions(bank, b_all, train_idx, groups, atoms, lam, target_mode)
        lengths = prediction_sq(bank, pred).clamp_min(0).sqrt()
        ratios = (lengths / norms).tolist()
        cosines = cosine_matrix(bank, pred, train_idx).diagonal().tolist()
        direction = summarize(cosines, labels)
        gain = shared_gain(ratios, cosines, labels)
        loss = summarize(row_losses(ratios, cosines, gain), labels)
        trials.append({
            "lambda": lam,
            "mean_m_ii": direction["lineage_mean"],
            "per_group": direction["per_group"],
            "output_gain": gain,
            "rms_gain": rms_gain(lengths.tolist(), norms.tolist(), labels),
            "calibrated_error": loss["lineage_mean"],
            "oracle_bound": summarize(oracle_bounds(ratios, cosines), labels),
        })

    def rank(trial):
        primary = -trial["calibrated_error"] if target_mode == "unit" else 0.0
        return primary, trial["mean_m_ii"], trial["lambda"]

    best = max(trials, key=rank)
    return {
        **best,
        "target_mode": target_mode,
        "lineage_weighted": target_mode == "unit",
        "inner_cv_mean_m_ii": best["mean_m_ii"],
        "trials": trials,
    }


def choose_protected(selected: Mapping[str, Mapping[str, Any]]) -> str:
    """Pick the protected dictionary by the same training objective as ridge."""
    kinds = sorted(k for k in selected if k != "dense")
    if not kinds:
        raise ValueError("no protected dictionary to choose from")
    return max(kinds, key=lambda k: (
        -selected[k].get("calibrated_error", 0.0),
        selected[k]["inner_cv_mean_m_ii"], k,
    ))


def freeze_and_gate(
    bank: GramBank,
    b_all: torch.Tensor,
    train_idx: list[int],
    val_idx: list[int],
    groups: list[str],
    lam: float,
    *,
    output_gain: float | None = None,
    atoms: list[int] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Refit the chosen direction, freeze its training gain, then gate once."""
    use = bank if atoms is None else subset_atoms(bank, atoms)
    if output_gain is None:
        # The matched teacher roster needs its own fold predictions at fixed lam.
        labels = [groups[i] for i in train_idx]
        atom_groups = labels if atoms is None else [labels[k] for k in atoms]
        result = select_lambda(
            use, b_all, train_idx, groups, (lam,), atom_groups=atom_groups
        )
        output_gain = result["output_gain"]
    dec = fit_ridge_decoder(
        use, b_all[train_idx], train_idx, lam=lam, groups=groups,
        target_mode="unit", output_gain=output_gain,
    )
    gate = anti_collapse_gate(use, dec, b_all, train_idx=train_idx,
                              heldout_idx=val_idx, groups=groups, seed=seed)
    return {"decoder": dec, "gate": gate, "lambda": lam, "atoms": atoms,
            "output_gain": output_gain}
