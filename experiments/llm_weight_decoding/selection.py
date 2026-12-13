"""Train-only decoder selection, then one validation gate per frozen decoder.

Ridge `lambda` (per dictionary) and the single protected `tau` are chosen by
leave-one-lineage-group-out cross-validation inside the training split. Only
after that choice is frozen is each decoder fit on all training checkpoints
and its anti-collapse gate evaluated on validation checkpoints, exactly once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .decoder import (
    GramBank,
    anti_collapse_gate,
    fit_ridge_decoder,
    inner_cv_score,
    subset_atoms,
)


def select_lambda(
    bank: GramBank,
    b_all: torch.Tensor,
    train_idx: list[int],
    groups: list[str],
    ridge: Sequence[float],
) -> dict[str, Any]:
    """Best ridge value by inner CV; ties go to the larger penalty."""
    atom_groups = [groups[i] for i in train_idx]
    trials = [inner_cv_score(bank, b_all, train_idx, groups, atom_groups, lam)
              for lam in ridge]
    best = max(trials, key=lambda t: (t["mean_m_ii"], t["lambda"]))
    return {"lambda": best["lambda"], "inner_cv_mean_m_ii": best["mean_m_ii"],
            "trials": trials}


def choose_protected(selected: Mapping[str, Mapping[str, Any]]) -> str:
    """The protected dictionary with the best inner-CV score (train only)."""
    kinds = sorted(k for k in selected if k != "dense")
    if not kinds:
        raise ValueError("no protected dictionary to choose from")
    return max(kinds, key=lambda k: (selected[k]["inner_cv_mean_m_ii"], k))


def freeze_and_gate(
    bank: GramBank,
    b_all: torch.Tensor,
    train_idx: list[int],
    val_idx: list[int],
    groups: list[str],
    lam: float,
    *,
    atoms: list[int] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit on all training checkpoints at the frozen `lam`; gate on val once.

    `atoms` restricts the dictionary (for the matched-roster decoder that
    combines only the merge constituents).
    """
    use = bank if atoms is None else subset_atoms(bank, atoms)
    dec = fit_ridge_decoder(use, b_all[train_idx], train_idx, lam=lam)
    gate = anti_collapse_gate(use, dec, b_all, train_idx=train_idx,
                              heldout_idx=val_idx, groups=groups, seed=seed)
    return {"decoder": dec, "gate": gate, "lambda": lam, "atoms": atoms}
