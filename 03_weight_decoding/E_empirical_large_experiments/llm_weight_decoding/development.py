"""Shared training selection, routed teachers and development-only diagnostics."""

from __future__ import annotations

from .decoder import routed_target_behavior, simplex_least_squares
from .diagnostics import factorial_report
from .selection import (
    RAW_GRID,
    RIDGE_GRID,
    choose_protected,
    freeze_and_gate,
    select_lambda,
)

DOMAINS = ("code", "math", "knowledge", "chat")


def domain_dims(n_probe):
    return {
        d: list(range(k * n_probe, (k + 1) * n_probe))
        for k, d in enumerate(DOMAINS)
    }


def evaluate_development(
    banks, b_all, pool, tr, val, groups, *, ridge=RIDGE_GRID, seed=0,
    gate_all=False,
):
    """Select on training folds. Optionally gate every available bank for replay."""
    dims = domain_dims(b_all.shape[1] // len(DOMAINS))

    def domain_mean(i: int, d: str) -> float:
        return float(b_all[i, dims[d]].mean())

    selected = {k: select_lambda(b, b_all, tr, groups, ridge)
                for k, b in banks.items()}
    raw = {
        k: select_lambda(b, b_all, tr, groups, RAW_GRID, target_mode="raw")
        for k, b in banks.items()
    }
    protected = choose_protected(selected)
    decoded_kinds = ("dense", protected)
    gated = tuple(banks) if gate_all else decoded_kinds
    fits = {k: freeze_and_gate(banks[k], b_all, tr, val, groups,
                               selected[k]["lambda"], seed=seed,
                               output_gain=selected[k]["output_gain"])
            for k in gated}

    # Routed target and constituents (training checkpoints only).
    teacher = {
        d: max(range(len(tr)), key=lambda k, d=d: domain_mean(tr[k], d))
        for d in DOMAINS
    }
    b_star = routed_target_behavior(b_all[tr], dims, teacher)
    w_star = simplex_least_squares(b_all[tr].T, b_star)
    con_atoms = sorted(set(teacher.values()))
    constituents = sorted({pool[tr[k]] for k in con_atoms})
    fits_con = {k: freeze_and_gate(banks[k], b_all, tr, val, groups,
                                   selected[k]["lambda"], atoms=con_atoms,
                                   seed=seed)
                for k in gated}
    gate_ok = {}
    for k in gated:
        gate_ok[f"decoded_{k}"] = bool(fits[k]["gate"]["passed"])
        gate_ok[f"decoded_{k}_refined"] = bool(fits[k]["gate"]["passed"])
        gate_ok[f"decoded_teachers_{k}"] = bool(fits_con[k]["gate"]["passed"])

    report = {
        "version": "0.2.1",
        "development_split_role": "development_reused_after_v0_1_diagnosis",
        "inner_cv_selection": selected,
        "raw_inner_cv_selection": raw,
        "factorial_ablation": {
            k: factorial_report(b, b_all, tr, val, groups, raw[k], selected[k])
            for k, b in banks.items()
        },
        "teacher_gains": {k: fits_con[k]["output_gain"] for k in gated},
        "decoded_kinds": decoded_kinds,
        "gates": {f"decoded_{k}": fits[k]["gate"] for k in gated}
        | {f"decoded_teachers_{k}": fits_con[k]["gate"] for k in gated},
        "gate_passed": gate_ok,
        "teachers": {d: pool[tr[k]] for d, k in teacher.items()},
        "w_star": w_star.tolist(), "constituents": constituents,
    }
    context = {
        "fits": fits, "fits_con": fits_con, "decoded_kinds": decoded_kinds,
        "b_star": b_star, "w_star": w_star, "teacher": teacher,
        "con_atoms": con_atoms, "constituents": constituents,
        "gate_ok": gate_ok,
    }
    return report, context
