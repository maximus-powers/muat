"""Subject-paired endpoints and the validation-only promotion rule."""

from statistics import fmean, median

import torch

from .chunkings import WIDTH
from .schedules import BUDGET, CYCLIC, GREEDY, JOINT_RIDGE, ORDER, matrix
from .splits import CFG, Record, rng


def group(rows: list[Record], regime: str, kind: str, name: str) -> list[Record]:
    subset = sorted(
        [
            r
            for r in rows
            if (r["regime"], r["chunking"], r["schedule"]) == (regime, kind, name)
        ],
        key=lambda r: r["subject"],
    )
    if len(subset) != 16 or len({r["subject"] for r in subset}) != 16:
        raise ValueError("Missing or duplicate subject")
    return subset


def difference(rows: list[Record], regime: str, kind: str) -> dict[str, float]:
    first = group(rows, regime, kind, GREEDY)
    last = group(rows, regime, kind, CYCLIC)
    if [r["subject"] for r in first] != [r["subject"] for r in last]:
        raise ValueError("Unpaired subjects")
    return {
        a["subject"]: b["target_mse"] - a["target_mse"]
        for a, b in zip(first, last, strict=True)
    }


def primary(rows: list[Record]) -> Record:
    specs = CFG["primary"]
    gen = rng(specs["seed"])
    diffs = difference(rows, "A", WIDTH)
    subjects = group(rows, "A", WIDTH, GREEDY)
    draws = []
    strata = {}
    for family in ("circuit", "composite"):
        values = torch.tensor(
            [diffs[r["subject"]] for r in subjects if r["family"] == family],
            dtype=torch.float64,
        )
        if len(values) != 8:
            raise ValueError("Invalid stratum")
        strata[family] = float(values.mean())
        draws.append(
            values[torch.randint(8, (specs["replicates"], 8), generator=gen)].mean(1)
        )
    interval = torch.quantile(
        torch.stack(draws).mean(0), torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    means = {
        name: fmean(r["target_mse"] for r in group(rows, "A", WIDTH, name))
        for name in (GREEDY, CYCLIC, JOINT_RIDGE, ORDER)
    }
    return {
        "means": means,
        "difference": fmean(strata.values()),
        "strata": strata,
        "interval": interval.tolist(),
        "pairs": diffs,
    }


def secondary(rows: list[Record]) -> Record:
    result = {}
    for regime in "AB":
        effects = {
            kind: fmean(difference(rows, regime, kind).values())
            for kind in CFG["secondary"]["eligible"]
        }
        result[regime] = {**effects, "equal_mean": fmean(effects.values())}
    return result


def cell_results(rows: list[Record]) -> list[Record]:
    result = []
    for cell in matrix():
        cohort = group(rows, cell["regime"], cell["chunking"], cell["schedule"])
        home = [r["home_regret"] for r in cohort if r["home_regret"]]
        metrics = {
            key: fmean(r[key] for r in cohort)
            for key in (
                "target_mse",
                "zero_delta",
                "shuffled_probe_readings",
                "same_task_competent_sibling_swap",
                "sibling_own_mse",
                "arbitrary_shuffle_mse",
                "drift",
                "realized_rank",
                "abstentions",
                "nonfinite",
            )
        }
        metrics.update(
            {
                key: median(r[key] for r in cohort)
                for key in ("synthesis_ms", "compiled_us", "inference_us")
            }
        )
        inventory = {
            k: cohort[0][k]
            for k in (
                "usable_delta_scalars",
                "stored_reads",
                "trainable_delta_scalars",
                "scaffold_scalars",
                "routing_key_scalars",
                "gate_scalars",
                "base_scalars",
                "full_callable_scalars",
                "serialized_bytes",
                "merged_callable_scalars",
                "merged_bytes",
                "synthesis_flops",
                "proposals",
                "gates",
                "solves",
                "linear_systems",
                "retained",
                "jacobians",
                "rescored",
                "local_maps",
            )
        }
        result.append(
            {
                **cell,
                **inventory,
                **metrics,
                "home_regret": [fmean(v) for v in zip(*home, strict=True)],
                "relative_mse": fmean(
                    r["target_mse"] / r["zero_delta"] for r in cohort
                ),
                "worst_drift": max(r["drift"] for r in cohort),
                "relabel_error": max(r["relabel_error"] for r in cohort),
            }
        )
    return result


def dominates(a: Record, b: Record) -> bool:
    axes = CFG["promotion"]["axes"]
    return all(a[k] <= b[k] for k in axes) and any(a[k] < b[k] for k in axes)


def promote(cells: list[Record]) -> Record:
    rule = CFG["promotion"]
    pairs = []
    for a in cells:
        if a["regime"] != "A":
            continue
        b = next(
            c
            for c in cells
            if c["regime"] == "B"
            and c["schedule"] == a["schedule"]
            and c["chunking"] == a["chunking"]
        )
        pair: Record = {"schedule": a["schedule"], "chunking": a["chunking"]}
        for key in rule["axes"]:
            pair[key] = fmean([a[key], b[key]])
        pair["drift"] = b["drift"]
        pair["relabel_error"] = max(a["relabel_error"], b["relabel_error"])
        pair["feasible"] = (
            all(
                c["relative_mse"] <= 1 - rule["min_relative_gain_each_regime"]
                and c["status"] != "duplicate_reduction"
                and c["nonfinite"] == 0
                for c in (a, b)
            )
            and b["worst_drift"] <= rule["max_subject_collateral_mse"]
            and pair["relabel_error"] <= rule["max_relabel_error"]
        )
        pairs.append(pair)
    frontier = [
        p
        for p in pairs
        if p["feasible"] and not any(c["feasible"] and dominates(c, p) for c in pairs)
    ]
    frontier.sort(key=lambda p: tuple(p[k] for k in rule["tie_break"]))
    selected = (
        frontier[: rule["max_candidates"]]
        if len(frontier) >= rule["min_candidates"]
        else []
    )
    return {
        "outcome": "selected" if selected else rule["fallback"],
        "selected": selected,
        "frontier": frontier,
        "pairs": pairs,
    }


def summarize(rows: list[Record]) -> Record:
    if any(not r["subject"].startswith("val/") for r in rows):
        raise ValueError("Only validation subjects can select candidates")
    cells = cell_results(rows)
    for cell in cells:
        cell["pareto"] = not any(
            c["regime"] == cell["regime"] and dominates(c, cell) for c in cells
        )
    extras = []
    for regime in "AB":
        for kind in CFG["secondary"]["eligible"] + ["flat_raster_slices"]:
            for name in (
                [BUDGET, ORDER, JOINT_RIDGE]
                if regime == "A" and kind == WIDTH
                else [BUDGET]
            ):
                cohort = group(rows, regime, kind, name)
                extras.append(
                    {
                        "regime": regime,
                        "chunking": kind,
                        "schedule": name,
                        "target_mse": fmean(r["target_mse"] for r in cohort),
                        "solves": cohort[0]["solves"],
                        "proposals": cohort[0]["proposals"],
                        "synthesis_ms": median(r["synthesis_ms"] for r in cohort),
                        "synthesis_flops": cohort[0]["synthesis_flops"],
                    }
                )
    return {
        "primary": primary(rows),
        "secondary": secondary(rows),
        "promotion": promote(cells),
        "cells": cells,
        "cost_controls": extras,
    }
