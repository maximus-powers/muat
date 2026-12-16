"""Summarize the complete grid and estimate an inverse-power cost frontier."""

from __future__ import annotations

import json
from importlib import import_module
from typing import Any

import numpy as np

from integrity import write
from protocol import ARMS, BUDGETS, RANKS, RECEIVERS, ROOT

Record = dict[str, Any]
RESULTS = ROOT / "results"


def load(name: str, arm: int, n: int, r: int) -> Record:
    row: Record = json.loads((RESULTS / f"{name}_{arm}_{n}_{r}.json").read_text())
    if row["arm"] != ARMS[arm] or not 0 < row["ratio"] <= 1.01:
        raise ValueError(row["key"])
    return row


def surface() -> list[Record]:
    return [load("small", 3, n, r) for n in BUDGETS for r in RANKS]


def selection(grid: list[Record]) -> str:
    eligible = [
        row
        for row in grid
        if row["branches"] >= 16384 and row["rank"] >= 64 and row["ratio"] <= 1.01
    ]
    best = min(eligible, key=lambda row: (row["kl"], row["branches"], row["rank"]))
    return str(best["key"])


def frontier(grid: list[Record]) -> Record:
    optimize = import_module("scipy.optimize")
    p = np.array([row["branches"] for row in grid], dtype=float)
    r = np.array([row["rank"] for row in grid], dtype=float)
    y = np.array([row["kl"] for row in grid])
    candidates = []
    for a in range(1, 41):
        for b in range(1, 41):
            matrix = np.stack(
                (np.ones(len(p)), (p / 256) ** (-a / 20), (r / 4) ** (-b / 20)), axis=1
            )
            coefs, error = optimize.nnls(matrix, y)
            candidates.append((float(error), a / 20, b / 20, *map(float, coefs)))
    error, alpha, beta, floor, left, right = min(candidates)
    ridge = left < 1e-12 or right < 1e-12
    best = {}
    for cost in sorted({int(a * b) for a in BUDGETS for b in RANKS}):
        options = [
            (floor + left * (n / 256) ** (-alpha) + right * (k / 4) ** (-beta), n, k)
            for n in BUDGETS
            for k in RANKS
            if n * k <= cost
        ]
        loss, n, k = min(options)
        best[str(cost)] = {"branches": n, "rank": k, "predicted_kl": loss}
    return {
        "floor": floor,
        "probe_coefficient": left,
        "rank_coefficient": right,
        "alpha": alpha if left > 1e-12 else None,
        "beta": beta if right > 1e-12 else None,
        "interior_identified": not ridge,
        "rmse": error / len(grid) ** 0.5,
        "discrete_frontier": best,
        "small_bank_high_rank_kl_difference": grid[3]["kl"] - grid[2]["kl"],
        "large_bank_low_rank_kl_difference": grid[-4]["kl"] - grid[-2]["kl"],
    }


def summarize() -> None:
    grid = surface()
    ladder = [
        load(name, j, *((256, 32) if j == 0 else (0, 0) if j == 5 else (16384, 64)))
        for name in RECEIVERS
        for j in range(len(ARMS))
    ]
    curve = frontier(grid)
    write(RESULTS / "frontier.json", curve)
    print(selection(grid), curve)
    lines = []
    for heading, rows in (
        ("Validation ladder", ladder),
        ("SmolLM2 native surface", grid),
    ):
        lines.extend(
            [
                f"## {heading}",
                "",
                "| Family | Method | Branches | Rank | KL | Correct of 192 | Anchor ratio |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            lines.append(
                f"| {row['family']} | {row['arm']} | {row['branches']} | {row['rank']} | {row['kl']:.8f} | {round(row['accuracy'] * 192)} | {row['ratio']:.8f} |"
            )
        lines.append("")
    (RESULTS / "validation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    summarize()
