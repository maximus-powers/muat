"""Frozen splits, assignments and study records. No accelerator dependencies."""

import json
import math
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

SEED = 20260413
CIFAR_REVISION = "aadb3af77e9048adbea6b47c21a81e47dd092ae5"
PYTHIA_REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"


@dataclass(frozen=True)
class VisionPlan:
    seen: tuple[int, ...]
    unseen: tuple[int, ...]
    probes: tuple[int, ...]
    tasks: tuple[tuple[int, ...], ...]


def vision_plan(fine: Sequence[int], coarse: Sequence[int]) -> VisionPlan:
    rng = random.Random(SEED)
    groups: list[set[int]] = [set() for _ in range(20)]
    for label, group in zip(fine, coarse, strict=True):
        groups[group].add(label)
    unseen = tuple(rng.choice(sorted(group)) for group in groups)
    seen = tuple(sorted(set(fine) - set(unseen)))
    if len(seen) != 80 or any(len(group) != 5 for group in groups):
        raise ValueError("Expected 20 disjoint five-class groups")
    # Exclude even unlabeled held-out examples from the probe bank.
    rows: list[list[int]] = [[] for _ in groups]
    for i, label in enumerate(fine):
        if label in seen:
            rows[coarse[i]].append(i)
    bank = [
        index
        for i, row in enumerate(rows)
        for index in rng.sample(row, 12 + int(i < 16))
    ]
    rng.shuffle(bank)
    tasks: list[tuple[int, ...]] = []
    while len(tasks) < 48:
        task = tuple(rng.sample(seen if len(tasks) < 40 else unseen, 10))
        if all(set(task) != set(previous) for previous in tasks):
            tasks.append(task)
    return VisionPlan(seen, unseen, tuple(bank), tuple(tasks))


def assignments(matrix: list[list[float]]) -> dict:
    """Rows are evaluation tasks, columns are sources of behavioral codes."""
    n = len(matrix)
    rng = random.Random(SEED)

    def score(order: Sequence[int]) -> float:
        return math.fsum(matrix[i][j] for i, j in enumerate(order)) / n

    observed = score(range(n))
    exact = sum(score(p) >= observed - 1e-12 for p in permutations(range(n)))
    draws = sum(
        score(rng.sample(range(n), n)) >= observed - 1e-12 for _ in range(10_000)
    )
    return {
        "matrix": matrix,
        "matched": observed,
        "cyclic": score([*range(1, n), 0]),
        "assignments": math.factorial(n),
        "exact_p": exact / math.factorial(n),
        "monte_carlo_p_10000": (draws + 1) / 10001,
    }


def paired_family_assignments(matrix: list[list[float]]) -> dict:
    """Whole-base permutation test preserving (+c, reflect_c) slot pairs."""
    n = len(matrix)
    if n < 2 or n % 2 != 0 or any(len(row) != n for row in matrix):
        raise ValueError("Expected an even square assignment matrix")
    families = n // 2
    reduced = [
        [
            (matrix[2 * i][2 * j] + matrix[2 * i + 1][2 * j + 1]) / 2.0
            for j in range(families)
        ]
        for i in range(families)
    ]
    return assignments(reduced)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        json.dump(data, file, allow_nan=False, indent=2)
    os.replace(file.name, path)


def scaling_table(vision: dict | None, language: dict | None) -> list[dict]:
    """Unmeasured historical quantities remain null."""
    rows = [
        {
            "target": "CNN3 (11.3K nominal, SANE 0.2.0)",
            "parameters": 10853,
            "decoded": 10853,
            "decoder_ratio": 202539421 / 10853,
            "peak_mb": None,
            "ms_per_forward": None,
            "accuracy": 0.2249,
            "delta_over_constant": 0.2249 - 0.1000,
            "source": "sane/README.md, CIFAR-10 CNN functional reconstruction",
        }
    ]
    if vision:
        rows.append(vision["scaling"])
    if language:
        rows.extend(result["scaling"] for result in language["ranks"].values())
    return rows
