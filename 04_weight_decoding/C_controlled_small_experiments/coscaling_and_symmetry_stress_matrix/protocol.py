"""Content commitments and checks that never construct a scoring teacher."""

import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import scipy  # type: ignore[import-untyped]
import torch
from weight_decoding import regression  # type: ignore[import-untyped]

from analysis import (
    FIXED,
    PER_PROBE,
    PER_RANK,
    allocations,
    cost,
    fit,
    forecast,
    frontier,
)
from circuits import GAUGES
from decoder import BUDGETS, METHODS, RANKS
from run_study import RESULTS, ROOT, write

STATE = Path("/Users/max/muat/.local_agent_state/refinement_state")
NAME = "coscaling_and_symmetry_stress_matrix"
LOCK = STATE / "unseal_claims" / (NAME + ".lock")
OUTPUT = STATE / NAME
MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def sealed() -> None:
    if (
        LOCK.exists()
        or LOCK.is_symlink()
        or (OUTPUT / "unseal_start_receipt.json").exists()
    ):
        raise RuntimeError("Scoring claim already present")


def runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ridge_dual_sha256": digest(Path(regression.__file__)),
    }


def verify_sums(path: Path) -> None:
    for line in path.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(path.parent / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")


def surface() -> list[float]:
    with (RESULTS / "validation.csv").open() as f:
        data = {
            (int(row["probes"]), int(row["rank"])): float(row["mse"])
            for row in csv.DictReader(f)
            if row["method"] == METHODS[0] and row["gauge"] == GAUGES[0]
        }
    return [data[p, r] for p in BUDGETS for r in RANKS]


def audit(split: str, count: int) -> dict[str, float]:
    with (RESULTS / f"{split}.csv").open() as f:
        summary = list(csv.DictReader(f))
    keys = ("gauge", "method", "probes", "rank")
    expected = {
        (g, m, str(p), str(r))
        for g in GAUGES
        for m in METHODS
        for p in BUDGETS
        for r in RANKS
    }
    if (
        len(summary) != len(expected)
        or {tuple(row[k] for k in keys) for row in summary} != expected
    ):
        raise ValueError("Invalid design")
    fields = list(summary[0])[4:]
    totals: list[dict[str, list[float]]] = [{k: [] for k in fields} for row in summary]
    with (RESULTS / f"{split}_teachers.csv").open() as f:
        n = 0
        for n, row in enumerate(csv.DictReader(f), 1):
            i = (n - 1) % len(summary)
            if int(row["index"]) != (n - 1) // len(summary) or any(
                row[k] != summary[i][k] for k in keys
            ):
                raise ValueError("Pairing mismatch")
            for k in fields:
                v = float(row[k])
                if not math.isfinite(v):
                    raise ValueError("Nonfinite observation")
                totals[i][k].append(v)
            for metric in ("mse", "kl"):
                parts = sum(
                    float(row[f"{metric}_{term}"])
                    for term in ("floor", "rep", "obs", "sel")
                )
                if abs(parts - float(row[metric])) > 1e-11:
                    raise ValueError("Decomposition mismatch")
        if n != count * len(summary):
            raise ValueError("Missing observations")
    for row, total in zip(summary, totals, strict=True):
        for k, samples in total.items():
            if float(row[k]) != (
                max(samples) if k.endswith("_max") else sum(samples) / count
            ):
                raise ValueError("Aggregate mismatch")
    maxima = {
        k: max(
            float(row[k])
            for row in summary
            if row["method"] in (METHODS[0], METHODS[3])
        )
        for k in ("teacher_max", "decoder_max")
    }
    if max(maxima.values()) >= 1e-11:
        raise ArithmeticError(maxima)
    return maxima


def check_seeds() -> None:
    expected = {271828: 80, **dict.fromkeys(range(2000, 2032), 1)}
    for first, count in ((1000, 32), (3000, 16)):
        for seed in range(first, first + count):
            expected.update(
                {
                    seed: 2 if first == 1000 else 1,
                    seed + 100: 8,
                    seed + 200: 1,
                    seed + 300: 4,
                }
            )
    with (RESULTS / "seed_counts.csv").open() as f:
        observed = [(int(row["seed"]), int(row["calls"])) for row in csv.DictReader(f)]
    if observed != sorted(expected.items()):
        raise ValueError("Unexpected random stream usage")


def verify() -> dict[str, Any]:
    sealed()
    check_seeds()
    verify_sums(ROOT / "SHA256SUMS")
    verify_sums(SCORER / "SHA256SUMS_STAGE2")
    binding = json.loads(BINDING.read_text())
    if binding != make_binding():
        raise ValueError("Binding mismatch")
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    for key, n in (("development", 32), ("validation", 16)):
        if manifest["drift"][key] != audit(key, n):
            raise ValueError("Gauge audit mismatch")
    law = fit(surface())
    if not all(
        math.isclose(value, manifest["law"][key], rel_tol=1e-7, abs_tol=1e-10)
        for key, value in law.items()
    ):
        raise ValueError("Validation fit mismatch")
    if manifest["arms"] != json.loads(json.dumps(allocations(law))):
        raise ValueError("Allocation mismatch")
    return manifest


def make_binding() -> dict[str, Any]:
    return {
        "manifest_sha256": digest(MANIFEST),
        "development_sums_sha256": digest(ROOT / "SHA256SUMS"),
        "scorer_sha256": digest(SCORER / "evaluate_heldout.py"),
        "lock": str(LOCK),
        "runtime": runtime(),
    }


def sums(path: Path, files: list[Path]) -> None:
    path.write_text(
        "".join(f"{digest(p)}  {p.relative_to(path.parent)}\n" for p in sorted(files))
    )


def freeze() -> None:
    sealed()
    law = fit(surface())
    arms = allocations(law)
    check_seeds()
    primary = cost(*arms["optimal"][0][:2])
    budgets = sorted({primary, *(cost(p, r) for p in BUDGETS for r in RANKS)})
    write(
        RESULTS / "validation_frontier.csv",
        [
            {
                "flops": c,
                "continuous_probes": p,
                "continuous_rank": r,
                "predicted_mse": forecast(law, p, r),
            }
            for c in budgets
            for p, r in [frontier(law, c)]
        ],
    )
    save(
        MANIFEST,
        {
            "stage": 1,
            "scoring": "sealed",
            "runtime": runtime(),
            "teachers": {"development": 32, "validation": 16, "heldout": 32},
            "evaluation_queries": {
                "development": 512,
                "validation": 1024,
                "heldout": 4096,
            },
            "seed_ranges": {
                "development": [1000, 1031],
                "validation": [3000, 3015],
                "training_probe": [2000, 2031],
            },
            "probes": BUDGETS,
            "ranks": RANKS,
            "gauges": GAUGES,
            "methods": METHODS,
            "law": law,
            "arms": arms,
            "flops": {
                "fixed": FIXED,
                "per_probe": PER_PROBE,
                "per_rank": PER_RANK,
                "primary": primary,
            },
            "drift": {
                k: audit(k, n) for k, n in (("development", 32), ("validation", 16))
            },
            "contrasts": {
                "A": "Canonical coupled MSE at optimum minus equal mean of the two iso-cost controls",
                "B": "Combined gauge coupled minus raw MSE at optimal allocation",
                "alpha_each": 0.0125,
                "draws": 10000,
                "seed": 17893,
                "decision": "one-sided percentile upper bound below zero",
                "unit": "teacher",
            },
            "claim": str(LOCK),
            "files": {p.name: digest(p) for p in sorted(RESULTS.glob("*.csv"))},
        },
    )
    sums(
        ROOT / "SHA256SUMS",
        [
            *ROOT.glob("*.py"),
            ROOT / "README.md",
            ROOT / "pytest.ini",
            MANIFEST,
            *RESULTS.glob("*.csv"),
        ],
    )
    save(BINDING, make_binding())
    sums(
        SCORER / "SHA256SUMS_STAGE2",
        [*SCORER.glob("*.py"), SCORER / "README.md", BINDING],
    )


if __name__ == "__main__":
    freeze()
