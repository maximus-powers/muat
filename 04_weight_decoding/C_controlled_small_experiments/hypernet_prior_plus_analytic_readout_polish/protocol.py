"""Frozen data and compute accounting, usable with the standard library."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
LOCK = Path(
    "/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/hypernet_prior_plus_analytic_readout_polish.lock"
)
RAW = "Raw-Hypernet-0Step"
MEAN = "Mean-Response"
SHUFFLE = "Shuffled-Response"
STEPS = (1, 4, 16, 64)
SCRATCH = (*STEPS, 256)
POOLS = ("shared", "disjoint")
CONDITIONS = ("conditioned", "Random-Feature-Analytic-Readout", "mean-nonlinear")
QUERIES = 512
FREE = 16_106_127_360
DRAWS = 10000
SEED = 85113
ALPHA = 0.05 / 2
Row = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj: object) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n"


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def arm(pool: str, sweeps: int, condition: str = CONDITIONS[0]) -> str:
    method = (
        "Analytic-Readout-Polish-0Grad"
        if not sweeps
        else f"Coupled-Block-Backfit-Polish-0Grad-{sweeps}"
    )
    return f"{condition}/{pool}/{method}"


def replay_arm(k: int) -> str:
    return f"Functional-Replay-Polish-{k}Step"


def scratch_arm(k: int) -> str:
    return f"Scratch-AdamW-{k}Step"


def costs() -> dict[str, int]:
    d, t, layers, width = 8, 4, 2, 64
    generated = 2 * width * (32 * t * d + width + layers * 7 * d * d)
    sequence = 2 * layers * t * (7 * d * d + 2 * t * d)
    # Four ridge candidates each recompute both products, solve and gate.
    candidate = 4 * (32 * t) * d * d + round(8 * d**3 / 3) + 8 * sequence
    result = dict.fromkeys((RAW, MEAN, SHUFFLE), generated)
    for condition in CONDITIONS:
        for pool in POOLS:
            for sweeps in range(4):
                result[arm(pool, sweeps, condition)] = (
                    generated * (2 if condition == CONDITIONS[2] else 1)
                    + 8 * sequence
                    + max(1, 4 * sweeps) * (32 * sequence + 4 * candidate)
                )
    for k in STEPS:
        result[replay_arm(k)] = generated + k * 3 * 64 * sequence
    for k in SCRATCH:
        result[scratch_arm(k)] = k * 3 * 64 * sequence
    return result


def roster(heldout: bool) -> list[tuple[str, int, int, int]]:
    seen = [(i, j) for i in range(4) for j in range(4) if i != j]
    rows = [
        ("seen", *seen[(i + 4) % 12], (3000 if heldout else 2000) + i)
        for i in range(16)
    ]
    if heldout:
        rows.extend(("unseen", i % 4, i % 4, 3016 + i) for i in range(16))
    return rows
