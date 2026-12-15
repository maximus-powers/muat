"""Fixed design for study 0.6.0. No model or panel imports."""

import hashlib
import json
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.with_name("causal_subject_routing_v3")
HILL = HERE.with_name("multiblock_collateral_hillclimb_v2")
OLD = HERE.with_name("multiblock_editing_and_merging")
RESULTS = HERE / "results"
MANIFEST = RESULTS / "dev_5a_freeze_manifest.json"
RECEIPT = RESULTS / "unseal_5a_start_receipt.json"
STATE = ROOT / ".local_agent_state/overnight"
CACHE = STATE / "wave5a_hf_cache"
VERSION = "0.6.0"
PYTHIA = "EleutherAI/pythia-410m"
SMOL = "HuggingFaceTB/SmolLM2-360M"
MODELS = {
    PYTHIA: {
        "revision": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        "baseline": "EleutherAI/pythia-70m",
        "small_revision": "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
        "depth": 24,
        "ridge": 0.01,
    },
    SMOL: {
        "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        "baseline": "HuggingFaceTB/SmolLM2-135M",
        "small_revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "depth": 32,
        "ridge": 0.25,
    },
}
PREFIXES = [
    "",
    "In general, ",
    "Historical note: ",
    "Fact check: ",
    "According to records, ",
    "Summary: ",
]
RHOS = [1.0, 1.25]
LAMBDAS = [0.001, 0.01, 0.1]
COMPARISONS = {
    "pythia4": {
        "repo": PYTHIA,
        "late": [20, 21, 22, 23],
        "early": [list(range(i, i + 4)) for i in (2, 5, 8, 11, 14, 17, 19)]
        + [[6, 9, 12, 15]],
        "budget": "Four writes versus two at 70M. Capacity and write budget change together.",
    },
    "pythia2": {
        "repo": PYTHIA,
        "late": [14, 23],
        "early": [[14, 18]],
        "budget": "Two writes with shared first site. Map each 70M site by round(l * 23 / 5).",
    },
    "smol8": {
        "repo": SMOL,
        "late": list(range(24, 32)),
        "early": [list(range(i, i + 8)) for i in (2, 5, 8, 11, 15, 19, 23)]
        + [list(range(4, 20, 2))],
        "budget": "Eight writes at both scales.",
    },
}
CLOSED = {
    "study_version": VERSION,
    "evaluation_subjects_opened": False,
    "evaluation_anchors_opened": False,
    "evaluation_controls_opened": False,
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(path: Path, data: dict):
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() == raw:
        return
    with path.open("x") as stream:
        stream.write(raw)


def closed():
    if (
        not __debug__
        or RECEIPT.exists()
        or any(RESULTS.glob("eval_*"))
        or CACHE.exists()
    ):
        raise RuntimeError(
            "Require assertions, closed evaluation and empty private scratch"
        )


def candidates(key: str):
    yield from product(COMPARISONS[key]["early"], RHOS, LAMBDAS)


def feasible(row: dict) -> bool:
    return (
        row["loeo"] >= 0.50
        and row["anchor_ratio"] <= 1.20
        and row["preservation"] >= 0.85
        and row["control_rate"] <= 0.10
        and row["cross_rate"] <= 0.10
    )


def select(grid: list[dict]) -> dict:
    valid = [i for i, row in enumerate(grid) if feasible(row)]
    if not valid:
        return {"feasible": False, "decision": "HOLD"}

    def order(i):
        r = grid[i]
        return (
            r["para_count"],
            r["both_hit_subjects"],
            r["loeo"],
            r["sensitivity"],
            -r["anchor_ratio"],
            -r["route"][0],
        )

    return {"feasible": True, "decision": "FREEZE", "grid_index": max(valid, key=order)}
