"""Verify paired observations before replaying the frozen, weight-free estimators."""

from __future__ import annotations

import json
import math
from importlib import import_module
from pathlib import Path
from statistics import fmean

from ._paired_pins import (
    BAKEOFF,
    BAKEOFF_REPORT,
    BOUNDARY,
    EXPERTS,
    FUSION,
    NONLINEAR,
    PINS,
    POLISH,
)
from .frontier import BINDING, DRAWS, MANIFEST, STAGE, checksum_list
from .replay import Record, check, digest, read, study_imports

VECTORS = "heldout_paired_vectors.json"
SUMMARY = "heldout_summary.json"
REPORT = "heldout_report.md"
RECEIPT = "heldout_receipt.json"
EVALUATOR = STAGE / "evaluate_heldout.py"


def verify_records(root: Path, path: Path) -> Record:
    """Both lists commit to source bytes, including the manifest and binding."""
    folder = root / path
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing required study: {path.name}")
    pins = PINS[path]
    stage = folder / STAGE
    dev = checksum_list(folder / "SHA256SUMS", folder, pins.development)
    scorer = checksum_list(
        stage / "SHA256SUMS_STAGE2",
        folder if path in (FUSION, BAKEOFF) else stage,
        pins.scorer,
    )
    results = folder / "results"
    manifest = digest(folder / MANIFEST)
    binding = digest(folder / BINDING)
    evaluator = digest(folder / EVALUATOR)
    frozen = read(folder / MANIFEST)
    bound = read(folder / BINDING)
    receipt = read(results / RECEIPT)
    outputs = {name: digest(results / name) for name in (VECTORS, SUMMARY, REPORT)}
    if path == FUSION:
        check(
            bound["files"],
            {str(MANIFEST): manifest, str(EVALUATOR): evaluator},
            "fusion binding",
        )
        check(receipt["binding"], binding, "fusion receipt")
        linked = receipt["files"]
    elif path == BAKEOFF:
        check(
            bound,
            {
                "claim": receipt["claim"],
                "development": dev["sha256"],
                "manifest": manifest,
                "evaluator": evaluator,
            },
            "bakeoff binding",
        )
        check(receipt["binding"], binding, "bakeoff receipt")
        check(receipt["winner"], frozen["winner"], "bakeoff selection")
        check(frozen["protocol"], digest(folder / "protocol.json"), "bakeoff protocol")
        check(sorted(receipt["files"]), sorted([VECTORS, SUMMARY]), "bakeoff files")
        linked = {**receipt["files"], REPORT: BAKEOFF_REPORT}
    else:
        dev_key, manifest_key = (
            ("development_sha256", "freeze_sha256")
            if path == EXPERTS
            else ("development_sums_sha256", "manifest_sha256")
        )
        check(bound[dev_key], dev["sha256"], "development list")
        check(bound[manifest_key], manifest, "binding manifest")
        check(bound["scorer_sha256"], evaluator, "bound evaluator")
        claim = receipt["claim"] if path in (POLISH, EXPERTS) else receipt
        check(claim["binding_sha256"], binding, "receipt binding")
        if path in (BOUNDARY, POLISH):
            check(receipt["manifest_sha256"], manifest, "receipt manifest")
        if path == BOUNDARY:
            check(receipt["scorer_sha256"], evaluator, "receipt evaluator")
        if path == EXPERTS:
            check(bound["selection"], frozen["selection"], "dense and routed choices")
        if path == NONLINEAR:
            check(receipt["state_sha256"], frozen["state_sha256"], "receipt state")
        linked = receipt[
            {
                BOUNDARY: "sha256",
                POLISH: "artifacts",
                EXPERTS: "hashes",
                NONLINEAR: "outputs",
            }[path]
        ]
    check(outputs, linked, f"{path.name} receipt")
    check(digest(results / RECEIPT), pins.receipt, RECEIPT)
    return {
        "SHA256SUMS": dev,
        "SHA256SUMS_STAGE2": scorer,
        "manifest_sha256": manifest,
        "binding_sha256": binding,
        "results": {RECEIPT: pins.receipt, **outputs},
    }


def boundary(rows: list[Record], frozen: Record) -> tuple[Record, Record]:
    protocol = import_module("protocol")
    chosen = frozen["chosen"]
    matrix = protocol.summarize(rows, tuple(range(32)))
    contrasts = protocol.inference(rows, chosen)
    size = len(protocol.cells())
    differences = [
        protocol.primary(*protocol.losses(rows[i : i + size]), chosen)
        for i in range(0, len(rows), size)
    ]
    wins = [sum(x < 0 for x in column) for column in zip(*differences, strict=True)]
    result = {"count": 32, "chosen": chosen, "contrasts": contrasts}
    return {**result, "matrix": matrix}, {**result, "wins": wins, "seed": 81357}


def polish(rows: list[Record], frozen: Record) -> tuple[Record, Record]:
    analysis = import_module("analysis")
    selection = frozen["selection"]
    summary = analysis.confirm(rows, selection)
    selected = selection["arm"]
    wins = sum(
        r["arms"][selected]["mse"] < r["arms"][analysis.RAW]["mse"] for r in rows
    )
    return summary, {
        "teachers": len(rows),
        "seed": analysis.SEED,
        "selection": selection,
        "wins": wins,
        "update_ms": summary["table"][selected]["polish_ms"],
        "contrasts": summary["contrasts"],
    }


def bakeoff(vectors: Record, frozen: Record) -> tuple[Record, Record]:
    # The frozen statistics module solves for the two cheapest assignments by
    # subset DP and computes the exact random-label fixed-point tail.
    stats = import_module("score_frozen")
    summary = stats.summarize(vectors)
    costs = vectors["assignment"]["cost"]
    # The scorer cycles through the three base checkpoints in teacher order.
    gaps = [
        cost - row[i]
        for i, row in enumerate(costs)
        for j, cost in enumerate(row)
        if i != j and i % 3 == j % 3
    ]
    wins = sum(gap > 0 for gap in gaps)
    check([len(gaps), wins], [70, 70], "same-base strict row minima")
    assignment = {k: v for k, v in vectors["assignment"].items() if k != "cost"}
    check(
        [assignment["unique"], assignment["correct"]], [True, 16], "optimal assignment"
    )
    # The p-value is smaller than the absolute float tolerance.
    check(summary["p"] == 1 / math.factorial(16), True, "exact assignment probability")
    delta = [x - y for x, y in zip(vectors["kl"], vectors["mean"], strict=True)]
    return summary, {
        **summary,
        "teachers": len(costs),
        "winner": frozen["winner"],
        "seed": 181,
        "assignment": assignment,
        "same_base": {"wins": wins, "comparisons": len(gaps), "minimum_gap": min(gaps)},
        "mean_difference": fmean(delta),
        "mean_interval": stats.interval(delta),
    }


def replay_pairs(folder: Path, path: Path) -> Record:
    """Use only pure statistics functions from verified sources, never an evaluator."""
    rows = json.loads((folder / "results" / VECTORS).read_bytes())
    frozen = read(folder / MANIFEST)
    with study_imports(folder):
        if path == BOUNDARY:
            summary, result = boundary(rows, frozen)
        elif path == POLISH:
            summary, result = polish(rows, frozen)
        elif path == EXPERTS:
            summary = import_module("analysis").summary(rows, frozen["selection"])
            result = {key: summary[key] for key in ("selection", "counts", "contrasts")}
            result["seed"] = 3941
        elif path == NONLINEAR:
            summary = import_module("score_frozen").summarize(
                rows, frozen["linear_choice"], True
            )
            result = {
                "teachers": len(rows),
                "seed": 390,
                "swaps": 1 << (len(rows) // 2),
                "contrasts": summary["inference"],
            }
        elif path == FUSION:
            import_module("score_frozen").check_layout(rows)
            summary = import_module("analysis_plan").summarize(rows, frozen["choice"])
            result = {
                "items": len(rows),
                "seed": 41819,
                "choice": frozen["choice"],
                "contrasts": summary["contrasts"],
            }
        elif path == BAKEOFF:
            summary, result = bakeoff(rows, frozen)
        else:
            raise ValueError(f"Unknown paired study: {path}")
    check(summary, read(folder / "results" / SUMMARY), f"{path.name} summary")
    return {"draws": DRAWS, **result}


def paired_studies(root: Path) -> dict[Path, Record]:
    integrity = {path: verify_records(root, path) for path in PINS}
    return {
        path: {"integrity": pins, **replay_pairs(root / path, path)}
        for path, pins in integrity.items()
    }
