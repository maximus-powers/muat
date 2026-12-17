"""Verify paired observations before replaying the frozen, weight-free estimators."""

from __future__ import annotations

import json
import math
import platform
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from statistics import fmean
from types import ModuleType

from ._paired_pins import (
    BAKEOFF,
    BAKEOFF_REPORT,
    CONFIRMATIONS,
    OBSERVABILITY,
    TRUST,
    BOUNDARY,
    EXPANSION,
    EXPERTS,
    FUSION,
    LOAD,
    MANIFEST_PINS,
    NONLINEAR,
    ORIGINAL_BINDING,
    PINS,
    POLISH,
    RECOVERY,
    RECOVERY_BINDING,
    RECOVERY_PIN,
    RECOVERY_RECEIPT,
    RECOVERY_REFERENCE,
    SYNTHESIS,
    TRANSFER,
)
from .confirmations import confirmation
from .releases import release_tree
from .frontier import BINDING, DRAWS, MANIFEST, STAGE, checksum_list
from .replay import Record, check, digest, read, study_imports

VECTORS = "heldout_paired_vectors.json"
SUMMARY = "heldout_summary.json"
REPORT = "heldout_report.md"
RECEIPT = "heldout_receipt.json"
EVALUATOR = STAGE / "evaluate_heldout.py"


def expansion_recovery(runner: Path, outputs: Record) -> Record:
    """Authenticate the sibling before importing or executing any study code."""
    sums = checksum_list(runner / "SHA256SUMS_RECOVERY", runner, RECOVERY_PIN)
    path = runner / "results/heldout_recovery_receipt.json"
    check(digest(path), RECOVERY_RECEIPT, path.name)
    recovered = read(path)
    check(recovered["sha256"], outputs, "recovery outputs")
    check(
        digest(runner / "recovery_binding.json"), RECOVERY_BINDING, "recovery binding"
    )
    return {
        "SHA256SUMS_RECOVERY": sums,
        "recovery": {
            "receipt_sha256": RECOVERY_RECEIPT,
            "binding_sha256": RECOVERY_BINDING,
            "original_binding_sha256": ORIGINAL_BINDING,
            "output_sha256": outputs,
        },
    }


def replay_expansion(folder: Path) -> Record:
    """The original replay attests the scores. Only the sibling checks the claim."""
    runner = folder.parent / RECOVERY.name
    for directory, args in (
        (folder, ["score_frozen.py", "replay", "--verify"]),
        (
            runner,
            [
                "verify_recovery.py",
                "--approved-original-binding",
                ORIGINAL_BINDING,
                "--approved-recovery-binding",
                RECOVERY_BINDING,
                "--human-authorization",
                RECOVERY_REFERENCE,
            ],
        ),
    ):
        proc = subprocess.run(
            [sys.executable, "-B", "-E", "-S", *args],
            cwd=directory,
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise ValueError(f"{directory.name} replay failed: {proc.stderr.strip()}")
    # Both verifiers recompute and byte-compare this file from the paired vectors.
    return read(folder / "results" / SUMMARY)


def verify_manifest(folder: Path, path: Path) -> Record:
    """Authenticate the embedded source map before following its relative paths."""
    pins = MANIFEST_PINS[path]
    check(digest(folder / MANIFEST), pins.manifest, MANIFEST.name)
    check(digest(folder / BINDING), pins.binding, BINDING.name)
    files = read(folder / MANIFEST)["files"]
    check(len(files), pins.entries, "manifest entries")
    for name, sha in files.items():
        check(digest(folder / name), sha, name)
    return {"manifest_entries": pins.entries}


def verify_records(root: Path, path: Path) -> Record:
    """Verify source pins before loading any study modules."""
    folder = root / path
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing required study: {path.name}")
    if path in CONFIRMATIONS:
        development, scoring, payloads = CONFIRMATIONS[path]
        stage = folder / STAGE
        dev = checksum_list(folder / "SHA256SUMS", folder, development)
        scorer = checksum_list(
            stage / "SHA256SUMS_STAGE2",
            folder if path in (TRUST, OBSERVABILITY) else stage,
            scoring,
        )
        for name, pin in payloads.items():
            check(digest(folder / "results" / name), pin, name)
        check(
            sorted(p.name for p in (folder / "results").glob("heldout_*")),
            sorted(payloads),
            "held-out inventory",
        )
        return {
            "SHA256SUMS": dev,
            "SHA256SUMS_STAGE2": scorer,
            "results": payloads,
            "manifest_sha256": digest(folder / MANIFEST),
            "binding_sha256": digest(folder / BINDING),
        }
    if path in MANIFEST_PINS:
        integrity = verify_manifest(folder, path)
        receipt_pin = MANIFEST_PINS[path].receipt
    else:
        pins = PINS[path]
        receipt_pin = pins.receipt
        stage = folder / STAGE
        dev = checksum_list(folder / "SHA256SUMS", folder, pins.development)
        scorer = checksum_list(
            stage / "SHA256SUMS_STAGE2",
            folder if path in (FUSION, BAKEOFF, SYNTHESIS, EXPANSION) else stage,
            pins.scorer,
        )
        integrity = {"SHA256SUMS": dev, "SHA256SUMS_STAGE2": scorer}
    results = folder / "results"
    manifest = digest(folder / MANIFEST)
    binding = digest(folder / BINDING)
    evaluator = digest(folder / EVALUATOR)
    frozen = read(folder / MANIFEST)
    bound = read(folder / BINDING)
    check(digest(results / RECEIPT), receipt_pin, RECEIPT)
    receipt = read(results / RECEIPT)
    outputs = {name: digest(results / name) for name in (VECTORS, SUMMARY, REPORT)}
    if path in (LOAD, TRANSFER, SYNTHESIS, EXPANSION):
        check(bound["manifest"], manifest, MANIFEST.name)
        check(receipt["binding"], binding, BINDING.name)
        if path == EXPANSION:
            check(binding, ORIGINAL_BINDING, "original binding")
            check(receipt["manifest"], manifest, "receipt manifest")
            check(outputs, receipt["sha256"], f"{path.name} receipt")
            check(bound["scorer"]["evaluate_heldout.py"], evaluator, EVALUATOR.name)
            integrity.update(
                expansion_recovery(root / RECOVERY, {RECEIPT: receipt_pin, **outputs})
            )
        else:
            check(bound["scorer"], evaluator, EVALUATOR.name)
        linked = receipt["sha256"]
    elif path == FUSION:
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
    if path == LOAD:
        check(
            sorted(p.name for p in results.glob("heldout_*")),
            sorted([VECTORS, SUMMARY, REPORT, RECEIPT]),
            "load output inventory",
        )
    check(outputs, linked, f"{path.name} receipt")
    return {
        **integrity,
        "manifest_sha256": manifest,
        "binding_sha256": binding,
        "results": {RECEIPT: receipt_pin, **outputs},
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


def _check_load_development(
    actual: object, expected: object, path: tuple[str, ...] = ()
) -> None:
    """Allow cross-platform FP64 drift only in fitted calibrator values."""
    if type(actual) is type(expected):
        if isinstance(expected, dict) and isinstance(actual, dict):
            if actual.keys() == expected.keys():
                for key, value in expected.items():
                    _check_load_development(actual[key], value, (*path, key))
                return
        elif isinstance(expected, list) and isinstance(actual, list):
            if len(actual) == len(expected):
                for i, value in enumerate(expected):
                    _check_load_development(actual[i], value, (*path, str(i)))
                return
        elif isinstance(expected, float) and isinstance(actual, float):
            fitted = (
                len(path) >= 3
                and path[0] == "models"
                and path[2] in {"mu", "sd", "beta", "intercept"}
            )
            if (
                math.isfinite(actual)
                and math.isfinite(expected)
                and abs(actual - expected) <= (1e-12 if fitted else 0)
            ):
                return
        elif actual == expected:
            return
    raise ValueError(f"Load selection drift at development.{'.'.join(path)}")


def _reconstruct_load(folder: Path, stats: ModuleType) -> Record:
    """Rebuild all four outputs with the authenticated, frozen coefficients."""
    results = folder / "results"
    check(
        stats.dump(stats.binding()).encode(),
        (folder / BINDING).read_bytes(),
        "load binding",
    )
    receipt = read(results / RECEIPT)
    ref = receipt["human_authorization"]
    stats.authorize(receipt["binding"], ref)
    data = read(results / "measurements.json")
    check(data["prior"], read(folder / MANIFEST)["prior"], "load prior")
    saved = read(results / "development.json")
    _check_load_development(stats.development(data), saved)
    rows = read(results / VECTORS)["rows"]
    artifacts = stats.artifacts(rows, saved, ref)
    for name in stats.FILES:
        if artifacts[name].encode() != (results / name).read_bytes():
            raise ValueError(f"Load replay mismatch: {name}")
    models: Record = saved["models"]
    return models


def replay_pairs(folder: Path, path: Path) -> Record:
    """Use only pure statistics functions from verified sources, never an evaluator."""
    with release_tree(folder.parents[2]) as repo:
        return replay_release(folder, path, repo)


def replay_release(folder: Path, path: Path, repo: Path) -> Record:
    if path in CONFIRMATIONS:
        return confirmation(folder, path, repo)
    rows = json.loads((folder / "results" / VECTORS).read_bytes())
    frozen = read(folder / MANIFEST)
    with study_imports(folder):
        if path == LOAD:
            freeze = import_module("freeze")
            check(
                freeze.library_hashes(
                    {
                        k: repo / p.relative_to(folder.parents[2])
                        for k, p in freeze.packages().items()
                    }
                ),
                frozen["packages"],
                "load packages",
            )
            stats = import_module("score_frozen")
            if sys.platform == "linux" and platform.machine().lower() in {
                "x86_64",
                "amd64",
            }:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-E",
                        "-S",
                        "score_frozen.py",
                        "replay",
                        "--verify",
                    ],
                    cwd=folder,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode:
                    raise ValueError(f"Load replay failed: {proc.stderr.strip()}")
                models = read(folder / "results/development.json")["models"]
            else:
                models = _reconstruct_load(folder, stats)
            # Keep the scorer's field order in CLI output. The saved JSON sorts keys.
            stats.validate(rows["rows"], 8)
            pairs = stats.paired(rows["rows"], models)
            check(pairs, rows["pairs"], "load pairs")
            summary = stats.diagnostics(rows["rows"], models)
            summary["contrasts"] = stats.bootstrap(pairs)
            result = {
                "teachers": len(pairs),
                "clusters": 8,
                "seed": 302191,
                **{k: summary[k] for k in ("contrasts", "combined", "jac")},
            }
        elif path == TRANSFER:
            freeze = import_module("freeze")
            packages = [freeze.source_digest(repo / p) for p in freeze.PACKAGES]
            check(packages, frozen["packages"], "transfer packages")
            summary = import_module("inference").summarize(rows, confirm=True)
            result = {"seed": 93431, **summary}
        elif path == SYNTHESIS:
            freeze = import_module("freeze")
            check(
                freeze.packages(repo),
                frozen["package_sha256"],
                "synthesis packages",
            )
            stats = import_module("score_frozen")
            check(rows["adjusted"]["penalty"], frozen["penalty"], "synthesis penalty")
            summary = stats.summarize(
                rows["grid"], frozen["coefficients"], rows["adjusted"]
            )
            summary["controls"] = stats.diagnostics(rows["controls"], True)
            result = {k: v for k, v in summary.items() if k != "controls"}
            result["seed"] = 87251
            result["scaling_penalty"] = frozen["scaling_penalty"]
            result["row_minima"] = [
                row.index(min(row)) for row in rows["adjusted"]["cost"]
            ]
        elif path == EXPANSION:
            for study in (EXPANSION, RECOVERY):
                shutil.copytree(folder.parents[2] / study, repo / study)
            summary = replay_expansion(repo / EXPANSION)
            result = {k: v for k, v in summary.items() if k != "domain"}
            result.update(
                seed=summary["contrasts"]["A"]["paired_supplement"]["seed"],
                items=len(rows["correct"]["base"]),
            )
        elif path == BOUNDARY:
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
    integrity = {
        path: verify_records(root, path)
        for path in (*PINS, *MANIFEST_PINS, *CONFIRMATIONS)
    }
    with release_tree(root) as repo:
        return {
            path: {"integrity": pins, **replay_release(root / path, path, repo)}
            for path, pins in integrity.items()
        }
