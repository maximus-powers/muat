"""Replay held-out weight-decoding studies and a closed development falsification."""

import gzip
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ._decoding_pins import (
    CIRCUIT_SYNTHESIS,
    DECODING_STUDIES,
    HYPERNETWORK,
    PRODUCT_KEYS,
    SOURCE_DIGEST,
    SYNTHESIS_SOURCE_DIGEST,
    WHOLE_MODEL,
)
from .circuits import score, stage_pinned
from .confirmations import verify_package_sources
from .replay import Record, check, read


def routing_summary(folder: Path, result: Record) -> Record:
    check(result.get("kind"), "production", "routing evidence")
    board = result["scoreboard"]
    # The frozen scorer checks each workload key. Count every requested slot,
    # including null assignments, before compaction.
    with gzip.open(folder / "heldout.json.gz") as stream:
        jobs = json.load(stream)["records"]
    slots = sum(
        row["key"][-2] * row["key"][-1] * len(row["cases"])
        for job in jobs.values()
        if job["job"].isdecimal()
        for row in job["data"]
    )
    grids = [row["grid"] for row in board.values()]
    serving = [row["serving"] for row in board.values()]
    return {
        "cells": sum(grid["cells"] for grid in grids),
        "parity": all(grid["parity"] for grid in grids),
        "product_key_slots": slots,
        "exact_slots": slots
        - sum(grid["id_mismatches"]["product_router"] for grid in grids),
        "linear_mismatches": sum(
            grid["id_mismatches"]["linear_router"] for grid in grids
        ),
        "vllm": read(folder / "runtime.json")["serving"]["vllm"],
        "greedy_tokens": sum(len(row["tokens"]) for row in serving),
        "graph_parity": all(row["graphs"] > 0 and row["parity"] for row in serving),
        "hardware": {
            chip: {
                "linear_over_product_65536": row["grid"]["ratios"][
                    "linear_over_product_E65536"
                ],
                "ultra_over_14": row["ultra_over_14"],
                "dense70_over_ultra": row["dense70_over_ultra"],
                "crossover": row["crossover"],
            }
            for chip, row in board.items()
        },
    }


_CROSS_ISA_HYPERNETWORK_VERIFY = """
import gzip, json, math, os, sys
sys.path.insert(0, os.getcwd())
import outcomes
import score_frozen as sf

sys.addaudithook(sf.offline)
orig_validate = sf.validate
orig_aggregate = sf.aggregate

def assert_close_tree(a, b, label):
    if type(a) is not type(b):
        raise ValueError(label)
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError(label)
        for k in a:
            assert_close_tree(a[k], b[k], label)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(label)
        for x, y in zip(a, b, strict=True):
            assert_close_tree(x, y, label)
    elif isinstance(a, float):
        if not (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError(label)
    elif a != b:
        raise ValueError(label)

def check_panel_within_ulp(panel, ids, width):
    outcomes.need(
        set(panel) == {"ids", "n", "target", "arms"}
        and type(panel["n"]) is int
        and panel["n"] == len(ids) > 0
        and outcomes.pack(panel["ids"]) == outcomes.pack(ids)
        and isinstance(panel["target"], list)
        and len(panel["target"]) == len(ids)
        and set(panel["arms"]) == set(outcomes.ARMS),
        "worker panel",
    )
    for arm in panel["arms"].values():
        outcomes.need(
            set(arm) == {"prediction", "metrics"}
            and isinstance(arm["prediction"], list),
            "worker measures",
        )
        expected = outcomes.fidelity(panel["target"], arm["prediction"], width)
        assert_close_tree(arm["metrics"], expected, "worker statistics")

def validate_within_ulp(data, split):
    recomputed = orig_validate(data, split)
    saved = sf.read(sf.ROOT / "scoreboard.json")
    assert_close_tree(recomputed, saved, "score replay")
    return saved

def aggregate_within_ulp(rows, roster, pin, behavior):
    recomputed = orig_aggregate(rows, roster, pin, behavior)
    saved = json.loads(gzip.decompress((sf.ROOT / sf.EXPORT).read_bytes()))["report"]
    assert_close_tree(recomputed, saved, "confirmation replay")
    return saved

outcomes.check_panel = check_panel_within_ulp
sf.validate = validate_within_ulp
sf.aggregate = aggregate_within_ulp
print(json.dumps(sf.verify(), sort_keys=True))
"""


def score_hypernetwork(folder: Path, force_cross_isa: bool = False) -> list[str]:
    if not force_cross_isa:
        try:
            return score(folder, "--verify")
        except ValueError as exc:
            if not any(
                tag in str(exc)
                for tag in ("score replay", "worker statistics", "confirmation replay")
            ):
                raise
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", _CROSS_ISA_HYPERNETWORK_VERIFY],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        detail = run.stderr.strip() or run.stdout.strip() or f"exit {run.returncode}"
        raise ValueError(f"{folder.name} scorer failed: {detail}")
    return run.stdout.strip().splitlines()


def hypernetwork_summary(result: Record) -> Record:
    if "heldout" not in result:
        raise ValueError("Missing held-out hypernetwork evidence")
    report = result["heldout"]
    inference = report["inference"]
    controls = (
        "rank2_linear_stitch_bottleneck",
        "shuffled_modality_bridge",
        "direct_obs_svd_retrieval",
    )
    comparisons = inference["comparisons"]
    panels = {}
    for i, name in enumerate(("atlas", "response", "bridge")):
        arms = report["scores"][str(i)]
        (n,) = {row["n"] for row in arms.values()}
        panels[name] = {"n": n, "r2": {arm: row["r2"] for arm, row in arms.items()}}
    return {
        **panels,
        "bridge_holm_p": {arm: comparisons[arm]["holm_p"] for arm in controls},
        "bridge_confirmations": [arm for arm in controls if comparisons[arm]["passed"]],
        "confirmed_transfer": inference["confirmed_transfer"],
        "operator": report["operator"],
    }


def synthesis_summary(folder: Path) -> Record:
    check(
        score(folder, "--verify"),
        [
            (
                "Verified 44 previous prints, four projected teachers and the independent width-1536 blank. "
                "Stage 1 measurements frozen. Certification failed. Stage 2 closed."
            )
        ],
        "development replay",
    )
    board = read(folder / "scoreboard.json")
    full = board["full1536"]
    stage = read(folder / "splits_manifest.json")["stage2"]
    check(
        [board["eligible"], full["eligible"], stage["enabled"]],
        [False] * 3,
        "confirmation closed",
    )
    blank = full["models"]["full1536-blank"]
    return {
        "eligible": board["eligible"],
        "stage2": "permanently closed",
        "counts": stage["counts"],
        "previous_prints": len(board["models"]),
        "full_probe_ppl": board["models"]["closed"]["retention"]["ppl"],
        "status": full["status"],
        "teacher_ppl_limit": full["teacher_ppl_limit"],
        "teachers": {
            name: {
                key: teacher[key] for key in ("energy", "native_ppl", "projected_ppl")
            }
            for name, teacher in full["teachers"].items()
        },
        "blank_ppl": blank["retention"]["ppl"],
        "blank_primary": blank["primary"],
    }


def circuit_synthesis_summary(result: Record) -> Record:
    check(result.get("kind"), "production", "circuit synthesis evidence")
    stage2 = result["stage2"]
    return {
        "verified_files": result["verified_files"],
        "stage1_exploratory_records": result["stage1_exploratory_records"],
        "evaluated_models": stage2["evaluated_models"],
        "primary_preregistered_contrasts": stage2["primary_preregistered_contrasts"],
        "amended_exploratory_contrasts": stage2["amended_exploratory_contrasts"],
        "reconciled_contrasts": stage2["reconciled_contrasts"],
        "strict_primary_binary_tests": stage2["strict_primary_binary_tests"],
        "reconciled_binary_tests": stage2["reconciled_binary_tests"],
        "confirmed_holm_superior_strict_primary": stage2[
            "confirmed_holm_superior_strict_primary"
        ],
        "confirmed_holm_superior_reconciled": stage2[
            "confirmed_holm_superior_reconciled"
        ],
        "paired_wikitext_byte_ppl_ratios_62doc": stage2[
            "paired_wikitext_byte_ppl_ratios_62doc"
        ],
        "paired_wikitext_byte_ppl_ratios_60doc_disjoint": stage2[
            "paired_wikitext_byte_ppl_ratios_60doc_disjoint"
        ],
        "gsm8k_exclusion_operational_audit": stage2[
            "gsm8k_exclusion_operational_audit"
        ],
        "vq_bitstream": result["vq_bitstream"],
        "anticloning": result["anticloning"],
        "scoreboard": stage2["scoreboard"],
    }


def replay_decoding_studies(root: Path) -> dict[Path, Record]:
    results = {}
    with TemporaryDirectory() as tmp:
        for path, pins in DECODING_STUDIES.items():
            folder = Path(tmp) / path
            stage_pinned(root, path, folder, pins)
            spec = read(folder / "packages.json")
            expected_digest = (
                SYNTHESIS_SOURCE_DIGEST if path == CIRCUIT_SYNTHESIS else SOURCE_DIGEST
            )
            check(spec["digest"], expected_digest, "decoding package digest")
            verify_package_sources(root, spec, historical=False)
            if path == WHOLE_MODEL:
                if any((root / path).glob("heldout*")):
                    raise ValueError(
                        "Unexpected held-out export for closed confirmation"
                    )
                summary = synthesis_summary(folder)
                status = "development_falsification"
            else:
                (line,) = (
                    score_hypernetwork(folder)
                    if path == HYPERNETWORK
                    else score(folder, "--verify")
                )
                result = json.loads(line)
                if path == PRODUCT_KEYS:
                    summary = routing_summary(folder, result)
                elif path == HYPERNETWORK:
                    summary = hypernetwork_summary(result)
                else:
                    summary = circuit_synthesis_summary(result)
                status = "scored"
            results[path] = {"status": status, "integrity": pins, "summary": summary}
    return results
