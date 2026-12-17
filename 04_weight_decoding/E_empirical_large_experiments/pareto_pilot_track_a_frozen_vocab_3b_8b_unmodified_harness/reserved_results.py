"""Assemble paired observations and independently replay the confirmation gate."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from pilot.custody import canonical
from pilot.paired import paired
from pilot.policy import SIZES, matrix
from pilot.replay import read
from reserved_data import HELD_COUNTS
from reserved_guard import summarize


def add_scores(
    rows: dict[str, Any], receipt: dict[str, Any], report: dict[str, Any]
) -> None:
    arm = receipt["arm"]
    stock = arm.split("/")[0]
    for task, observation in receipt["rows"].items():
        scores = observation["items"]
        if task in rows[arm] or len(scores) != HELD_COUNTS[task]:
            raise ValueError("Duplicate or incomplete result")
        row = {
            **observation,
            **{
                k: receipt[k]
                for k in ("started_utc", "finished_utc", "call_id", "checkpoint_sha256")
            },
            "receipt_sha256": hashlib.sha256(canonical(receipt)).hexdigest(),
            "score": sum(scores.values()) / len(scores),
            "input_sha256": report[task]["input_sha256"],
        }
        if arm != stock:
            row["paired"] = paired(rows[stock][task]["items"], scores)
        rows[arm][task] = row


def check_stock(rows: dict[str, Any], floors: dict[str, Any]) -> None:
    for size in SIZES:
        if rows[size].keys() != floors[size].keys() or any(
            not v <= rows[size][k]["score"] <= 1 for k, v in floors[size].items()
        ):
            raise ValueError("Reserved stock admission failed")


def evidence(result: dict[str, Any], checkpoints: dict[str, Any]) -> None:
    from reserved_data import GROUPS, digest

    records = result["retention"]
    calls = result["calls"]
    if (
        records.keys() != checkpoints.keys()
        or calls.keys() != records.keys()
        or result["G_heldout"] != summarize(records)
    ):
        raise ValueError("Missing or inconsistent held-out retention")
    seen = set()
    for arm, groups in calls.items():
        if groups.keys() != GROUPS.keys():
            raise ValueError("Missing runner")
        for group, call in groups.items():
            if call in seen or not re.fullmatch("fc-[A-Za-z0-9]+", call):
                raise ValueError("Missing or reused call")
            seen.add(call)
            for task in GROUPS[group]:
                row = result["heldout"][arm][task]
                if arm not in SIZES and matrix()[arm][task] == "quarantined_mink":
                    continue
                if (
                    row["call_id"] != call
                    or row["checkpoint_sha256"] != digest(checkpoints[arm])
                    or not re.fullmatch("[a-f0-9]{64}", row["receipt_sha256"])
                ):
                    raise ValueError("Invalid reserved measurement provenance")


def replay(study: Path) -> None:
    result = read(study / "results/stage2/measurements.json")
    evidence(result, read(study / "dev_freeze_manifest.json")["checkpoints"])
