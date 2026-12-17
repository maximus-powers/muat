"""Keep the original development checks and verify the newly sampled confirmation."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pilot.confirmation import margin_floor, verify_export
from pilot.custody import sha
from pilot.paired import paired
from pilot.policy import SIZES
from pilot.replay import (
    check_measurements,
    counts,
    read,
    screen_complete,
    source_hashes,
    split_audit,
)
from reserved_data import digest
from reserved_panel import AUDIT, REFERENCES, package_commitment, sizes, verify_panel
from reserved_results import check_stock

Record = dict[str, Any]
# Canonical Stage 1 fields other than the audit and confirmation sampling plan.
OPEN_DIGEST = "5cd11be6415b0d794026220e6bc4f2d0e22505080d388141ed5d10e5716719e5"


def binding(study: Path) -> Record:
    return {
        "manifest": sha(study / "dev_freeze_manifest.json"),
        "packages": package_commitment(study.parents[2]),
        "files": {
            **source_hashes(study),
            **{
                p: sha(study / p)
                for p in (
                    "split.json",
                    AUDIT,
                    REFERENCES,
                    "results/retention_screen.json",
                )
            },
        },
    }


def floors(panel: Record, held_counts: dict[str, int]) -> Record:
    return {
        size: {
            task: margin_floor(row["score"], len(row["items"]), held_counts[task])
            for task, row in panel[size].items()
            if held_counts[task]
        }
        for size in SIZES
    }


def available(data: Record) -> Record:
    return {
        arm: {t: r for t, r in row.items() if data["heldout_counts"][t]}
        for arm, row in data["open"].items()
    }


def check_heldout(data: Record, rows: Record, report: Record) -> None:
    expected = available(data)
    if rows.keys() != expected.keys():
        raise ValueError("Incomplete confirmation panel")
    check_stock(rows, data["heldout_floors"])
    # Include the open-only tasks whose confirmation pools are exhausted.
    opened = {
        item
        for tasks in data["open"].values()
        for observation in tasks.values()
        for item in observation.get("items", {})
    }
    stock_end = max(
        datetime.fromisoformat(row["finished_utc"])
        for s in SIZES
        for row in rows[s].values()
    )
    for arm, tasks in rows.items():
        if tasks.keys() != expected[arm].keys():
            raise ValueError("Confirmation coverage drift")
        stock = arm.split("/")[0]
        for task, row in tasks.items():
            if expected[arm][task] == {"status": "quarantined_mink"}:
                if row != expected[arm][task]:
                    raise ValueError("Scored quarantined cell")
                continue
            start, end = (
                datetime.fromisoformat(row[k]) for k in ("started_utc", "finished_utc")
            )
            items = row["items"]
            if not opened.isdisjoint(items):
                raise ValueError("Reused development item")
            if (
                start.utcoffset() != timedelta()
                or end.utcoffset() != timedelta()
                or end < start
                or (arm != stock and start <= stock_end)
                or not items
                or len(items) != data["heldout_counts"][task]
                or items.keys() != rows[SIZES[0]][task]["items"].keys()
                or any(
                    type(x) not in (float, int) or not 0 <= x <= 1
                    for x in items.values()
                )
                or type(row["score"]) not in (float, int)
                or not 0 <= row["score"] <= 1
                or not math.isclose(
                    math.fsum(items.values()) / len(items), row["score"], abs_tol=1e-9
                )
                or row["input_sha256"] != report[task]["input_sha256"]
                or not re.fullmatch("[a-f0-9]{64}", row["raw_output_sha256"])
                or (
                    arm != stock
                    and row["paired"] != paired(rows[stock][task]["items"], items)
                )
            ):
                raise ValueError("Invalid confirmation observation")
            if task == "minerva_math" and (
                row["exact_match"].keys() != items.keys()
                or any(v not in (0, 1) for v in row["exact_match"].values())
            ):
                raise ValueError("Missing Minerva diagnostic")


def verify(study: Path) -> bool:
    bound = study / "scorer_binding.json"
    data = read(study / "dev_freeze_manifest.json")
    if read(bound) != binding(study):
        raise ValueError("Scorer drift")
    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    split_audit(study)
    frozen = {
        k: v
        for k, v in data.items()
        if k not in ("heldout_counts", "heldout_floors", "audit")
    }
    if (
        digest(frozen) != OPEN_DIGEST
        or data["screen"] != sha(study / "results/prompt_screen.json")
        or data["frontier"] != read(study / "results/frontier_sources.json")
    ):
        raise ValueError("Development evidence drift")
    # The pilot checker also requires the historical reserved counts even in open mode.
    check_measurements(study, {**data, "heldout_counts": counts("reserved")}, report)
    counts_now = sizes(verify_panel(study))
    if (
        data["audit"] != read(study / AUDIT)
        or data["heldout_counts"] != counts_now
        or data["heldout_floors"] != floors(data["open"], counts_now)
    ):
        raise ValueError("Confirmation sampling drift")
    held = verify_export(study, sha(bound), {**data, "open": available(data)})
    if held is None:
        return False
    check_heldout(data, held, report)
    return True
