"""Scoring entry point for an independently authorized, already reserved coordinator."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pilot.custody import B, key, reloaded_worker, sha
from pilot.paired import paired
from pilot.replay import read

from admission import DONORS, REUSE, STOCK, stock_sanity
from evidence import Record, check_panel, identifiers, verify


def score_reserved(
    study: Path,
    root: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    claim: dict[str, str],
    authenticated: str,
    upstream: Callable[[str, Path, dict[str, dict[str, list[int]]]], Record],
) -> Record:
    """Pass only the bound reserved indices to a future upstream worker.

    This function cannot issue a claim or publish an export. The coordinator
    supplies its authenticated claim digest and returns upstream item vectors.
    """
    if verify(study):
        raise FileExistsError("Confirmation already exported")
    binding = sha(study / "scorer_binding.json")
    data = read(study / "dev_freeze_manifest.json")
    held: Record = {}
    for arm in DONORS:
        checkpoint = root / ("sources" if arm in STOCK else "candidates") / arm
        if approvals.get((key(B), binding)) != claim["authorization_sha256"]:
            raise PermissionError("Approval missing or changed")
        reloaded_worker(
            B,
            volume,
            claims,
            root / "stage2",
            claim,
            binding,
            authenticated,
            checkpoint,
            data["checkpoints"][arm],
        )
        selection = {
            task: {
                name: list(parts["reserved"])
                for name, parts in data["split"][task].items()
                if parts["reserved"]
            }
            for task, ok in data["eligibility"][arm].items()
            if ok
        }
        if arm in REUSE:
            source = REUSE[arm]
            held[arm] = {
                task: {**held[source][task], "reused_from": source}
                for task in selection
            }
            continue
        rows = upstream(arm, checkpoint, selection)
        if rows.keys() != selection.keys():
            raise ValueError("Unexpected confirmation tasks")
        for task, row in rows.items():
            vector = row["items"]
            if vector.keys() != identifiers(data["split"], task, "reserved"):
                raise ValueError("Unexpected confirmation items")
            score = sum(vector.values()) / len(vector)
            row.update(
                score=score,
                calibration_retention_passed=data["guards"][arm][
                    "calibration_retention_passed"
                ],
                accuracy_per_billion=score * 1e9 / data["guards"][arm]["parameters"],
            )
            if arm not in STOCK:
                row["paired"] = paired(held["1.5B"][task]["items"], vector)
        if arm in STOCK:
            stock_sanity(
                {t: r["score"] for t, r in rows.items()}, data["heldout_floors"][arm]
            )
        held[arm] = rows
    check_panel(data, held, "reserved")
    return {
        "stage": 2,
        "claim_sha256": authenticated,
        "checkpoints": data["checkpoints"],
        "guards": data["guards"],
        "eligibility": data["eligibility"],
        "heldout": held,
    }
