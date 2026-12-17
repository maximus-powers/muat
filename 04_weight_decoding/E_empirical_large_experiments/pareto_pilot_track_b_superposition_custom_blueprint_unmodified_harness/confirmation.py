"""Consume once, check every persisted model and commit one complete panel."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pilot.custody import canonical, sha, verify_checkpoint
from pilot.paired import paired
from pilot.replay import read

from admission import DONORS, REUSE, STOCK, stock_sanity
from evidence import Record, check_panel, digest, identifiers, verify
from execution import COMMITMENT, EXPORT, STATE, check_active, consume
from heldout import summarize
from reserved import Plan, plan


def score_reserved(
    study: Path,
    root: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    claim: dict[str, str],
    authenticated: str,
    upstream: Callable[[str, Path, Plan, dict[str, str]], tuple[Record, Record]],
    *,
    token: str,
    call: str,
    owner: str,
) -> Record:
    if verify(study):
        raise FileExistsError("Confirmation already exported")
    folder = root / STATE
    record = consume(
        study,
        folder,
        volume,
        claims,
        approvals,
        claim,
        authenticated,
        token,
        call,
        owner,
    )
    data = read(study / "dev_freeze_manifest.json")
    checkpoints = {
        arm: root / ("sources" if arm in STOCK else "candidates") / arm
        for arm in DONORS
    }
    for arm, path in checkpoints.items():
        verify_checkpoint(path, data["checkpoints"][arm])
    held: Record = {}
    traces: Record = {}
    for arm, checkpoint in checkpoints.items():
        check_active(folder, volume, claims, approvals, claim, record)
        selection = plan(data, arm)
        if arm in REUSE:
            source = REUSE[arm]
            held[arm] = {
                task: {**held[source][task], "reused_from": source}
                for task in selection
            }
            traces[arm] = traces[source]
            continue
        rows, traces[arm] = upstream(arm, checkpoint, selection, record)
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
                {t: r["score"] for t, r in rows.items()},
                data["heldout_floors"][arm],
                reserved=True,
            )
        held[arm] = rows
    check_active(folder, volume, claims, approvals, claim, record)
    for arm, path in checkpoints.items():
        verify_checkpoint(path, data["checkpoints"][arm])
    check_panel(data, held, "reserved")
    return {
        "stage": 2,
        "claim_sha256": authenticated,
        "checkpoints": data["checkpoints"],
        "guards": data["guards"],
        "eligibility": data["eligibility"],
        "heldout": held,
        "G_heldout": traces,
        "retention": summarize(traces, data),
    }


def publish(
    folder: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    claim: dict[str, str],
    result: Record,
) -> str:
    record = read(folder / "execution.json")
    check_active(folder, volume, claims, approvals, claim, record)
    if record["claim_sha256"] != digest(claim) or result["claim_sha256"] != digest(
        claim
    ):
        raise PermissionError("Wrong execution commitment")
    for name, data in (("claim.json", claim), ("measurements.json", result)):
        with (folder / name).open("xb") as stream:
            stream.write(canonical(data))
    anchor = digest({name: sha(folder / name) for name in EXPORT})
    volume.commit()
    volume.reload()
    approved_files = {name: sha(folder / name) for name in EXPORT}
    if digest(approved_files) != anchor or not claims.put(
        COMMITMENT, anchor, skip_if_exists=True
    ):
        raise PermissionError("Commitment conflict")
    return anchor
