"""Sampling margins and offline verification of an independently committed export."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

from .custody import canonical, commitment, sha
from .policy import SIZES as STOCK


def margin_floor(score: float, count: int, n_heldout: int | None = None) -> float:
    n = count if n_heldout is None else n_heldout
    if (
        type(n) is not int
        or n <= 0
        or type(count) is not int
        or count <= 0
        or type(score) not in (int, float)
        or not 0 <= score <= 1
    ):
        raise ValueError("Invalid open stock observation")
    if score * count <= 4 or n <= 16:
        return 0.0
    return max(0.0, min(0.65 * score, score - 3.5 * math.sqrt(score * (1 - score) / n)))


def floors(
    panel: dict[str, Any], counts: dict[str, int]
) -> dict[str, dict[str, float]]:
    return {
        arm: {
            task: margin_floor(row["score"], len(row["items"]), counts[task])
            for task, row in panel[arm].items()
        }
        for arm in STOCK
    }


def verify_export(
    study: Path, binding: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    from .replay import read

    folder = study / "results" / "stage2"
    anchor = study / "heldout_commitment.sha256"
    external = os.environ.get("MUAT_CLAIM_COMMITMENT_SHA256")
    if (
        not any(p.exists() or p.is_symlink() for p in (folder, anchor))
        and external is None
    ):
        return None
    files = {"claim.json", "lock.json", "measurements.json"}
    if (
        folder.resolve() != folder.absolute()
        or anchor.is_symlink()
        or not anchor.is_file()
        or not folder.is_dir()
        or {p.name for p in folder.iterdir()} != files
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise PermissionError("Incomplete confirmation export")
    digest = hashlib.sha256(
        canonical({name: sha(folder / name) for name in files})
    ).hexdigest()
    if anchor.read_text(encoding="ascii").strip() != digest:
        raise PermissionError("Confirmation export commitment mismatch")
    claim = read(folder / "claim.json")
    authenticated = hashlib.sha256(canonical(claim)).hexdigest()
    if external is not None and external != authenticated:
        raise PermissionError("Claim commitment mismatch")
    commitment(study.name, claim, binding, authenticated)
    if (folder / "lock.json").read_bytes() != canonical(
        {**claim, "claim_sha256": authenticated}
    ):
        raise PermissionError("Persisted lock mismatch")
    result = read(folder / "measurements.json")
    if (
        result["claim_sha256"] != authenticated
        or result["stage"] != 2
        or result["checkpoints"] != data["checkpoints"]
    ):
        raise ValueError("Wrong confirmation identity")
    held: dict[str, Any] = result["heldout"]
    opened = data["open"]
    if held.keys() != opened.keys():
        raise ValueError("Incomplete confirmation panel")
    for arm, rows in held.items():
        if rows.keys() != opened[arm].keys():
            raise ValueError("Incomplete confirmation tasks")
        for task, row in rows.items():
            if opened[arm][task] == {"status": "quarantined_mink"}:
                if row != opened[arm][task]:
                    raise ValueError("Scored quarantined cell")
                continue
            ids = row["items"].keys()
            if (
                not ids
                or ids != held[STOCK[0]][task]["items"].keys()
                or len(ids) != data["heldout_counts"][task]
                or any(
                    ids & observed.get("items", {}).keys()
                    for by_task in opened.values()
                    for observed in by_task.values()
                )
            ):
                raise ValueError("Unmatched or reused confirmation items")
    return held
