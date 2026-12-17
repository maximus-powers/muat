"""Validate the original transfers in isolation, then fill gaps without replacement."""

from __future__ import annotations

import base64
import ctypes
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pilot.custody import canonical, sha
from pilot.policy import SIZES, matrix
from pilot.replay import read, unique
from reserved_data import GROUPS, digest
from reserved_guard import summarize
from reserved_replay import check_heldout
from reserved_results import add_scores, check_stock, evidence
from reserved_worker import harness_file, tasks_for
from stage2_recovery.custody import Store
from stage2_recovery.records import Plan, Record


def unpack(plan: Plan, row: Record, spool: Store, temp: Path) -> Record:
    arm, group, cid = row["arm"], row["group"], row["call_id"]
    raw = spool.verify(cid, row["return_sha256"], row["spool_bytes"])
    payload = json.loads(raw, object_pairs_hook=unique)
    if (
        not isinstance(payload, dict)
        or "receipt.json" not in payload
        or canonical(payload) != raw
    ):
        raise ValueError("Invalid transfer envelope")
    folder = temp / cid
    folder.mkdir()
    hashes = set()
    for name, text in payload.items():
        path = Path(name)
        if (
            not path.parts
            or path.is_absolute()
            or str(path) != name
            or ".." in path.parts
            or "private" in path.parts
            or "\\" in name
            or (name != "receipt.json" and not harness_file(path))
        ):
            raise ValueError("Unsafe worker artifact")
        compressed = base64.b64decode(text, validate=True)
        if not compressed or base64.b64encode(compressed).decode("ascii") != text:
            raise ValueError("Invalid worker encoding")
        output = folder / path
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(gzip.decompress(compressed))
        if name != "receipt.json":
            hashes.add(sha(output))
    receipt = read(folder / "receipt.json")
    expected = {"guard"} if group == "guard" else set(tasks_for(arm, group))
    if (
        receipt["arm"] != arm
        or receipt["group"] != group
        or receipt["call_id"] != cid
        or receipt["claim_sha256"] != plan.auth
        or receipt["checkpoint_sha256"] != digest(plan.data["checkpoints"][arm])
        or receipt["rows"].keys() != expected
        or (
            group != "guard"
            and any(
                r["raw_output_sha256"] not in hashes for r in receipt["rows"].values()
            )
        )
    ):
        raise ValueError("Inconsistent worker receipt")
    return receipt


def assemble(plan: Plan, spool: Store, temp: Path) -> Record:
    models = plan.data["checkpoints"]
    report = read(plan.study / "results/prompt_screen.json")
    policy = matrix()
    rows: Record = {
        arm: {
            t: {"status": s} for t, s in policy.get(arm, {}).items() if s != "eligible"
        }
        for arm in models
    }
    guards: Record = {}
    ids: Record = {arm: {} for arm in models}
    workers = {(r["arm"], r["group"]): r for r in plan.workers}
    for phase in (SIZES, tuple(policy)):
        for arm in phase:
            for group in GROUPS:
                receipt = unpack(plan, workers[arm, group], spool, temp)
                ids[arm][group] = receipt["call_id"]
                if group == "guard":
                    guards[arm] = receipt["rows"]["guard"]
                else:
                    add_scores(rows, receipt, report)
        if phase == SIZES:
            check_stock(rows, plan.data["heldout_floors"])
            if any(r["eos_rate"] < 0.5 for r in summarize(guards).values()):
                raise ValueError("Stock failed retention")
    result = {
        "stage": 2,
        "claim_sha256": plan.auth,
        "checkpoints": models,
        "heldout": rows,
        "retention": guards,
        "G_heldout": summarize(guards),
        "calls": ids,
    }
    evidence(result, models)
    check_heldout(plan.data, rows, report)
    return result


def publish(source: Path, target: Path) -> None:
    """Publish complete bytes with Linux renameat2(RENAME_NOREPLACE)."""
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as stream:
        stream.write(source.read_bytes())
        stream.close()
        # Both paths are absolute. AT_FDCWD = -100, RENAME_NOREPLACE = 1.
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        if rename(-100, os.fsencode(stream.name), -100, os.fsencode(target), 1):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), target)


def compare(source: Path, target: Path, *, complete: bool) -> None:
    if target.is_symlink():
        raise ValueError("Linked artifact")
    if not complete and not target.exists():
        return
    if source.is_dir() and target.is_dir():
        expected = {p.name for p in source.iterdir()}
        actual = {p.name for p in target.iterdir()}
        if actual - expected or (complete and actual != expected):
            raise ValueError("Unexpected or missing artifact")
        for name in actual:
            compare(source / name, target / name, complete=complete)
    elif (
        not source.is_file()
        or not target.is_file()
        or target.read_bytes() != source.read_bytes()
    ):
        raise ValueError("Artifact conflict")


def reconcile(temp: Path, artifacts: Path) -> None:
    compare(temp, artifacts, complete=False)
    artifacts.mkdir(exist_ok=True)
    for path in sorted(temp.rglob("*")):
        dest = artifacts / path.relative_to(temp)
        if not dest.exists():
            if path.is_dir():
                dest.mkdir()
            else:
                publish(path, dest)
    compare(temp, artifacts, complete=True)
