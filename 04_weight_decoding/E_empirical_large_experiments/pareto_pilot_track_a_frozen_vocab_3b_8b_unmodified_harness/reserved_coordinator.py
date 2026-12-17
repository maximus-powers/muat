"""One human-authorized reservation with an independent, atomic execution marker."""

from __future__ import annotations

import gzip
import secrets
from pathlib import Path
from typing import Any

import modal

import spool
from pilot.custody import RESOURCES, A, canonical, commitment, key, reserve, sha
from pilot.policy import SIZES, matrix
from pilot.replay import read
from reserved_data import GROUPS, STATE, checkpoint, digest, inputs
from reserved_guard import summarize
from reserved_replay import check_heldout, verify
from reserved_results import add_scores, check_stock, evidence
from reserved_worker import harness_file, tasks_for

APPROVALS = "muat-frozen-vocabulary-track-a-approvals"
SCRATCH = "muat-frozen-vocabulary-track-a-confirmation-transfers"
STUDY = Path("/frozen/04_weight_decoding/E_empirical_large_experiments") / A


def write(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))


def consume(
    record: dict[str, str], binding: str, claims: Any, approvals: Any, folder: Path
) -> str:
    auth = digest(record)
    commitment(A, record, binding, auth)
    if (
        record["owner_id"] != modal.current_input_id()
        or record["call_id"] != modal.current_function_call_id()
        or approvals.get((key(A), binding)) != record["authorization_sha256"]
        or claims.get(key(A)) != record
        or (folder / "lock.json").is_symlink()
        or (folder / "lock.json").read_bytes()
        != canonical({**record, "claim_sha256": auth})
    ):
        raise PermissionError("Unauthenticated coordinator or changed approval")
    if not claims.put((key(A), "execution"), auth, skip_if_exists=True):
        raise FileExistsError("Confirmation execution consumed")
    write(folder / "consumed.json", {"claim_sha256": auth})
    return auth


MOUNT = Path("/cache")


def artifact_path(folder: Path, name: str) -> Path:
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid worker path")
    root = MOUNT.resolve(strict=True)
    path = root
    for part in (folder.relative_to(MOUNT) / relative).parts:
        path /= part
        if part == ".." or path.is_symlink():
            raise ValueError("Linked worker path")
    if path.resolve() != path or not path.is_relative_to(root) or path == root:
        raise ValueError("Invalid worker path")
    return path


def collect(
    scratch: Any, call: Any, arm: str, group: str, auth: str, files: dict[str, str]
) -> dict[str, Any]:
    folder = STATE / "artifacts" / call.object_id
    artifact_path(folder, "receipt.json").parent.mkdir(parents=True, exist_ok=False)
    hashes = set()
    for name, blob in spool.retrieve(scratch, call.object_id, call.get()).items():
        path = artifact_path(folder, name)
        if name != "receipt.json" and (
            "private" in Path(name).parts or not harness_file(Path(name))
        ):
            raise ValueError("Unexpected worker artifact")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(gzip.decompress(blob))
        hashes.add(sha(path))
    receipt = read(folder / "receipt.json")
    expected = {"guard"} if group == "guard" else set(tasks_for(arm, group))
    if (
        receipt["arm"] != arm
        or receipt["group"] != group
        or receipt["call_id"] != call.object_id
        or receipt["claim_sha256"] != auth
        or receipt["checkpoint_sha256"] != digest(files)
        or set(receipt["rows"]) != expected
        or (
            group != "guard"
            and any(
                r["raw_output_sha256"] not in hashes for r in receipt["rows"].values()
            )
        )
    ):
        raise ValueError("Inconsistent worker receipt")
    return receipt


def confirm(
    record: dict[str, str],
    binding: str,
    claims: Any,
    approvals: Any,
    volume: Any,
    workers: dict[str, Any],
    data: dict[str, Any],
    report: dict[str, Any],
) -> str:
    auth = consume(record, binding, claims, approvals, STATE)
    volume.commit()
    write(STATE / "claim.json", record)
    models = data["checkpoints"]
    tickets = {
        arm: {group: secrets.token_hex(32) for group in GROUPS} for arm in models
    }
    write(
        STATE / "execution.json",
        {
            "claim_sha256": auth,
            "checkpoints": models,
            "inputs": inputs(report),
            "tickets": {
                arm: {g: digest(t) for g, t in v.items()} for arm, v in tickets.items()
            },
        },
    )
    volume.commit()
    scratch = modal.Volume.from_name(SCRATCH)
    rows: dict[str, Any] = {
        arm: {
            t: {"status": s}
            for t, s in matrix().get(arm, {}).items()
            if s != "eligible"
        }
        for arm in models
    }
    guards = {}
    ids: dict[str, dict[str, str]] = {arm: {} for arm in models}
    handles = STATE / "handles"
    handles.mkdir()
    for phase in (SIZES, tuple(matrix())):
        pending = {}
        for arm in phase:
            for group, token in tickets[arm].items():
                if (
                    approvals.get((key(A), binding)) != record["authorization_sha256"]
                    or claims.get(key(A)) != record
                    or claims.get((key(A), "execution")) != auth
                ):
                    raise PermissionError("Execution approval changed")
                call = workers[group].spawn(arm, group, token, auth)
                ids[arm][group] = call.object_id
                write(
                    handles / (call.object_id + ".json"),
                    {"arm": arm, "group": group, "call_id": call.object_id},
                )
                pending[arm, group] = call
            volume.commit()
        for (arm, group), call in pending.items():
            receipt = collect(scratch, call, arm, group, auth, models[arm])
            if group == "guard":
                guards[arm] = receipt["rows"]["guard"]
            else:
                add_scores(rows, receipt, report)
            volume.commit()
        if phase == SIZES:
            check_stock(rows, data["heldout_floors"])
            if any(r["eos_rate"] < 0.5 for r in summarize(guards).values()):
                raise ValueError("Stock failed retention")
    result = {
        "stage": 2,
        "claim_sha256": auth,
        "checkpoints": models,
        "heldout": rows,
        "retention": guards,
        "G_heldout": summarize(guards),
        "calls": ids,
    }
    evidence(result, models)
    check_heldout(data, rows, report)
    write(STATE / "measurements.json", result)
    checksum = digest(
        {
            name: sha(STATE / name)
            for name in ("claim.json", "lock.json", "measurements.json")
        }
    )
    with (STATE / "heldout_commitment.sha256").open("x") as stream:
        stream.write(checksum + "\n")
    volume.commit()
    return checksum


def coordinate(binding: str, approval: str, workers: dict[str, Any]) -> str:
    from reserved_screen import verify_screen

    verify_screen(STUDY)
    owner = modal.current_input_id()
    call = modal.current_function_call_id()
    if (
        not owner
        or not call
        or sha(STUDY / "scorer_binding.json") != binding
        or verify(STUDY)
    ):
        raise PermissionError("A sealed, authenticated Modal coordinator is required")
    data = read(STUDY / "dev_freeze_manifest.json")
    volume = modal.Volume.from_name(RESOURCES[A][0])
    claims = modal.Dict.from_name(RESOURCES[A][1])
    approvals = modal.Dict.from_name(APPROVALS)
    record = {
        "key": key(A),
        "owner_id": owner,
        "call_id": call,
        "binding_sha256": binding,
        "authorization_sha256": approval,
    }
    volume.reload()
    if claims.contains((key(A), "execution")):
        raise FileExistsError("Execution already consumed")
    reserve(
        A,
        volume,
        claims,
        approvals,
        STATE,
        record,
        binding,
        checkpoint("3B"),
        data["checkpoints"]["3B"],
    )
    return confirm(
        record,
        binding,
        claims,
        approvals,
        volume,
        workers,
        data,
        read(STUDY / "results/prompt_screen.json"),
    )
