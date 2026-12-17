"""Durable, fail-closed consumption of one human-approved confirmation."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from pilot.custody import RESOURCES, VERSION, B, canonical, sha, verify_checkpoint

PANEL = "confirmed_panel"
STATE = Path(PANEL) / "stage2"
KEY = f"{B}:{VERSION}:{PANEL}:stage2"
EXECUTION = KEY + ":execution"
COMMITMENT = KEY + ":commitment"
APPROVALS = "muat-blueprint-independent-approvals"
EXPORT = ("claim.json", "lock.json", "execution.json", "measurements.json")


def preflight() -> dict[str, int]:
    import modal

    volume, register = RESOURCES[B]
    claims = modal.Dict.from_name(register)
    vol = modal.Volume.from_name(volume)
    prefix = Path(VERSION) / STATE
    contents = {p.path.strip("/") for p in vol.listdir(VERSION)}
    if str(prefix.parent) in contents:
        contents = {p.path.strip("/") for p in vol.listdir(str(prefix.parent))}
    files = (
        {p.path.strip("/") for p in vol.listdir(str(prefix), recursive=True)}
        if str(prefix) in contents
        else set()
    )
    lock = str(prefix / "lock.json")
    marker = str(prefix / "execution.json")
    return {
        "claims": int(claims.contains(KEY)),
        "execution": int(claims.contains(EXECUTION) or marker in files),
        "locks": int(lock in files),
        "outputs": len(files - {lock, marker}) + int(claims.contains(COMMITMENT)),
    }


def commitment(claim: dict[str, str], binding: str, authenticated: str) -> None:
    if (
        set(claim)
        != {"key", "binding_sha256", "authorization_sha256", "owner_id", "call_id"}
        or claim["key"] != KEY
        or claim["binding_sha256"] != binding
        or not re.fullmatch("[a-f0-9]{64}", binding)
        or not re.fullmatch("[a-f0-9]{64}", claim["authorization_sha256"])
        or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", claim["owner_id"])
        or not re.fullmatch("fc-[A-Za-z0-9]+", claim["call_id"])
        or hashlib.sha256(canonical(claim)).hexdigest() != authenticated
    ):
        raise PermissionError("Invalid confirmation claim")


def authorization(token: str) -> str:
    if not re.fullmatch(
        r"human:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        token,
    ):
        raise PermissionError("Require canonical human UUIDv4 approval")
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def marker(study: Path, claim: dict[str, str], authenticated: str) -> dict[str, str]:
    binding = sha(study / "scorer_binding.json")
    commitment(claim, binding, authenticated)
    return {
        **claim,
        "claim_sha256": authenticated,
        "manifest_sha256": sha(study / "dev_freeze_manifest.json"),
    }


def approved(approvals: Any, record: dict[str, str]) -> None:
    index = (KEY, record["manifest_sha256"], record["binding_sha256"])
    if approvals.get(index) != record["authorization_sha256"]:
        raise PermissionError("Approval missing or changed")


def claim_once(
    study: Path,
    root: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    token: str,
    call: str,
    owner: str,
    files: dict[str, str],
) -> tuple[dict[str, str], str]:
    binding = sha(study / "scorer_binding.json")
    claim = {
        "key": KEY,
        "owner_id": owner,
        "call_id": call,
        "binding_sha256": binding,
        "authorization_sha256": authorization(token),
    }
    record = marker(study, claim, hashlib.sha256(canonical(claim)).hexdigest())
    approved(approvals, record)
    volume.reload()
    if claims.contains(EXECUTION) or claims.contains(COMMITMENT):
        raise FileExistsError("Prior execution")
    folder = root / STATE
    if (
        folder.parent.is_symlink()
        or folder.is_symlink()
        or folder.exists()
        or not claims.put(KEY, claim, skip_if_exists=True)
    ):
        raise FileExistsError("Confirmation already reserved")
    authenticated = record["claim_sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock.json").open("xb") as stream:
        stream.write(canonical({**claim, "claim_sha256": authenticated}))
    volume.commit()
    volume.reload()
    check_lock(folder, record, consumed=False)
    if claims.get(KEY) != claim or {p.name for p in folder.iterdir()} != {"lock.json"}:
        raise PermissionError("Reservation changed after reload")
    verify_checkpoint(root / "sources/1.5B", files)
    approved(approvals, record)
    return claim, authenticated


def check_lock(folder: Path, record: dict[str, str], *, consumed: bool) -> None:
    lock = folder / "lock.json"
    execution = folder / "execution.json"
    if (
        folder.parent.parent.is_symlink()
        or folder.is_symlink()
        or folder.parent.is_symlink()
        or lock.is_symlink()
        or lock.read_bytes()
        != canonical({k: v for k, v in record.items() if k != "manifest_sha256"})
        or (
            consumed
            and (execution.is_symlink() or execution.read_bytes() != canonical(record))
        )
    ):
        raise PermissionError("Execution lock mismatch")


def check_active(
    folder: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    claim: dict[str, str],
    record: dict[str, str],
) -> None:
    volume.reload()
    approved(approvals, record)
    check_lock(folder, record, consumed=True)
    if (
        claims.get(KEY) != claim
        or claims.get(EXECUTION) != record
        or claims.contains(COMMITMENT)
        or {p.name for p in folder.iterdir()} != {"lock.json", "execution.json"}
    ):
        raise PermissionError("Execution state changed")


def consume(
    study: Path,
    folder: Path,
    volume: Any,
    claims: Any,
    approvals: Any,
    claim: dict[str, str],
    authenticated: str,
    token: str,
    call: str,
    owner: str,
) -> dict[str, str]:
    record = marker(study, claim, authenticated)
    if (call, owner, authorization(token)) != (
        claim["call_id"],
        claim["owner_id"],
        claim["authorization_sha256"],
    ):
        raise PermissionError("Wrong execution owner or provenance")
    approved(approvals, record)
    volume.reload()
    check_lock(folder, record, consumed=False)
    if claims.get(KEY) != claim:
        raise PermissionError("Wrong reservation")
    if (
        {p.name for p in folder.iterdir()} != {"lock.json"}
        or claims.contains(COMMITMENT)
        or not claims.put(EXECUTION, record, skip_if_exists=True)
    ):
        raise FileExistsError("Execution already consumed")
    # No rollback. A crash between the registry and Volume writes burns the run.
    with (folder / "execution.json").open("xb") as out:
        out.write(canonical(record))
    volume.commit()
    check_active(folder, volume, claims, approvals, claim, record)
    return record
