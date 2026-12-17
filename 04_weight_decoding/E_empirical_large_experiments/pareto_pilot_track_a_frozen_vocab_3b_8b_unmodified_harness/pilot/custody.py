"""Read-only inventory and single-reservation checks. No dataset imports."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any

VERSION = "modern_11suite_v1"
A = "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
B = "pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness"
RESOURCES = {
    A: ("muat-frozen-vocabulary-track-a", "muat-frozen-vocabulary-track-a-claims"),
    B: ("muat-blueprint-development", "muat-blueprint-confirmation"),
}


def key(study: str) -> str:
    if study not in RESOURCES:
        raise ValueError("Unknown study")
    return f"{study}:{VERSION}:stage2"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj: object) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def inventory(study: str, claims: Any, folder: Path) -> dict[str, int]:
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Linked custody directory")
    names = {p.name for p in folder.iterdir()} if folder.exists() else set()
    return {
        "claims": int(claims.contains(key(study))),
        "locks": int("lock.json" in names),
        "outputs": len(names - {"lock.json"}),
    }


def preflight(study: str) -> dict[str, int]:
    import time

    from modal.exception import ResourceExhaustedError

    for delay in (2, 4, 8, 16, 32):
        try:
            return _preflight(study)
        except ResourceExhaustedError:
            time.sleep(delay)
    return _preflight(study)


def _preflight(study: str) -> dict[str, int]:
    import modal

    volume, register = RESOURCES[study]
    vol = modal.Volume.from_name(volume, create_if_missing=False)
    claims = modal.Dict.from_name(register, create_if_missing=False)
    prefix = VERSION + "/stage2"
    # Listing the parent first distinguishes absent state from unavailable storage.
    names = {entry.path.strip("/") for entry in vol.listdir("/")}
    contents = (
        {e.path.strip("/") for e in vol.listdir(VERSION)} if VERSION in names else set()
    )
    if prefix in contents:
        contents = {e.path.strip("/") for e in vol.listdir(prefix, recursive=True)}
    files = {
        p.removeprefix(prefix + "/") for p in contents if p.startswith(prefix + "/")
    }
    return {
        "claims": int(claims.contains(key(study))),
        "locks": int("lock.json" in files),
        "outputs": len(files - {"lock.json"}),
    }


def commitment(
    study: str, record: dict[str, str], binding: str, authenticated: str
) -> None:
    if (
        set(record)
        != {"key", "binding_sha256", "owner_id", "call_id", "authorization_sha256"}
        or record["key"] != key(study)
        or record["binding_sha256"] != binding
        or not re.fullmatch("[a-f0-9]{64}", binding)
        or not re.fullmatch("[a-f0-9]{64}", record["authorization_sha256"])
        or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", record["owner_id"])
        or not re.fullmatch("fc-[A-Za-z0-9]+", record["call_id"])
        or not hmac.compare_digest(
            hashlib.sha256(canonical(record)).hexdigest(), authenticated
        )
    ):
        raise PermissionError("Claim differs from the authenticated commitment")


def verify_checkpoint(folder: Path, expected: dict[str, str]) -> None:
    if (
        not expected
        or "config.json" not in expected
        or "tokenizer.json" not in expected
        or not any(n.endswith(".safetensors") for n in expected)
        or folder.is_symlink()
        or not folder.is_dir()
        or set(expected) != {p.name for p in folder.iterdir()}
    ):
        raise ValueError("Invalid checkpoint inventory")
    for name, value in expected.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha(path) != value:
            raise ValueError("Checkpoint drift")


def reloaded_worker(
    study: str,
    volume: Any,
    claims: Any,
    folder: Path,
    record: dict[str, str],
    binding: str,
    authenticated: str,
    checkpoint: Path,
    expected: dict[str, str],
) -> None:
    volume.reload()
    commitment(study, record, binding, authenticated)
    lock = folder / "lock.json"
    if (
        lock.is_symlink()
        or lock.read_bytes() != canonical({**record, "claim_sha256": authenticated})
        or claims.get(key(study)) != record
        or inventory(study, claims, folder) != {"claims": 1, "locks": 1, "outputs": 0}
    ):
        raise PermissionError("Reloaded custody state differs")
    verify_checkpoint(checkpoint, expected)


def reserve(
    study: str,
    volume: Any,
    claims: Any,
    approvals: Any,
    folder: Path,
    record: dict[str, str],
    binding: str,
    checkpoint: Path,
    expected: dict[str, str],
) -> str:
    """For a future approved coordinator. No CLI exposes this operation during development."""
    authenticated = hashlib.sha256(canonical(record)).hexdigest()
    commitment(study, record, binding, authenticated)
    approval = record["authorization_sha256"]
    if approvals.get((key(study), binding)) != approval:
        raise PermissionError("Missing independent approval")
    if any(inventory(study, claims, folder).values()) or not claims.put(
        key(study), record, skip_if_exists=True
    ):
        raise FileExistsError("Confirmation already reserved")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock.json").open("xb") as stream:
        stream.write(canonical({**record, "claim_sha256": authenticated}))
    volume.commit()
    reloaded_worker(
        study,
        volume,
        claims,
        folder,
        record,
        binding,
        authenticated,
        checkpoint,
        expected,
    )
    if approvals.get((key(study), binding)) != approval:
        raise PermissionError("Approval changed")
    return authenticated


def entries(volume: Any, path: str, *, recursive: bool = False) -> list[Any]:
    """Back off when multiple development workers list the shared volume."""
    import time

    from modal.exception import ResourceExhaustedError

    for delay in (3, 8, 16, 32, 64):
        try:
            return list(volume.listdir(path, recursive=recursive))
        except ResourceExhaustedError:
            time.sleep(delay)
    return list(volume.listdir(path, recursive=recursive))
