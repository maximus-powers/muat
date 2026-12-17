"""Canonical exports and externally anchored claim commitments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from barrier import validate_claim

Row = dict[str, Any]
VERSION = "template_aware_v2"


def claim_key(root: Path) -> str:
    return f"{root.name}:{VERSION}:stage2"


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing artifact")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(payload: Row) -> Row:
    return dict(json.loads(json.dumps(payload, allow_nan=False)))


def emit(path: Path, payload: Row) -> None:
    path.write_text(
        json.dumps(
            canonical(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    )


EXPORT_FILES = (
    "heldout_lock.json",
    "heldout_receipt.json",
    "heldout_vectors.json",
    "heldout_summary.json",
)


def make_receipt(directory: Path, bound: str) -> Row:
    lock = directory / "heldout_lock.json"
    claim = validate_claim(read(lock), bound)
    lock_hash = digest(lock)
    raw = json.dumps(claim, sort_keys=True, separators=(",", ":")) + "\n"
    if raw.encode() != lock.read_bytes():
        raise ValueError("noncanonical lock")
    fields = {
        "owner": claim["owner"],
        "authorization_sha256": hashlib.sha256(
            claim["authorization"].encode()
        ).hexdigest(),
        "binding_sha256": bound,
        "call_id": claim["call_id"],
        "vectors_sha256": digest(directory / "heldout_vectors.json"),
        "lock_sha256": lock_hash,
    }
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        claim, **fields, claim_commitment_sha256=hashlib.sha256(encoded).hexdigest()
    )
