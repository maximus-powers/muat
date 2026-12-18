"""Exclusive publications on the coordinator and isolated worker volumes."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Protocol

from metrics import Row, canonical, require, sha
from score_frozen import SCOPE, audit, checked, checksum, read, receipt, verify

TOKEN = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE
CLAIM = "confirmation/claim.json"
INTENT = "confirmation/intent.json"
ENTRY = "confirmation/entry.json"
OUTPUT = "confirmation/output.json"
FINAL = "confirmation/heldout.json"


class Volume(Protocol):
    def commit(self) -> None: ...
    def reload(self) -> None: ...


def publish(root: Path, name: str, body: bytes, volume: Volume) -> None:
    dest = checked(root, name)
    dest.parent.mkdir(exist_ok=True)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    require(checksum(dest) == sha(body), "publication readback")
    volume.commit()


def state(root: Path, spool: Path) -> list[int]:
    return [
        int(checked(base, key).exists())
        for base, key in (
            (root, CLAIM),
            (root, INTENT),
            (spool, ENTRY),
            (spool, OUTPUT),
            (root, FINAL),
        )
    ]


def authorize(token: str, binding: Row, decision: Row) -> None:
    require(
        hmac.compare_digest(token.encode(), TOKEN.encode())
        and binding["scope"] == SCOPE,
        "scope",
    )
    require(
        canonical(decision) == canonical(audit(binding)), "independent preclaim audit"
    )


def claim(
    study: Path,
    root: Path,
    spool: Path,
    registry: Path,
    volume: Volume,
    transfers: Volume,
    token: str,
    execution: str,
) -> Row:
    volume.reload()
    transfers.reload()
    dev, binding, status = verify(study)
    require(
        status == "sealed"
        and bool(execution.strip())
        and state(root, spool) == [0] * 5,
        "prior custody",
    )
    authorize(token, binding, read(checked(registry, "referee.json")))
    manifest = read(study / "manifest.json")
    require(
        checksum(checked(root, "bundle/manifest.json"))
        == checksum(study / "manifest.json"),
        "volume mismatch",
    )
    for name, expected in manifest["artifacts"].items():
        require(checksum(checked(root, "bundle/" + name)) == expected, "artifact drift")
    rec = {"execution": execution, "binding": binding, "input": dev["cases_sha256"]}
    publish(root, CLAIM, canonical(rec), volume)
    publish(root, INTENT, canonical(rec), volume)
    return rec


def evaluate(
    study: Path, root: Path, spool: Path, registry: Path, transfers: Volume, rec: Row
) -> bytes:
    dev, binding, status = verify(study)
    require(
        status == "sealed"
        and rec["binding"] == binding
        and rec["input"] == dev["cases_sha256"],
        "worker binding",
    )
    require(read(checked(registry, "referee.json")) == audit(binding), "worker audit")
    for name in (CLAIM, INTENT):
        require(checked(root, name).read_bytes() == canonical(rec), "worker intent")
    transfers.reload()
    require(state(root, spool) == [1, 1, 0, 0, 0], "redelivery")
    publish(spool, ENTRY, canonical(rec), transfers)
    path = checked(root, "bundle/heldout_input.json.gz")
    require(
        checksum(path) == read(study / "manifest.json")["artifacts"][path.name],
        "reserved input digest",
    )
    cases = read(path)
    require(sha(canonical(cases)) == rec["input"], "reserved case digest")
    common = read(study / "development.json.gz")["common"]
    data = canonical(receipt(common, cases, binding, rec["execution"]))
    publish(spool, OUTPUT, data, transfers)
    return data
