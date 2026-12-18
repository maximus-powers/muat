"""Reserve once, persist dispatch before waiting and commit only a validated replay."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from weight_decoding import resilient_stage2_custody as ledger

from score_frozen import require, sha, verified
from stage2_recovery.assembly import (
    COMMITMENT,
    RECEIPT,
    Handle,
    collect,
    dispatch,
    outputs,
    reservation,
    validate,
    verify,
)
from stage2_recovery.history import empty, entries, history, inputs
from stage2_recovery.records import (
    AUDIT,
    INDEX,
    KEY,
    PREFIX,
    TOKEN_HASH,
    Plan,
)

ANCHOR = KEY + "/receipt"


class Registry(Protocol):
    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool: ...
    def get(self, key: str) -> object: ...


def authorize(plan: Plan, token: str, audit: Path) -> None:
    if sha(token.encode()) != TOKEN_HASH:
        raise PermissionError("Wrong human recovery scope")
    entries(audit, {AUDIT})
    if verified(audit, AUDIT) != plan.audit:
        raise PermissionError("Independent recovery approval required")


def publish(cache: Path, volume: ledger.Volume, bodies: dict[str, bytes]) -> None:
    for name, body in bodies.items():
        # The locked helper uses O_CREAT | O_EXCL, fsync, length and SHA-256 read-back.
        ledger.publish_exclusive(cache, Path(PREFIX) / name, body)
    volume.commit()
    volume.reload()
    for name, body in bodies.items():
        require(
            verified(cache, PREFIX + "/" + name) == body, "Publication did not persist"
        )


def coordinate(
    plan: Plan,
    cache: Path,
    volume: ledger.Volume,
    audit: Path,
    token: str,
    owner: str,
    registry: Callable[[], Registry],
    spawn: Callable[[], Handle],
    attach: Callable[[str], Handle],
) -> str:
    """The registry is opened lazily, after all read-only checks pass."""
    volume.reload()
    authorize(plan, token, audit)
    history(cache, plan)
    empty(cache)
    inputs(cache)
    records = reservation(plan, owner)
    lock = sha(records[f"claims/{plan.pin}/plan.json"])
    authorize(plan, token, audit)
    empty(cache)
    claims = registry()
    if claims.get(ANCHOR) is not None or not claims.put(KEY, lock, skip_if_exists=True):
        raise FileExistsError("Recovery already reserved")
    root = cache / PREFIX
    root.mkdir()
    publish(cache, volume, records)

    def active() -> None:
        authorize(plan, token, audit)
        directories: dict[Path, set[str]] = {}
        for name in records:
            child = Path(name)
            while child.name:
                directories.setdefault(child.parent, set()).add(child.name)
                child = child.parent
        for path, names in directories.items():
            entries(root / path, names)
        require(
            claims.get(KEY) == lock and claims.get(ANCHOR) is None,
            "Lost recovery reservation",
        )
        for name, body in records.items():
            require(
                verified(cache, PREFIX + "/" + name) == body, "Changed recovery lock"
            )

    active()
    # Rehydrate all reusable handles before spending GPU time. Never attach the failure.
    handles: dict[int, Handle] = {}
    for i, call in enumerate(plan.calls):
        if i != INDEX:
            handle = attach(call)
            require(handle.object_id == call, "Wrong reattached call")
            handles[i] = handle
    active()
    replacement = spawn()
    call = replacement.object_id
    saved = dispatch(plan, owner, call)
    publish(cache, volume, saved)
    records.update(saved)
    active()
    handles[INDEX] = replacement
    scores = collect(plan, handles)
    result = outputs(plan, owner, call, scores)
    validate(plan, result)
    volume.reload()
    history(cache, plan)
    active()
    checksum = result.pop(COMMITMENT)
    publish(cache, volume, result)
    records.update(result)
    active()
    publish(cache, volume, {COMMITMENT: checksum})
    records[COMMITMENT] = checksum
    anchor = sha(result[RECEIPT])
    verify(plan, lambda name: verified(cache, PREFIX + "/" + name), anchor)
    active()
    require(
        claims.put(ANCHOR, anchor, skip_if_exists=True)
        and claims.get(ANCHOR) == anchor,
        "Receipt anchor conflict",
    )
    return anchor
