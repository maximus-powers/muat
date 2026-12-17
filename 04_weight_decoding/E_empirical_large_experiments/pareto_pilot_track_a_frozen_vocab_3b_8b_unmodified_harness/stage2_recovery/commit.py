"""Single-use assembly, durable verification and four-file export."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from pilot.custody import canonical, sha
from reserved_data import digest
from stage2_recovery.assembly import assemble, compare, reconcile
from stage2_recovery.custody import (
    ANCHOR,
    COMMITMENT,
    LOCK,
    MEASUREMENTS,
    RECEIPT,
    RESULTS,
    Registry,
    Store,
    verify_sources,
)
from stage2_recovery.publication import write_new
from stage2_recovery.records import RECOVERY_KEY, REPLAYED, SCOPE, Plan, Record, offline


def receipt(plan: Plan, record: Record, checksum: str) -> Record:
    return {
        "recovery": record,
        "call_to_transfer_sha256": digest(plan.calls),
        "transfers": len(plan.workers),
        "heldout_commitment": checksum,
    }


def verified_output(
    plan: Plan, registry: Registry, state: Store, record: Record, checksum: str
) -> dict[str, bytes]:
    registry.verify_lock(plan, state, record)
    if (
        state.names(SCOPE) != {Path(LOCK).name, Path(RECEIPT).name}
        or state.read(RECEIPT) != canonical(receipt(plan, record, checksum))
        or state.read(ANCHOR) != (checksum + "\n").encode("ascii")
    ):
        raise ValueError("Uncommitted recovery receipt")
    expected = plan.ledger["state_sha256"]
    output = {name: state.read(name) for name in RESULTS}

    hashes = {name: sha256(body).hexdigest() for name, body in output.items()}
    if digest(hashes) != checksum or any(
        hashes[k] != expected[k] for k in ("claim.json", "lock.json")
    ):
        raise ValueError("Committed output mismatch")
    return {**output, ANCHOR: (checksum + "\n").encode("ascii")}


def finalize(
    plan: Plan,
    registry: Registry,
    volume: modal.Volume,
    state: Path,
    spool: Store,
    approval: str,
) -> str:
    owner, call = modal.current_input_id(), modal.current_function_call_id()
    if not owner or not call:
        raise PermissionError("Detached CPU input required")
    record = {
        "key": RECOVERY_KEY,
        "binding_sha256": plan.pin,
        "authorization_sha256": approval,
        "original_claim_sha256": plan.auth,
        "owner_id": owner,
        "call_id": call,
    }
    mounted = Store(state)

    def check_active() -> None:
        registry.verify_lock(plan, mounted, record)
        if (
            owner != modal.current_input_id()
            or call != modal.current_function_call_id()
            or mounted.names() & {MEASUREMENTS, ANCHOR}
            or mounted.names(SCOPE) != {Path(LOCK).name}
            or registry.claims.contains(COMMITMENT)
        ):
            raise PermissionError("Inactive recovery or prior output")

    volume.reload()
    registry.history(plan, mounted)
    registry.authorize(plan.pin, approval)
    registry.empty(mounted.names())
    verify_sources(plan, mounted, spool)
    registry.history(plan, mounted)
    registry.reserve(state, record)
    volume.commit()
    volume.reload()
    check_active()
    verify_sources(plan, mounted, spool)
    check_active()
    with TemporaryDirectory(dir="/tmp") as path:
        temp = Path(path)
        result = assemble(plan, spool, temp)
        check_active()
        reconcile(temp, state / "artifacts")
        check_active()
        write_new(mounted.path(MEASUREMENTS), canonical(result))
        checksum = digest({name: sha(state / name) for name in RESULTS})
        write_new(mounted.path(ANCHOR), (checksum + "\n").encode("ascii"))
        write_new(mounted.path(RECEIPT), canonical(receipt(plan, record, checksum)))
        volume.commit()
        volume.reload()
        compare(temp, state / "artifacts", complete=True)
        verify_sources(plan, mounted, spool)
        verified_output(plan, registry, mounted, record, checksum)
        if not registry.claims.put(COMMITMENT, checksum, skip_if_exists=True):
            raise FileExistsError("Recovery was already committed")
        if registry.claims.get(COMMITMENT) != checksum:
            raise ValueError("Commitment did not persist")
    return checksum


def export(plan: Plan, registry: Registry, state: Store, approval: str) -> str:
    registry.authorize(plan.pin, approval)
    record = registry.claims.get(RECOVERY_KEY)
    checksum = registry.claims.get(COMMITMENT)
    if (
        not isinstance(checksum, str)
        or not record
        or record["authorization_sha256"] != approval
    ):
        raise PermissionError("Missing recovery commitment")
    bodies = verified_output(plan, registry, state, record, checksum)
    folder = plan.study / "results/stage2"
    anchor = plan.study / ANCHOR
    if folder.resolve() != folder.absolute() or anchor.exists() or anchor.is_symlink():
        raise FileExistsError("Unsafe or occupied export destination")
    folder.mkdir()
    for name, body in bodies.items():
        path = anchor if name == ANCHOR else folder / name
        write_new(path, body)
        if path.read_bytes() != body:
            raise ValueError("Export copy mismatch")
    if digest({name: sha(folder / name) for name in RESULTS}) != checksum:
        raise ValueError("Local export commitment mismatch")
    offline(plan.study, REPLAYED)
    return checksum
