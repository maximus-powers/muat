"""Verify historical custody and reserve one independent CPU assembly."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import modal
from modal.types import FileEntryType

from pilot.custody import RESOURCES, VERSION, A, canonical, entries
from reserved_coordinator import APPROVALS, SCRATCH
from reserved_data import digest
from stage2_recovery.publication import write_new
from stage2_recovery.records import (
    ORIGINAL,
    RECOVERY_KEY,
    RETIRED_APPROVAL,
    RETIRED_BINDING,
    RETIRED_BINDINGS,
    SCOPE,
    SPENT_APPROVALS,
    V1_APPROVAL,
    V1_BINDING,
    V1_KEY,
    K,
    Plan,
    Record,
)

V1_LOCK = "recovery_lock.json"
V1_RECEIPT = "recovery_receipt.json"
LOCK = f"{SCOPE}/recovery_lock.json"
RECEIPT = f"{SCOPE}/recovery_receipt.json"
ANCHOR = "heldout_commitment.sha256"
MEASUREMENTS = "measurements.json"
RESULTS = ("claim.json", "lock.json", MEASUREMENTS)
EXECUTION = (RECOVERY_KEY, "execution")
COMMITMENT = (RECOVERY_KEY, "commitment")


@dataclass(frozen=True)
class Registry:
    claims: Any
    approvals: Any

    @classmethod
    def live(cls) -> Registry:
        return cls(
            modal.Dict.from_name(RESOURCES[A][1]), modal.Dict.from_name(APPROVALS)
        )

    def original(self, plan: Plan) -> None:
        claim = plan.ledger["claim"]
        if (
            self.approvals.get((K, claim["binding_sha256"])) != ORIGINAL
            or self.claims.get(K) != claim
            or self.claims.get((K, "execution")) != plan.auth
            or self.claims.contains((K, "commitment"))
        ):
            raise PermissionError("Original custody changed")

    def history(self, plan: Plan, state: Store) -> None:
        self.original(plan)
        prior = plan.ledger["recovery_v1"]
        expected = {
            (K, plan.ledger["claim"]["binding_sha256"]),
            (V1_KEY, RETIRED_BINDING),
            (V1_KEY, V1_BINDING),
        }
        active = (RECOVERY_KEY, plan.pin)
        keys = {
            k
            for k in self.approvals.keys()
            if isinstance(k, tuple) and k and k[0] in (K, V1_KEY, RECOVERY_KEY)
        }
        if (
            keys - {active} != expected
            or self.approvals.get((V1_KEY, RETIRED_BINDING)) != RETIRED_APPROVAL
            or self.approvals.get((V1_KEY, V1_BINDING)) != V1_APPROVAL
            or self.claims.get(V1_KEY) != prior["claim"]
            or self.claims.get((V1_KEY, "execution")) != prior["execution_sha256"]
            or self.claims.contains((V1_KEY, "commitment"))
            or V1_RECEIPT in state.names()
            or state.read(V1_LOCK) != canonical(prior["claim"])
        ):
            raise PermissionError("Historical recovery custody changed")
        if active in keys:
            self.authorize(plan.pin, self.approvals.get(active))

    def authorize(self, pin: str, approval: str) -> None:
        if (
            not isinstance(approval, str)
            or not re.fullmatch("[0-9a-f]{64}", approval)
            or not re.fullmatch("[0-9a-f]{64}", pin)
            or pin in RETIRED_BINDINGS
            or approval in SPENT_APPROVALS
            or self.approvals.get((RECOVERY_KEY, pin)) != approval
        ):
            raise PermissionError("Fresh independent recovery approval required")

    def empty(self, names: set[str]) -> None:
        if names & {SCOPE, V1_RECEIPT, MEASUREMENTS, ANCHOR} or any(
            self.claims.contains(k) for k in (RECOVERY_KEY, EXECUTION, COMMITMENT)
        ):
            raise FileExistsError("Recovery already spent or prior output present")

    def reserve(self, state: Path, record: Record) -> None:
        self.authorize(record["binding_sha256"], record["authorization_sha256"])
        self.empty(Store(state).names())
        if not self.claims.put(RECOVERY_KEY, record, skip_if_exists=True):
            raise FileExistsError("Recovery already claimed")
        if not self.claims.put(EXECUTION, digest(record), skip_if_exists=True):
            raise FileExistsError("Recovery execution consumed")
        store = Store(state)
        store.path(SCOPE).mkdir()
        write_new(store.path(LOCK), canonical(record))

    def verify_lock(self, plan: Plan, state: Store, record: Record) -> None:
        self.history(plan, state)
        self.authorize(plan.pin, record["authorization_sha256"])
        if (
            record["key"] != RECOVERY_KEY
            or record["binding_sha256"] != plan.pin
            or record["original_claim_sha256"] != plan.auth
            or not record["owner_id"]
            or not record["call_id"]
            or self.claims.get(RECOVERY_KEY) != record
            or self.claims.get(EXECUTION) != digest(record)
            or state.read(LOCK) != canonical(record)
        ):
            raise PermissionError("Recovery lock mismatch")


@dataclass(frozen=True)
class Store:
    """Use Volume APIs from the CLI and mounted files only inside the CPU job."""

    root: Path
    volume: modal.Volume | None = None

    def path(self, name: str) -> Path:
        relative = Path(name)
        path = self.root / relative
        if relative.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid custody path")
        if self.volume is None:
            # Only the authenticated mount itself may be a link. Walk from
            # the top so a linked parent is rejected before visiting its child.
            path = path.absolute()
            for part in (*reversed(path.parents), path):
                if part.is_symlink():
                    raise ValueError("Linked custody path")
        return path

    def names(self, folder: str = "") -> set[str]:
        path = self.path(folder)
        if self.volume is None:
            children = list(path.iterdir())
            if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in children):
                raise ValueError("Unsafe custody entry")
            return {p.name for p in children}
        listing = entries(self.volume, "/" if str(path) == "." else str(path))
        if any(
            e.type not in (FileEntryType.DIRECTORY, FileEntryType.FILE) for e in listing
        ):
            raise ValueError("Unsafe Volume entry")
        return {Path(e.path).name for e in listing}

    def read(self, name: str) -> bytes:
        path = self.path(name)
        if self.volume is not None:
            return b"".join(self.volume.read_file(str(path)))
        if not path.is_file():
            raise ValueError("Unsafe custody file")
        return path.read_bytes()

    def verify(self, name: str, expected: str, length: int | None = None) -> bytes:
        raw = self.read(name)
        if sha256(raw).hexdigest() != expected or (
            length is not None and len(raw) != length
        ):
            raise ValueError(f"Byte mismatch for {name}")
        return raw


def remote_state() -> Store:
    return Store(Path(VERSION) / "stage2", modal.Volume.from_name(RESOURCES[A][0]))


def verify_sources(plan: Plan, state: Store, spool: Store) -> None:
    ledger = plan.ledger
    if (
        state.names("inputs") != set(ledger["input_sha256"])
        or state.names("handles") != {f"{cid}.json" for cid in plan.calls}
        or spool.names() != set(plan.calls)
    ):
        raise ValueError("Input, handle or transfer inventory changed")
    for name, expected in ledger["state_sha256"].items():
        state.verify(name, expected)
    for name, expected in ledger["input_sha256"].items():
        state.verify("inputs/" + name, expected)

    def verify_one(row: Record) -> None:
        cid = row["call_id"]
        state.verify(f"handles/{cid}.json", row["handle_sha256"])
        spool.verify(cid, row["spool_sha256"], row["spool_bytes"])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(verify_one, plan.workers))


def preflight(plan: Plan, registry: Registry) -> Record:
    spool = Store(Path("."), modal.Volume.from_name(SCRATCH))
    return inspect_custody(plan, registry, remote_state(), spool)


def inspect_custody(
    plan: Plan, registry: Registry, state: Store, spool: Store
) -> Record:
    registry.history(plan, state)
    registry.empty(state.names())
    verify_sources(plan, state, spool)
    registry.history(plan, state)
    names = state.names()
    registry.empty(names)
    claim = plan.ledger["claim"]
    return {
        "original": {
            "approvals": int(registry.approvals.contains((K, claim["binding_sha256"]))),
            "claims": int(registry.claims.contains(K)),
            "execution": int(registry.claims.contains((K, "execution"))),
            "locks": int("lock.json" in names),
        },
        "recovery_v1": {
            "approvals": int(registry.approvals.contains((V1_KEY, V1_BINDING))),
            "claims": int(registry.claims.contains(V1_KEY)),
            "execution": int(registry.claims.contains((V1_KEY, "execution"))),
            "locks": int(V1_LOCK in names),
            "commitment": int(registry.claims.contains((V1_KEY, "commitment"))),
        },
        "recovery": {
            "approvals": int(registry.approvals.contains((RECOVERY_KEY, plan.pin))),
            "claims": int(registry.claims.contains(RECOVERY_KEY)),
            "execution": int(registry.claims.contains(EXECUTION)),
            "locks": int(SCOPE in names),
            "commitment": int(registry.claims.contains(COMMITMENT)),
        },
        "retired_approvals": int(
            registry.approvals.contains((V1_KEY, RETIRED_BINDING))
        ),
        "verified_transfers": len(plan.workers),
        "call_to_transfer_sha256": digest(plan.calls),
        MEASUREMENTS: MEASUREMENTS in names,
        ANCHOR: ANCHOR in names,
        "binding_sha256": plan.pin,
    }
