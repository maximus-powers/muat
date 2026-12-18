"""Validate worker identities and replay the exact three-file v2 export."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from weight_decoding import resilient_stage2_custody as ledger

from custody import copy_export
from score_frozen import canonical, replay, require, sha, verified
from stage2_recovery.entry import check_attempt
from stage2_recovery.records import (
    AUDIT,
    CLAIM,
    GPU,
    IMAGE,
    INDEX,
    KEY,
    NAMES,
    TERMINAL,
    TOKEN_HASH,
    WORKER,
    Plan,
    Record,
    check_call,
)

RECEIPT = "recovery_receipt.json"
COMMITMENT = "heldout/commitment.sha256"
REPLAY = "Held-out replay verified."
Read = Callable[[str], bytes]


class Handle(Protocol):
    @property
    def object_id(self) -> str: ...
    def get(self) -> Record: ...


def reservation(plan: Plan, owner: str) -> dict[str, bytes]:
    check_call(owner)
    require(owner not in plan.calls, "Reused coordinator ID")
    record = canonical(
        {
            "scope": KEY,
            "recovery_binding_sha256": plan.pin,
            "coordinator": owner,
            "original_claim_sha256": CLAIM,
            "audit_sha256": sha(plan.audit),
            "authorization_sha256": TOKEN_HASH,
            "worker": WORKER,
            "index": INDEX,
            "image_id": IMAGE,
            "options": GPU,
        }
    )
    return {
        "tokens/" + TOKEN_HASH: record,
        "bindings/" + sha(KEY.encode()): record,
        f"claims/{plan.pin}/plan.json": record,
        f"claims/{plan.pin}/{INDEX}.intent": canonical(WORKER),
    }


def dispatch(plan: Plan, owner: str, call: str) -> dict[str, bytes]:
    check_call(call)
    require(call not in (*plan.calls, owner), "Reused replacement ID")
    path = f"claims/{plan.pin}/"
    return {
        path + f"{INDEX}.json": canonical(
            [sha(reservation(plan, owner)[path + "plan.json"]), INDEX, call]
        )
    }


def collect(plan: Plan, handles: dict[int, Handle], replacement: Record) -> bytes:
    """Leave old results unopened if the replacement fails or returns incomplete data."""
    require(set(handles) == set(range(len(NAMES))) - {INDEX}, "Missing worker handles")
    rows = {}
    for i in [INDEX, *(j for j in range(len(NAMES)) if j != INDEX)]:
        worker = NAMES[i]
        if i == INDEX:
            result = replacement
        else:
            handle = handles[i]
            require(handle.object_id == plan.calls[i], "Changed handle")
            result = handle.get()
        require(
            isinstance(result, dict)
            and set(result) == {"worker", "claim", "scores"}
            and result["worker"] == worker
            and result["claim"] == CLAIM
            and isinstance(result["scores"], dict)
            and len(canonical(result)) <= 32768,
            "Invalid worker payload for " + worker,
        )
        scores = result["scores"]
        if i == INDEX:
            panels = json.loads(verified(plan.study, "dev_freeze_manifest.json"))[
                "panels"
            ]
            expected = {str(n) for n in panels["livecodebench"]["heldout"]}
            require(
                set(scores) == {"livecodebench"}
                and isinstance(scores["livecodebench"], dict)
                and set(scores["livecodebench"]) == expected
                and all(
                    type(v) is int and v in (0, 1)
                    for v in scores["livecodebench"].values()
                ),
                "Incomplete replacement",
            )
        rows[worker] = scores
    return canonical(rows)


def outputs(
    plan: Plan, owner: str, call: str, attempt: str, scores: bytes
) -> dict[str, bytes]:
    check_attempt(attempt)
    checksum = sha(plan.claim + scores)
    rows = json.loads(scores)
    require(
        scores == canonical(rows) and set(rows) == set(NAMES), "Noncanonical scores"
    )
    provenance = {
        "scope": KEY,
        "recovery_binding_sha256": plan.pin,
        "coordinator": owner,
        "original_claim_sha256": CLAIM,
        "audit_sha256": sha(plan.audit),
        "terminal_ledger_sha256": TERMINAL,
        "heldout_commitment": checksum,
        "replacement_call_id": call,
        "attempt_id": attempt,
        "image_id": IMAGE,
        "gpu": GPU["gpu"],
        "workers": [
            {
                "index": i,
                "worker": name,
                "mode": row["mode"],
                "call_id": call if i == INDEX else row["call_id"],
                "payload_sha256": sha(
                    canonical({"claim": CLAIM, "worker": name, "scores": rows[name]})
                ),
            }
            for i, (name, row) in enumerate(zip(NAMES, plan.workers, strict=True))
        ],
    }
    return {
        "heldout/claim.json": plan.claim,
        "heldout/scores.json": scores,
        RECEIPT: canonical(provenance),
        COMMITMENT: (checksum + "\n").encode(),
    }


def validate(plan: Plan, bodies: dict[str, bytes]) -> None:
    """Reject invalid groups, item IDs, code results, retention or floors before publication."""
    with TemporaryDirectory() as tmp:
        message = copy_export(
            plan.study, Path(tmp) / "export", lambda n: bodies["heldout/" + n]
        )
        require(message == REPLAY, "Frozen replay failed")


def verify(plan: Plan, read: Read, anchor: str) -> dict[str, bytes]:
    receipt = read(RECEIPT)
    require(sha(receipt) == anchor, "Wrong provenance digest")
    record = json.loads(receipt)
    owner, call = record["coordinator"], record["replacement_call_id"]
    expected = {
        **reservation(plan, owner),
        **dispatch(plan, owner, call),
        **outputs(plan, owner, call, record["attempt_id"], read("heldout/scores.json")),
    }
    for name, body in expected.items():
        require(read(name) == body, "Changed recovery evidence " + name)
    validate(plan, expected)
    return expected


def export(plan: Plan, read: Read, anchor: str, dest: Path) -> str:
    """Include the separate receipt and custody records outside heldout/."""
    bodies = verify(plan, read, anchor)
    require(dest.parent.resolve() == dest.parent.absolute(), "Linked destination")
    dest.mkdir()
    manifest = json.loads(verified(plan.study, "dev_freeze_manifest.json"))
    for name in [
        *manifest["files"],
        "dev_freeze_manifest.json",
        "scorer_binding.json",
        "SHA256SUMS",
    ]:
        ledger.publish_exclusive(dest, Path(name), verified(plan.study, name))
    for name, body in {AUDIT: plan.audit, **bodies}.items():
        ledger.publish_exclusive(dest, Path(name), body)
    return verify_export(plan, dest, anchor)


def verify_export(plan: Plan, dest: Path, anchor: str) -> str:
    require(verified(dest, AUDIT) == plan.audit, "Incorrect recovery audit")
    verify(plan, lambda name: verified(dest, name), anchor)
    require(
        verified(dest, "SHA256SUMS") == verified(plan.study, "SHA256SUMS"),
        "Different exported freeze",
    )
    message = replay(dest)
    require(message == REPLAY, "Incomplete export")
    return message
