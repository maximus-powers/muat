"""Durable dispatch and attempt evidence on the separate worker Volume."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from weight_decoding import resilient_stage2_custody as ledger

from score_frozen import canonical, require, sha, verified
from stage2_recovery.history import entries


def check_attempt(attempt: str) -> None:
    require(isinstance(attempt, str), "Missing worker attempt")
    identifier = UUID(attempt)
    require(
        identifier.version == 4 and str(identifier) == attempt, "Invalid worker attempt"
    )


@dataclass(frozen=True)
class EntrySpool:
    root: Path
    volume: ledger.Volume

    def empty(self) -> None:
        self.volume.reload()
        entries(self.root, set())

    def issue(self, dispatch: bytes) -> None:
        self.empty()
        ledger.publish_exclusive(self.root, Path("dispatch.json"), dispatch)
        self.volume.commit()
        self.volume.reload()
        entries(self.root, {"dispatch.json"})
        require(
            verified(self.root, "dispatch.json") == dispatch,
            "Lost dispatch authorization",
        )

    def verify(self, dispatch: bytes, binding: str, call: str, attempt: str) -> None:
        self.volume.reload()
        check_attempt(attempt)
        marker = binding + ".json"
        witness = attempt + ".sha256"
        entries(self.root, {"dispatch.json", "worker_entry", witness})
        entries(self.root / "worker_entry", {marker})
        expected = canonical(
            {
                "attempt_id": attempt,
                "binding": binding,
                "call_id": call,
                "dispatch_sha256": sha(dispatch),
            }
        )
        require(
            verified(self.root, "dispatch.json") == dispatch
            and verified(self.root, "worker_entry/" + marker) == expected
            and verified(self.root, witness) == sha(expected).encode(),
            "Worker entry mismatch",
        )
