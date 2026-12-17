"""Authenticate the frozen study and the public record of the interrupted run."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pilot.custody import A, canonical, commitment, key, sha
from pilot.replay import read
from reserved_data import CODE, GROUPS, LIGHT, digest

Record = dict[str, Any]
K = key(A)
V1_KEY = f"{K}:cpu_assembly_recovery"
SCOPE = "cpu_assembly_recovery_v2"
RECOVERY_KEY = f"{K}:{SCOPE}"
V1_CALL = "fc-01MA2T1YZDQJ42AC9VV1SMC7PP"
V1_BINDING = "f16a8c190cd19a229df3fcf7c664a4920336a1cb138e0a9fc299d643b4193aab"
V1_APPROVAL = "5ff6c4287ab364db4c34c7af4a80e0a0aee12b2cf1fd45e36d3d38e4bbb5ed6d"
ORIGINAL = "8fae6cb7fc6be697a8d0d773a864ce4881b2619bf04fbd18f7d8c849729f36c1"
RETIRED_BINDING = "a2b1803a6536829b0ffe38361ecd0940d49406f894bcfbf08c71f3f1e05a4230"
RETIRED_APPROVAL = "07dee6e4e5afa631b2c1bec7fb159a7bde90837f56259f8fbe3eb454503bef88"
RETIRED_BINDINGS = frozenset((RETIRED_BINDING, V1_BINDING))
SPENT_APPROVALS = frozenset((ORIGINAL, RETIRED_APPROVAL, V1_APPROVAL))
FROZEN = {
    "dev_freeze_manifest.json": "97f4ccb5744db8f17fdfcc2ceee58be03d6f89438270c4bc54c4d0d62a976864",
    "scorer_binding.json": "500b9f42222da9ad52dc9d13382ca7835ffc1790da2e49de8b202dbcc05dda2f",
}
BINDING = "recovery_binding.json"
SUMS = "SHA256SUMS_RECOVERY"
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SEALED = "Development freeze verified. Stage 2 remains sealed."
REPLAYED = "Held-out replay verified."


def offline(study: Path, expected: str) -> None:
    result = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py"],
        text=True,
        cwd=study,
        env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if result.strip() != expected:
        raise ValueError("Unexpected frozen replay state")


def inventory(study: Path) -> Record:
    folder = study / "stage2_recovery"
    files = {}
    for path in folder.iterdir():
        if path.is_symlink():
            raise ValueError("Linked recovery source")
        if path.name == "__pycache__" and path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Unexpected recovery directory")
        if path.name not in (BINDING, SUMS):
            files[path.name] = sha(path)
    return {
        "key": RECOVERY_KEY,
        "study": {name: sha(study / name) for name in FROZEN},
        "files": files,
    }


def checksums(bound: Record, pin: str) -> bytes:
    hashes = dict(bound["study"])
    for name, value in {**bound["files"], BINDING: pin}.items():
        hashes["stage2_recovery/" + name] = value
    return "".join(
        f"{value}  {name}\n" for name, value in sorted(hashes.items())
    ).encode()


@dataclass(frozen=True)
class Plan:
    study: Path
    pin: str
    ledger: Record
    workers: list[Record]
    data: Record

    @property
    def auth(self) -> str:
        return digest(self.ledger["claim"])

    @property
    def calls(self) -> dict[str, str]:
        return {r["call_id"]: r["return_sha256"] for r in self.workers}

    @classmethod
    def load(cls, study: Path, pin: str) -> Plan:
        folder = study / "stage2_recovery"
        bound = inventory(study)
        if (
            pin in RETIRED_BINDINGS
            or study.name != A
            or folder.resolve() != folder.absolute()
            or bound["study"] != FROZEN
            or sha(folder / BINDING) != pin
            or (folder / BINDING).read_bytes() != canonical(bound)
            or (folder / SUMS).read_bytes() != checksums(bound, pin)
        ):
            raise ValueError("Recovery binding mismatch")
        scorer = read(study / "scorer_binding.json")["files"]
        if any(sha(study / name) != value for name, value in scorer.items()):
            raise ValueError("Frozen source mismatch")
        offline(study, SEALED)
        ledger = read(folder / "incident_ledger.json")
        manifest = read(folder / "worker_transfer_manifest.json")
        plan = cls(
            study,
            pin,
            ledger,
            manifest["workers"],
            read(study / "dev_freeze_manifest.json"),
        )
        plan.validate(manifest["call_to_transfer_sha256"])
        return plan

    def validate(self, mapping: str) -> None:
        ledger = self.ledger
        claim = ledger["claim"]
        attempt = ledger["pre_reservation_attempt"]
        prior = ledger["recovery_v1"]
        lock = prior["claim"]
        commitment(
            A,
            claim,
            FROZEN["scorer_binding.json"],
            ledger["state_sha256"]["claim.json"],
        )
        models = self.data["checkpoints"]
        if (
            ledger["study"] != FROZEN
            or claim["authorization_sha256"] != ORIGINAL
            or attempt["retired_binding_sha256"] != RETIRED_BINDING
            or attempt["retired_authorization_sha256"] != RETIRED_APPROVAL
            or lock["key"] != V1_KEY
            or lock["call_id"] != V1_CALL
            or lock["original_claim_sha256"] != self.auth
            or lock["binding_sha256"] != V1_BINDING
            or lock["authorization_sha256"] != V1_APPROVAL
            or not lock["owner_id"]
            or digest(lock) != prior["execution_sha256"]
            or set(ledger["input_sha256"]) != {*CODE, *LIGHT}
            or len(self.calls) != 104
            or len({r["input_id"] for r in self.workers}) != 104
            or digest(self.calls) != mapping
            or [(r["arm"], r["group"]) for r in self.workers]
            != sorted((a, g) for a in models for g in GROUPS)
        ):
            raise ValueError("Invalid incident inventory")
        tickets: dict[str, dict[str, str]] = {a: {} for a in models}
        for row in self.workers:
            handle = {k: row[k] for k in ("call_id", "arm", "group")}
            if (
                not re.fullmatch("fc-[A-Za-z0-9]+", row["call_id"])
                or row["handle_sha256"] != digest(handle)
                or row["status"] != "SUCCESS"
                or row["attempts"][-1]["status"] != "success"
                or row["function"] != "reserved_" + row["group"]
                or row["configured_retries"] != 0
                or row["return_sha256"] != row["spool_sha256"]
                or not re.fullmatch("[0-9a-f]{64}", row["return_sha256"])
                or not re.fullmatch("[0-9a-f]{64}", row["ticket_sha256"])
                or row["spool_bytes"] <= 0
            ):
                raise ValueError("Invalid worker identity or transfer")
            tickets[row["arm"]][row["group"]] = row["ticket_sha256"]
        execution = {
            "claim_sha256": self.auth,
            "checkpoints": models,
            "inputs": ledger["input_sha256"],
            "tickets": tickets,
        }
        if ledger["state_sha256"] != {
            "claim.json": self.auth,
            "lock.json": digest({**claim, "claim_sha256": self.auth}),
            "consumed.json": digest({"claim_sha256": self.auth}),
            "execution.json": digest(execution),
        }:
            raise ValueError("Original execution mismatch")
