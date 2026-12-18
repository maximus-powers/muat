"""Bind every recovery source, the unmodified scorer and the terminal ledger."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from score_frozen import (
    ARMS,
    DIRECTIVE,
    PACKAGES,
    SCOPE,
    SPOOL,
    canonical,
    file_sha,
    inspect,
    plan,
    require,
    sha,
    verified,
)

Record = dict[str, Any]
STUDY = Path(__file__).resolve().parents[1]
FOLDER = "stage2_recovery"
BINDING = "recovery_binding.json"
SUMS = "SHA256SUMS"
KEY = SCOPE + "_recovery"
PREFIX = SPOOL + "_recovery"
REFEREE = "muat-study45-independent-audit-v2-recovery"
AUDIT = "recovery_audit.json"
REGISTRY = "muat-study45-stage2-v2-recovery-claims"
VOLUME = "muat-study45-flagship-shootout-vol"
ENTRY_VOLUME = "muat-study45-v2-recovery-spool"
CLAIM = "dd07afd0a32c7c289c84f148944e0ec2cf4c7d6dee25bda173e4fcb7ae4c8e43"
PLAN = "6ea6c9f0470c02fb759cb501ea5fb242ec0957e4969a86ff3be45b61553a11d4"
TERMINAL = "53d6388559f797d6bbf37d89c8050dbf962e3d4c76b0ea2408123e6d6e0253eb"
INDEX = 178
WORKER = "7B-moe/live"
FAILED = "fc-01MA3TY72M8981J88VWQAD9Y4W"
IMAGE = "im-2GusUWkNT2dzoduxA4x2NB"
TOKEN_HASH = sha(f"human:{DIRECTIVE}:{KEY}".encode())
FROZEN = {
    "dev_freeze_manifest.json": "7d6f29f1ee2a1e40de3d7ed6b66c7852b86396127256f72c21ae5fcad52c0b67",
    "scorer_binding.json": "df2ea0631565d23a19744837a1c2c164cc84e7d14e4bcc038ef9265f8a609a40",
    SUMS: "be17a5c62ff78977d232c441150837e11e33e861b6c8e547cd3e9b1ac60f0a37",
}
GPU = {
    "gpu": "A100-80GB",
    "nonpreemptible": False,
    "retries": 0,
    "block_network": True,
    "restrict_modal_access": True,
    "single_use_containers": True,
    "timeout": 7200,
    "max_containers": 1,
    "cpu": 6,
    "memory": 49152,
}
CPU = {
    "gpu": None,
    "nonpreemptible": True,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 1,
    "timeout": 14400,
}
NAMES = plan(ARMS)


def check_call(call: str) -> None:
    require(
        isinstance(call, str) and re.fullmatch(r"fc-[A-Z0-9]{26}", call) is not None,
        "Invalid call ID",
    )


def freeze(study: Path) -> tuple[Record, bytes]:
    for name, digest in FROZEN.items():
        require(file_sha(study, name) == digest, "Frozen digest mismatch")
    manifest, hashes = inspect(study)
    for marker in ("heldout", "SYNTHETIC"):
        path = study / marker
        require(
            not path.is_symlink() and not path.exists(), "Expected sealed v2 freeze"
        )
    proof = {
        "scope": SCOPE,
        "status": "independent-pass",
        "binding": hashes,
        "synthetic": False,
    }
    claim = canonical({**proof, "audit_sha256": sha(canonical(proof))})
    require(sha(claim) == CLAIM, "Wrong v2 claim")
    return manifest, claim


def inventory(study: Path, terminal: Record) -> Record:
    """Reconstruct the original diagnostics bytes independently of recovery policy."""
    require(sha(canonical(terminal)) == TERMINAL, "Terminal ledger drift")
    directory = study / FOLDER
    require(not directory.is_symlink(), "Linked recovery directory")
    files = {}
    for path in directory.iterdir():
        require(not path.is_symlink(), "Linked recovery source")
        if path.name == "__pycache__" and path.is_dir():
            continue
        require(path.is_file(), "Unexpected recovery directory")
        if path.name not in (BINDING, SUMS):
            files[path.name] = file_sha(directory, path.name)
    workers = []
    for i, (name, row) in enumerate(zip(NAMES, terminal["worker_calls"], strict=True)):
        check_call(row["call_id"])
        require(row["index"] == i and row["worker"] == name, "Worker order changed")
        if i == INDEX:
            require(
                name == WORKER
                and row["call_id"] == FAILED
                and row["status"] == "FAILURE",
                "Wrong replacement",
            )
            workers.append({**row, "mode": "single_use_a100_80gb", **GPU})
        else:
            require(row["status"] == "SUCCESS", "Cannot reattach unsuccessful worker")
            workers.append({**row, "mode": "reattach_readonly"})
    require(len({r["call_id"] for r in workers}) == 196, "Duplicate worker")
    return {
        "key": KEY,
        "prefix": PREFIX,
        "referee_volume": REFEREE,
        "receipt": "/" + AUDIT,
        "authorization_sha256": TOKEN_HASH,
        "registry": REGISTRY,
        "worker_entry_volume": ENTRY_VOLUME,
        "files": files,
        "study": FROZEN,
        "workspace_sha256": PACKAGES,
        "claim_sha256": CLAIM,
        "plan_sha256": PLAN,
        "terminal_ledger_sha256": TERMINAL,
        "terminal": {k: v for k, v in terminal.items() if k != "worker_calls"},
        "coordinator": CPU,
        "workers": workers,
        "replacement": {
            "image": "live",
            "image_id": IMAGE,
            "index": INDEX,
            "entrypoint": "/cache/stage1/frozen_v2/shard.py",
            "shard_sha256": file_sha(study, "shard.py"),
            "image_recipe_sha256": file_sha(study, "modal_runs.py"),
            "launcher_sha256": file_sha(study, "confirmation.py"),
            "container": "ta-01MA3YGFDAA78GVA7KJM0VDBJR",
            "reason": "pre-generation KV cache capacity",
            "generated": 0,
            "scored": 0,
        },
    }


def checksums(bound: Record, pin: str) -> bytes:
    files = {**bound["files"], BINDING: pin}
    hashes = {**FROZEN, **{FOLDER + "/" + k: v for k, v in files.items()}}
    return "".join(f"{h}  {n}\n" for n, h in sorted(hashes.items())).encode()


@dataclass(frozen=True)
class Plan:
    study: Path
    pin: str
    claim: bytes
    workers: tuple[Record, ...]

    @classmethod
    def load(cls, study: Path, pin: str) -> Plan:
        _, claim = freeze(study)
        raw = verified(study, FOLDER + "/" + BINDING)
        require(sha(raw) == pin, "Wrong recovery digest")
        bound = json.loads(raw)
        rows = [
            {k: v for k, v in row.items() if k != "mode" and k not in GPU}
            for row in bound["workers"]
        ]
        expected = inventory(study, {**bound["terminal"], "worker_calls": rows})
        require(raw == canonical(expected), "Changed recovery binding")
        require(
            verified(study, FOLDER + "/" + SUMS) == checksums(expected, pin),
            "Changed recovery inventory",
        )
        return cls(study, pin, claim, tuple(expected["workers"]))

    @property
    def audit(self) -> bytes:
        return canonical(
            {
                "scope": KEY,
                "status": "independent-pass",
                "synthetic": False,
                "recovery_binding_sha256": self.pin,
                "original_claim_sha256": CLAIM,
                "terminal_ledger_sha256": TERMINAL,
            }
        )

    @property
    def calls(self) -> tuple[str, ...]:
        return tuple(row["call_id"] for row in self.workers)
