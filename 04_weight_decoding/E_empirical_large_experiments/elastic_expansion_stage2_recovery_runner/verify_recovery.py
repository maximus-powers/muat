"""Verify the sibling and frozen study using only the standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

HERE = Path(__file__).resolve().parent
STUDY = "elastic_dense_expansion_and_repacking_1b_8b"
ORIGINAL = HERE.parent / STUDY
BOUND = HERE / "recovery_binding.json"
SUMS = HERE / "SHA256SUMS_RECOVERY"
ORIGINAL_SHA = "73116c096c3fbd2a29409df7706c830694a8154003fad422fb4eba1305e79fb5"
MANIFEST_SHA = "e91f223867c4b9f72c8ca54db47066a7ed6a607bced39368acbab8f0d659d857"
SCORER_SHA = "ea67a9844c2acea42d10477b472cec50dd7739b8a041947780cca3701232d5fd"
FIRST = "ta-01MA073PANJN3BNQQ7RM8YG8NR"
KEY = STUDY + ":stage2_recovery_v1"
VOLUME = "vo-ZAdu4iGhzULMl2hMn1InkG"
EVIDENCE = HERE / "attempt1_abort_evidence.json"
RECEIPT = "heldout_recovery_receipt.json"
OUTPUTS = {
    "heldout_" + f
    for f in ("paired_vectors.json", "summary.json", "report.md", "receipt.json")
}
Record = dict[str, Any]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def original_inventory() -> None:
    for name, count, expected in (
        (
            "SHA256SUMS",
            24,
            "190f602e107753e04058c308871d28ecb2f012a02ce61d5374540fa5343364f8",
        ),
        (
            "stage2_scorer/SHA256SUMS_STAGE2",
            4,
            "2a6ebf8637ef812d3170bcf1574f09439bab213b9770d8f755f8a0c5472730b7",
        ),
    ):
        data = (ORIGINAL / name).read_bytes()
        check(
            sha(data) == expected and len(data.splitlines()) == count,
            "Original inventory changed",
        )
        for line in data.decode().splitlines():
            digest, filename = line.split("  ")
            path = ORIGINAL / filename
            check(not path.is_symlink() and sha(path.read_bytes()) == digest, filename)


if TYPE_CHECKING:
    import freeze
    import score_frozen as frozen
else:
    original_inventory()
    sys.path.insert(0, str(ORIGINAL))
    freeze = import_module("freeze")
    frozen = import_module("score_frozen")

__all__ = ["freeze", "frozen"]


def binding() -> Record:
    original_inventory()
    manifest = frozen.verify()
    check(
        frozen.HERE == ORIGINAL
        and frozen.digest(frozen.BINDING) == ORIGINAL_SHA
        and frozen.digest(frozen.MANIFEST) == MANIFEST_SHA
        and frozen.digest(frozen.SCORER / "evaluate_heldout.py") == SCORER_SHA,
        "Wrong study",
    )
    check(
        freeze.packages() == manifest["packages"] and len(manifest["packages"]) == 3,
        "Package mismatch",
    )
    attempt = json.loads(EVIDENCE.read_bytes())["attempt1"]
    check(attempt["task"] == FIRST, "Wrong first task")
    sources = [
        *HERE.glob("*.py"),
        HERE / "README.md",
        HERE / "mypy.ini",
        HERE / "tokenizers.json",
        EVIDENCE,
    ]
    check(all(not p.is_symlink() for p in sources), "Linked source")
    return {
        "attempt1": attempt,
        "original_binding": ORIGINAL_SHA,
        "manifest": MANIFEST_SHA,
        "original_scorer": SCORER_SHA,
        "original_key": frozen.KEY,
        "recovery_key": KEY,
        "volume": VOLUME,
        "retries": 0,
        "packages": manifest["packages"],
        "sources": {p.name: frozen.digest(p) for p in sources},
    }


def checksums(contract: Record) -> str:
    files = {**contract["sources"], BOUND.name: frozen.digest(BOUND)}
    return "".join(f"{files[k]}  {k}\n" for k in sorted(files))


def verify(original: str, recovery: str) -> Record:
    check(
        original == ORIGINAL_SHA and recovery == frozen.digest(BOUND),
        "Unapproved binding",
    )
    contract = binding()
    check(
        BOUND.read_bytes() == frozen.canonical(contract).encode()
        and SUMS.read_bytes() == checksums(contract).encode(),
        "Recovery freeze mismatch",
    )
    manifest: Record = json.loads(frozen.MANIFEST.read_bytes())
    return manifest


def authorization(value: str) -> None:
    frozen.require_authorization(value)
    check(
        value.startswith("human:recovery:"),
        "Recovery-specific human reference required",
    )
    frozen.require_authorization("human:" + value.removeprefix("human:recovery:"))


def validate_identity(identity: dict[str, str]) -> None:
    first = json.loads(EVIDENCE.read_bytes())["attempt1"]
    for key, pattern in (
        ("task", r"ta-[0-9A-Z]{26}"),
        ("call", r"fc-[0-9A-Z]{26}"),
        ("input", r"in-[0-9A-Za-z]{26}(?::[0-9]+-[0-9]+)?"),
    ):
        value = identity.get(key, "")
        check(
            bool(re.fullmatch(pattern, value))
            and value.partition(":")[0].upper() != first[key].upper(),
            "Invalid Modal identity",
        )


def claim_record(identity: dict[str, str], recovery: str, human: str) -> Record:
    authorization(human)
    check(
        recovery == frozen.digest(BOUND)
        and frozen.digest(frozen.BINDING) == ORIGINAL_SHA,
        "Binding digest changed",
    )
    validate_identity(identity)
    return {
        "task": identity["task"],
        "call": identity["call"],
        "input": identity["input"],
        "original_binding": ORIGINAL_SHA,
        "recovery_binding": recovery,
        "attempt1_task": FIRST,
        "human_authorization": human,
    }


def receipt(claim: Record, files: dict[str, bytes]) -> bytes:
    check(set(files) == OUTPUTS, "Unexpected export")
    check(
        json.loads(files["heldout_receipt.json"])["human_authorization"]
        == claim["human_authorization"],
        "Authorization mismatch",
    )
    return frozen.canonical(
        {
            "attempt1": json.loads(EVIDENCE.read_bytes())["attempt1"],
            "original": {"key": frozen.KEY, "lock": STUDY + ".lock", "value": FIRST},
            "recovery": {"key": KEY, "lock": STUDY + ".recovery.lock", "value": claim},
            "sha256": {k: sha(v) for k, v in files.items()},
        }
    ).encode()


def replay(
    results: Path, sibling: Path, manifest: Record, recovery: str, human: str
) -> None:
    check({p.name for p in sibling.iterdir()} == {RECEIPT}, "Unexpected sibling files")
    raw = (sibling / RECEIPT).read_bytes()
    claim = claim_record(json.loads(raw)["recovery"]["value"], recovery, human)
    files = {name: (results / name).read_bytes() for name in OUTPUTS}
    check(raw == receipt(claim, files), "Recovery receipt mismatch")
    frozen.replay(results, manifest["selected"], MANIFEST_SHA, ORIGINAL_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-recovery-binding", default=frozen.digest(BOUND))
    parser.add_argument("--approved-original-binding", default=ORIGINAL_SHA)
    parser.add_argument("--human-authorization")
    args = parser.parse_args()
    data = verify(args.approved_original_binding, args.approved_recovery_binding)
    if (
        args.human_authorization
        or list(frozen.RESULTS.glob("heldout_*"))
        or (HERE / "results").exists()
    ):
        replay(
            frozen.RESULTS,
            HERE / "results",
            data,
            args.approved_recovery_binding,
            args.human_authorization or "",
        )
        print("Recovery replay verified.")
    else:
        print("Recovery freeze verified. Scoring remains on hold.")
