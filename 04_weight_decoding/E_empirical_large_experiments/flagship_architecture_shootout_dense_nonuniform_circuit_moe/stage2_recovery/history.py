"""Read only reservation metadata, frozen sources and dispatch records."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from custody import check_custody
from score_frozen import (
    DIRECTIVE,
    FROZEN_PATH,
    SCOPE,
    SPOOL,
    canonical,
    file_sha,
    require,
    sha,
    verified,
)
from stage2_recovery.records import CLAIM, NAMES, PLAN, PREFIX, Plan, freeze

STATUS = "v1 = 1/1/1/1/0, v2 = 1/1/1/1/0, v2_recovery = 0/0/0/0/0"
TOKEN = sha(UUID(DIRECTIVE).bytes)
BINDING_KEY = sha(SCOPE.encode())
DIRECTORY = "claims/" + CLAIM


def entries(root: Path, expected: set[str]) -> None:
    require(
        not root.is_symlink()
        and root.is_dir()
        and {p.name for p in root.iterdir()} == expected,
        "Unexpected ledger entries",
    )


def history(cache: Path, plan: Plan) -> None:
    require(
        check_custody(cache, sealed=False) == "Historical custody: 1/1/1/1/0.",
        "Missing historical custody",
    )
    study = cache / FROZEN_PATH
    manifest, claim = freeze(study)
    require(claim == plan.claim, "Changed v2 claim")
    for name, digest in manifest["packages"].items():
        require(
            file_sha(cache, "lib/" + name.split("/src/")[1]) == digest,
            "Workspace drift",
        )
    spool = cache / SPOOL
    entries(spool, {"claims", "tokens", "bindings", "prepared"})
    entries(spool / "tokens", {TOKEN})
    entries(spool / "bindings", {BINDING_KEY})
    entries(spool / "claims", {CLAIM})
    for path in (
        "tokens/" + TOKEN,
        "bindings/" + BINDING_KEY,
        DIRECTORY + "/plan.json",
    ):
        require(file_sha(spool, path) == PLAN, "Changed v2 reservation")
    claim_dir = spool / DIRECTORY
    expected = {"plan.json"}
    for i, (worker, row) in enumerate(zip(NAMES, plan.workers, strict=True)):
        # The v2 ledger encodes compact JSON without a final newline.
        for suffix, value, digest in (
            ("intent", worker, row["intent_sha256"]),
            ("json", [PLAN, i, row["call_id"]], row["receipt_sha256"]),
        ):
            name = f"{i}.{suffix}"
            expected.add(name)
            data = verified(claim_dir, name)
            require(
                sha(data) == digest and data == canonical(value).rstrip(b"\n"),
                "Changed v2 dispatch " + name,
            )
    entries(claim_dir, expected)


def empty(cache: Path) -> None:
    path = cache / PREFIX
    if path.is_symlink() or path.exists():
        raise FileExistsError("Recovery already spent or partial")


def preflight(cache: Path, plan: Plan) -> str:
    history(cache, plan)
    empty(cache)
    return STATUS


def inputs(cache: Path) -> None:
    """Only after approval. Reuse prepared inputs and never rematerialize them."""
    from preparation import inventory

    study = cache / FROZEN_PATH
    manifest, _ = freeze(study)
    inventory(cache, study, manifest)
    index = verified(study, "confirmation_inputs.json")
    base = f"{SPOOL}/prepared/{CLAIM}/"
    require(verified(cache, base + "index.json") == index, "Input index drift")
    for name, digest in json.loads(index).items():
        require(file_sha(cache, base + name) == digest, "Corrupt input " + name)
