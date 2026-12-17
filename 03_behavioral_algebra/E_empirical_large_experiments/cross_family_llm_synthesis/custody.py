"""One irreversible reservation per study, with durable post-commit checks."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cross_family_llm_synthesis.score_frozen import (
        BINDING,
        canonical,
        digest,
        require,
        verify,
    )
else:
    from score_frozen import BINDING, canonical, digest, require, verify
if TYPE_CHECKING:
    from cross_family_llm_synthesis.upstream import evaluate, inventory
else:
    from upstream import evaluate, inventory

Record = dict[str, Any]
VOLUME = "muat-refinement-vol"
LEDGER = "muat-refinement-unseal-claims"
OPEN = Path("/vol/refinement_state/upstream_v1/open")


def reserve(
    volume: Any,
    claims: Any,
    directory: Path,
    claim: Record,
    check_weights: Callable[[], None],
) -> None:
    key = claim["key"]
    if directory.exists() or claims.contains(key):
        raise PermissionError("Attempt consumed")
    check_weights()
    if not claims.put(key, claim, skip_if_exists=True):
        raise PermissionError("Claim race")
    directory.mkdir(parents=True, exist_ok=False)
    lock = directory / "lock.json"
    with lock.open("xb") as f:
        f.write(canonical(claim))
    volume.commit()
    volume.reload()
    require(
        claims.get(key) == claim and lock.read_bytes() == canonical(claim),
        "Claim did not survive reload",
    )
    check_weights()


def confirm(study: Path, expected: str, volume: Any, claims: Any) -> Record:
    require(digest(study / BINDING) == expected, "Binding mismatch")
    manifest = verify(study)
    binding = json.loads((study / BINDING).read_bytes())
    key = binding["claim_key"]
    directory = Path("/vol/refinement_state") / key
    claim = {"key": key, "binding_sha256": expected}
    private = OPEN / study.name / "receipt.pem"

    def check_weights() -> None:
        require(
            subprocess.check_output(
                ["openssl", "pkey", "-in", str(private), "-pubout"]
            ).decode()
            == binding["verification_key"],
            "Signing key mismatch",
        )
        for row in manifest["arms"].values():
            require(
                inventory(OPEN / row["checkpoint"]) == row["files"],
                "Checkpoint mismatch",
            )

    reserve(volume, claims, directory, claim, check_weights)
    screen = json.loads((study / "results/screen.json").read_bytes())
    body = {
        "claim": claim,
        "outputs": {
            name: evaluate(OPEN / row["checkpoint"], screen, True)
            for name, row in manifest["arms"].items()
        },
    }
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "body"
        path.write_bytes(canonical(body))
        sig = subprocess.check_output(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-inkey",
                str(private),
                "-rawin",
                "-in",
                str(path),
            ]
        )
    result = {"body": body, "signature": sig.hex()}
    output = directory / "heldout.json"
    with output.open("xb") as f:
        f.write(canonical(result))
    volume.commit()
    volume.reload()
    require(output.read_bytes() == canonical(result), "Output changed")
    return result
