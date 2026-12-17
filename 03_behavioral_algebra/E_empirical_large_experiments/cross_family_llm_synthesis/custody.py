"""One irreversible reservation per study, with durable post-commit checks."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from cross_family_llm_synthesis.score_frozen import (
        BINDING,
        canonical,
        digest,
        paired,
        require,
        verify,
    )
else:
    from score_frozen import BINDING, canonical, digest, paired, require, verify
if TYPE_CHECKING:
    from cross_family_llm_synthesis.upstream import evaluate, inventory
else:
    from upstream import evaluate, inventory

Record = dict[str, Any]
VOLUME = "muat-refinement-vol"
LEDGER = "muat-refinement-unseal-claims"
STATE = Path("/vol/refinement_state")
OPEN = STATE / "upstream_v1/open"


def authorization_digest(value: str | None) -> str:
    require(
        isinstance(value, str)
        and value.startswith("human:")
        and bool(value[6:].strip()),
        "Explicit human authorization required",
    )
    assert value is not None
    return sha256(value.encode()).hexdigest()


def reserve(
    volume: Any,
    claims: Any,
    directory: Path,
    claim: Record,
    check_weights: Callable[[], None],
) -> Record:
    key = claim["key"]
    if directory.exists() or claims.contains(key):
        raise PermissionError("Attempt consumed")
    check_weights()
    if not claims.put(key, claim, skip_if_exists=True):
        raise PermissionError("Claim race")
    directory.mkdir(parents=True, exist_ok=False)
    lock = directory / "lock.json"
    locked = {
        k: claim[k]
        for k in ("key", "binding_sha256", "owner_id", "authorization_sha256")
    }
    locked.update(
        claim_sha256=sha256(canonical(claim)).hexdigest(),
        locked_at_utc=datetime.now(UTC).isoformat(),
    )
    with lock.open("xb") as f:
        f.write(canonical(locked))
    volume.commit()
    volume.reload()
    require(
        claims.get(key) == claim and lock.read_bytes() == canonical(locked),
        "Claim did not survive reload",
    )
    check_weights()
    return locked


def confirm(
    study: Path, expected: str, volume: Any, claims: Any, authorization_sha256: str
) -> Record:
    require(digest(study / BINDING) == expected, "Binding mismatch")
    manifest = verify(study)
    binding = json.loads((study / BINDING).read_bytes())
    key = binding["claim_key"]
    directory = STATE / key
    import re

    from weight_decoding.realistic_harness_contract import (  # type: ignore[import-untyped]
        assert_published_stock_sanity_floor,
    )

    require(
        bool(re.fullmatch("[a-f0-9]{64}", authorization_sha256))
        and authorization_sha256 != sha256(b"").hexdigest(),
        "Missing authorization",
    )
    assert_published_stock_sanity_floor(
        {"gsm8k": manifest["arms"]["stock"]["score"]}, {"gsm8k": 0.268}
    )
    claim = {
        "key": key,
        "binding_sha256": expected,
        "owner_id": uuid4().hex,
        "authorization_sha256": authorization_sha256,
        "claimed_at_utc": datetime.now(UTC).isoformat(),
    }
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

    locked = reserve(volume, claims, directory, claim, check_weights)
    screen = json.loads((study / "results/screen.json").read_bytes())
    arms = manifest["arms"]
    stock = evaluate(OPEN / arms["stock"]["checkpoint"], screen, True)
    assert_published_stock_sanity_floor(
        {"arc_challenge": stock["score"]}, {"arc_challenge": 0.25}
    )
    stamp = stock["evaluated_at_utc"]
    edit = evaluate(OPEN / arms["edit"]["checkpoint"], screen, True)
    require(stamp < edit["started_at_utc"], "Stock must precede edit")
    body = {
        "paired": paired(stock, edit),
        "claim": claim,
        "lock": locked,
        "owner_id": claim["owner_id"],
        "authorization_sha256": authorization_sha256,
        "lock_sha256": sha256(canonical(locked)).hexdigest(),
        "stock_evaluated_at_utc": stamp,
        "outputs": {"stock": stock, "edit": edit},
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
