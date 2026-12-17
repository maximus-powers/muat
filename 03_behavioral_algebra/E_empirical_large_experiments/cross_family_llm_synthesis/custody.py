"""One irreversible reservation per study, with durable post-commit checks."""

from __future__ import annotations

import json
import re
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
        REVOKED_TOKEN_SHA256,
        approval_record,
        canonical,
        digest,
        paired,
        require,
        verify,
    )
else:
    from score_frozen import (
        BINDING,
        REVOKED_TOKEN_SHA256,
        approval_record,
        canonical,
        digest,
        paired,
        require,
        verify,
    )
if TYPE_CHECKING:
    from cross_family_llm_synthesis.upstream import evaluate, inventory
else:
    from upstream import evaluate, inventory

Record = dict[str, Any]
VOLUME = "muat-refinement-vol"
AUTHORIZED_HUMAN_TOKEN_SHA256 = (
    "a5474fbe8a1cc9f2479d922c38b902bfebdd14847f7018c90243fbcc83473f1e"
)
LEDGER = "muat-refinement-unseal-claims"
STATE = Path("/vol/refinement_state")
OPEN = STATE / "upstream_v1/open"


def authorization_digest(value: str | None) -> str:
    require(
        isinstance(value, str)
        and bool(
            re.fullmatch(
                r"human:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
                value,
            )
        ),
        "Explicit human authorization required",
    )
    assert value is not None
    digest_value = sha256(value.encode("utf-8")).hexdigest()
    if (
        digest_value != AUTHORIZED_HUMAN_TOKEN_SHA256
        or digest_value == REVOKED_TOKEN_SHA256
    ):
        raise PermissionError("Unauthenticated human authorization preimage")
    return digest_value


def reserve(
    volume: Any,
    claims: Any,
    directory: Path,
    claim: Record,
    check_weights: Callable[[], None],
    token: str | None,
) -> Record:
    auth = authorization_digest(token)
    key = claim["key"]
    approval = approval_record(claim["study"], key, claim["binding_sha256"], auth)
    claim_hash = sha256(canonical(claim)).hexdigest()
    require(
        claim["authorization_sha256"]
        not in (claim["manifest_sha256"], claim["owner_id"], claim_hash),
        "Authorization collision",
    )
    require(
        all(claim[k] == v for k, v in approval.items())
        and claim["approval_sha256"] == sha256(canonical(approval)).hexdigest(),
        "Approval commitment mismatch",
    )
    if directory.exists() or claims.contains(key):
        raise PermissionError("Attempt consumed")
    check_weights()
    if not claims.put(key, claim, skip_if_exists=True):
        raise PermissionError("Claim race")
    directory.mkdir(parents=True, exist_ok=False)
    lock = directory / "lock.json"
    locked = {k: v for k, v in claim.items() if k != "claimed_at_utc"}
    locked.update(
        claim_sha256=claim_hash,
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
    study: Path, expected: str, volume: Any, claims: Any, token: str | None
) -> Record:
    authorization_sha256 = authorization_digest(token)
    require(digest(study / BINDING) == expected, "Binding mismatch")
    manifest = verify(study)
    binding = json.loads((study / BINDING).read_bytes())
    key = binding["claim_key"]
    directory = STATE / key

    from weight_decoding.realistic_harness_contract import (  # type: ignore[import-untyped]
        assert_published_stock_sanity_floor,
    )

    require(
        binding["authorized_human_token_sha256"] == authorization_sha256,
        "Authorization pin mismatch",
    )
    approval = approval_record(study.name, key, expected, authorization_sha256)
    require(
        authorization_sha256 != binding["manifest_sha256"], "Authorization collision"
    )
    assert_published_stock_sanity_floor(
        {"gsm8k": manifest["arms"]["stock"]["score"]}, {"gsm8k": 0.268}
    )
    identity = {
        **approval,
        "manifest_sha256": binding["manifest_sha256"],
        "owner_id": uuid4().hex,
        "approval_sha256": sha256(canonical(approval)).hexdigest(),
    }
    claim = {
        **identity,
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

    locked = reserve(volume, claims, directory, claim, check_weights, token)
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
        **identity,
        "approval": approval,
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
