"""Standard-library evidence shared by the referee, CPU coordinator and replay."""

from __future__ import annotations

from pathlib import Path

import development
from metrics import ROSTER, Row, canonical, load, need, sha
from panels import PANELS

BINDING = "stage2_recovery/recovery_binding.json"
ORIGINAL = "flagship_pareto_breaker_open_weight_suite_stage2"
SCOPE = ORIGINAL + "_recovery"
PROD = "muat-study47-stage2-prod-vol"
AUDIT = "muat-study47-independent-audit"
REFEREE = "muat-study47-independent-audit-recovery"
VOLUME = "muat-study47-stage2-recovery-vol"
REGISTRY = "muat-study47-stage2-recovery-once"
REVIEW = "recovery_audit.json"
AUTHORIZATION = "4b0d78e8628c625a35add28f2810ace536f38e2e5973616a0a4ea82f7789c6ac"
OLD_AUTHORIZATION = "15ad886a084e326352d3d9b76d4bee5756ee0ce7c050105dabdea7848a8c120b"
OLD_REFEREE = "491164a7c22cb8be6340b773cdf05cdd8e5a74776a8b9bbf0711ec066d36e9cc"
OLD_CHECKSUMS = "52f7d446f493ac8878937059eba03f22c5427b94b36d6f1092301c166606d0f1"
CUSTODY = {
    "claim.json": "5a3e7a84cbe411325aabe3a33d1bab29adcd910e88e30a316f8fb1f0ad54a35f",
    "reservation.json": "42eeb6dd99997beb3f6b6d3b9e73999b82d0e0f4a2a4f465d879e9f7d1a2f6cf",
    "run.json": "18750e03ba780daf374895cd2f2b0158db999a9894912c1a198cab2e904b5e24",
    "outputs.json": "e16c092a549f5dd6589205cc5176f5b26e78acc417d4720d6fdc768dd2de7507",
}
RECORDS = "647277d9a69d052472f65973d44577a1ba71d8269f3bdd80c0672ca0c3c6f873"
NAMES = {f"records/{arm}.{group}.json" for arm in ROSTER for group in PANELS}
PREPARED = ("index", "supplement", "code", "panels")
PARTIAL = "1/1/1/1/0"
FINAL = "1/1/1/1/1"


def plan(files: dict[str, str], original: Row, hashes: Row) -> Row:
    """The outer checksum list and referee bind this document after it is written."""
    need(set(hashes) == NAMES and sha(canonical(hashes)) == RECORDS, "record list")
    return dict(
        scope=SCOPE,
        files={k: v for k, v in files.items() if k != BINDING},
        workspace_sha256=development.LOCKED,
        workspace_files=111,
        production=dict(
            revision="be867e089340781da84dd548a6ff422ff4a46bfe",
            app="ap-GF52e7XrajSGuGXCcF33gd",
            call="fc-01MA5F11KB8PG4FFVV067QS7ZP",
            volume=PROD,
            state=PARTIAL,
            custody=CUSTODY,
            records=hashes,
            records_sha256=RECORDS,
            binding=original,
            authorization_sha256=OLD_AUTHORIZATION,
            audit=AUDIT + ":/referee.json",
            referee_sha256=OLD_REFEREE,
        ),
        authorization_sha256=AUTHORIZATION,
        audit=REFEREE + ":/" + REVIEW,
        volume=VOLUME,
        registry=REGISTRY,
        export_state=FINAL,
        gpu_workers=0,
        retries=0,
    )


def identity(root: Path, files: dict[str, str], original: Row) -> Row:
    bound = plan(files, original, load(root / BINDING)["production"]["records"])
    need((root / BINDING).read_bytes() == canonical(bound), "recovery binding")
    return dict(
        **bound,
        recovery_binding_sha256=files[BINDING],
        checksums=sha((root / "SHA256SUMS").read_bytes()),
    )


def review(pin: Row) -> bytes:
    """Expected bytes for independent comparison. No storage or registration."""
    return canonical(
        dict(scope=SCOPE, status="independent-pass", synthetic=False, binding=pin)
    )


def check_review(raw: bytes, pin: Row) -> None:
    need(pin["scope"] == SCOPE and raw == review(pin), "independent recovery decision")


def claim(pin: Row, execution: str, decision: Row) -> Row:
    check_review(canonical(decision), pin)
    need(
        isinstance(execution, str)
        and execution.startswith("in-")
        and len(execution) > 3,
        "recovery input",
    )
    return dict(
        execution=execution,
        referee=decision,
        authorization_sha256=AUTHORIZATION,
        production_state=PARTIAL,
        volume=VOLUME,
        export_state=FINAL,
    )


def history(source: Row, original: Row, inputs: Row, hashes: Row) -> dict[str, bytes]:
    """Reconstruct the four original files, including all prepared inputs."""
    binding = source["binding"]
    referee = dict(binding=binding, status="independent-pass", scope=ORIGINAL)
    need(
        sha(canonical(referee)) == OLD_REFEREE
        and original
        == dict(binding=binding, referee=referee, execution=original["execution"])
        and original["execution"].startswith("in-"),
        "historical referee",
    )
    need(
        set(inputs) == set(PREPARED)
        and hashes == source["records"]
        and set(hashes) == NAMES,
        "original inputs or records",
    )
    files = {
        "claim.json": canonical(original),
        "reservation.json": canonical(
            dict(**original, authorization_sha256=OLD_AUTHORIZATION)
        ),
        "run.json": canonical(
            dict(**original, roster=list(ROSTER), groups=list(PANELS))
        ),
        "outputs.json": canonical(dict(**original, inputs=inputs, records=hashes)),
    }
    need(
        {k: sha(v) for k, v in files.items()} == source["custody"], "production custody"
    )
    return files


def provenance(receipt: Row, pin: Row) -> Row:
    """Recompute every worker digest from the canonical bytes in the export."""
    original = {key: receipt[key] for key in ("binding", "referee", "execution")}
    inputs = {key: receipt[key] for key in PREPARED}
    hashes = {
        f"records/{arm}.{group}.json": sha(canonical(row))
        for arm, groups in receipt["arms"].items()
        for group, row in groups.items()
    }
    history(pin["production"], original, inputs, hashes)
    rec = receipt["recovery"]
    need(
        set(receipt) == {*original, *inputs, "kind", "arms", "recovery"}
        and rec["execution"] != original["execution"]
        and canonical(rec) == canonical(claim(pin, rec["execution"], rec["referee"])),
        "recovery custody",
    )
    return dict(production=original, recovery=rec)
