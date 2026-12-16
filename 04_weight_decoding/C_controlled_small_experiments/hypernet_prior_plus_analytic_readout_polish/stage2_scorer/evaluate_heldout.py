"""Single-use CPU evaluation. Authorization must be obtained independently."""

import argparse
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import confirm, report
from protocol import (
    BINDING,
    FREE,
    LOCK,
    MANIFEST,
    RESULTS,
    Row,
    digest,
    encode,
    read,
    roster,
)
from score_frozen import OUTPUTS, receipt, require, verify


def validate_request(key: str, authorization: str, available: int) -> None:
    require(key == digest(BINDING), "Incorrect binding digest")
    require(
        bool(re.fullmatch(r"human:[A-Za-z0-9._-]+", authorization)),
        "Missing human approval reference",
    )
    require(available >= FREE, "Less than 15 GiB free")


def exclusive(path: Path, data: str) -> None:
    with path.open("x") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())


def claim(path: Path, start: Row) -> None:
    exclusive(path, encode(start))
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_outputs(results: Path, rows: list[Row], start: Row) -> None:
    if any((results / n).exists() for n in OUTPUTS):
        raise FileExistsError("Prior output")
    summary = confirm(rows, read(MANIFEST)["selection"])
    for name, content in zip(
        OUTPUTS[:3], (encode(rows), encode(summary), report(summary)), strict=True
    ):
        exclusive(results / name, content)
    exclusive(results / OUTPUTS[3], encode(receipt(results, start)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    key = args.claim_binding_sha256
    auth = args.human_authorization
    validate_request(key, auth, shutil.disk_usage(RESULTS).free)
    verify()
    require(
        LOCK.parent.resolve() == LOCK.parent
        and not LOCK.is_symlink()
        and not LOCK.exists(),
        "Claim unavailable",
    )
    require(
        not any(RESULTS.glob("heldout_*")) and not RESULTS.is_symlink(),
        "Outputs unavailable",
    )
    from development import runtime
    from measure import load, measure
    from model import CHECKPOINT, fingerprint

    manifest = read(MANIFEST)
    require(digest(CHECKPOINT) == manifest["checkpoint_sha256"], "Wrong checkpoint")
    net, _ = load()
    require(
        runtime() == manifest["runtime"]
        and fingerprint(net) == manifest["generator_sha256"],
        "Runtime or generator mismatch",
    )
    validate_request(key, auth, shutil.disk_usage(RESULTS).free)
    start = {
        "binding_sha256": key,
        "authorization": auth,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    claim(LOCK, start)
    rows = [measure(net, *case) for case in roster(True)]
    write_outputs(RESULTS, rows, start)


if __name__ == "__main__":
    main()
