"""One authorized attempt, with all confirmation generation downstream of the claim."""

import argparse
import os
from pathlib import Path
import shutil
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import digest, dump
from score_frozen import (
    BINDING,
    LOCK,
    OUTPUTS,
    RESULTS,
    artifacts,
    authorization,
    receipt,
    require,
    verify,
)

MIN_FREE = 16_106_127_360


def check_space(free: int) -> None:
    require(free >= MIN_FREE, "15.0 GiB free space required")


def claim(path: Path, text: str) -> None:
    with path.open("x", encoding="ascii") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run(expected: str, ref: str) -> None:
    authorization(ref)
    require(digest(BINDING) == expected, "claim binding mismatch")
    manifest = verify()
    require(
        not any(os.path.lexists(RESULTS / n) for n in OUTPUTS), "output already exists"
    )
    from evaluate import diagnostics, evaluate, runtime
    from experiment import acquire, panels

    require(runtime() == manifest["runtime"], "runtime differs from development")
    banks = panels(acquire())
    require(diagnostics(banks) == manifest["panels"], "panel drift")
    check_space(shutil.disk_usage(RESULTS).free)
    claim(LOCK, dump(dict(binding_sha256=expected, human_authorization=ref, retries=0)))
    # Only the exclusive claimant can reach this cohort. Report ordinal IDs.
    seeds = tuple(range(100000, 100032))
    rows = evaluate(seeds, banks)
    for row in rows:
        row["teacher"] = seeds.index(row["teacher"])
    files = artifacts(rows, manifest["chosen"], ref)
    files[OUTPUTS[3]] = receipt(ref, files)
    for name, content in files.items():
        claim(RESULTS / name, content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    run(args.claim_binding_sha256, args.human_authorization)


if __name__ == "__main__":
    main()
