"""Verify the frozen development record from a plain, disconnected archive."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from confirmation import verify as verify_custody
from metrics import LOCKED, Row, canonical, check, replay, sha
from report import results

ROOT = Path(__file__).resolve().parent
IGNORE = {"__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache"}


def sums(root: Path) -> str:
    rows = []
    for f in sorted(root.rglob("*")):
        relative = f.relative_to(root)
        if IGNORE.intersection(relative.parts) or str(relative) == "SHA256SUMS":
            continue
        check(not f.is_symlink(), "Symlink")
        if f.is_file():
            rows.append(f"{sha(f.read_bytes())}  {relative}\n")
    return "".join(rows)


def packages(root: Path, repo: Path | None = None) -> None:
    manifest = json.loads((root / "packages.json").read_bytes())
    files = manifest["files"]
    check(
        len(files) == 115 and sha(canonical(files)) == manifest["digest"] == LOCKED,
        "Source drift",
    )
    if repo is not None:
        actual = {
            str(p.relative_to(repo)): sha(p.read_bytes())
            for p in repo.glob("0*/[a-z]*-*/src/**/*.py")
        }
        check(actual == files, "Checkout differs from source manifest")


def verify(root: Path = ROOT) -> Row:
    check((root / "SHA256SUMS").read_text() == sums(root), "Archive drift")
    packages(root)
    split = json.loads((root / "splits_manifest.json").read_bytes())
    verify_custody(split)
    check(
        sha(canonical({k: v for k, v in split.items() if k != "stage2"}))
        == "ac0547b4608f52d8a3682154ee7536dd5e359545bb62946eef8be29610369dc8",
        "Development split drift",
    )
    dev = json.loads(gzip.decompress((root / "development.json.gz").read_bytes()))
    check(
        dev["fitted"]["inventory"]
        == json.loads((root / "inventory.json").read_bytes()),
        "Header record",
    )
    from full_replay import PREVIOUS_DATA, commitment

    legacy = {k: v for k, v in dev.items() if k != "full1536"}
    check(sha(canonical(legacy)) == PREVIOUS_DATA, "Previous 44 prints changed")
    check(
        (root / "full_volume.sha256").read_text() == commitment(dev["full1536"]),
        "Full-width volume commitment",
    )
    prior = {k: v for k, v in legacy.items() if k != "fitted"}
    prior["status"] = "incomplete"
    check(
        sha(canonical(prior))
        == "b87c648b1aeef598f2cacffe063f0221126f5ef80576563670a223ac75319c68",
        "Original calibration changed",
    )
    from artifacts import pointer, check_files

    check(
        (root / "trained_volume.sha256").read_text() == pointer(dev["fitted"]["files"]),
        "Volume commitment",
    )
    check_files(dev["fitted"])
    board = replay(dev, split, root)
    check(board == json.loads((root / "scoreboard.json").read_bytes()), "Score drift")
    check((root / "RESULTS.md").read_text() == results(board), "Report drift")
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    report = verify()
    decision = (
        "Eligible for independent review."
        if report["eligible"]
        else "Certification failed. Stage 2 closed."
    )
    print(
        f"Verified {len(report['models'])} previous prints, four projected teachers and the independent width-1536 blank. Stage 1 measurements frozen. {decision}"
    )
