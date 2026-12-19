"""Verify the partial development record from a plain, disconnected archive."""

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
    dev = json.loads(gzip.decompress((root / "development.json.gz").read_bytes()))
    board = replay(dev, split)
    check(board == json.loads((root / "scoreboard.json").read_bytes()), "Score drift")
    check((root / "RESULTS.md").read_text() == results(board), "Report drift")
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    report = verify()
    print(
        f"Verified {len(report['models'])} development controls. Stage 1 incomplete. Stage 2 closed."
    )
