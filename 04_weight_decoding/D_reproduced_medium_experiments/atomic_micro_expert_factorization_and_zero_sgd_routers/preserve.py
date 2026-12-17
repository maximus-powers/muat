"""Commit a per-file package snapshot independently of the worktree."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def package_files() -> dict[str, str]:
    result = {}
    for path in sorted(REPO.glob("0[234]_*/*-*/src/**/*.py")):
        if path.parts[len(REPO.parts) + 1] not in {
            "behavioral-algebra",
            "behavioral-fingerprinting",
            "weight-decoding",
        }:
            continue
        key = path.relative_to(REPO).as_posix()
        data = path.read_bytes()
        if data != subprocess.check_output(["git", "show", "HEAD:" + key], cwd=REPO):
            raise ValueError(key)
        result[key] = hashlib.sha256(data).hexdigest()
    if len(result) != 108:
        raise ValueError(len(result))
    return result


if __name__ == "__main__":
    hashes = package_files()
    data = (json.dumps(hashes, sort_keys=True, separators=(",", ":")) + "\n").encode()
    print(len(hashes), hashlib.sha256(data).hexdigest())
    (ROOT / "packages.json").write_bytes(data)
