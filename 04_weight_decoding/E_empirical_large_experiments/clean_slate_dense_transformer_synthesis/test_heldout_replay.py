"""Authenticate the held-out receipt against the original study files."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
COMMITMENT = "0b2417c7fec1f0eeb891c4960b6331d130e01e4862c7a7e4898eb27e2010f717"


def _replay(commitment: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-S", "score_frozen.py", "--claim-commitment", commitment],
        cwd=STUDY,
        capture_output=True,
        text=True,
        check=False,
    )


def test_heldout_replay() -> None:
    result = _replay(COMMITMENT)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Held-out replay verified.\n"


def test_wrong_commitment() -> None:
    result = _replay("0" * 64)
    assert result.returncode != 0
    assert "ValueError: Claim commitment" in result.stderr


def test_frozen_checksums() -> None:
    entries = (STUDY / "SHA256SUMS").read_text().splitlines()
    manifest = "results/dev_freeze_manifest.json"
    files = json.loads((STUDY / manifest).read_bytes())["files"]
    assert {line.split("  ", 1)[1] for line in entries} == {
        *files,
        manifest,
        "stage2_scorer/scorer_binding.json",
    }
    for line in entries:
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((STUDY / name).read_bytes()).hexdigest() == expected, name
