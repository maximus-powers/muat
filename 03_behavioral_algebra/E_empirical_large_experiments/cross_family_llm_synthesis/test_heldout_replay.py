"""Exercise the offline scorer with a genuine receipt and a modified copy."""

import json
import subprocess
import sys
from pathlib import Path

from .score_frozen import HELD, ROOT


def replay(study: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=study,
        check=False,
        capture_output=True,
        text=True,
    )


def test_committed_release() -> None:
    result = replay(ROOT)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Held-out replay verified."


def test_rejects_modified_release(sealed_study: Path) -> None:
    target = sealed_study / HELD
    target.write_bytes((ROOT / HELD).read_bytes())
    control = replay(sealed_study)
    assert control.returncode == 0, control.stderr
    assert control.stdout.strip() == "Held-out replay verified."

    receipt = json.loads(target.read_bytes())
    receipt["body"]["outputs"]["edit"]["score"] += 0.01
    target.write_text(json.dumps(receipt))
    result = replay(sealed_study)
    assert result.returncode != 0, result.stdout
