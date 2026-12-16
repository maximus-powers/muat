"""No confirmation seed, query, teacher or real claim is needed for these tests."""

import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from protocol import ROOT, METRICS, cells, Row, digest
from score_frozen import BINDING, DEV, STAGE, OUTPUTS, artifacts, receipt, verify
from stage2_scorer import evaluate_heldout as scorer


@pytest.fixture
def scratch() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir=ROOT) as path:
        yield Path(path)


def test_exclusive(scratch: Path) -> None:
    path = scratch / "synthetic.lock"
    scorer.claim(path, "first")
    with pytest.raises(FileExistsError):
        scorer.claim(path, "second")
    assert path.read_text() == "first"
    assert scorer.MIN_FREE == 16_106_127_360
    with pytest.raises(ValueError):
        scorer.check_space(scorer.MIN_FREE - 1)
    scorer.check_space(scorer.MIN_FREE)


def test_rejections_before_claim(
    monkeypatch: pytest.MonkeyPatch, scratch: Path
) -> None:
    path = scratch / "synthetic.lock"
    monkeypatch.setattr(scorer, "LOCK", path)
    with pytest.raises(ValueError, match="human"):
        scorer.run(digest(BINDING), "")
    with pytest.raises(ValueError, match="binding"):
        scorer.run("0" * 64, "human:synthetic")
    assert not path.exists()


def test_synthetic_archive(scratch: Path) -> None:
    manifest = verify()
    for name in (
        *DEV,
        "SHA256SUMS",
        *("stage2_scorer/" + s for s in (*STAGE, "SHA256SUMS_STAGE2")),
    ):
        (scratch / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, scratch / name)
    assert not (scratch / ".git").exists()
    rows: list[Row] = []
    for i in range(32):
        for n, p, g, o in cells():
            values = {k: float(i + 1) / 64 for k in METRICS}
            values["id_error"] = 0.0
            rows.append(
                dict(teacher=i, budget=n, policy=p, gauge=g, operator=o, **values)
            )
    ref = "human:synthetic"
    files = artifacts(rows, manifest["chosen"], ref)
    files[OUTPUTS[3]] = receipt(ref, files)
    for name, content in files.items():
        scorer.claim(scratch / "results" / name, content)
    command = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    ok = subprocess.run(
        command, cwd=scratch, capture_output=True, text=True, check=True
    )
    assert "receipt and report verified" in ok.stdout
    (scratch / "results" / OUTPUTS[1]).write_text("{}")
    bad = subprocess.run(command, cwd=scratch, capture_output=True, text=True)
    assert bad.returncode and "replay mismatch" in bad.stderr
    (scratch / "experiment.py").write_text("")
    bad = subprocess.run(command, cwd=scratch, capture_output=True, text=True)
    assert bad.returncode and "SHA256SUMS" in bad.stderr
