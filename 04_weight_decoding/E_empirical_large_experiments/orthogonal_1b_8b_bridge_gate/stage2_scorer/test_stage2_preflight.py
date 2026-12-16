"""Exercise only synthetic data, local test claims and negative preflight paths."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from .. import panel
from .. import score_frozen as f
from ..paired import Row, replay
from . import evaluate_heldout as stage


def test_claim_not_reusable(tmp_path: Path) -> None:
    lock = tmp_path / "test.lock"

    def failure() -> None:
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError, match="simulated"):
        stage.claim(lock, "abc", lambda: True, failure)
    assert lock.read_text() == "abc\n"
    with pytest.raises(PermissionError):
        stage.claim(lock, "abc", lambda: True, failure)
    with pytest.raises(PermissionError):
        stage.claim(tmp_path / "other", "abc", lambda: False, failure)
    assert stage.RETRIES == 0


def test_bad_binding_denied_before_access() -> None:
    with (
        patch.object(panel, "load_split") as render,
        patch.object(stage, "snapshot_download") as fetch,
    ):
        with pytest.raises(PermissionError):
            stage.evaluate("0" * 64)
        render.assert_not_called()
        fetch.assert_not_called()


def test_offline(tmp_path: Path) -> None:
    m = f.check()
    base = tmp_path / f.ROOT.name
    for p in [
        *f.files(f.ROOT),
        *f.files(f.SCORER),
        f.ROOT / "SHA256SUMS",
        f.SCORER / "SHA256SUMS_STAGE2",
    ]:
        target = base / p.relative_to(f.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    rows: list[Row] = [
        dict(
            id=i,
            cluster=g,
            donors=[j % 2, 1 - j % 2] + [0] * 9,
            router=1,
            merged=0,
            kl=[0.01, 0.02, 0.03],
            nll=[1.0, 1.0, 1.0],
        )
        for j, (i, g) in enumerate(m["order"])
    ]
    with pytest.raises(ValueError):
        replay(rows[::-1], m["small"], m["order"])
    result = replay(rows, m["small"], m["order"])
    assert result["C"]["gain"] == pytest.approx(0.01)
    assert result["A"]["gain"] == pytest.approx(187 / 375)
    assert result["B"]["gain"] == pytest.approx(-188 / 375)
    vectors = base / "results" / f.VECTORS.name
    stage.write(vectors, rows)
    stage.write(
        base / "results" / f.SUMMARY.name,
        dict(
            binding=f.sha(f.BINDING), vectors=f.sha(vectors), count=375, results=result
        ),
    )
    cmd = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    subprocess.run(cmd, cwd=base, check=True)
    for target in [
        base / "content.py",
        base / "stage2_scorer/evaluate_heldout.py",
        vectors,
    ]:
        raw = target.read_bytes()
        target.write_bytes(raw + b" ")
        assert subprocess.run(cmd, cwd=base, capture_output=True).returncode != 0
        target.write_bytes(raw)
