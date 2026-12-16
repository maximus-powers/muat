"""Synthetic exports in an isolated, Git-free copy. No remote handles are called."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import score_frozen as frozen
from common import assignment, shuffle
from stage2_scorer.evaluate_heldout import scratch_path, write_outputs


def test_guards() -> None:
    with pytest.raises(PermissionError):
        frozen.authorize("0" * 64, "human:synthetic")
    with pytest.raises(PermissionError):
        frozen.authorize(frozen.digest(frozen.BINDING), "")
    with pytest.raises(ValueError):
        scratch_path("../unseal_claims")
    assert frozen.verify()["winner"] == "HybridTrunk-AnalyticReadout"


def test_synthetic_replay(tmp_path: Path) -> None:
    root = tmp_path / "study"
    shutil.copytree(
        frozen.ROOT,
        root,
        ignore=shutil.ignore_patterns(".*", "__pycache__", "heldout_*"),
    )
    assert not (root / ".git").exists()
    out = root / "results"
    cost = 1 - torch.eye(16)
    vectors = {
        "assignment": assignment(cost),
        "permutation": shuffle(16),
        "kl": [0.0] * 16,
        "mean": [0.5] * 16,
        "shuffled": [1.0] * 16,
        "agreement": [1.0] * 16,
        "teacher_ce": [1.0] * 16,
        "student_ce": [1.0] * 16,
    }
    record = {
        "claim": frozen.CLAIM,
        "binding": frozen.digest(frozen.BINDING),
        "authorization": "human:synthetic-fixture",
        "winner": frozen.verify()["winner"],
    }
    write_outputs(out, vectors, record)
    cmd = [sys.executable, "-S", "score_frozen.py", "replay"]
    subprocess.run(cmd, cwd=root, check=True)
    subprocess.run([*cmd, "--verify"], cwd=root, check=True)
    assert json.loads((out / frozen.OUTPUTS[1]).read_text())["difference"] == -1
    (out / frozen.OUTPUTS[0]).write_text("{}")
    assert (
        subprocess.run(
            [*cmd, "--verify"], cwd=root, capture_output=True, check=False
        ).returncode
        != 0
    )
    (root / "extra.py").write_text("# changed")
    assert (
        subprocess.run(cmd[:3], cwd=root, capture_output=True, check=False).returncode
        != 0
    )


def test_proof_cleanup_on_bad_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from stage2_scorer import evaluate_heldout as scorer

    writer = Mock()
    reader = Mock()
    reader.remote.return_value = {}
    monkeypatch.setattr(scorer, "scratch", writer)
    monkeypatch.setattr(scorer, "fresh_reader", reader)
    with pytest.raises(RuntimeError, match="Reload failed"):
        scorer.proof()
    calls = writer.remote.call_args_list
    assert [c.args[1] for c in calls] == [False, True]
    assert calls[0].args[0] == calls[1].args[0]


def test_duplicate_refused_without_disk_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from stage2_scorer import evaluate_heldout as scorer

    fake = Mock()
    fake.Dict.from_name.return_value.put.return_value = False
    monkeypatch.setattr(scorer, "modal", fake)
    monkeypatch.setattr(scorer, "LOCK", tmp_path / "claim.lock")
    monkeypatch.setattr(scorer, "DEST", tmp_path / "results")
    with pytest.raises(FileExistsError):
        scorer.reserve({})
    fake.Dict.from_name.return_value.put.assert_called_once_with(
        frozen.CLAIM, {}, skip_if_exists=True
    )
    assert not list(tmp_path.iterdir())
