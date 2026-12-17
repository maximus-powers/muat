"""Offline negative checks and a synthetic export with no teacher or prompts."""

from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from audit import ARMS, COMPARATORS, CONTROLS, SEARCH, audit
from score_frozen import (
    BINDING,
    OUTPUTS,
    ROOT,
    authorize,
    check_input,
    digest,
    encode,
    receipt,
)


def fixture() -> dict[str, Any]:
    n = 16
    arm = {
        "cost": [[float(i != j) for i in range(n)] for j in range(n)],
        "kl": 0.0,
        "correct": [1] * n,
        "calibration": [1.0] * n,
        "retention": [1.0] * n,
        "assignment": list(range(n)),
        "global_gap": 2 * 10**9,
        "domain_gap": 2 * 10**9,
        "identified": True,
    }
    group = {
        "arms": dict.fromkeys(ARMS, arm),
        "flops": dict.fromkeys((*CONTROLS, SEARCH), 100),
        "tree_beats_both": False,
        "paired_hit_lower_bound": dict.fromkeys(COMPARATORS, 0),
    }
    return {
        "groups": dict.fromkeys(
            ("edit", "Attention+SwiGLU", "SSM", "G_heldout_unseen"), group
        ),
        "zero_edit_exact": True,
        "twin_max": {"torch.float32": 0.0, "torch.float64": 0.0},
        "active_peak_bytes": 1,
    }


def test_input_and_authorization() -> None:
    for worker in ("in-67A", "in-aB1:0-55"):
        check_input(worker)
    for worker in ("in-", "in-a:1", "in-b:1-x", "in-c:1-3/", "in-c\n", "fc-42"):
        with pytest.raises(ValueError):
            check_input(worker)
    for text in ("", "yes", "human:123", "human:" + str(uuid.UUID(int=0))):
        with pytest.raises(PermissionError):
            authorize(text)


def test_gap_tamper() -> None:
    panel = fixture()
    panel["groups"]["edit"]["arms"]["unedited"]["domain_gap"] = 1
    with pytest.raises(ValueError, match="gap"):
        audit(panel, True)


def test_archive(tmp_path: Path) -> None:
    root = tmp_path / "experiment"
    shutil.copytree(
        ROOT, root, ignore=shutil.ignore_patterns("__pycache__", ".*", "heldout*")
    )
    assert not (root / ".git").exists()
    command = [sys.executable, "-S", "score_frozen.py"]

    def invoke(*args: str) -> str:
        return subprocess.check_output(
            [*command, *args], cwd=root, text=True, env={}
        ).strip()

    verified = invoke()
    print(verified)
    assert verified == "Development freeze verified. Stage 2 remains sealed."
    human = "human:" + str(uuid.uuid4())
    panel = fixture()
    files = {OUTPUTS[0]: encode(panel), OUTPUTS[1]: encode(audit(panel, True))}
    files[OUTPUTS[2]] = encode(
        receipt(digest(BINDING), human, "in-Synthetic:0-1", files)
    )
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    args = ["replay", "--directory", str(tmp_path), "--human-authorization", human]
    message = invoke(*args)
    print(message)
    assert message == "Held-out replay verified."
    (tmp_path / OUTPUTS[1]).write_text("{}")
    assert (
        subprocess.run(
            [*command, *args], cwd=root, capture_output=True, env={}
        ).returncode
        != 0
    )
    (root / "results/compute_cost_receipt.json").write_text("{}")
    assert (
        subprocess.run(command, cwd=root, capture_output=True, env={}).returncode != 0
    )
