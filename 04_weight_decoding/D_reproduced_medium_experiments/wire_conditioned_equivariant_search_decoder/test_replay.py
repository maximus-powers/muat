"""Offline negative checks and a synthetic export with no teacher or prompts."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from audit import ARMS, COMPARATORS, CONTROLS, SEARCH, audit
from score_frozen import (
    BINDING,
    CLAIM,
    OUTPUTS,
    ROOT,
    authorize,
    check_input,
    digest,
    encode,
    read,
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
            [*command, *args], cwd=root, capture_output=True, check=False, env={}
        ).returncode
        != 0
    )
    (root / "results/compute_cost_receipt.json").write_text("{}")
    assert (
        subprocess.run(
            command, cwd=root, capture_output=True, check=False, env={}
        ).returncode
        != 0
    )


@pytest.mark.parametrize(
    "drift", [None, "input", "call", "binding", "authorization_sha256", "claim", "cas"]
)
def test_lock_before_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str | None
) -> None:
    import modal
    from stage2_scorer import evaluate_heldout as scorer

    events: list[str] = []
    lock = tmp_path / "stage2_v1.lock"
    store: dict[str, dict[str, str]] = {}
    pin = digest(BINDING)
    human = "human:" + str(uuid.uuid4())
    run = read(ROOT / "results/development.json")

    def put(key: str, record: dict[str, str], *, skip_if_exists: bool) -> bool:
        assert skip_if_exists and key == CLAIM
        assert record == {
            "claim": key,
            "binding": pin,
            "authorization_sha256": hashlib.sha256(human.encode()).hexdigest(),
            "input": "in-Worker",
            "call": "fc-Call",
        }
        events.append("CAS")
        store[key] = record.copy()
        return True

    def reload_volume() -> None:
        events.append("reload")
        if lock.exists():
            persisted = read(lock)
            assert persisted == store[CLAIM]
            if drift == "cas":
                store[CLAIM]["input"] = "in-Other"
            elif drift:
                persisted[drift] = "changed"
                lock.write_text(encode(persisted))

    def read_record(path: Path) -> dict[str, Any]:
        if path == lock:
            events.append("verify_lock")
            return read(lock)
        return run

    class BeforePrompts(Exception):
        pass

    def stop(*args: object) -> None:
        events.append("before_prompts")
        raise BeforePrompts

    volume = Mock(reload=reload_volume, commit=lambda: events.append("commit"))
    registry = Mock(put=put, get=store.get, contains=store.__contains__)
    monkeypatch.setattr(scorer, "VOL", volume)
    monkeypatch.setattr(scorer, "LOCK", lock)
    monkeypatch.setattr(scorer, "DEST", tmp_path / "results")
    monkeypatch.setattr(scorer, "claims", lambda: registry)
    monkeypatch.setattr(scorer, "read", read_record)
    monkeypatch.setattr(
        scorer,
        "digest",
        lambda path: run["checkpoints"][str(path.relative_to(scorer.STATE))],
    )
    monkeypatch.setattr(scorer, "inspect_frozen", lambda pin: scorer.inspect_open(run))
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-Worker")
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-Call")
    monkeypatch.setattr(scorer, "_score_reserved", stop)
    torch = Mock(__version__=run["torch"])
    torch.cuda.get_device_name.return_value = "NVIDIA L4"
    monkeypatch.setitem(sys.modules, "torch", torch)

    expected = ["reload", "CAS", "commit", "reload", "verify_lock"]
    if drift:
        with pytest.raises(ValueError, match="Claim mismatch"):
            scorer.evaluate.local(pin, human)
    else:
        with pytest.raises(BeforePrompts):
            scorer.evaluate.local(pin, human)
        expected.append("before_prompts")
    assert events == expected
    print(drift, events)
