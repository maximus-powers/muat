"""Exercise the reservation boundary with local fakes only."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from score_frozen import BINDING, sha
from stage2_cli import configure


def test_authorization() -> None:
    configure()
    custody = import_module("custody")
    valid = "human:" + str(uuid4())
    assert custody.authorize(valid) == valid
    for invalid in (
        "",
        valid[6:],
        "human:no",
        "human:00000000-0000-0000-0000-000000000000",
    ):
        with pytest.raises(ValueError):
            custody.authorize(invalid)


@pytest.mark.parametrize("failure", ["duplicate", "lost_lock", "drift"])
def test_barrier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str) -> None:
    configure()
    custody = import_module("custody")
    events: list[str] = []
    lock = tmp_path / "lock.json"

    class Ledger:
        record: dict[str, Any]

        def contains(self, key: str) -> bool:
            return False

        def put(self, key: str, value: dict[str, Any], *, skip_if_exists: bool) -> bool:
            assert skip_if_exists and key == custody.KEY
            events.append("claim")
            self.record = value
            return failure != "duplicate"

        def get(self, key: str) -> dict[str, Any]:
            return self.record

    class Volume:
        def commit(self) -> None:
            assert lock.exists()
            events.append("commit")

        def reload(self) -> None:
            events.append("reload")
            if failure == "lost_lock":
                lock.unlink()

    def check(m: dict[str, Any]) -> Path:
        if events:
            assert events[-1] == "reload"
            raise ValueError("Drift")
        events.append("verify")
        return tmp_path

    ledger = Ledger()
    monkeypatch.setattr(custody, "LOCK", lock)
    monkeypatch.setattr(custody, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(custody, "VOL", Volume())
    monkeypatch.setattr(custody, "ledger", lambda: ledger)
    monkeypatch.setattr(custody, "reload_checkpoints", check)
    monkeypatch.setattr(custody.modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(custody.modal, "current_input_id", lambda: "in-test")
    with pytest.raises((ValueError, FileNotFoundError)):
        custody.score(sha(BINDING), "human:" + str(uuid4()))
    assert events == ["verify", "claim"] + (
        [] if failure == "duplicate" else ["commit", "reload"]
    )
    assert not (tmp_path / "outputs").exists()
