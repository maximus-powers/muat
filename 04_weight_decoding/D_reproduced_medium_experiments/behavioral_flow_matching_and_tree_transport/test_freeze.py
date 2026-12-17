"""Synthetic replay uses only open measurements and temporary files."""

import subprocess
import sys
from pathlib import Path

import pytest
from reporting import summarize
from score_frozen import (
    BINDING,
    CLAIM,
    FILES,
    RESULTS,
    ROOT,
    authorize,
    check_input,
    digest,
    encode,
    read,
    receipt,
    replay,
)


def test_input_and_authorization() -> None:
    for value in ("in-x", "in-AB3:1234-0"):
        check_input(value)
    for value in ("in-", "in-/", "in-x:", "in-x:1-2-3", "in-x:1-", "in-x\n"):
        with pytest.raises(ValueError):
            check_input(value)
    with pytest.raises(ValueError):
        authorize(digest(BINDING), "human:wrong")


def test_synthetic_replay(tmp_path: Path) -> None:
    pin = digest(BINDING)
    data = read(RESULTS / "validation.json")
    data["compile/G_heldout_unseen"] = data.pop("compile/G_val_unseen")
    for item in data.values():
        for row in item["arms"].values():
            row["retention"] = [1.0] * 8
    payload = {FILES[0]: encode(data), FILES[1]: encode(summarize(data, True))}
    record = {
        "binding": pin,
        "claim": CLAIM,
        "authorization": "human:12345678-1234-4567-89ab-123456789abc",
        "input": "in-fixture:12-0",
    }
    payload[FILES[2]] = encode(receipt(record, payload))
    for name, body in payload.items():
        (tmp_path / name).write_text(body)
    result = subprocess.check_output(
        [
            sys.executable,
            "-S",
            str(ROOT / "score_frozen.py"),
            "--replay",
            str(tmp_path),
        ],
        text=True,
    )
    assert result.strip() == "Held-out replay verified."
    print(result.strip())
    (tmp_path / FILES[1]).write_text("{}")
    with pytest.raises(ValueError, match="Export mismatch"):
        replay(tmp_path, pin)


def test_claim_order_and_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual referee with only in-memory stores and a temporary lock."""
    from importlib import import_module

    referee = import_module("stage2_scorer.evaluate_heldout")

    events: list[str] = []
    lock = tmp_path / "test.lock"

    class Claims:
        def put(
            self, key: str, value: dict[str, object], *, skip_if_exists: bool
        ) -> bool:
            assert key == CLAIM and skip_if_exists
            events.append("claim")
            return len(events) == 1

    class Volume:
        def commit(self) -> None:
            assert read(lock)["input"] == "in-fixture"
            events.append("commit")

    monkeypatch.setattr(referee, "CLAIMS", Claims())
    monkeypatch.setattr(referee, "LOCK", lock)
    monkeypatch.setattr(referee, "VOL", Volume())
    monkeypatch.setattr(referee, "inspect_state", lambda pin: {"input": "in-fixture"})
    pin = digest(BINDING)
    with pytest.raises(ValueError):
        referee.claim(pin, "")
    assert not events
    token = "human:12345678-1234-4567-89ab-123456789abc"
    assert referee.claim(pin, token) == read(lock)
    assert events == ["claim", "commit"]
    with pytest.raises(FileExistsError):
        referee.claim(pin, token)
    assert events == ["claim", "commit", "claim"]


def test_replay_rejects_budget_drift_and_failed_retention() -> None:
    data = read(RESULTS / "validation.json")
    data["compile/G_heldout_unseen"] = data.pop("compile/G_val_unseen")
    for item in data.values():
        for row in item["arms"].values():
            row["retention"] = [1.0] * 8
    tree = data["edit/SSM"]["arms"]["tree"]
    tree["retention"][0] = 1.011
    with pytest.raises(ValueError):
        summarize(data, True)
    tree["eligible"] = False
    assert "S2" not in summarize(data, True)["edit/SSM"]["passed"]
    data["edit/SSM"]["trace"]["tree"]["flops"] += 1
    with pytest.raises(ValueError):
        summarize(data, True)
