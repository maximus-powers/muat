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


@pytest.mark.filterwarnings(
    "ignore:The .* function is executing locally and will not have access to the mounted Volume data:UserWarning"
)
@pytest.mark.parametrize(
    "drift",
    [
        None,
        "duplicate",
        "claim",
        "input",
        "binding",
        "authorization",
        "authorization_sha256",
        "cas",
        "owner",
    ],
)
def test_claim_order_and_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str | None
) -> None:
    """Run the referee locally with an isolated claim, checkpoint and scorer."""
    from hashlib import sha256
    from importlib import import_module
    from types import ModuleType, SimpleNamespace

    referee = import_module("stage2_scorer.evaluate_heldout")
    events: list[str] = []
    lock = tmp_path / "test.lock"
    dest = tmp_path / "results"
    pin = digest(BINDING)
    token = "human:12345678-1234-4567-89ab-123456789abc"
    owner = "in-fixture"
    checkpoint = sha256(b"fixture").hexdigest()
    (tmp_path / "development").mkdir()
    (tmp_path / "development" / f"{checkpoint}.safetensors").write_bytes(b"fixture")
    stored: dict[str, object] = {}

    class Claims:
        def contains(self, key: str) -> bool:
            assert key == CLAIM
            return False

        def put(
            self, key: str, value: dict[str, object], *, skip_if_exists: bool
        ) -> bool:
            assert key == CLAIM and skip_if_exists
            events.append("claim")
            if drift == "duplicate":
                return False
            stored.update(value)
            return True

        def get(self, key: str) -> dict[str, object]:
            assert key == CLAIM
            return stored

    class Volume:
        def commit(self) -> SimpleNamespace:
            if dest.exists():
                assert all((dest / name).is_file() for name in FILES)
                events.append("commit-output")
            else:
                assert read(lock) == stored
                assert (
                    stored["authorization_sha256"] == sha256(token.encode()).hexdigest()
                )
                events.append("commit-lock")
            return SimpleNamespace(skip_reload=True)

        def reload(self) -> None:
            nonlocal owner
            after_lock = bool(events) and events[-1] == "commit-lock"
            events.append("reload")
            if not after_lock:
                return
            if drift == "cas":
                stored["input"] = "in-other"
            elif drift == "owner":
                owner = "in-other"
            elif drift is not None:
                lock.write_text(encode({**stored, drift: "changed"}))

    def read_lock(path: Path) -> dict[str, object]:
        assert path == lock
        events.append("verify-lock")
        return read(path)

    def score(*args: object) -> dict[str, object]:
        events.append("mock-score")
        return {}

    confirmation = ModuleType("confirmation")
    monkeypatch.setattr(confirmation, "score", score, raising=False)
    monkeypatch.setitem(sys.modules, "confirmation", confirmation)
    monkeypatch.setattr(referee, "CLAIMS", Claims())
    monkeypatch.setattr(referee, "LOCK", lock)
    monkeypatch.setattr(referee, "STATE", tmp_path)
    monkeypatch.setattr(referee, "DEST", dest)
    monkeypatch.setattr(referee, "VOL", Volume())
    monkeypatch.setattr(referee.modal, "current_input_id", lambda: owner)
    monkeypatch.setattr(referee, "read", read_lock)
    monkeypatch.setattr(
        referee, "verify", lambda pin: {"checkpoint": checkpoint, "torch": "fixture"}
    )
    monkeypatch.setattr(referee, "summarize", lambda paired, heldout: {})
    with pytest.raises(ValueError):
        referee.claim(pin, "")
    assert not events
    if drift == "duplicate":
        with pytest.raises(FileExistsError):
            referee.claim(pin, token)
        assert events == ["reload", "claim"]
        assert not lock.exists()
    elif drift is not None:
        with pytest.raises(PermissionError, match="lock"):
            referee.evaluate.local(pin, token)
        assert events == ["reload", "claim", "commit-lock", "reload", "verify-lock"]
        assert not dest.exists()
    else:
        hashes = referee.evaluate.local(pin, token)
        exported = referee.export_reader.local()
        assert hashes == {
            k: sha256(v.encode()).hexdigest() for k, v in exported.items()
        }
        assert events == [
            "reload",
            "claim",
            "commit-lock",
            "reload",
            "verify-lock",
            "mock-score",
            "commit-output",
            "reload",
        ]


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
