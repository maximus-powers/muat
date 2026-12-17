"""Exercise the recovery boundaries with open data and isolated custody records."""

from __future__ import annotations

import inspect
import json
import runpy
import shutil
import subprocess
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import run_recovery as runner
from reporting import Record
import score_frozen as frozen
import reporting
import modal
from weight_decoding.decoder_bakeoff_contract import unique_integer_hungarian_gap

HUMAN = "human:recovery:12345678-1234-4567-89ab-123456789abc"
OWNER = "in-fixtureB21:1234567-0"


def fixture() -> Record:
    data = frozen.read(frozen.RESULTS / "validation.json")
    data["compile/G_heldout_unseen"] = data.pop("compile/G_val_unseen")
    for item in data.values():
        for row in item["arms"].values():
            row["retention"] = [1.0] * 8
            row["assignment"] = asdict(
                unique_integer_hungarian_gap(
                    row["kl"], domain_ids=[i // 2 for i in range(8)]
                )
            )
    return data


def test_tuple_failure_and_git_free_export(tmp_path: Path) -> None:
    pin = frozen.digest(runner.BINDING)
    runner.verify(pin)
    data = fixture()
    arm = next(iter(next(iter(data.values()))["arms"].values()))
    assert isinstance(arm["assignment"]["block_gaps"], tuple)
    with pytest.raises(ValueError, match="Invalid paired evidence") as exc:
        reporting.summarize(data, True)
    assert any(
        frame.name == "assignment" and frame.lineno + 1 == 60 for frame in exc.traceback
    )
    record = runner.reservation(pin, HUMAN, OWNER)
    files = runner.render(data, record)
    assert files[frozen.FILES[0]] == frozen.encode(data)
    assert set(files) == set(runner.OUTPUTS)
    assert json.loads(files[frozen.FILES[2]])["record"]["recovery"] == record
    # Recreate only the frozen files and dependencies, without a .git directory.
    repo = frozen.ROOT.parents[2]
    study = tmp_path / frozen.ROOT.relative_to(repo)
    for relative in runner.binding_record()["study"]:
        target = study / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen.ROOT / relative, target)
    from runtime import PACKAGE, PACKAGES

    for relative in frozen.inventory():
        name = relative.split("/")[0]
        root = Path(PACKAGE) if name == "configs" else Path(PACKAGES[name]) / "src"
        target = tmp_path / root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / root / relative, target)
    folder = study / "results"
    runner.write_new(folder, files)
    assert runner.validate_export(folder, record) == files
    assert (
        subprocess.check_output(
            [sys.executable, "-S", "score_frozen.py"], cwd=study, text=True
        ).strip()
        == "Held-out replay verified."
    )
    (folder / runner.REPORT).write_text("changed")
    with pytest.raises(ValueError, match="report drift"):
        runner.validate_export(folder, record)


def test_computation_unchanged() -> None:
    original = (frozen.SCORER / "confirmation.py").read_text()
    marker = "    if (\n        str(torch.__version__)"
    source = inspect.getsource(runner.score)
    assert source[source.index(marker) :] == original[original.index(marker) :]


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        HUMAN.replace("recovery:", ""),
        HUMAN.upper(),
        HUMAN[:-1] + "C",
        HUMAN + "\n",
        HUMAN.replace("-", ""),
        "human:recovery:00000000-0000-0000-0000-000000000000",
    ],
)
def test_requires_fresh_approval(invalid: str) -> None:
    with pytest.raises(ValueError):
        runner.authorize(invalid)


def test_binding() -> None:
    with pytest.raises(ValueError, match="binding mismatch"):
        runner.verify("0" * 64)
    ledger = frozen.read(runner.HERE / "attempt1_abort_ledger.json")
    assert ledger["attempt1"]["claim_and_lock_sha256"] == runner.FIRST
    assert ledger["checkpoint_sha256"] == runner.CHECKPOINT


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "attempt1_lock",
        "reused_approval",
        "attempt1_claim",
        "duplicate",
        "race",
        "prior_lock",
        "partial",
        "lost_lock",
        "changed_claim",
        "changed_owner",
        "changed_original",
    ],
)
def test_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    events: list[str] = []
    pin = frozen.digest(runner.BINDING)
    original = tmp_path / "stage2.lock"
    lock = tmp_path / runner.LOCK
    dest = tmp_path / "results"
    first = {"claim": frozen.CLAIM, "input": "in-first"}
    first["authorization"] = (
        HUMAN.replace("recovery:", "")
        if failure == "reused_approval"
        else "human:11111111-1111-4111-8111-111111111111"
    )
    original.write_text(frozen.encode(first))
    store = {frozen.CLAIM: first}
    owner = OWNER
    monkeypatch.setattr(runner, "FIRST", frozen.digest(original))
    monkeypatch.setattr(runner, "STATE", tmp_path)
    monkeypatch.setattr(modal, "current_input_id", lambda: owner)
    checkpoint = runner.sha("fixture")
    monkeypatch.setattr(runner, "CHECKPOINT", checkpoint)
    (tmp_path / "development").mkdir()
    (tmp_path / "development" / (checkpoint + ".safetensors")).write_text("fixture")
    monkeypatch.setattr(runner, "verify", lambda value: {"checkpoint": checkpoint})
    if failure == "attempt1_lock":
        original.write_text("changed")
    if failure == "attempt1_claim":
        store.clear()
    if failure == "duplicate":
        store[runner.KEY] = first
    if failure == "prior_lock":
        lock.touch()
    if failure == "partial":
        dest.mkdir()

    class Claims:
        def contains(self, key: str) -> bool:
            return key in store

        def get(self, key: str) -> object:
            if events == ["reload"] and key == frozen.CLAIM:
                events.append("verify_attempt1_spent")
            if events[-2:] == ["commit_recovery_lock", "reload"] and key == runner.KEY:
                events.append("verify_recovery_lock")
            return store.get(key)

        def put(self, key: str, value: Record, *, skip_if_exists: bool) -> bool:
            assert key == runner.KEY and skip_if_exists and key not in store
            events.append("claim_recovery")
            if failure == "race":
                return False
            store[key] = value.copy()
            return True

    class Volume:
        def commit(self) -> SimpleNamespace:
            if dest.exists():
                assert {p.name for p in dest.iterdir()} == set(runner.OUTPUTS)
                events.append("commit_outputs")
            else:
                assert frozen.read(lock) == store[runner.KEY]
                events.append("commit_recovery_lock")
            return SimpleNamespace(skip_reload=True)

        def reload(self) -> None:
            nonlocal owner
            events.append("reload")
            if events[-2:] != ["commit_recovery_lock", "reload"]:
                return
            if failure == "lost_lock":
                lock.write_text("{}")
            if failure == "changed_claim":
                store[runner.KEY]["input"] = "in-other"
            if failure == "changed_owner":
                owner = "in-other"
            if failure == "changed_original":
                original.write_text("changed")

    def score(*args: object) -> Record:
        events.append("score")
        return fixture()

    canonical = runner.json_canonicalize
    summarize = reporting.summarize

    def convert(payload: Record) -> Record:
        events.append("json_canonicalize")
        return canonical(payload)

    def validate(payload: Record, held: bool) -> Record:
        events.append("verify_reporting")
        return summarize(payload, held)

    monkeypatch.setattr(runner, "CLAIMS", Claims())
    monkeypatch.setattr(runner, "VOL", Volume())
    monkeypatch.setattr(runner, "score", score)
    monkeypatch.setattr(runner, "json_canonicalize", convert)
    monkeypatch.setattr(reporting, "summarize", validate)
    with pytest.raises(ValueError):
        runner.evaluate(pin, HUMAN.replace("recovery:", ""))
    assert not events
    if failure:
        with pytest.raises((ValueError, FileExistsError)):
            runner.evaluate(pin, HUMAN)
        assert "score" not in events and "commit_outputs" not in events
        if failure in {
            "duplicate",
            "prior_lock",
            "partial",
            "attempt1_lock",
            "reused_approval",
            "attempt1_claim",
        }:
            assert "claim_recovery" not in events
        if failure == "race":
            assert not lock.exists()
        return
    hashes = runner.evaluate(pin, HUMAN)
    assert events == [
        "reload",
        "verify_attempt1_spent",
        "claim_recovery",
        "commit_recovery_lock",
        "reload",
        "verify_recovery_lock",
        "score",
        "json_canonicalize",
        "verify_reporting",
        "commit_outputs",
        "reload",
    ]
    assert original.read_text() == frozen.encode(first)
    assert store[frozen.CLAIM] == first
    exported = runner.read_export(pin, HUMAN, getattr(runner, "VOL"))
    assert hashes == {key: runner.sha(body) for key, body in exported.items()}
    with pytest.raises(FileExistsError):
        runner.evaluate(pin, HUMAN)
    assert events.count("score") == 1


def test_worker_serialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    serialization = import_module("modal._serialization")
    ns = runpy.run_path(str(runner.HERE / "run_recovery.py"))
    worker = SimpleNamespace(
        READ_ONLY="mounted",
        inspect_state=lambda pin, volume: (None, {"volume": volume}),
        evaluate=lambda pin, human: {"worker": "evaluate"},
        read_export=lambda pin, human, volume: {"volume": volume},
    )
    monkeypatch.setitem(sys.modules, "stage2_recovery.run_recovery", worker)
    for name, args, expected in [
        ("recovery_preflight", ("pin",), {"volume": "mounted"}),
        ("recovery_evaluate", ("pin", HUMAN), {"worker": "evaluate"}),
        ("recovery_export_reader", ("pin", HUMAN), {"volume": "mounted"}),
    ]:
        raw = inspect.unwrap(ns[name]._raw_f_)
        restored = serialization.deserialize(serialization.serialize(raw), None)
        assert not restored.__closure__
        assert not any(isinstance(item, Path) for item in restored.__globals__.values())
        assert restored(*args) == expected
