"""CPU-only confirmation tests use temporary evidence and in-memory custody."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal
import pytest

from qwen import custody, jobs, retention
from qwen.custody import (
    HERE,
    PACKAGES,
    Row,
    commitment,
    digest,
    encode,
    key,
    layout,
    read,
)
from test_freeze import Registry, fields, sealed_copy
from test_reserved import synthetic


class Volume:
    def __init__(self) -> None:
        self.commits = 0
        self.reloads = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        self.reloads += 1


def authorize(study: Path, registry: Registry) -> Row:
    approval = {
        "key": key(study),
        "binding_sha256": digest(study / "scorer_binding.json"),
        "authorization_sha256": "a" * 64,
    }
    registry[key(study) + ":approval"] = approval
    return approval


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "volume"
    monkeypatch.setattr(custody, "state", lambda study: folder)
    monkeypatch.setattr(jobs, "state", custody.state)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-Coordinator")
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-Input")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-Task")
    monkeypatch.setattr(jobs, "verify_checkpoints", lambda *args: {})
    return folder


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "registry",
        "lock",
        "tamper",
        "call",
        "hash",
        "token",
        "file",
        "commitment",
    ],
)
def test_arm_guard(local: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    store, volume = Registry(), Volume()
    k = key(HERE)
    claim: Row = {
        "key": k,
        "call": "fc-Coordinator",
        "input": "in-Input",
        "task": "ta-Task",
        "binding": digest(HERE / "scorer_binding.json"),
        "authorization": "test",
        "arm_authorizations": {"1/base": commitment("correct")},
    }
    fields(claim)
    store[k + ":approval"] = {
        f: claim[f] for f in ("key", "binding_sha256", "authorization_sha256")
    }
    if fault not in {"empty", "registry"}:
        store[k] = claim
    if fault not in {"empty", "lock"}:
        local.mkdir()
        lock = dict(claim, claim_sha256=commitment(claim))
        (local / "lock.json").write_bytes(b"{}" if fault == "tamper" else encode(lock))
    if fault == "file":
        (local / "heldout").mkdir()
        (local / "heldout/heldout.json").write_bytes(b"{}")
    if fault == "commitment":
        store[k + ":commitment"] = "0" * 64

    def forbidden(*args: Any) -> None:
        pytest.fail("Read reserved data before authentication")

    monkeypatch.setattr(jobs, "verify", forbidden)
    monkeypatch.setattr(jobs, "read", forbidden)
    monkeypatch.setattr(jobs, "evaluate", forbidden)
    monkeypatch.setattr(
        modal, "Dict", SimpleNamespace(from_name=lambda *a, **kw: store)
    )
    monkeypatch.setattr(
        modal, "Volume", SimpleNamespace(from_name=lambda *a, **kw: volume)
    )
    with pytest.raises(ValueError, match="reservation|authorization"):
        jobs.arm_worker(
            "1/base",
            "fc-Other" if fault == "call" else claim["call"],
            "0" * 64 if fault == "hash" else commitment(claim),
            "wrong" if fault == "token" else "correct",
        )
    assert volume.reloads == 1


def test_failure_is_permanent(local: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, volume = Registry(), Volume()
    approval = authorize(HERE, store)
    spawned: list[str] = []

    def fail() -> None:
        raise RuntimeError("Interrupted arm")

    def spawn(label: str, call: str, sha: str, token: str) -> Any:
        assert volume.commits == 1
        assert read(local / "lock.json")["claim_sha256"] == sha
        assert store[key(HERE)]["call"] == call
        assert store[key(HERE)]["arm_authorizations"][label] == commitment(token)
        spawned.append(label)
        return SimpleNamespace(get=fail)

    def run() -> None:
        jobs.reserved(
            HERE,
            store,
            volume,
            approval["binding_sha256"],
            approval["authorization_sha256"],
            SimpleNamespace(spawn=spawn),
        )

    monkeypatch.setattr(jobs, "verify", lambda study: {})
    with pytest.raises(RuntimeError, match="Interrupted arm"):
        run()
    assert spawned == ["1/base", "2/base"]
    monkeypatch.setattr(jobs, "verify", lambda study: pytest.fail("Read inputs twice"))
    monkeypatch.setattr(jobs, "read", lambda path: pytest.fail("Read panel twice"))
    with pytest.raises(ValueError, match="spent"):
        run()
    assert spawned == ["1/base", "2/base"] and volume.commits == 1
    assert not (local / "heldout").exists()


def test_retention_subprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "qwen"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "retention.py").write_text(
        "import json,os,sys\nfrom pathlib import Path\n"
        "request=json.load(sys.stdin)\n"
        "request.update(pid=os.getpid(), output=sys.argv[2], model=sys.argv[1])\n"
        "Path(sys.argv[2]).write_text(json.dumps(request))\n"
    )
    monkeypatch.setattr(retention, "HERE", tmp_path)
    monkeypatch.setattr(
        retention, "load", lambda *args: pytest.fail("Parent loaded a model")
    )
    ids = list(range(64))
    prompts = list(map(str, ids))
    row = retention.retention(tmp_path, prompts, reserved=(ids, ["sample"]))
    assert row["pid"] != os.getpid() and row["model"] == str(tmp_path)
    assert row["reserved"] == [ids, ["sample"]] and row["prompts"] == prompts
    assert not Path(row["output"]).exists()
    (package / "retention.py").write_text("raise SystemExit(17)\n")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        retention.retention(tmp_path, prompts)
    assert exc.value.returncode == 17


def test_coordinator_and_offline_replay(tmp_path: Path, local: Path) -> None:
    root = HERE.parents[2]
    study = sealed_copy(HERE, tmp_path / HERE.relative_to(root))
    for package in PACKAGES:
        shutil.copytree(
            root / package,
            tmp_path / package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    assert not (tmp_path / ".git").exists()
    store, volume = Registry(), Volume()
    approval = authorize(study, store)
    submitted: list[str] = []
    returned: list[str] = []

    def spawn(label: str, call: str, sha: str, token: str) -> Any:
        assert call == "fc-Coordinator" and volume.commits == 1
        assert commitment(store[key(study)]) == sha
        assert store[key(study)]["arm_authorizations"][label] == commitment(token)
        if not label.endswith("/base"):
            assert returned[:2] == ["1/base", "2/base"]
        submitted.append(label)
        identity = "fc-Worker" + str(len(submitted))

        def get() -> Row:
            assert len(submitted) == (2 if label.endswith("/base") else 36)
            returned.append(label)
            panel = read(study / "splits.json")["reserved"]
            prose = (study / "reserved_prose.txt").read_text().splitlines()
            scores = {
                task: {"items": {str(i): 1 for i in ids}, "score": 1.0}
                for task, ids in panel["indices"].items()
            }
            return {
                "call": identity,
                "label": label,
                "scores": scores,
                "retention": synthetic(panel["rollout_indices"], prose),
            }

        return SimpleNamespace(object_id=identity, get=get)

    result = jobs.reserved(
        study,
        store,
        volume,
        approval["binding_sha256"],
        approval["authorization_sha256"],
        SimpleNamespace(spawn=spawn),
    )
    assert returned == submitted == list(layout(study))
    assert len(result["paired"]) == 34
    assert sum(len(row["rollouts"]) for row in result["retention"].values()) == 2304
    assert sum(len(row["passages"]) for row in result["retention"].values()) == 252
    path = study / "results/heldout.json"
    path.write_bytes((local / "heldout/heldout.json").read_bytes())
    saved = store[key(study) + ":commitment"]
    assert digest(path) == saved
    sidecar = study / "results/heldout_commitment.sha256"
    sidecar.write_text(saved + "\n")

    def replay() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py"],
            cwd=study,
            check=False,
            capture_output=True,
            text=True,
        )

    good = replay()
    assert (
        good.returncode == 0 and good.stdout.strip() == "Held-out replay verified."
    ), good.stderr
    result["retention"]["1/base"]["passages"][0]["nll_sum"] += 1
    path.write_bytes(encode(result))
    bad = replay()
    assert bad.returncode and "registry commitment" in bad.stderr
    sidecar.write_text(commitment(result))
    forged = replay()
    assert forged.returncode and "passage likelihood" in forged.stderr


def test_atomic_race_loser_never_reads_inputs(
    local: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LostRace(Registry):
        def put(self, name: str, value: Any, *, skip_if_exists: bool) -> bool:
            assert name == key(HERE) and skip_if_exists
            return False

    store, volume = LostRace(), Volume()
    approval = authorize(HERE, store)
    monkeypatch.setattr(
        jobs, "verify", lambda study: pytest.fail("Read inputs after race")
    )
    with pytest.raises(ValueError, match="Spent"):
        jobs.reserved(
            HERE,
            store,
            volume,
            approval["binding_sha256"],
            approval["authorization_sha256"],
            None,
        )
    assert not local.exists() and volume.commits == 0


def test_stock_collapse_prevents_edits(
    local: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, volume = Registry(), Volume()
    approval = authorize(HERE, store)
    spawned: list[str] = []
    limits = {f"{i}/base": {"task": 0.25} for i in (1, 2)}
    monkeypatch.setattr(jobs, "verify", lambda study: {"reserved_stock_floors": limits})

    def spawn(label: str, *args: Any) -> Any:
        spawned.append(label)
        identity = f"fc-Stock{len(spawned)}"
        scores = {"task": {"score": 1.0 if label == "1/base" else 0.125}}
        return SimpleNamespace(
            object_id=identity,
            get=lambda: {"call": identity, "label": label, "scores": scores},
        )

    with pytest.raises(ValueError, match="floor failed"):
        jobs.reserved(
            HERE,
            store,
            volume,
            approval["binding_sha256"],
            approval["authorization_sha256"],
            SimpleNamespace(spawn=spawn),
        )
    assert spawned == ["1/base", "2/base"]
    assert not (local / "heldout").exists()


def test_dispatch_detaches_only_coordinator(monkeypatch: pytest.MonkeyPatch) -> None:
    from uuid import uuid4

    settings: dict[str, Row] = {}
    calls: list[Any] = []

    def function(**options: Any) -> Any:
        def register(fn: Any) -> Any:
            settings[fn.__name__] = options
            return fn

        return register

    def detached(app: Any, fn: Any, handle: Path, *args: Any) -> Row:
        calls.append(fn)
        assert args[-1] is jobs.arm_worker
        assert args[0] == digest(HERE / "scorer_binding.json")
        return {}

    monkeypatch.setattr(modal, "App", lambda name: SimpleNamespace(function=function))
    monkeypatch.setattr(jobs, "run_detached", detached)
    monkeypatch.setattr(
        jobs, "verify", lambda study: pytest.fail("Read panel before reservation")
    )
    jobs.dispatch(HERE, "score", f"human:{uuid4()}")
    assert calls == [jobs.coordinator]
    assert set(settings) == {"coordinator", "arm_worker"}
    coordinator, worker = settings["coordinator"], settings["arm_worker"]
    assert coordinator["gpu"] is None
    assert coordinator["timeout"] == 86400 and coordinator["max_containers"] == 1
    assert worker["gpu"] == "L40S" and worker["max_containers"] == 10
    assert (
        worker["timeout"] == 14400 and worker["cpu"] == 4 and worker["memory"] == 32768
    )
    for options in settings.values():
        assert options["retries"] == 0 and options["single_use_containers"]
