"""Local replay, denial paths and stale writer tests. No network access."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from score_frozen import canonical, paired, replay, summarize
from seal import reserve


class State:
    def __init__(self, folder: Path, fault: str = "") -> None:
        self.folder = folder
        self.fault = fault
        self.items: dict[str, Any] = {}
        self.events: list[str] = []

    def len(self) -> int:
        return len(self.items)

    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if self.fault == "race":
            return False
        self.items[key] = canonical(value)
        return True

    def get(self, key: str) -> Any:
        return self.items[key]

    def commit(self) -> None:
        self.events.append("commit")

    def reload(self) -> None:
        self.events.append("reload")
        if self.fault == "disk":
            (self.folder / "exclusive.lock").write_text("{}")
        if self.fault in {"owner", "authorization", "binding"}:
            self.items["confirmation"][self.fault] = "unexpected"


@pytest.mark.parametrize(
    "fault", ["disk", "owner", "authorization", "binding", "skip", "race", ""]
)
def test_claim(tmp_path: Path, fault: str) -> None:
    state = State(tmp_path, fault)

    def attempt() -> None:
        reserve(
            state,
            state,
            tmp_path,
            "a" * 64,
            "confirm:" + "a" * 64,
            "in-abc91:1711123334-8",
            skip_reload=fault == "skip",
        )

    if fault:
        with pytest.raises((PermissionError, FileExistsError)):
            attempt()
    else:
        attempt()
        with pytest.raises(FileExistsError):
            attempt()
    assert state.events == ([] if fault == "race" else ["commit", "reload"])


def test_reject_bad_auth(tmp_path: Path) -> None:
    state = State(tmp_path)
    with pytest.raises(PermissionError):
        reserve(state, state, tmp_path, "b" * 64, "confirm:" + "a" * 64, "in-abc")
    assert not state.items and not list(tmp_path.iterdir())


def test_tie_and_replay() -> None:
    assert paired([[1], [-1]], 14) == 0
    folder = Path(__file__).resolve().parent
    assert replay(folder)["displacement"] is False
    cfg = json.loads((folder / "dev_freeze_manifest.json").read_text())["config"]
    records = json.loads((folder / "validation.json").read_text())
    records["sequence"] = {
        **records["1.5B"],
        "params": 2013229568,
        "scores": records["3B"]["scores"],
    }
    result = summarize(records, cfg, cfg["open_count"])
    assert result["lower_sum"] == 0 and not result["displacement"]
    records["sequence"]["scores"]["gsm8k"][0] = 0.0
    with pytest.raises(ValueError):
        summarize(records, cfg, cfg["open_count"])


def test_detached_mount(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    binding = json.loads((root / "scorer_binding.json").read_text())
    for name in (
        "score_frozen.py",
        "validation.json",
        "dev_freeze_manifest.json",
        "scorer_binding.json",
    ):
        shutil.copy(root / name, tmp_path / name)
    env = {"PATH": os.environ["PATH"]}
    subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
    )
    paths = {
        "behavioral_algebra": repo / "03_behavioral_algebra/behavioral-algebra/src",
        "behavioral_fingerprinting": repo
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
        "weight_decoding": root.parents[1] / "weight-decoding/src",
        "weight_editing": root.parents[1] / "weight-decoding/src",
    }
    for name in binding["packages"]:
        src = paths[name.split("/")[0]] / name
        target = tmp_path / "packages" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
    for name in binding["study"]:
        shutil.copy(root / name, tmp_path / name)
    shutil.copy(
        root.parents[1]
        / "weight-decoding/configs/superposition_custom_blueprint_compiler.json",
        tmp_path / "config.json",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path / "packages"), sysconfig.get_paths()["purelib"]]
    )
    code = """import json
from pathlib import Path
import panel,seal
seal.verify(Path('.'),Path('packages'),Path('config.json'))
seal.verify_development(json.loads(Path('dev_freeze_manifest.json').read_text()))
"""
    subprocess.run(
        [sys.executable, "-S", "-c", code], cwd=tmp_path, env=env, check=True
    )


def test_confirmation_replay(tmp_path: Path) -> None:
    from score_frozen import receipt, sha, write

    root = Path(__file__).resolve().parent
    for name in (
        "score_frozen.py",
        "scorer_binding.json",
        "dev_freeze_manifest.json",
        "validation.json",
    ):
        shutil.copy(root / name, tmp_path / name)

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

    sealed = run()
    assert (
        sealed.returncode == 0
        and sealed.stdout.strip()
        == "Development freeze verified. Stage 2 remains sealed."
    )
    binding = sha(tmp_path / "scorer_binding.json")
    manifest = json.loads((tmp_path / "dev_freeze_manifest.json").read_text())
    cfg = manifest["config"]
    count = cfg["confirmation_count"]
    records = {
        arm: {
            "params": row["params"],
            "panel": "b" * 64,
            "rollout_digest": "c" * 64,
            "scores": {task: [int(arm == "sequence")] * count for task in cfg["tasks"]},
            "ppl": 2.0,
            "repeated": [1, 2, 3, 4],
        }
        for arm, row in manifest["summary"]["table"].items()
    }
    payload = {
        "claim": {
            "owner": "in-abc:123-4",
            "binding": binding,
            "authorization": "confirm:" + binding,
        },
        "records": records,
        "overlap": {**manifest["overlap"], "prose": manifest["overlap"]["mbpp"]},
        "summary": summarize(records, cfg, count),
    }
    path = tmp_path / "results" / "confirmation.json"
    path.parent.mkdir()
    write(path, receipt(payload))
    verified = run()
    assert (
        verified.returncode == 0
        and verified.stdout.strip() == "Held-out replay verified."
    ), verified.stderr
    for keys, value in [
        (("claim", "owner"), "bad"),
        (("claim", "binding"), "a" * 64),
        (("claim", "authorization"), "confirm:wrong"),
        (("overlap", "prose", "max_sim"), 0.5),
        (("summary", "lower_sum"), 0),
        (("summary", "displacement"), False),
        (("records", "sequence", "ppl"), 2.1),
        (("records", "sequence", "repeated"), [0] * 4),
        (("records", "sequence", "scores", "gsm8k"), [0] * count),
    ]:
        changed = canonical(payload)
        target = changed
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        write(path, receipt(changed))
        rejected = run()
        assert rejected.returncode and "ValueError" in rejected.stderr, keys
    damaged = receipt(payload)
    damaged["claim"]["owner"] = "in-changed"
    write(path, damaged)
    assert "ValueError" in run().stderr
    (tmp_path / "validation.json").write_text("{}")
    assert "Replay inputs changed" in run().stderr


@pytest.mark.parametrize(
    "fault", ["directory", "shard", "bytes", "tokenizer", "extra", ""]
)
def test_worker_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    import confirm
    import harness
    import seal
    from score_frozen import sha, write

    folder = tmp_path / "sources" / "3B"
    folder.mkdir(parents=True)
    files = {}
    for name in ("model-01.safetensors", "model-02.safetensors", "tokenizer.json"):
        (folder / name).write_text(name)
        files[name] = sha(folder / name)
    manifest = {
        "config": {"arms": ["3B"], "models": {"3B": "revision"}},
        "models": {"3B": files},
    }
    write(tmp_path / "dev_freeze_manifest.json", manifest)
    state = State(tmp_path / "confirmation")
    binding = "a" * 64
    reserve(state, state, state.folder, binding, "confirm:" + binding, "in-test")
    assert state.events == ["commit", "reload"]
    if fault == "directory":
        shutil.rmtree(folder)
    elif fault == "shard":
        (folder / "model-02.safetensors").unlink()
    elif fault == "bytes":
        (folder / "model-02.safetensors").write_bytes(b"changed")
    elif fault == "tokenizer":
        (folder / "tokenizer.json").write_text("changed")
    elif fault == "extra":
        (folder / "model.safetensors").touch()
    monkeypatch.setattr(confirm, "Path", lambda path: tmp_path)
    monkeypatch.setattr(seal, "verify", lambda *args: binding)
    calls: list[Path] = []

    def evaluate(path: Path, *args: Any) -> dict[str, Any]:
        calls.append(path)
        return {}

    monkeypatch.setattr(harness, "evaluate", evaluate)
    if fault:
        with (
            pytest.warns(UserWarning, match="executing locally"),
            pytest.raises(ValueError, match="Model artifact"),
        ):
            confirm.evaluate_once.local("3B", {}, [], state.get("confirmation"))
        assert not calls
    else:
        with pytest.warns(UserWarning, match="executing locally"):
            confirm.evaluate_once.local("3B", {}, [], state.get("confirmation"))
        assert calls == [folder]


def test_worker_import(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent
    worker = tmp_path / "opt" / "study"
    worker.mkdir(parents=True)
    (worker.parent / "config.json").write_text("{}")
    for name in ("cloud.py", "confirm.py", "runtime.py"):
        shutil.copy(root / name, worker)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import confirm, sys
from pathlib import Path
from modal._serialization import serialize
for name in ("preflight", "evaluate_once"):
    Path(sys.argv[1], name).write_bytes(serialize(getattr(confirm, name)._raw_f_))
""",
            str(worker),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
from modal._serialization import deserialize
from unittest.mock import patch
import modal
with patch.object(modal.Image, "add_local_dir", side_effect=AssertionError):
    import confirm
for name in ("preflight", "evaluate_once"):
    fn = deserialize(Path(name).read_bytes(), None)
    assert fn.__name__ == name
assert Path(confirm.__file__).parent == Path.cwd()

""",
        ],
        cwd=worker,
        env={"PATH": os.environ["PATH"]},
        check=True,
    )


def test_reload_precedes_reserved_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal

    import confirm
    import panel
    from score_frozen import sha

    binding = "a" * 64
    authorization = "confirm:" + binding
    model = tmp_path / "candidates" / "sequence" / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"original")
    manifest = {
        "config": {"arms": ["sequence"], "models": {}},
        "models": {"sequence": {model.name: sha(model)}},
    }

    class ChangedVolume(State):
        def reload(self) -> None:
            super().reload()
            if "commit" in self.events:
                model.write_bytes(b"changed")

    state = ChangedVolume(tmp_path / "confirmation")

    def registry(name: str, **kwargs: Any) -> Any:
        return {
            "muat-blueprint-approval": {binding: authorization},
            "muat-blueprint-confirmation": state,
        }[name]

    monkeypatch.setattr(confirm, "Path", lambda path: tmp_path)
    monkeypatch.setattr(confirm, "vol", state)
    monkeypatch.setattr(confirm, "validate", lambda: (binding, manifest))
    monkeypatch.setattr(modal.Dict, "from_name", registry)
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-test")
    monkeypatch.setattr(
        panel, "rows", lambda *a, **kw: pytest.fail("Reserved rows requested")
    )
    with (
        pytest.warns(UserWarning, match="executing locally"),
        pytest.raises(ValueError, match="Model artifact"),
    ):
        confirm.confirm.local(authorization)
    assert state.events == ["reload", "commit", "reload"]
