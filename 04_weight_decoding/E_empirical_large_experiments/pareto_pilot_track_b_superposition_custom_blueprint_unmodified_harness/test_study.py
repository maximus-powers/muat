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
