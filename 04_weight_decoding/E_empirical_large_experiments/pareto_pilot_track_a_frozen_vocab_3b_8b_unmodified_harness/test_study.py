"""No checkpoint, network, Modal account or protected item is needed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from gates import LOCK, reserve
from score_frozen import (
    ARMS,
    BINDING,
    MANIFEST,
    SIZES,
    UNIT,
    canonical,
    digest,
    export,
    identity,
    lower,
    summarize,
)

B = "a" * 64
AUTH = "approval/synthetic-only"
OWNER = "in-01abcZ:1711111111111-0"


class Store(dict[str, Any]):
    def len(self) -> int:
        return len(self)

    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        if not skip_if_exists or key in self:
            return False
        self[key] = value
        return True


class Volume:
    def __init__(
        self, path: Path, claims: Store, skip_reload: bool = False, corrupt: str = ""
    ):
        self.path = path / LOCK
        self.claims = claims
        self.skip_reload = skip_reload
        self.corrupt = corrupt
        self.persistent = b""
        self.calls: list[str] = []

    def commit(self) -> None:
        self.calls.append("commit")
        self.persistent = self.path.read_bytes()
        self.path.write_bytes(b"stale")

    def reload(self) -> None:
        self.calls.append("reload")
        if self.skip_reload:
            return
        obj = json.loads(self.persistent)
        if self.corrupt == "cas":
            self.claims.clear()
        elif self.corrupt:
            obj[self.corrupt] = "different"
        self.path.write_bytes(canonical(obj))


@pytest.mark.parametrize("corrupt", ["cas", "owner", "auth", "binding", "skip", ""])
def test_reserve(tmp_path: Path, corrupt: str) -> None:
    claims = Store()
    vol = Volume(tmp_path, claims, skip_reload=corrupt == "skip", corrupt=corrupt)

    def claim() -> dict[str, str]:
        return reserve(tmp_path, vol, claims, {B: AUTH}, B, AUTH, lambda: OWNER)

    if corrupt:
        with pytest.raises(ValueError):
            claim()
    else:
        assert claim() == identity(B, AUTH, OWNER)
        with pytest.raises(ValueError):
            claim()
    assert vol.calls == ["commit", "reload"]


def test_owner_and_ties() -> None:
    assert identity(B, AUTH, "in-ABC123")["owner"] == "in-ABC123"
    with pytest.raises(ValueError):
        identity(B, AUTH, "in-a:17")
    assert lower([0] * 10, 2) == 0
    assert lower([UNIT, -UNIT] * 5, 2, 200) < 0
    assert lower([UNIT] * 10, 2, 200) > 0


def fixture(tasks: list[str]) -> dict[str, Any]:
    return {
        k: {
            a: {
                "scores": {
                    t: {
                        "metric": "acc",
                        "values": [0],
                        "items": [("id", "q", "a")],
                        "mean": 0.0,
                    }
                    for t in tasks
                },
                "guard": {
                    "rollouts": [[0] * 256] * 4,
                    "repeats": [252] * 4,
                    "tokens": 4,
                    "nll": 2.0,
                },
            }
            for a in ARMS
        }
        for k in SIZES
    }


def test_git_free_export(tmp_path: Path) -> None:
    cfg: dict[str, Any] = {
        "open_tasks": list("abcde"),
        "confirmation_tasks": list("uvwxy"),
        "open_items": 1,
        "confirmation_items": 1,
    }
    here = Path(__file__).resolve().parent
    shutil.copyfile(here / "score_frozen.py", tmp_path / "score_frozen.py")
    results = tmp_path / "results"
    folder = results / "heldout_stage2"
    folder.mkdir(parents=True)
    development = fixture(cfg["open_tasks"])
    for k, v in development.items():
        (results / f"validate_{k}.json").write_bytes(canonical({"arms": v}))
    (results / "development.json").write_bytes(
        canonical(summarize(development, cfg["open_tasks"], 1, confirm=False))
    )
    (tmp_path / MANIFEST).write_bytes(canonical({"settings": cfg, "artifacts": {}}))
    (tmp_path / BINDING).write_bytes(
        canonical({"manifest": digest(tmp_path / MANIFEST), "study": {}})
    )
    claim = identity(digest(tmp_path / BINDING), AUTH, OWNER)
    files = export(fixture(cfg["confirmation_tasks"]), claim, cfg)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    assert not json.loads(files["heldout_report.json"])["3"]["passed"]
    cmd = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    subprocess.run(cmd, cwd=tmp_path, check=True, env={})
    (folder / "heldout_report.json").write_bytes(b"{}")
    result = subprocess.run(cmd, cwd=tmp_path, env={}, check=False, capture_output=True)
    assert result.returncode != 0


def test_mounted_import(tmp_path: Path) -> None:
    for name in ("gates.py", "confirmation.py", "score_frozen.py"):
        shutil.copyfile(Path(__file__).with_name(name), tmp_path / name)
    subprocess.run(
        [sys.executable, "-S", "-c", "import confirmation, gates, score_frozen"],
        cwd=tmp_path,
        check=True,
        env={},
    )


def test_no_approval_and_lost_cas(tmp_path: Path) -> None:
    class Contended(Store):
        def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
            return False

    claims = Contended()
    volume = Volume(tmp_path, claims)
    for approvals in ({}, {B: AUTH}):
        with pytest.raises(ValueError):
            reserve(tmp_path, volume, claims, approvals, B, AUTH, lambda: OWNER)
    assert not volume.calls
    assert not (tmp_path / LOCK).exists()


@pytest.mark.parametrize("change", ["swapped", "noninteger", "repetition", "short"])
def test_reject_broken_pairs(change: str) -> None:
    tasks = list("abcde")
    data = fixture(tasks)
    row = data["3"]["vertex"]
    if change == "swapped":
        row["scores"]["a"]["items"] = [("other", "q", "a")]
    if change == "noninteger":
        row["scores"]["a"]["values"] = [0.0]
    if change == "repetition":
        row["guard"]["repeats"][0] = 0
    if change == "short":
        row["guard"]["rollouts"][0] = [1]
    with pytest.raises(ValueError):
        summarize(data, tasks, 1, confirm=False)


def test_binding_tampering(tmp_path: Path) -> None:
    from score_frozen import verify

    artifact = tmp_path / "raw.json"
    artifact.write_bytes(canonical({"a": 1}))
    (tmp_path / MANIFEST).write_bytes(
        canonical(
            {
                "artifacts": {artifact.name: digest(artifact)},
                "settings": {"open_tasks": ["a"], "confirmation_tasks": ["z"]},
            }
        )
    )
    (tmp_path / BINDING).write_bytes(
        canonical({"manifest": digest(tmp_path / MANIFEST), "study": {}})
    )
    sha = digest(tmp_path / BINDING)
    verify(tmp_path, sha)
    with pytest.raises(ValueError):
        verify(tmp_path, "0" * 64)
    artifact.write_text("{}")
    with pytest.raises(ValueError):
        verify(tmp_path, sha)
