"""Synthetic receipts only. Never import or call the reserved input builder."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from analysis import lower, repetition
from panel import audit, opened
from reservation import owns, reserve
from runtime import HERE, KEY, ROOT, Record, canonical, digest, read
from score_frozen import BIND, EXPORT, MANIFEST, RESULTS, exported, identity, verify

LIVE = {"input": "in-Test123:1699999999-1", "call": "fc-Test", "task": "ta-Test"}
HUMAN = "human:00000000-0000-4000-8000-000000000001"


class Store(dict[str, Record]):
    def put(self, key: str, obj: Record, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = obj.copy()
        return True


class Volume:
    def __init__(self, path: Path, *, skip_reload: bool = False) -> None:
        self.path = path
        self.skip_reload = skip_reload
        self.events: list[str] = []

    def commit(self) -> None:
        self.events.append("commit")
        self.persisted = self.path.read_bytes()
        self.path.write_bytes(b"stale")

    def reload(self) -> None:
        self.events.append("reload")
        if not self.skip_reload:
            self.path.write_bytes(self.persisted)


def test_reservation(tmp_path: Path) -> None:
    lock = tmp_path / "exclusive"
    store = Store(
        {KEY + ":approval": {"binding": digest(BIND), "authorization": HUMAN}}
    )
    vol = Volume(lock)
    claim = reserve(vol, store, lock, LIVE, digest(BIND), HUMAN)
    assert vol.events == ["commit", "reload"]
    with pytest.raises(ValueError):
        reserve(vol, store, lock, LIVE, digest(BIND), HUMAN)
    for key in ("owner", "authorization", "binding", "input"):
        store[KEY] = claim | {key: "changed"}
        with pytest.raises(ValueError):
            owns(store, lock, claim, LIVE, digest(BIND), HUMAN)
    store[KEY] = claim.copy()
    lock.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        owns(store, lock, claim, LIVE, digest(BIND), HUMAN)
    del store[KEY]
    lock.unlink()
    with pytest.raises(ValueError):
        reserve(Volume(lock, skip_reload=True), store, lock, LIVE, digest(BIND), HUMAN)
    assert KEY in store


def test_overlap_and_ties() -> None:
    assert lower([0] * 8) == 0 and lower([1] * 8) == 8
    assert repetition([0, 1]) == 0 and repetition([0] * 5) == 0.5
    identity(LIVE)
    with pytest.raises(ValueError):
        identity(LIVE | {"input": "in-a:10"})
    banks = opened()
    with pytest.raises(ValueError):
        audit(banks | {"G_cal": banks["P_fit"]})


def synthetic() -> Record:
    claim = LIVE | {
        "key": KEY,
        "owner": LIVE["input"],
        "authorization": HUMAN,
        "binding": digest(BIND),
    }
    # Opaque synthetic identifiers and constant arrays, no experiment inputs.
    split = read(HERE / "teachers.json")["split"]
    for key, n in (("X_heldout", 128), ("G_heldout", 16)):
        split["ids"][key] = [
            hashlib.sha256(f"mock-{key}-{i}".encode()).hexdigest() for i in range(n)
        ]
    row = {
        "answers": [0] * 128,
        "predictions": [0] * 128,
        "nll": 1.0,
        "forced": [[0] * 256] * 32,
        "natural_lengths": [1] * 32,
        "extra": (1, 2),
    }
    arms = {arm: row for arm in read(RESULTS / "validation.json")["arms"]}
    return exported(arms, claim, split)


def test_unmapped_replay(tmp_path: Path) -> None:
    verify()
    binding = read(BIND)
    files = (
        set(binding["packages"])
        | set(binding["scorer"])
        | set(read(MANIFEST)["sources"])
    )
    files.update(str(p.relative_to(ROOT)) for p in (MANIFEST, BIND))
    for rel in files:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    cwd = tmp_path / HERE.relative_to(ROOT)
    paths = {
        str((tmp_path / p).parents[1])
        for p in binding["packages"]
        if p.endswith("/__init__.py")
    }
    assert any("weight_editing/" in p for p in binding["packages"])
    env = {"PYTHONPATH": os.pathsep.join(sorted(paths)), "PYTHONDONTWRITEBYTECODE": "1"}

    def execute(*args: str) -> None:
        subprocess.run(
            [sys.executable, "-S", *args],
            cwd=cwd,
            env=env,
            check=True,
            capture_output=True,
        )

    execute("-c", "import score_frozen,worker,stage2_scorer.evaluate_heldout")
    execute("score_frozen.py")
    # Only the Python dependencies installed in the image, no .pth or editable hooks.
    execute(
        "-c",
        f"import sys; sys.path.append({sysconfig.get_path('purelib')!r}); from worker import package_files; from score_frozen import BIND,read; assert package_files()==read(BIND)['packages']",
    )
    mock = synthetic()
    assert mock["report"]["joint_gate"] is False
    assert mock["arms"]["base"]["extra"] == [1, 2]
    dest = cwd / "results" / EXPORT
    dest.write_text(canonical(mock))
    execute("score_frozen.py")
    mock["report"]["joint_gate"] = True
    dest.write_text(canonical(mock))
    with pytest.raises(subprocess.CalledProcessError):
        execute("score_frozen.py")
