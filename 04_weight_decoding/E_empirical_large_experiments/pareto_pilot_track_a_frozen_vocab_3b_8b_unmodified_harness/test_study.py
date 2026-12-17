"""No checkpoint, network, Modal account or protected item is needed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from confirmation import measure, recover
from gates import LOCK, owns, reserve, verify_weights
from score_frozen import (
    ARMS,
    BINDING,
    KEY,
    MANIFEST,
    OUTPUT,
    RECEIPT,
    REPORT,
    SIZES,
    UNIT,
    VECTORS,
    canonical,
    checksums,
    digest,
    export,
    get,
    identity,
    lower,
    summarize,
)

B = "a" * 64
AUTH = "human:17829cc0-bc52-4c83-b070-ab3a87202770"
OTHER = "human:c1502836-7e8d-4f90-a207-a813c3b73df3"
CALL = "fc-Synthetic"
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


@pytest.mark.parametrize(
    "corrupt",
    [
        "cas",
        "owner",
        "authorization",
        "authorization_sha256",
        "binding",
        "call_id",
        "retries",
        "skip",
        "",
    ],
)
def test_reserve(tmp_path: Path, corrupt: str) -> None:
    claims = Store()
    vol = Volume(tmp_path, claims, skip_reload=corrupt == "skip", corrupt=corrupt)

    def claim() -> dict[str, Any]:
        return reserve(
            tmp_path, vol, claims, {B: AUTH}, B, AUTH, lambda: OWNER, lambda: CALL
        )

    if corrupt:
        with pytest.raises(ValueError):
            claim()
    else:
        assert claim() == identity(B, AUTH, OWNER, CALL)
        with pytest.raises(ValueError):
            claim()
    assert vol.calls == ["commit", "reload"]


def test_owner_and_ties() -> None:
    assert identity(B, AUTH, "in-ABC123", CALL)["owner"] == "in-ABC123"
    with pytest.raises(ValueError):
        identity(B, AUTH, "in-a:17", CALL)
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
    results.mkdir()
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
    for name in ("README.md", "mypy.ini", "ruff.toml", "preflight.json"):
        (tmp_path / name).touch()
    sums = tmp_path / "SHA256SUMS"
    sums.write_bytes(checksums(tmp_path, get(tmp_path / MANIFEST)))

    def run(*args: str, valid: bool = True, pin: str | None = None) -> str:
        result = subprocess.run(
            [sys.executable, "-S", "score_frozen.py", *args],
            cwd=tmp_path,
            env={} if pin is None else {"MUAT_CLAIM_COMMITMENT_SHA256": pin},
            capture_output=True,
            check=False,
            text=True,
        )
        assert (result.returncode == 0) == valid, result.stderr
        return result.stdout

    assert run() == "Development freeze verified. Stage 2 remains sealed.\n"
    run("replay", "--verify", valid=False)
    folder.mkdir()
    (folder / VECTORS).write_bytes(b"broken")
    run(valid=False)
    claim = identity(digest(tmp_path / BINDING), AUTH, OWNER, CALL)
    files = export(fixture(cfg["confirmation_tasks"]), claim, cfg)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    assert not json.loads(files["heldout_report.json"])["3"]["passed"]
    for args in ((), ("replay", "--verify")):
        assert run(*args) == "Held-out replay verified.\n"
        for name, original in files.items():
            path = folder / name
            path.unlink()
            run(*args, valid=False)
            path.write_bytes(b"{}")
            run(*args, valid=False)
            path.write_bytes(original)
        for key, value in (
            ("owner", "in-Other"),
            ("authorization", OTHER),
            ("call_id", "fc-Other"),
            ("retries", False),
        ):
            receipt = json.loads(files[RECEIPT])
            receipt["claim"][key] = value
            (folder / RECEIPT).write_bytes(canonical(receipt))
            run(*args, valid=False)
        (folder / RECEIPT).write_bytes(files[RECEIPT])
    pin = json.loads(files[RECEIPT])["claim_commitment_sha256"]
    assert run(pin=pin) == "Held-out replay verified.\n"
    replacement = identity(claim["binding"], OTHER, "in-Other", CALL)
    forged = export(fixture(cfg["confirmation_tasks"]), replacement, cfg)
    (folder / RECEIPT).write_bytes(forged[RECEIPT])
    run(valid=False, pin=pin)
    (folder / RECEIPT).write_bytes(files[RECEIPT])
    sums.write_bytes(b"")
    run(valid=False)


@pytest.mark.parametrize(
    "bad",
    [
        "approval/synthetic-only",
        "human:1234",
        AUTH.upper(),
        AUTH + " ",
        AUTH.replace("-", ""),
    ],
)
def test_invalid_authority(bad: str) -> None:
    with pytest.raises(ValueError, match="Invalid authority"):
        identity(B, bad, OWNER, CALL)


def test_recovery_requires_identical_claim(tmp_path: Path) -> None:
    tasks = list("uvwxy")
    cfg = {"confirmation_tasks": tasks, "confirmation_items": 1}
    claim = identity(B, AUTH, OWNER, CALL)
    folder = tmp_path / OUTPUT
    folder.mkdir()

    def save(record: dict[str, Any]) -> None:
        for name, data in export(fixture(tasks), record, cfg).items():
            (folder / name).write_bytes(data)

    def recover_files() -> dict[str, str]:
        return recover(tmp_path, claims, {B: AUTH}, B, AUTH, cfg)

    for other in (
        identity(B, AUTH, "in-Other", CALL),
        identity(B, OTHER, OWNER, CALL),
        identity(B, AUTH, OWNER, "fc-Other"),
    ):
        claims = Store({KEY: claim})
        (tmp_path / LOCK).write_bytes(canonical(claim))
        save(other)
        with pytest.raises(ValueError, match="Receipt claim"):
            recover_files()
        save(claim)
        assert set(recover_files()) == {RECEIPT, REPORT, VECTORS}
        claims[KEY] = other
        with pytest.raises(ValueError, match="Persisted reservation"):
            recover_files()
        claims[KEY] = claim
        (tmp_path / LOCK).write_bytes(canonical(other))
        with pytest.raises(ValueError, match="Persisted reservation"):
            recover_files()


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "target", ["checkpoint/attention.safetensors", "svf.safetensors"]
)
def test_reload_mutation_precedes_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: str, target: str
) -> None:
    import harness

    prepare = Mock(side_effect=AssertionError("Reserved task access"))
    monkeypatch.setattr(harness, "prepare", prepare)
    results = tmp_path / "results"
    results.mkdir()
    root = tmp_path / "open/transfer"
    for k in SIZES:
        folder = root / ("compiled_" + k)
        (folder / "checkpoint").mkdir(parents=True)
        checkpoint = folder / "checkpoint/attention.safetensors"
        checkpoint.write_bytes(b"original")
        for arm in ARMS:
            (folder / (arm + ".safetensors")).write_bytes(b"original")
        sha = digest(checkpoint)
        info = {
            "checkpoint": {checkpoint.name: sha},
            "patches": dict.fromkeys(ARMS, sha),
        }
        (results / f"validate_{k}.json").write_bytes(canonical({"info": info}))

    class MutatingVolume(Volume):
        def reload(self) -> None:
            super().reload()
            (root / ("compiled_" + size) / target).write_bytes(b"changed")

    verify_weights(tmp_path, tmp_path)
    claims = Store()
    vol = MutatingVolume(tmp_path, claims)
    claim = reserve(
        tmp_path, vol, claims, {B: AUTH}, B, AUTH, lambda: OWNER, lambda: CALL
    )

    def check() -> None:
        owns(tmp_path, claims, {B: AUTH}, claim, lambda: OWNER, lambda: CALL)

    with pytest.raises(ValueError, match="attention|svf"):
        measure(tmp_path, tmp_path, {}, check)
    assert vol.calls == ["commit", "reload"]
    prepare.assert_not_called()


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
            reserve(
                tmp_path,
                volume,
                claims,
                approvals,
                B,
                AUTH,
                lambda: OWNER,
                lambda: CALL,
            )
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
