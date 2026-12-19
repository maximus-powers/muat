from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import confirmation
import custody
import gpu
from metrics import ROSTER, Row, canonical, parse
from panels import PANELS


class Memory:
    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        pass

    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self.seen:
            return False
        self.seen.add(key)
        return True


def test_no_claim_without_external_review(tmp_path: Path) -> None:
    volume = Memory()
    pin = {"scope": custody.SCOPE}
    for token in (custody.TOKEN, "invalid"):
        with pytest.raises(ValueError):
            custody.acquire(tmp_path, volume, volume, token, pin, tmp_path, "in-test")
    assert not volume.seen and not any(tmp_path.iterdir())
    review = Mock(spec=Path)
    review.__truediv__ = Mock(return_value=review)
    review.is_file.return_value = True
    review.is_symlink.return_value = False
    review.read_bytes.return_value = canonical(
        dict(status="independent-pass", scope=custody.SCOPE, binding={"wrong": True})
    )
    with pytest.raises(ValueError):
        custody.authenticate(custody.TOKEN, pin, review)


def test_single_use(tmp_path: Path) -> None:
    volume = Memory()
    assert custody.state(tmp_path) == "0/0/0/0/0"
    with patch.object(custody, "authenticate", return_value={}):
        args = (
            tmp_path,
            volume,
            volume,
            custody.TOKEN,
            {"scope": custody.SCOPE},
            tmp_path,
            "in-test",
        )
        rec = custody.acquire(*args)
        with pytest.raises(ValueError):
            custody.acquire(*args)
        other = tmp_path.parent / (tmp_path.name + "-empty")
        other.mkdir()
        with pytest.raises(ValueError, match="already reserved"):
            custody.acquire(other, *args[1:])
    for step in (2, 3, 4):
        custody.advance(tmp_path, volume, step, rec)
    assert custody.state(tmp_path) == "1/1/1/1/1" and volume.commits == 5
    with pytest.raises(FileExistsError):
        custody.write_once(tmp_path, custody.STEPS[2], b"")
    with pytest.raises(ValueError):
        custody.write_once(tmp_path, "../outside", b"")


def test_scheduler_and_transfer(tmp_path: Path) -> None:
    mutex = threading.Lock()
    active = 0
    maximum = 0

    def local(
        fn: object,
        queue: object,
        a: str,
        g: str,
        split: str,
        script: str,
        bundle: bytes,
    ) -> bytes:
        nonlocal maximum, active
        with mutex:
            active += gpu.topology(a)[3]
            maximum = max(active, maximum)
        data = canonical(dict(arm=a, group=g, execution={}))
        with mutex:
            active -= gpu.topology(a)[3]
        return data

    for g in PANELS:
        (tmp_path / (g + ".zip")).write_bytes(b"")
    workers = {(a, k): None for a in ROSTER for k in gpu.GROUPS.values()}
    dev: Row = dict(inventory={a: dict(inventory_sha256=a) for a in ROSTER})
    with (
        patch.object(confirmation, "LEDGER", tmp_path),
        patch.object(gpu, "collect", local),
    ):
        hashes = confirmation.schedule(workers, tmp_path, "", None, dev, Memory())
    assert len(hashes) == 119 and 0 < maximum <= 10
    file = tmp_path / "records/3B.lm.json"
    assert parse(file.read_bytes())["arm"] == "3B"
    assert len(confirmation.assemble(tmp_path, {}, {}, hashes)["arms"]) == 17
    file.write_bytes(b"")
    with pytest.raises(ValueError):
        confirmation.assemble(tmp_path, {}, {}, hashes)
    with pytest.raises(ValueError):
        gpu.topology("32B-moe")
