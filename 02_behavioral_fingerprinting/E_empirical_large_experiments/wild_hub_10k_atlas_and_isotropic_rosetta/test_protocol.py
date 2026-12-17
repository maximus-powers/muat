"""No live reservations or future prompt construction in these tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import pytest
from analyze import analyze, paired_interval
from barrier import input_id, reserve
from score_frozen import digest, emit, export, replay
from survey import group, inspect_open


class Claims(dict[str, Any]):
    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        if key in self or not skip_if_exists:
            return False
        self[key] = value
        return True


class Volume:
    def __init__(self, path: Path, skip_reload: bool):
        self.path = path
        self.skip_reload = skip_reload
        self.saved = b""

    def commit(self) -> None:
        self.saved = self.path.read_bytes()
        self.path.write_bytes(b"stale")

    def reload(self) -> None:
        if self.saved and not self.skip_reload:
            self.path.write_bytes(self.saved)


@pytest.mark.parametrize("skip_reload", [False, True])
def test_reload(tmp_path: Path, skip_reload: bool) -> None:
    state = tmp_path / "state"
    volume = Volume(state / "lock.json", skip_reload)
    claims = Claims()

    def attempt() -> dict[str, str]:
        return reserve(
            state,
            claims,
            volume,
            "key",
            "human:12345678-1234-1234-1234-123456789abc",
            "in-Abc7:123-0",
            "b" * 64,
            lambda: "b" * 64,
        )

    if skip_reload:
        with pytest.raises(ValueError):
            attempt()
    else:
        assert attempt() == claims["key"]
        with pytest.raises(RuntimeError):
            attempt()


def test_reserved_rejected_before_network() -> None:
    with pytest.raises(ValueError):
        inspect_open({"stage": 2})
    assert input_id("in-a0:11234-1") == "in-a0:11234-1"
    with pytest.raises(ValueError):
        input_id("in-a0:11234")
    assert paired_interval([0] * 8) == [0, 0]


def test_alias_requires_object_identity() -> None:
    rows = [
        {
            "repo": str(i),
            "sha256": h * 64,
            "layout": "same",
            "status": "eligible",
            "stratum": "causal",
        }
        for i, h in enumerate("aba")
    ]
    group(rows)
    assert rows[1]["status"] == "eligible" and rows[2]["clone_alias_of"] == "0"


def test_replay_rechecks_coverage(tmp_path: Path) -> None:
    root = tmp_path / "domain" / "experiments" / "study"
    root.mkdir(parents=True)
    cfg = tmp_path / "domain" / "behavioral-fingerprinting" / "configs"
    cfg.mkdir(parents=True)
    config = {
        "probe_count": 256,
        "reserved": 2,
        "minimum_reserved_measured": 1,
        "maximum_reserved_infrastructure_fraction": 0.1,
    }
    emit(cfg / "wild_10k_atlas_cartographer.json", config)
    roster = [{"repo": str(i), "revision": str(i) * 40, "stage": 2} for i in range(2)]
    (root / "manifest.json").write_text(json.dumps(roster))
    claim = {"binding": "a" * 64, "owner": "in-a:123-1"}
    directory = tmp_path / "export"
    rows = [
        dict(r, status="measured", fingerprint=[(1, 2, 3, 4)] * 256, quarantine=False)
        for r in roster
    ]
    export(root, directory, claim, rows)
    assert replay(root, directory, claim["binding"])["measured"] == 2
    for failed in (
        [dict(r, status="excluded") for r in roster],
        [rows[0], dict(rows[1], status="infrastructure")],
    ):
        with pytest.raises(ValueError, match="reserved coverage"):
            analyze(roster, failed, config, reserved=True)
        path = directory / "heldout_vectors.json"
        emit(path, {"rows": failed})
        emit(
            directory / "heldout_receipt.json", dict(claim, vectors_sha256=digest(path))
        )
        with pytest.raises(ValueError, match="reserved coverage"):
            replay(root, directory, claim["binding"])


def test_gap_certificate() -> None:
    import numpy as np
    from analyze import verify_assignment
    from behavioral_fingerprinting.wild_10k_atlas_cartographer import identify

    for matrix in (
        np.eye(8),
        np.ones((8, 8)),
        np.random.default_rng(10).uniform(-1, 1, (8, 8)),
    ):
        pair = identify(matrix)
        verify_assignment(pair, 8)
        pair["min_gap"] += 1e-12
        with pytest.raises(ValueError):
            verify_assignment(pair, 8)


@pytest.mark.parametrize("field", ["owner", "authorization", "binding"])
def test_reloaded_claim_must_match(tmp_path: Path, field: str) -> None:
    claims = Claims()
    state = tmp_path / "state"

    class Drift(Volume):
        def reload(self) -> None:
            super().reload()
            if self.saved:
                claims["key"][field] = "different"

    with pytest.raises(RuntimeError, match="drift"):
        reserve(
            state,
            claims,
            Drift(state / "lock.json", False),
            "key",
            "human:12345678-1234-1234-1234-123456789abc",
            "in-ABC:1-2",
            "a" * 64,
            lambda: "a" * 64,
        )


def test_binding_rejected_before_claim(tmp_path: Path) -> None:
    claims = Claims()
    state = tmp_path / "state"
    with pytest.raises(ValueError, match="binding"):
        reserve(
            state,
            claims,
            Volume(state / "lock.json", False),
            "key",
            "human:12345678-1234-1234-1234-123456789abc",
            "in-ABC:1-2",
            "a" * 64,
            lambda: "b" * 64,
        )
    assert not claims and not state.exists()


def test_secondary_annotation_cannot_quarantine() -> None:
    from score_frozen import check_decisions

    row: dict[str, Any] = {
        "status": "measured",
        "clean": {"verbatim": [-1.0] * 5, "twin": [-1.0] * 5},
        "forensics": {"gap": 0.0, "oren_holm_p": 0.0},
        "quarantine": False,
    }
    check_decisions([row], 2.0)
    with pytest.raises(ValueError, match="decision"):
        check_decisions([dict(row, quarantine=True)], 2.0)


def test_interrupted_shard_resumes_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from collections.abc import Iterator

    import requests
    from freeze import dependencies

    ingestion = next(
        p.parent
        for p in dependencies(Path(__file__).resolve().parent)
        if p.name == "panel.py"
    )
    monkeypatch.syspath_prepend(str(ingestion))
    from stream import Shards

    ranges: list[str | None] = []

    class Response:
        def __init__(self, start: bool):
            self.status_code = 206 if start else 200
            self.headers = {"Content-Range": "bytes 3-5/6"} if start else {}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, size: int) -> Iterator[bytes]:
            if self.status_code == 200:
                yield b"abc"
                raise requests.exceptions.ChunkedEncodingError("short")
            yield b"def"

    def get(url: str, *, headers: dict[str, str], **kw: Any) -> Response:
        ranges.append(headers.get("Range"))
        return Response("Range" in headers)

    monkeypatch.setattr("stream.requests.get", get)
    monkeypatch.setattr("stream.time.sleep", lambda delay: None)
    reader = object.__new__(Shards)
    reader.root = tmp_path
    reader.url = "https://example.invalid/"
    reader.row = {"shards": {"part": hashlib.sha256(b"abcdef").hexdigest()}}
    reader.download("part")
    assert (
        ranges == [None, "bytes=3-"] and (tmp_path / "part").read_bytes() == b"abcdef"
    )
    reader.row["shards"]["part"] = "0" * 64
    with pytest.raises(ValueError, match="whole shard digest"):
        reader.download("part")
