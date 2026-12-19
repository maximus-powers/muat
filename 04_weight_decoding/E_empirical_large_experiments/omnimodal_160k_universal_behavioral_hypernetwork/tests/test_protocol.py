from __future__ import annotations
from pathlib import Path
import struct
from typing import Any
import pytest
from confirmation import STEPS, TOKEN, advance, authorize, state
from metrics import ARMS, summary
from score_frozen import SCOPE, array, check_audit, behavior


class Store:
    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


def test_custody(tmp_path: Path) -> None:
    volume = Store()
    assert state(tmp_path) == "0/0/0/0/0"
    for i in range(5):
        advance(tmp_path, volume, i, dict(index=i))
        with pytest.raises(ValueError):
            advance(tmp_path, volume, i, {})
    assert state(tmp_path) == "1/1/1/1/1"


def test_gap_and_alias(tmp_path: Path) -> None:
    (tmp_path / STEPS[2]).touch()
    with pytest.raises(ValueError):
        state(tmp_path)
    (tmp_path / STEPS[2]).unlink()
    (tmp_path / STEPS[0]).symlink_to(tmp_path)
    with pytest.raises(ValueError):
        state(tmp_path)


def test_independent_binding() -> None:
    review: dict[str, Any] = dict(
        scope=SCOPE,
        status="independent-pass",
        binding={"scope": SCOPE, "inventory": "a" * 64},
        targets_sha256="b" * 64,
    )
    authorize(TOKEN, review["binding"], review)
    variants: list[tuple[str, dict[str, Any]]] = [
        ("", {}),
        (TOKEN, dict(scope="other")),
        (TOKEN, dict(status="pending")),
        (TOKEN, dict(targets_sha256="")),
        (TOKEN, dict(binding={})),
    ]
    for grant, change in variants:
        with pytest.raises(ValueError):
            authorize(grant, review["binding"], dict(review, **change))


def test_negative_r2_and_zero_variance() -> None:
    r = summary([[1, 4, 1, -1, 1], [1, 4, 1, -1, -1]])
    assert r == dict(count=2, mse=4, r2=-3, cosine=-1)
    assert summary([[1, 0, 0, 0, 0]])["r2"] is None


def test_nonfinite() -> None:
    with pytest.raises(ValueError):
        array(struct.pack("<f", float("nan")).hex(), 1)


def test_excluded_mass() -> None:
    jobs = [
        dict(clean=["A"] if i < 24 else ["B"], chart="causal_text_llm", repo=str(i))
        for i in range(48)
    ]
    audit: dict[str, Any] = {
        s: dict(excluded=0, mass=[float(s in j["clean"]) / 24 for j in jobs])
        for s in ("A", "B")
    }
    row = dict(arm=ARMS[3], audit=audit)
    check_audit(row, jobs, ["A", "B"])
    audit["A"]["mass"][-1] = 1e-12
    with pytest.raises(ValueError):
        check_audit(row, jobs, ["A", "B"])


def test_missing_control() -> None:
    cases: list[dict[str, Any]] = [
        dict(
            identity=f"{i:064x}",
            index=i,
            scores={a: [-0.25, False] for a in ("native", "ablated", *ARMS)},
            tokens=1,
            retention=i > 0,
        )
        for i in range(13)
    ]
    assert behavior(dict(cases=cases), 1)["dev"][ARMS[2]]["delta"] == 0
    cases[0]["scores"].pop(ARMS[-1])
    with pytest.raises(ValueError):
        behavior(dict(cases=cases), 1)


def test_probe_doses() -> None:
    import numpy as np
    from bank import records, gram8

    bank = records()
    assert bank.shape == (1048576, 4)
    lexical, rope, counter = (bank[bank[:, 0] == j] for j in range(3))
    assert np.array_equal(lexical[:, 1], np.arange(152064))
    assert np.array_equal(np.unique(rope[:, 3]), np.arange(64, 8193))
    assert set(counter[:, 2]) == set(range(2, 12))
    assert len(np.unique(rope[:, 1] * 10000 + rope[:, 3])) == 430837
    assert np.bincount(bank[::4, 0]).tolist() == [38016, 111360, 112768]
    assert gram8(list(range(13))) & gram8(list(range(5, 20)))
    assert not gram8(list(range(7)))


def test_offline_and_control() -> None:
    from score_frozen import offline

    offline("open", ())
    with pytest.raises(PermissionError):
        offline("socket.connect", ())


def test_partition_summary() -> None:
    from confirmation import aggregate

    panel = {
        str(i): dict(
            n=(22550 if i == 0 else 2),
            ss=9.0,
            sum=[0.0] * w,
            arms={a: dict(sse=4.0, cosine_sum=1.0) for a in ARMS},
        )
        for i, w in enumerate((2, 128, 2, 1024))
    }
    report = aggregate([dict(panels=panel)])
    assert report["1"][ARMS[0]]["cosine"] == 0.5
    assert report["3"][ARMS[2]]["mse"] == 4 / 2048
    with pytest.raises(ValueError):
        aggregate([dict(panels=panel)] * 2)
