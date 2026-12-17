"""Offline controls never import weights or issue a reserved query."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from panel import panel, vault
from score_frozen import ROOT, authorize, replay, verify
from stage2_scorer.evaluate_heldout import input_id, reserve
from statistics_panel import ARMS, paired, report


def test_panel() -> None:
    prompts, answers = panel(43491)
    original, twin = vault(43491)
    assert len(set(prompts)) == len(answers) == 576
    assert set(prompts).isdisjoint(original + twin)
    assert set(original).isdisjoint(twin)
    assert all(a.split("=")[1] == b.split("=")[1] for a, b in zip(original, twin))


def test_input_ids() -> None:
    for valid in ("in-ABC132", "in-abc:2728-0"):
        assert input_id(valid) == valid
    for bad in ("in-", "in-x:1", "in-x:-1", "in-x:1-2\n", "abc", None):
        with pytest.raises(ValueError):
            input_id(bad)
    for value in (
        "",
        "yes",
        "human:test",
        "human:00000000-0000-0000-0000-000000000000",
    ):
        with pytest.raises(ValueError):
            authorize(value)


class Claims(dict[str, Any]):
    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


class Volume:
    committed = False

    def reload(self) -> None:
        pass

    def commit(self) -> None:
        self.committed = True


def test_barriers(tmp_path: Path) -> None:
    claims = Claims()
    volume = Volume()
    args = (
        tmp_path,
        claims,
        volume,
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123:1-2",
        "f" * 64,
    )
    record = reserve(*args)
    assert (
        volume.committed
        and json.loads((tmp_path / "lock.json").read_text()) == record == claims["test"]
    )
    with pytest.raises(RuntimeError):
        reserve(*args)
    claims.clear()
    with pytest.raises(RuntimeError):
        reserve(*args)
    assert not claims


def test_order_statistics() -> None:
    assert paired([1] * 128, [0] * 128)["paired_95_counts"] == [128, 128]
    with pytest.raises(ValueError):
        paired([True] * 128, [0] * 128)


def synthetic() -> dict[str, Any]:
    curve = {
        str(n): {
            a: [int((i + j) % 3 == 0) for i in range(128)] for j, a in enumerate(ARMS)
        }
        for n in (100, 300, 500, 1000)
    }
    return {"curve": curve, "report": report(curve), "binding": verify()}


def test_synthetic_replay() -> None:
    data = synthetic()
    replay(data, verify())
    data["report"]["1000"]["correct"]["oren"] += 1
    with pytest.raises(ValueError):
        replay(data, verify())


def test_open_only() -> None:
    rows = json.loads((ROOT / "results/open.json").read_text())["rows"]
    pins = json.loads((ROOT / "roster.json").read_text())
    open_names = {r["repo"] for r in pins if r["stage"] == 1}
    assert len(open_names) == 500
    for row in rows:
        assert row["repo"] in open_names
        if row.get("gate") == "pass":
            assert len(row["fingerprint"]) == 256
            assert len(row["correct"]) == 320


def test_failed_commit_cannot_be_retried(tmp_path: Path) -> None:
    class FailingVolume(Volume):
        def commit(self) -> None:
            raise OSError("interruption")

    claims = Claims()
    args = (
        tmp_path,
        claims,
        FailingVolume(),
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123",
        "a" * 64,
    )
    with pytest.raises(OSError):
        reserve(*args)
    assert "test" in claims
    with pytest.raises(RuntimeError):
        reserve(*args)


def test_selection_is_blind_to_validation() -> None:
    from analyze import select

    a = {"repo": "a", "correct": [0] * 64 + [1] * 128 + [0] * 128}
    b = {"repo": "b", "correct": [0] * 192 + [1] * 128}
    assert select([a, b], "pareto_lcb", None) == [a] * 4


def test_clean_selection_does_not_require_a_gain() -> None:
    from analyze import select

    incumbent = {"repo": "a", "correct": [0] * 320}
    challenger = {"repo": "b", "correct": [0] * 64 + [1] + [0] * 255}
    assert (
        select([incumbent, challenger], "pareto_lcb", [incumbent] * 4)
        == [incumbent] * 4
    )
