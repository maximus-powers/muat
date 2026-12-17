"""Only open rows and fabricated controls are used here."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from behavioral_fingerprinting.tikhonov_rosetta import LowRankTikhonovRosettaChart
from paths import ATLAS, ROOT

from compare import BRIDGE, RANK, TAU, compare
from custody import read
from harvest import harvest
from score_frozen import summarize, verify


def test_bridge_only(monkeypatch: pytest.MonkeyPatch) -> None:
    data = read(ATLAS / "results/charts.json")
    actual = LowRankTikhonovRosettaChart.fit
    observed = []

    def checked(
        left: Any, right: Any, *, rank: int, tau: float
    ) -> LowRankTikhonovRosettaChart:
        assert left.shape == right.shape == (BRIDGE, 64)
        assert (rank, tau) == (RANK, TAU)
        observed.append((left.copy(), right.copy()))
        return actual(left, right, rank=rank, tau=tau)

    monkeypatch.setattr(LowRankTikhonovRosettaChart, "fit", staticmethod(checked))
    result = compare(data)
    assert summarize(result, 64) == read(ROOT / "results/development.json")
    for view in data["views"].values():
        view["contrast"][-1] = [0.125] * 128
    compare(data)
    assert len(observed) == 6
    for a, b in zip(observed[:3], observed[3:], strict=True):
        np.testing.assert_array_equal(a, b)


def test_local_quarantine_and_roster() -> None:
    rows = read(ATLAS / "results/open.json")["rows"]
    blocked = set(read(ROOT / "results/screening.json")["excluded"])
    matrix, roster = harvest(rows, blocked)
    assert matrix == read(ROOT / "results/eligibility.json")
    assert roster == read(ROOT / "results/roster.json")
    native = {r["repo"] for r in rows if r.get("chat_template") is True}
    assert len(native) == 440
    assert all(
        v["repo"] in native
        for vertices in roster["champions"].values()
        for v in vertices.values()
    )
    assert len(roster["contrasts"]) == 2
    assert len(verify(ROOT)) == 64


def test_invalid_recall() -> None:
    data = read(ROOT / "results/comparison.json")
    data["tikhonov"]["recall"] = 0.0
    with pytest.raises(ValueError, match="recall"):
        summarize(data, 64)
