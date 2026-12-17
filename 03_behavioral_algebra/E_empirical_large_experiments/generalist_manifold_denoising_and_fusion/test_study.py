"""Mechanism, matched control, family statistics and fail-closed checks."""

import pytest
import torch
from analysis_plan import AE, LINE, MID, POOL, interval
from bank import BANK, REVISION, STAGES
from constructors import (
    BehavioralManifoldAutoencoder,
    Router,
    consensus,
    forward,
    rollout,
    seed_mean,
)
from panel import Query


def test_roster() -> None:
    assert len(set(BANK)) == 24 and len(REVISION) == 40
    assert list(STAGES.values()) == [4, 32, 60, 88]


class Planted(Router):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def logits(self, texts: list[str]) -> torch.Tensor:
        self.calls.append(texts)
        return torch.tensor(
            [[int(t.startswith("a")), int(t.startswith("b"))] for t in texts]
        )


def test_prefix_handoff() -> None:
    q = [
        Query("full", "a" if j % 2 else "b", "b{x}" if j % 2 else "a{x}")
        for j in range(16)
    ]
    first = torch.zeros(16, 2, 4)
    second = torch.zeros(16, 4, 2, 4)
    for j in range(16):
        first[j, 1 - j % 2, 2] = 1
        second[j, 2, j % 2, 3] = 1
    r = Planted()
    x, y, _ = rollout(q, first, second, r)
    assert x.eq(2).all() and y.eq(3).all()
    assert all(t.endswith("2") for t in r.calls[1])
    _, control, _ = rollout(q, first, second, r, True)
    assert control.eq(3).sum() < 16 and len(r.calls) == 4
    assert [len(row) for row in r.calls] == [16] * 4


def test_identical_orbit_and_seed_equivariance() -> None:
    x = torch.randn(3, 1, 4).expand(-1, 24, -1)
    fused, _ = consensus(torch.zeros(3, 24), x, x)
    assert torch.allclose(fused, x[:, 0], atol=1e-6)
    assert torch.equal(seed_mean(x), x)
    assert torch.equal(forward(x, x), torch.zeros(3))


def test_no_future_and_planted_kl() -> None:
    model = BehavioralManifoldAutoencoder(8)
    with pytest.raises(ValueError):
        model.forecast(torch.zeros(24, 3, 8), torch.zeros(4, 24, 3, 4))
    rows = [
        {"family": str(i), "composite": False, "kl": {AE: 0.0, LINE: 0.2, MID: 0.1}}
        for i in range(4)
    ]
    assert interval(rows, "C", AE, 50)["lower"] == pytest.approx(0.1)
    for i, r in enumerate(rows):
        r.update(correct={POOL: 1}, donors=[i % 2, 1 - i % 2])
    assert interval(rows, "A", POOL, 1000)["lower"] == 0
