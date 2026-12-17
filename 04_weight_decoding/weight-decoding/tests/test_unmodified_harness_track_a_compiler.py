"""Small diagnostics for the frozen-vocabulary compiler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.unmodified_harness_track_a_compiler import (
    Observation,
    Weights,
    compile_blocks,
    merge,
    obs_step,
    orient,
    vertex,
)


def test_column_orientation() -> None:
    v = torch.tensor([[-2.0, -1.0], [2.0, 4.0]])
    torch.testing.assert_close(orient(v), orient(-v))
    assert orient(v)[0, 0] == 2
    with pytest.raises(ValueError):
        orient(v * float("nan"))


def test_guard_and_stop_directions() -> None:
    x = torch.eye(3)
    g = torch.diag(torch.tensor([10.0, 0.5, 0.1]))
    stop = torch.tensor([0.0, 1.0, 0.0])

    def step(p: float) -> Tensor:
        return obs_step(x, g, x, stop, damping=0.01, protect=1, penalty=p)

    raw = step(0.0)
    protected = step(31.0)
    assert not protected[:, 0].count_nonzero()
    torch.testing.assert_close(protected[1], raw[1] / 32)
    torch.testing.assert_close(protected[2], raw[2])
    with pytest.raises(ValueError):
        step(-1)


def test_vertex_rejects_infeasible_delta() -> None:
    core = ["multiply apples", "multiply pears", "print a word", "print a letter"]
    scores = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]] * 5)
    out, winners, ray = vertex(
        core,
        torch.zeros(4, dtype=torch.long),
        ["multiply apples"],
        scores,
        torch.tensor([[-2.0, 3.0]]),
        torch.diag(torch.tensor([3.0, 1.0])),
        1,
    )
    assert winners.tolist() == [0]
    torch.testing.assert_close(out, scores[4, :1])
    assert ray.flatten().tolist() == [1.0, 0.0]


@pytest.mark.parametrize("method", ["arithmetic", "ties", "dare", "della", "stock"])
def test_deterministic_merges(method: str) -> None:
    d = torch.arange(24, dtype=torch.float).view(3, 2, 4)
    torch.testing.assert_close(merge(d, method, 3), merge(d, method, 3))
    assert not merge(torch.zeros_like(d), method, 3).count_nonzero()
    with pytest.raises(ValueError):
        merge(d[:1], method, 3)


def test_schedule_and_zero_identity() -> None:
    cfg = json.loads(
        (
            Path(__file__).parents[1]
            / "configs/unmodified_harness_track_a_compiler.json"
        ).read_text()
    )
    base = (torch.zeros(2, 2), torch.zeros(2, 2))
    target = torch.eye(2)
    seen: list[None] = []

    def observe(w: Weights) -> Observation:
        seen.append(None)
        return Observation(
            w[0].T + w[1].T, (torch.cat([target, target]),) * 2, target.expand(2, 2, 2)
        )

    def score(w: Weights, p: tuple[str, ...]) -> float:
        assert p == ("select",)
        return -float((target - w[0].T - w[1].T).norm())

    def solve(t: Tensor, s: str) -> Weights:
        return compile_blocks(
            base,
            ["x", "y"],
            [s],
            t,
            observe,
            score,
            target[0],
            steps=cfg["steps"],
            protect=0,
            damping=0.01,
            penalty=0,
        )

    assert solve(target * 0, "select") is base
    assert len(seen) == 1
    seen.clear()
    best = solve(target, "select")
    assert len(seen) == 1 + 4 * (1 + 4 * 2)
    assert score(best, ("select",)) > score(base, ("select",))
    assert all(not t.count_nonzero() for t in base)
    with pytest.raises(ValueError):
        solve(target, "x")
