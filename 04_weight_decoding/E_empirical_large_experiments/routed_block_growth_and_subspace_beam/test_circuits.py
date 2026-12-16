from __future__ import annotations

import pytest
import torch

from circuits import candidate_counts, eigenspace, gates, router, update
from panel import commitments, development, keys, oracle, stream


def test_separate_panels() -> None:
    assert {k: len(v) for k, v in commitments().items()} == {
        "screen": 64,
        "probe": 128,
        "val": 192,
        "heldout": 256,
        "fit": 512,
    }
    assert len(development()) == 896
    assert all(oracle(key) in range(4) for key in keys("val"))
    with pytest.raises(PermissionError):
        list(stream("heldout"))


def test_abstention() -> None:
    torch.manual_seed(8)
    a = torch.randn(200, 32, dtype=torch.double)
    x = torch.randn(128, 32, dtype=torch.double) + 4
    r = router(x, a, 16, False)
    assert not gates(a, r).any()
    g = gates(x, r)
    assert g.sum() > 0 and (g > 0).sum(1).max() <= 2


def test_spectrum() -> None:
    torch.manual_seed(1)
    x = torch.randn(64, 24, dtype=torch.double)
    a = torch.randn_like(x)
    v = eigenspace(x, a, torch.ones(64, dtype=torch.double))
    assert v.shape == (24, 24) and torch.isfinite(v).all()


def test_work() -> None:
    for width in (1, 4, 8, 16, 32):
        assert sum(candidate_counts(width, 4)) == sum(candidate_counts(1, 16)) == 512


def test_monotone() -> None:
    z = torch.randn(704, 8, dtype=torch.double)
    y = torch.randn(704, 12, dtype=torch.double)
    pred = torch.zeros_like(y)
    new, _, alpha = update(z, y, pred)
    assert alpha >= 0 and (new[576:] - y[576:]).norm() <= y[576:].norm()


def test_factor_replay_matches_projected_search() -> None:
    from circuits import MERGED, ROUTED, center, design, factors, replay, search

    gen = torch.Generator().manual_seed(184)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.double, generator=gen)

    x = sample(4, 704, 32)
    a = sample(4, 200, 32)
    head = sample(96, 32)
    target = center(sample(704, 96))
    data = design(x, a, head, target)
    for method in (MERGED, ROUTED):
        path, r = search(data, method, 2)
        f = factors(path, r, data.inverse, method == MERGED)
        torch.testing.assert_close(replay(x, f), x[-1] + path.prediction @ data.inverse)
        if method == MERGED:
            read = torch.cat(list(f["reads"]), 1)
            write = (f["writes"] * f["alpha"][:, None, None]).flatten(0, 1)
            merged = head + head @ write.T @ read.T
            torch.testing.assert_close(replay(x, f) @ head.T, x[-1] @ merged.T)
        else:
            assert torch.equal(replay(a, f), a[-1])


def test_deterministic_data_and_answer_guard() -> None:
    from panel import prompt

    assert list(stream("val")) == [prompt(key) for key in keys("val")]
    with pytest.raises(PermissionError):
        oracle(keys("fit")[0])


def test_prose_panels() -> None:
    from panel import ANCHORS, prose_panels

    panels = prose_panels()
    assert panels["calibration_anchors"] == ANCHORS
    assert {name: len(texts) for name, texts in panels.items()} == {
        "calibration_anchors": 64,
        "unseen_general_prose": 32,
        "near_domain_prose": 32,
    }
    passages = [text.strip().casefold() for texts in panels.values() for text in texts]
    assert len(set(passages)) == 128
    assert not set(passages).intersection(s.casefold() for s in development())
    assert all("?" not in text for text in passages)


@pytest.mark.parametrize("k", [1, 2, 4, 8, 16])
def test_exact_budget(k: int) -> None:
    from circuits import (
        ROUTED,
        design,
        factors,
        float_count,
        iso_factors,
        linear_map,
        replay,
        search,
    )

    gen = torch.Generator().manual_seed(31)
    d = 144

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.double, generator=gen)

    x, a, head = sample(4, 704, d), sample(4, 200, d), sample(200, d)
    data = design(x, a, head, sample(704, 200))
    path, r = search(data, ROUTED, k)
    routed = factors(path, r, data.inverse, False)
    iso = iso_factors(data, k)
    assert float_count(iso) == float_count(routed) == (17 * k + 2) * d + 2 * k
    read, write = linear_map(iso)
    assert abs(2 * d * read.shape[1] - float_count(routed)) <= 2 * d
    merged = head + head @ write.T @ read.T
    torch.testing.assert_close(replay(x, iso) @ head.T, x[-1] @ merged.T)


def test_gate_denominators() -> None:
    from evaluate import activation

    g = torch.tensor([[0.0, 1.0], [0.0, 0.0], [1.0, 2.0], [0.0, 0.0]])
    assert activation(g, [3, 1]) == {
        "passages": 2,
        "tokens": 4,
        "firing_tokens": 2,
        "firing_passages": 1,
        "token_rate": 0.5,
        "passage_rate": 0.5,
    }
