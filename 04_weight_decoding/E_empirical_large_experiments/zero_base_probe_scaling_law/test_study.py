"""Development invariants. No confirmation queries or models."""

import json
from pathlib import Path

import pytest
import torch

from compiler import Statistics, accumulate, design
from corpus import MODES, SCALES, V, build_hashed_split_spec
from law import frontier, predict_kl, threshold
from network import Transformer, frame
from observations import branches, observe, target
from teacher import inputs


def test_frame_is_shape_only() -> None:
    a = frame((32, 2), "cpu")
    t = Transformer(32, 2)
    with torch.no_grad():
        for p in t.parameters():
            p.fill_(88)
    torch.manual_seed(997)
    b = frame((32, 2), "cpu")
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)
        assert not torch.any(p == 88)
    x = torch.randint(256, (4, 32))
    assert a(x).count_nonzero() == 0
    x2 = x.clone()
    x2[:, 16:] = 0
    assert torch.equal(a.features(x)[:, :16], a.features(x2)[:, :16])


def test_streaming_matches_materialized() -> None:
    x = torch.randint(256, (521, 32))
    m = Transformer(32, 2).cuda()
    bank = observe(m, x)
    anchor = frame((32, 2))
    acc = Statistics(65)
    control = Statistics(65)
    accumulate(acc, control, anchor, bank, 0, 256)
    accumulate(acc, control, anchor, bank, 256, len(x))
    with torch.no_grad():
        h = torch.cat(
            [design(anchor, x[i : i + 256].cuda(), 32) for i in range(0, len(x), 256)]
        ).double()
    y = target(bank.ids.cuda(), bank.values.cuda()).flatten(0, 1).double()
    torch.testing.assert_close(acc.xx, h.T @ h)
    torch.testing.assert_close(acc.xy, h.T @ y)
    assert not torch.allclose(acc.xy, control.xy)
    assert acc.n == 521 * 32


def test_planted_readout() -> None:
    g = torch.Generator().manual_seed(54)
    h = torch.randn((2048, 17), generator=g)
    w = torch.randn((17, 4), generator=g) @ torch.randn((4, V), generator=g)
    acc = Statistics(17, "cpu")
    acc.add(h, h @ w)
    recovered = next(acc.solve())[1]
    assert float((h @ (w - recovered)).norm() / (h @ w).norm()) < 0.08


def test_split_disjointness() -> None:
    train, gate, probe, val = inputs()
    raw = {"train": train.x, "gate": gate.x, "probe": probe.x, "evaluation": val.x}
    assert len(probe.x) == 65536
    for n, shape in SCALES.items():
        blocked = {bytes(row) for t in raw.values() for row in t.tolist()}
        active = branches(probe.x, probe.kind, frame(shape), blocked)
        assert len(active) == 65536
        assert torch.equal(active[::2, :16], active[1::2, :16])
        spec = build_hashed_split_spec({**raw, "active": active})
        assert spec == json.loads(Path(f"results/val_{n}.json").read_text())["split"]
    with pytest.raises(ValueError):
        build_hashed_split_spec({"probe": probe.x, "evaluation": probe.x[-1:]})


def test_inverse_and_frontier() -> None:
    k = {
        "c_0": 0.5,
        "A": 100.0,
        "alpha": 0.4,
        "beta": 0.5,
        "B": 2.0,
        "gamma": 0.1,
        "delta": 0.3,
        "active_multiplier": 2.0,
    }
    p = threshold(k, 10, 2.0, MODES[0], V)
    assert p and predict_kl(k, 10, p, MODES[0], V) <= 2.0 < predict_kl(
        k, 10, p - 1, MODES[0], V
    )
    assert threshold(k, 10, 0.1, MODES[0], V) is None
    best = frontier(k, 10, 4096, MODES[0])
    assert best["probes"] * best["rank"] <= 4096
