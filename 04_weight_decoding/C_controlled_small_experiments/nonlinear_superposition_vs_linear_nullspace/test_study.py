"""Mechanism and budget checks on independent development fixtures."""

import torch
from blocks import D, GRID, PROBES, World, block, initial, rescale, unpack
from generators import Generator, compute
from linear import RANKS, edits


def test_independent_inputs_and_sgd() -> None:
    torch.set_num_threads(2)
    for cell in range(len(GRID)):
        world = World.make(cell)
        p = world.panel(500 + cell, PROBES)
        fresh = world.panel(40004 + cell * 1000, 256)
        assert int(torch.linalg.matrix_rank(torch.cov(fresh[:128].T))) == D
        assert not (p[:, None] == fresh).all(-1).any()
    seeds = [10000, 10010, 10020]
    trained = World.make(0).train(seeds, neutral=True)
    for seed, w in zip(seeds, trained, strict=True):
        assert all(
            not torch.equal(v, u)
            for v, u in zip(unpack(w), unpack(initial(seed)), strict=True)
        )
    assert not torch.allclose(trained[0], trained[1])


def test_frozen_gates_and_cap() -> None:
    p = World.make(1).panel(501, PROBES)
    w = initial(800, True)
    original = block(w, p)
    target = block(initial(900), p)
    edited = edits(w, p, target, original + 0.001)
    assert tuple(edited) == RANKS
    for rank, v in edited.items():
        for i, part in enumerate(unpack(v - w)):
            if i == 6:
                assert int(torch.linalg.matrix_rank(part, atol=1e-5)) <= rank
            else:
                assert not part.any()
        assert float((block(v, p) - original)[:64].square().mean()) <= 1.01e-6


def test_scaling_and_budgets() -> None:
    w = initial(900)
    x = World.make(0).panel(500, 128)
    assert torch.allclose(block(w, x), block(rescale(w, 5), x))
    assert not torch.allclose(block(w, x), block(rescale(w, 4), x))
    clean, delta = Generator(False), Generator(True)
    assert compute(clean) == compute(delta)
    assert compute(clean)["parameters"] == 399984
    y = block(w, x)[None] - x
    zero = torch.zeros_like(w)[None]
    assert torch.equal(clean(y, y, zero), clean(y, -y, zero))
    assert not torch.equal(delta(y, y, zero), delta(y, -y, zero))
    assert all(t.any() for t in unpack(clean(y, y, zero) - clean(-y, y, zero)))
