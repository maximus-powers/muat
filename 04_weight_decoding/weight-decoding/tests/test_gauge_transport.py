import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.observability import (
    Shape,
    Weights,
    canonicalize,
    initialize,
    logits,
    positive_qr,
    restore,
    trunk,
)
from weight_decoding.procrustes import forward, pin, residual
from weight_decoding.repacking import WiderSwiGLU, repack
from weight_decoding.shape_decoder import UniversalAnyToAnyDecoder, edit, polish_readout


def test_projection_and_split() -> None:
    x = torch.eye(4, dtype=torch.double)
    projected = repack(x, x, lambda y: 1 + float(y.max()) / 10, limit=1.02)
    assert 0.299 < projected.alpha <= 0.30 and projected.ratio <= 1.02
    assert projected.multiplier == pytest.approx(1 / projected.alpha - 1)
    assert repack(x, x, lambda y: 1.0).alpha == 1
    with pytest.raises(ValueError):
        repack(x, x, lambda y: 2.0)
    gen = torch.Generator().manual_seed(9)
    g, u, d = torch.randn(3, 4, 4, generator=gen, dtype=x.dtype)
    block = WiderSwiGLU(g, u, d, torch.tensor([1, 2]))
    y = block(x)
    torch.testing.assert_close(
        y, F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d), rtol=0, atol=0
    )
    y.sum().backward()
    assert block.gate.grad is not None and block.extra_gate.grad is not None
    assert not torch.equal(block.gate.grad[1:3], block.extra_gate.grad)


def test_sequential_pinning_preserves_logits() -> None:
    gen = torch.Generator().manual_seed(42)
    ref = torch.randn(46, 16, 16, generator=gen, dtype=torch.double) / 4
    rotated = ref.clone()
    residual(rotated, torch.eye(16, dtype=ref.dtype).flip(0))
    probes = torch.randint(256, (24, 6), generator=gen)
    pinned = pin(rotated, ref, probes)
    torch.testing.assert_close(
        forward(pinned[None], probes[None]), forward(ref[None], probes[None])
    )
    torch.testing.assert_close(pinned, ref, atol=1e-9, rtol=1e-9)


def test_chart_round_trip_and_nonzero_transport() -> None:
    a = Shape(1, 8, 12, 2, 1, 32)
    w = {k: v.double() for k, v in initialize(a, 12, "cpu").items()}
    ids = torch.randint(32, (32, 5), generator=torch.Generator().manual_seed(23))
    chart, witness = canonicalize(w, a, ids)
    for k, v in restore(chart, a, witness).items():
        torch.testing.assert_close(v, w[k])
    torch.testing.assert_close(logits(chart, a, ids), logits(w, a, ids))
    assert edit(w, a, ids, {}) is w
    tied = initialize(a, 12, "cpu", tied=True)
    tied_chart, frame = canonicalize(tied, a, ids)
    recovered = restore(tied_chart, a, frame)
    assert recovered["head"] is recovered["embed"]
    with pytest.raises(ValueError):
        edit(tied, a, ids, {"head": w["head"]})
    q = torch.eye(8, dtype=torch.double).flip(0)
    rotated = trunk(w, q)

    def polish(c: Weights) -> Weights:
        return polish_readout(
            c, a, ids[:8], ids[8:16], torch.full((8, 32), 1 / 32), torch.eye(32)
        )

    delta = {"head": torch.ones_like(w["head"])}

    def updated(source: Weights) -> Tensor:
        return logits(edit(source, a, ids, delta, polish=polish), a, ids)

    assert not torch.allclose(updated(w), logits(w, a, ids))
    torch.testing.assert_close(updated(w), updated(rotated), rtol=1e-8, atol=1e-8)
    with pytest.raises(ValueError):
        positive_qr(torch.zeros(3, 3))
    with pytest.raises(ValueError):
        canonicalize(w, a, ids[:3])


def test_decoder_uses_shape_and_fingerprint() -> None:
    model = UniversalAnyToAnyDecoder()
    for d in (8, 16):
        a = Shape(1, d, 12, 2, 1, 16)
        tokens = tuple(bytes([i]) for i in range(16))
        base = model.generate(None, a, tokens)
        conditioned = model.generate(torch.ones(8, 256), a, tokens)
        assert base["0.gate"].shape == (12, d)
        assert not torch.equal(base["head"], conditioned["head"])
