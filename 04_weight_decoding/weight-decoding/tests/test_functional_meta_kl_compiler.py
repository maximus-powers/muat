"""Invariants for functional transfer and constrained block updates."""

import pytest
import torch
from weight_decoding.functional_meta_kl_compiler import (
    SHAPE,
    VOCAB,
    D,
    Dense,
    Hypernetwork,
    Objective,
    Verifier,
    block,
    choose,
    edit,
    gram,
    kl,
    nll,
    step,
    stream,
)


def fixture() -> tuple[Objective, Verifier]:
    torch.manual_seed(15)
    m = Dense(
        torch.randn(VOCAB, D),
        torch.randn(D, VOCAB) * 0.2,
        torch.randn(1, *SHAPE) * 0.1,
        2,
    )
    fit, cov, select, cal = torch.randint(0, VOCAB, (4, 5, 7)).unbind()
    target = torch.randn(1, 5, 2, VOCAB).softmax(-1)
    hints = gram(torch.randn(1, 4, 5, 7, 21))
    return (
        Objective(
            m, fit, cov, target, hints, m.run(cov, m.base)[0].softmax(-1), 0.35, 2.0
        ),
        Verifier(m, select, cal, target, nll(m.run(cal, m.base)[0], cal)),
    )


def test_orthogonal_invariance_and_permutation_sensitivity() -> None:
    torch.manual_seed(0)
    h = torch.randn(1, 7, 8, 11, dtype=torch.float64)
    q = torch.linalg.qr(torch.randn(11, 11, dtype=h.dtype))[0]
    assert gram(h).shape == (1, 7, 7)
    torch.testing.assert_close(gram(h), gram(h @ q))
    assert not torch.allclose(gram(h), gram(h.roll(1, 1)))
    assert not torch.allclose(gram(h), gram(h * torch.arange(11)))


def test_identity_and_causality() -> None:
    obj, _ = fixture()
    base = obj.model.base
    assert edit(base, torch.zeros(3), torch.full_like(base, float("nan"))) is base
    assert torch.equal(edit(base, torch.ones(3), base), 2 * base)
    x = torch.randn(1, 3, 6, D)
    altered = x.clone()
    altered[:, :, 4:] += torch.randn_like(altered[:, :, 4:])
    for kv in (1, 2):
        torch.testing.assert_close(
            block(x, base[:, 0], kv)[:, :, :4], block(altered, base[:, 0], kv)[:, :, :4]
        )
    logits = torch.randn(1, 4, 2, VOCAB)
    assert abs(float(kl(logits.softmax(-1), logits))) < 1e-6


def test_checkpoint_gradient_and_hint_ablation() -> None:
    obj, _ = fixture()
    net = Hypernetwork(5)
    weights = obj.model.base + net(obj.targets)
    a = obj.loss(weights, replay=False)
    b = obj.loss(weights, replay=True)
    torch.testing.assert_close(a, b)
    ga = torch.autograd.grad(a, weights)[0]
    gb = torch.autograd.grad(b, weights)[0]
    torch.testing.assert_close(ga, gb)
    assert gb.norm() > 0
    from dataclasses import replace

    assert replace(obj, strength=0).loss(weights, replay=False) < a


def test_causal_stream_uses_compiled_prefix() -> None:
    obj, _ = fixture()
    changed = obj.model.base.clone()
    changed[:, 0] += 0.1
    noise = torch.zeros_like(changed[:, 1])
    causal = step(obj, changed, 1, noise, False)
    frozen = step(obj, changed, 1, noise, True)
    assert not torch.allclose(causal[:, 1], frozen[:, 1])
    torch.testing.assert_close(causal[:, 0], changed[:, 0])
    torch.testing.assert_close(causal[:, 2:], changed[:, 2:])


def test_infeasible_candidate_and_search_budget() -> None:
    obj, verifier = fixture()
    base = obj.model.base
    assert choose(base * float("nan"), verifier, 0).abstained
    for variant in ("s1", "tree", "long", "best"):
        result = stream(obj, verifier, base, variant, 8)
        assert result.trials == (8 if variant == "s1" else 32)
        assert 0 < result.ratio <= 1.007
    with pytest.raises(ValueError):
        stream(obj, verifier, base, "invalid", 1)
