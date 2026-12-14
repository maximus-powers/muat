"""Compare full autograd with the exact same emitted nonlinear chain."""

from collections import Counter
from collections.abc import Sequence
import weakref

import pytest
import torch
from torch import Tensor

from weight_decoding.streaming import generated_chain_backward, stream_panel, streamed_sum


@pytest.mark.parametrize("depth", [1, 4, 5])
@pytest.mark.parametrize("schedule", ["all", "bisect"])
def test_shared_gradient_and_emission_count(depth, schedule):
    rng = torch.Generator().manual_seed(35)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    bank = rand(4, 3, 3).requires_grad_()
    projection = rand(3, 4).requires_grad_()
    params = (bank, projection)
    features, x, target = rand(3), rand(5, 3), rand(5, 3)
    counts: Counter[tuple[int, int]] = Counter()

    def emit(z: Tensor, i: int, c: int) -> Tensor:
        counts[i, c] += 1
        # Both chunks use the same trainable tensor and the same encoder.
        w = torch.einsum("k,kij->ij", z.roll(i + c), bank)
        return w / 4 if c == 0 else w[0] / 5

    def apply(i: int, h: Tensor, weights: Sequence[Tensor]) -> Tensor:
        matrix, bias = weights
        return h / 3 + (h @ matrix + bias).tanh()

    def objective(y: Tensor) -> Tensor:
        return (y - target).square().mean()

    code = (features @ projection).tanh()
    h = x
    for i in range(depth):
        h = apply(i, h, [emit(code, i, c) for c in (0, 1)])
    expected = objective(h)
    reference = torch.autograd.grad(expected, params)
    counts.clear()
    actual = generated_chain_backward(
        (features @ projection).tanh(), x, [2] * depth,
        emit, apply, objective, boundaries=schedule,
    )
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    for param, grad in zip(params, reference, strict=True):
        torch.testing.assert_close(param.grad, grad, rtol=1e-11, atol=1e-12)
    assert len(counts) == 2 * depth
    if schedule == "all":
        assert set(counts.values()) == {3}
    else:
        # Number of replayed block forwards for bisection of 1, 4 and 5.
        replayed = {1: 0, 4: 4, 5: 5}[depth]
        assert sum(counts.values()) == 2 * (3 * depth + replayed)


def test_one_loaded_block_and_no_retained_generator_graph():
    calls = []
    refs = []

    def load(i):
        assert all(ref() is None for ref in refs)
        calls.append(i)
        w = torch.eye(2) * (i + 1)
        refs.append(weakref.ref(w))
        return [w]

    x = torch.arange(8.0).reshape(4, 2).requires_grad_()
    out = stream_panel(x, 3, load, lambda i, h, w: h @ w[0])
    torch.testing.assert_close(out, 6 * x)
    assert not out.requires_grad and calls == [0, 1, 2]
    assert all(ref() is None for ref in refs)
    components = [x, x.square(), -x]
    p = torch.tensor([0.2, 0.3, 0.5])
    mixed = streamed_sum(3, lambda i: p[i] * components[i])
    torch.testing.assert_close(mixed, sum(p[i] * components[i] for i in range(3)))
    assert not mixed.requires_grad


def test_unused_weight_does_not_contribute_and_gradients_accumulate():
    z = torch.tensor(2.0, requires_grad=True)
    z.grad = torch.tensor(7.0)
    loss = generated_chain_backward(
        z, torch.tensor(4.0), [2], lambda value, i, c: value * (c + 1),
        lambda i, h, w: h * w[0], lambda y: y.square(),
    )
    assert loss.item() == 64.0
    assert z.grad.item() == 71.0
