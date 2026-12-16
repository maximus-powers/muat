import pytest
import torch
from torch import Tensor

from weight_decoding.generation import (
    GraphTokenHypernet,
    analytic_readout,
    assignment,
    assignment_cost,
    polish_readouts,
    widen,
    ResidualExpansion,
    ContrastiveRouter,
)


def test_prior_and_chunk_conditioning() -> None:
    torch.manual_seed(12)
    net = GraphTokenHypernet(5, layers=2, chunks=3, rows=4, columns=7, rank=2, width=8)
    z = torch.randn(2, 6, 5)
    weights = net(z)
    assert weights.shape == (2, 2, 3, 4, 7)
    assert not torch.allclose(weights[0], weights[1])
    assert torch.linalg.matrix_rank(weights - net.prior, atol=1e-6).max() <= 2
    torch.testing.assert_close(weights[0], net(z[:1])[0])
    torch.autograd.backward(weights.square().mean())
    assert net.prior.grad is not None and net.prior.grad.abs().sum() > 0
    assert net.depth.grad is not None and net.depth.grad.abs().sum() > 0


def test_bijection_and_collapse() -> None:
    logits = torch.eye(4)[:, None, :] * 5
    good = assignment(assignment_cost(logits, logits))
    assert good.accuracy == 1 and good.p_value == pytest.approx(1 / 24)
    bad = assignment(assignment_cost(logits, logits.roll(1, 0)))
    assert bad.accuracy == 0
    tied = assignment(assignment_cost(logits, logits[:1].expand_as(logits)))
    assert tied.accuracy is None and tied.p_value == 1
    with pytest.raises(ValueError):
        assignment(torch.ones(3, 2))


def test_polish_refits_residual_and_rejects_harmful_updates() -> None:
    def forward(x: Tensor, weights: Tensor) -> tuple[Tensor, list[Tensor]]:
        return x @ weights[0] + x.square() @ weights[1], [x, x.square()]

    x = torch.arange(-4.0, 5.0).view(-1, 1)
    y = 2 * x + x.square()
    w = torch.zeros(2, 1, 1)
    fit, gate = (x[::2], y[::2]), (x[1::2], y[1::2])
    result, history = polish_readouts(w, forward, fit, gate, sweeps=4)
    assert len(history) == 9 and history == sorted(history, reverse=True)
    assert history[-1] < history[0] / 100 and not w.any()
    assert result.abs().min() > 0.9
    # Removing the last positive row correlates the linear and quadratic features.
    correlated = (fit[0][:-1], fit[1][:-1])
    _, losses = polish_readouts(w, forward, correlated, gate, sweeps=4, rank=1)
    assert losses[-1] < losses[2] < losses[0]
    last, _ = polish_readouts(w, forward, fit, gate, sweeps=0)
    assert not last[0].any() and last[1].abs().min() > 0.9
    with pytest.raises(ValueError):
        polish_readouts(w, forward, fit, gate, sweeps=1, encoder_inputs=fit[0][:1])
    rejected, _ = polish_readouts(w, forward, fit, (gate[0], -gate[1]), sweeps=1)
    torch.testing.assert_close(rejected, w)
    with pytest.raises(ValueError):
        polish_readouts(w, forward, fit, (fit[0].clone(), fit[1]), sweeps=1)


def test_expansion_preserves_function_and_routing_can_abstain() -> None:
    torch.manual_seed(77)
    x = torch.randn(4, 3, dtype=torch.double)
    read, write = torch.randn(5, 3, dtype=x.dtype), torch.randn(2, 5, dtype=x.dtype)
    a, b = widen(read, write, 13)
    torch.testing.assert_close((x @ a.T).relu() @ b.T, (x @ read.T).relu() @ write.T)
    positive = torch.eye(3)[:2, None, None, :]
    router = ContrastiveRouter(positive, torch.eye(3)[2:, None, :], hard_negatives=1)
    gates = router(torch.eye(3)[:, None, :])
    assert (gates > 0).tolist() == [[True, False], [False, True], [False, False]]
    block = ResidualExpansion(3, 4, experts=2)
    inputs = torch.eye(3)[:, None, :]
    torch.testing.assert_close(block(inputs, gates), inputs)
    torch.testing.assert_close(ResidualExpansion(3, 4)(inputs), inputs)
    with torch.no_grad():
        block.write.weight.fill_(1)
    changed = block(inputs, gates)
    assert torch.equal(changed[2], inputs[2]) and not torch.equal(changed[0], inputs[0])


@pytest.mark.parametrize("n", [2, 9])
def test_analytic_readout_matches_regularized_normal_equation(n: int) -> None:
    g = torch.Generator().manual_seed(33)
    x = torch.randn(n, 5, generator=g, dtype=torch.double)
    w = torch.randn(3, 5, generator=g, dtype=x.dtype)
    y = torch.randn(n, 3, generator=g, dtype=x.dtype)
    inputs = torch.arange(n)[:, None]
    head = analytic_readout(
        w, x, y, encoder_inputs=inputs + n, fit_inputs=inputs, penalty=2
    )
    torch.testing.assert_close(x.T @ (x @ head.T - y), 2 * (w - head).T)
    with pytest.raises(ValueError):
        analytic_readout(w, x, y, encoder_inputs=inputs, fit_inputs=inputs, penalty=2)
