"""Nested budgets, compensated elimination and implicit mask derivatives."""

import pytest
import torch
from torch import Tensor

from behavioral_fingerprinting import (
    SecondOrderMatryoshkaCircuitAttributor as Attributor,
    sigmoid_topk,
)


def reinvert(x: Tensor, h: Tensor) -> tuple[int, ...]:
    remaining = list(range(len(x)))
    removed: list[int] = []
    while remaining:
        # Solve the original constrained quadratic from scratch.
        inv = torch.linalg.inv(h[remaining][:, remaining])
        residual = x[remaining] + inv @ h[remaining][:, removed] @ x[removed]
        costs = residual.square() / (2 * inv.diagonal())
        removed.append(remaining.pop(int(costs.argmin())))
    return tuple(reversed(removed))


@pytest.mark.parametrize("block", [1, 3, 8, None])
def test_schur_exact(block: int | None) -> None:
    g = torch.Generator().manual_seed(22)
    x, j = torch.split(torch.randn(9, 8, dtype=torch.double, generator=g), [1, 8])
    x = x.flatten()
    h = j.T @ j + torch.eye(8, dtype=x.dtype) * 0.1
    groups = torch.arange(8) // (block or 8)
    h[groups[:, None] != groups[None, :]] = 0
    result = Attributor(block_size=block, damping=0.1).fit(
        x, j, [0, 1, 3, 8], split="train"
    )
    assert result.order == reinvert(x, h)
    assert result.steps == 0 and result.matrix_flops > 0 and result.elapsed_seconds > 0
    assert result.is_nested()
    assert set(result.circuits[1]) < set(result.circuits[3]) < set(result.circuits[8])


def test_sparse_recovery() -> None:
    # Two correlated nuisance columns nearly cancel. Only the planted
    # contrast in column zero is required for the response.
    x = torch.tensor([1.0, 4.0, -4.0])
    j = torch.tensor(
        [[3.0, 1.0, 1.0], [-3.0, 1.0, 1.0], [3.0, 1.0, 1.01], [-3.0, 1.0, 0.99]]
    )
    assert (j @ x - j[:, 0]).norm() < 0.06
    for method in ("obs_cholesky_matryoshka", "first_order_grad_act", "magnitude"):
        result = Attributor(method).fit(x, j, [1], split="train")
        assert (result.order[0] == 0) == (method == "obs_cholesky_matryoshka")


def test_smooth_mass_and_derivative() -> None:
    scores = torch.tensor(
        [-2.0, -1.0, 0.0, 0.0, 4.0], dtype=torch.double, requires_grad=True
    )
    for k in range(6):
        m = sigmoid_topk(scores, k, 0.4)
        assert abs(float(m.sum().detach()) - k) < 1e-12
        assert torch.all(m.diff() >= 0)
        torch.testing.assert_close(m, sigmoid_topk(scores + 200, k, 0.4))
    assert torch.autograd.gradcheck(lambda z: sigmoid_topk(z, 2, 0.4), (scores,))
    assert torch.autograd.gradcheck(lambda z: sigmoid_topk(z, 3, 1.5), (scores,))


def learned(device: str) -> None:
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    j = torch.diag(x)
    results = []
    for method in ("matryoshka_sigmoid_topk", "jacobian_preconditioned_matryoshka"):
        r = Attributor(method, steps=12, seed=42, block_size=2).fit(
            x, j, [1, 2, 3], split="train"
        )
        assert r.steps == 12 and r.is_nested() and r.order[0] == 3
        assert len(set(r.sampled_budgets)) > 1
        results.append(r)
    assert results[0].sampled_budgets == results[1].sampled_budgets
    assert results[0].matrix_flops == results[1].matrix_flops > 0
    r = Attributor("matryoshka_sigmoid_topk", steps=3).fit(
        x,
        j,
        [1, 2],
        split="train",
        loss=lambda m: -m[1],
        probabilities=torch.tensor([1.0, 0.0]),
    )
    assert r.order[0] == 1 and r.sampled_budgets == (1, 1, 1)


def test_matched_training() -> None:
    learned("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_ranking() -> None:
    learned("cuda")
    j = torch.eye(4, device="cuda")
    assert Attributor().fit(
        torch.arange(4.0, device="cuda"), j, [1, 2], split="train"
    ).order == (3, 2, 1, 0)


def test_controls_and_errors() -> None:
    x = torch.ones(4)
    j = torch.eye(4)
    f = Attributor("random_nested", seed=1)
    assert (
        f.fit(x, j, [1, 4], split="train").order
        == f.fit(x, j, [2], split="train").order
    )
    for budgets in ([], [3, 2], [2, 2], [5], [-1]):
        with pytest.raises(ValueError):
            f.fit(x, j, budgets, split="train")
    for split in ("test", "validation"):
        with pytest.raises(ValueError):
            f.fit(x, j, [1], split=split)
    with pytest.raises(ValueError):
        f.fit(x, j * torch.nan, [1], split="train")
    with pytest.raises(ValueError):
        sigmoid_topk(x, 3, 0)
    with pytest.raises(ValueError):
        Attributor(damping=0)
