"""Small planted tests for the geometry of the native blueprint."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from weight_decoding.superposition_custom_blueprint_compiler import (
    allocation,
    canonical,
    correction,
    load,
    merge,
    slice_rank,
    widen,
)


def test_scale_normalization_and_allocation() -> None:
    x = torch.tensor([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]])
    assert load(x) == pytest.approx(load(x * torch.tensor([2.0, 0.5, 3.0])[:, None]))
    assert load(torch.eye(4)) == 0
    assert load(torch.ones(4, 2)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        load(torch.zeros(4, 2))
    assert allocation([0.9, 0.2, 0.1, 0.7], 1) == ([0], [2])
    assert allocation([0.9, 0.2, 0.1, 0.7], 1, True) == ([2], [])
    with pytest.raises(ValueError):
        allocation([0.0, float("nan")], 1)


def test_rank_and_sign() -> None:
    x = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
    torch.testing.assert_close(
        slice_rank(x, 1), torch.diag(torch.tensor([4.0, 2.0, 0.0]))
    )
    torch.testing.assert_close(canonical(-x), canonical(x))


def test_split_preserves_response() -> None:
    torch.manual_seed(7)
    mlp = SimpleNamespace(
        gate_proj=nn.Linear(4, 8, bias=False),
        up_proj=nn.Linear(4, 8, bias=False),
        down_proj=nn.Linear(8, 4, bias=False),
    )
    x = torch.randn(5, 4)

    def run() -> torch.Tensor:
        output: torch.Tensor = mlp.down_proj(
            torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        )
        return output

    before = run()
    widen(mlp, 3, False, True)
    torch.testing.assert_close(run(), before)
    assert mlp.down_proj.in_features == 11


def test_protected_directions_and_eos() -> None:
    fit = torch.eye(4)
    guard = fit[:2]
    change = correction(fit, guard, fit, fit[-1])
    torch.testing.assert_close(change @ guard.T, torch.zeros(4, 2))
    assert 0 < change[3, 3] < change[2, 2] / 30
    torch.testing.assert_close(
        correction(fit, guard, fit * 0, fit[-1]), torch.zeros(4, 4)
    )


@pytest.mark.parametrize("arm", ["convex", "ties", "dare", "stock"])
def test_identical_merge(arm: str) -> None:
    base = torch.randn(10, 4)
    torch.testing.assert_close(merge(base, base, base, arm), base)
