"""Numerical invariants for streaming, selection, backfitting and routing."""

from collections.abc import Iterator
from itertools import cycle

import pytest
import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from weight_decoding.coupled_varpro import coupled_fit, varpro_basis
from weight_decoding.gated_routing import Centroids, routed_delta
from weight_decoding.gsvd_subspaces import gsvd, second_moment, select_layers
from weight_decoding.inducing_attention import OnlineInducingCrossAttention


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_attention(dtype: torch.dtype, atol: float) -> None:
    torch.manual_seed(17)
    layer = OnlineInducingCrossAttention(24).to(dtype)
    k = torch.randn(16384, 24, dtype=dtype)
    v = torch.randn(16384, 16, dtype=dtype)

    def stream() -> Iterator[tuple[Tensor, Tensor]]:
        start = 0
        for size in cycle([13, 257, 1024]):
            yield k[start : start + size], v[start : start + size]
            start += size
            if start >= len(k):
                break

    reference = scaled_dot_product_attention(layer.query, k, v)
    result = layer(stream)
    assert (result - reference).abs().max() < atol
    assert (layer(stream()) - reference).abs().max() < atol
    actual = torch.autograd.grad(result.sum(), layer.query)[0]
    expected = torch.autograd.grad(reference.sum(), layer.query)[0]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
    with pytest.raises(ValueError):
        layer([])


def test_anchor_metric() -> None:
    f = second_moment([torch.diag(torch.tensor([5.0, 3.0, 1.0]))])
    c = torch.diag(torch.tensor([100.0, 1.0, 1.0], dtype=torch.double))
    selected = gsvd(f, c, 2, 0.1)
    q = selected.directions
    assert q[:, 0].abs().argmax() == 1
    metric = c + torch.eye(3, dtype=c.dtype) * 0.1
    torch.testing.assert_close(q.T @ metric @ q, torch.eye(2, dtype=c.dtype))
    torch.testing.assert_close(f @ q, (metric @ q) * selected.leverage)
    assert select_layers({"low": gsvd(f * 0.5, c, 2, 0.1), "high": selected}, 1) == [
        "high"
    ]


def test_joint_and_backfit() -> None:
    torch.manual_seed(12)
    x = torch.randn(150, 10, dtype=torch.double)
    y = x[:, :2] @ torch.randn(2, 4, dtype=x.dtype)
    basis = varpro_basis(x, y, 2, 1e-9)
    design = x @ basis
    fit = coupled_fit([design[:, :1], design[:, 1:]], y, lambda _: 1.0, ridge=1e-12)
    torch.testing.assert_close(design @ fit.coefficients, y, atol=1e-7, rtol=0)
    bounded = coupled_fit(
        [x[:, j : j + 1] for j in range(4)],
        y,
        lambda w: 1 + float(w.square().sum()) * 0.01,
    )
    assert 0 < bounded.steps[0] < 1
    assert max(bounded.ratios) <= 1.01
    assert len(bounded.steps) == 9


@pytest.mark.parametrize("precision", [None, torch.eye(3)])
def test_gate(precision: Tensor | None) -> None:
    h = torch.eye(3)
    gate = Centroids(h[:2], h[2:], precision)
    u = torch.ones(2, 2, 1)
    v = torch.ones(2, 3, 1)
    torch.testing.assert_close(
        routed_delta(h, u, v, gate), torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(routed_delta(h, u, v), torch.full((3, 2), 2.0))


def test_infeasible_update_restores_base() -> None:
    x = torch.eye(4)
    attempts = []

    def ratio(w: Tensor) -> float:
        attempts.append(w)
        return 2.0 if torch.count_nonzero(w) else 1.0

    with pytest.raises(RuntimeError, match="No feasible"):
        coupled_fit([x], x, ratio)
    assert torch.count_nonzero(attempts[-1]) == 0
