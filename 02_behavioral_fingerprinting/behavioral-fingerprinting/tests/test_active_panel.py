import pytest
import torch

from behavioral_fingerprinting.active import (
    logdet_panel,
    paired_silu_scale,
    profile_silu_scale,
)


def test_conditional_pivots_match_greedy_determinant() -> None:
    responses = torch.randn(
        13, 4, 2, generator=torch.Generator().manual_seed(13), dtype=torch.double
    )
    x = (responses - responses.mean(1, keepdim=True)).flatten(1) / 2
    selected: list[int] = []
    for _ in range(10):

        def objective(i: int) -> float:
            z = x[selected + [i]]
            return float(torch.logdet(z.T @ z + 0.01 * torch.eye(8, dtype=x.dtype)))

        selected.append(max((i for i in range(13) if i not in selected), key=objective))
    assert logdet_panel(responses, 10) == selected
    assert logdet_panel(responses + 4, 5) == selected[:5]
    with pytest.raises(ValueError):
        logdet_panel(responses, 14)


def test_scale_recovery_with_unknown_linear_context() -> None:
    g = torch.Generator().manual_seed(51)
    inputs = torch.randn(96, 6, generator=g, dtype=torch.double)
    t, x = inputs[:, :3], inputs[:, 3:]
    a = torch.tensor([0.25, 1.37, 4.0], dtype=t.dtype)
    up = x @ torch.randn(3, 3, generator=g, dtype=t.dtype)
    y = t * (a * t).sigmoid() * up
    torch.testing.assert_close(profile_silu_scale(t, x, y), a, atol=1e-10, rtol=0)
    torch.testing.assert_close(
        paired_silu_scale(t, y, -t * (-a * t).sigmoid() * up), a, atol=1e-13, rtol=0
    )
    with pytest.raises(ValueError):
        paired_silu_scale(t, y, y)
    with pytest.raises(ValueError):
        profile_silu_scale(t, x, torch.zeros_like(y))
