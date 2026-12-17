from __future__ import annotations

import pytest
import torch
from weight_decoding.second_order_block_compiler import (
    DepthPlanner,
    edit,
    expand,
    positive_qr,
    spectral_basis,
)


def test_solve() -> None:
    torch.manual_seed(1)
    w, x, y, c, e = [
        torch.randn(*s, dtype=torch.float64)
        for s in [(4, 12), (7, 12), (7, 4), (18, 12), (4,)]
    ]
    assert edit(w, x, y * 0, c, e, damping=1) is w
    z = edit(w, x, y, c, e, damping=1, protect=2, penalty=0) - w
    v = torch.linalg.eigh(c.T @ c)[1][:, -2:]
    assert (z @ v).norm() < 1e-10
    assert (x @ z.T - y).norm() < y.norm()
    p = edit(w, x, y, c, e, damping=1, protect=2) - w
    torch.testing.assert_close(e @ p, e @ z / 33)
    a = torch.linalg.qr(torch.randn(12, 12, dtype=w.dtype))[0]
    torch.testing.assert_close(
        edit(w @ a, x @ a, y, c @ a, e, damping=1, protect=2) @ a.T, w + p
    )
    ridge = edit(w, x, y, c, e, damping=1, curvature=False, protect=0, penalty=0)
    torch.testing.assert_close(
        ridge - w,
        torch.linalg.solve(
            x.T @ x + 7 * c.square().mean() * torch.eye(12, dtype=w.dtype), x.T @ y
        ).T,
    )
    with pytest.raises(ValueError):
        edit(w, x, y, c, e, damping=-1)


def test_sizing() -> None:
    torch.manual_seed(2)
    x, g, u, d = [
        torch.randn(*s, dtype=torch.float64) for s in [(13, 6), (8, 6), (8, 6), (6, 8)]
    ]

    def run(a: torch.Tensor, b: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return (torch.nn.functional.silu(x @ a.T) * (x @ b.T)) @ h.T

    torch.testing.assert_close(run(*expand(g, u, d, 3)), run(g, u, d))
    assert not torch.allclose(run(*expand(g, u, d, 3, True)), run(g, u, d))
    q, r = positive_qr(x)
    assert (r.diagonal() > 0).all()
    torch.testing.assert_close(q @ r, x)
    with pytest.raises(ValueError):
        positive_qr(x * 0)
    b = spectral_basis(x, 6)
    torch.testing.assert_close(x @ b @ b.T, x)
    plan = DepthPlanner.fit(torch.stack([x, x * 2, x * 4]))
    torch.testing.assert_close(plan(x, x * 4, 0.5), x * 2)
    torch.testing.assert_close(plan(x, x * 4, 1.0), x * 4)
