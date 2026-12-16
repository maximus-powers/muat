"""Weighted ridge and simplex-constrained fits on training coordinates."""

import torch


def ridge_dual(z: torch.Tensor, lam: float, weights: torch.Tensor) -> torch.Tensor:
    """Transpose of the weighted ridge map from training values to slopes."""
    root = weights.sqrt()[:, None]
    x = root * z
    eye = torch.eye(len(z), dtype=z.dtype, device=z.device)
    return root * torch.linalg.solve(x @ x.T + lam * eye, x)


def simplex_projection(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto the probability simplex (Duchi et al., 2008)."""
    u, _ = torch.sort(v, descending=True)
    css = torch.cumsum(u, dim=0) - 1.0
    ks = torch.arange(1, v.numel() + 1, dtype=v.dtype)
    rho = int(torch.nonzero(u - css / ks > 0).max())
    theta = css[rho] / (rho + 1)
    return (v - theta).clamp_min(0.0)


def simplex_least_squares(
    basis: torch.Tensor, target: torch.Tensor, n_iter: int = 5000
) -> torch.Tensor:
    """`argmin_{w in simplex} ||basis @ w - target||^2` by projected gradient.

    `basis`: `[p, K]` (columns are training behavior coordinates).
    """
    b = basis.to(torch.float64)
    t = target.to(torch.float64)
    lip = float(torch.linalg.matrix_norm(b, ord=2) ** 2) + 1e-12
    w = torch.full((b.shape[1],), 1.0 / b.shape[1], dtype=torch.float64)
    for _ in range(n_iter):
        w = simplex_projection(w - (b.T @ (b @ w - t)) / lip)
    return w
