"""Local down-projection edits and function-preserving receiver sizing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .decoder_bakeoff_contract import verify_vram_budget, verify_zero_edit_identity


@dataclass(frozen=True)
class DepthPlanner:
    """Estimate progress at each slice from open reference residual velocities."""

    progress: Tensor

    @classmethod
    def fit(cls, states: Tensor) -> DepthPlanner:
        if states.ndim != 3 or len(states) < 2:
            raise ValueError("Need consecutive depth slices")
        lengths = states.diff(dim=0).flatten(1).norm(dim=1).clamp_min(1e-8)
        return cls(lengths.cumsum(0) / lengths.sum())

    def __call__(self, z0: Tensor, star: Tensor, tau: float) -> Tensor:
        if not 0 < tau <= 1 or star.shape != z0.shape:
            raise ValueError("Invalid depth or endpoints")
        index = tau * len(self.progress)
        knots = torch.cat((self.progress.new_zeros(1), self.progress))
        i = min(int(index), len(knots) - 2)
        return z0 + (star - z0) * knots[i : i + 2].lerp(knots[i + 1], index - i)[0]


def positive_qr(x: Tensor) -> tuple[Tensor, Tensor]:
    """Thin Iwasawa coordinates on a full column rank frame."""
    q, r = torch.linalg.qr(x, mode="reduced")
    d = r.diagonal()
    if (
        x.size(0) < x.size(1)
        or not torch.isfinite(r).all()
        or (d.abs() <= torch.finfo(x.dtype).eps * x.norm()).any()
    ):
        raise ValueError("Degenerate frame")
    signs = d.sign()
    return q * signs, signs[:, None] * r


def spectral_basis(states: Tensor, width: int) -> Tensor:
    """Retain leading residual directions. Compression can lose information."""
    if not 0 < width <= states.shape[-1]:
        raise ValueError("Residual width")
    x = states.flatten(0, -2).double()
    _, v = torch.linalg.eigh(x.T @ x)
    basis: Tensor = v[:, -width:].to(states)
    return basis


def expand(
    gate: Tensor, up: Tensor, down: Tensor, extra: int, cold: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Duplicate incoming rows, split outgoing signal with opposite deviations."""
    if (
        gate.shape != up.shape
        or down.T.shape != gate.shape
        or not 0 <= extra <= len(gate)
    ):
        raise ValueError("Invalid expansion")
    if not extra:
        return gate, up, down

    def rows(w: Tensor) -> Tensor:
        clone = w[:extra]
        if cold:
            clone = clone + 0.02 * w.std() * torch.randn_like(clone)
        return torch.cat((w, clone))

    d = down[:, :extra]
    delta = 0.02 * d.square().mean().sqrt() * torch.randn_like(d)
    return (
        rows(gate),
        rows(up),
        torch.cat((d / 2 + delta, down[:, extra:], d / 2 - delta), 1),
    )


def edit(
    weight: Tensor,
    fit: Tensor,
    residual: Tensor,
    cov: Tensor,
    eos: Tensor,
    *,
    damping: float,
    curvature: bool = True,
    protect: int = 4,
    penalty: float = 32.0,
) -> Tensor:
    """Solve constrained ridge in the low-curvature complement of G_cov.

    Inputs are rows. The rank-one output proximal step penalizes movement
    along the local linear EOS readout. Only one projection is active.
    """
    if damping <= 0 or penalty < 0 or not 0 <= protect < min(cov.shape) or not len(fit):
        raise ValueError("Invalid regularization")
    if not torch.count_nonzero(residual):
        verify_zero_edit_identity(weight, weight)
        return weight
    if weight.is_cuda:
        verify_vram_budget(torch.cuda.max_memory_allocated(weight.device))
    n = fit.size(1)
    eye = torch.eye(n, device=fit.device, dtype=fit.dtype)
    g = cov.T @ cov / len(cov)
    scale = g.diagonal().mean().clamp_min(1e-10)
    if protect:
        _, v = torch.linalg.eigh(g)
        basis = v[:, :-protect]
    else:
        basis = eye
    x = fit @ basis
    h = (g if curvature else torch.zeros_like(g)) + damping * scale * eye
    chol = torch.linalg.cholesky(basis.T @ h @ basis)
    inverse_x = torch.cholesky_solve(x.T, chol)
    gram = x @ inverse_x + len(fit) * torch.eye(
        len(fit), device=fit.device, dtype=fit.dtype
    )
    q, r = positive_qr(gram)
    coeff = torch.linalg.solve_triangular(r, q.T @ residual, upper=True)
    delta = coeff.T @ inverse_x.T @ basis.T
    stop = eos.flatten() / eos.norm().clamp_min(1e-10)
    delta -= penalty / (1 + penalty) * torch.outer(stop, stop @ delta)
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite edit")
    if weight.is_cuda:
        verify_vram_budget(torch.cuda.max_memory_allocated(weight.device))
    updated: Tensor = weight + delta
    return updated
