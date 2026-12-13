"""Pointwise spectral transfer and six matched controls."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .splits import SEED, assignments

EPS = 1e-12
ARMS = (
    "Yoneda-SpectralGraft",
    "AnchorBridge-Ridge",
    "AnchorBridge-Procrustes",
    "NonEquivariant-SVD-MLP",
    "Permuted-Anchor-Control",
    "Random-Orthogonal-Control",
    "Mean-Latent-Prefix-Control",
)


class Affine(NamedTuple):
    weight: Tensor
    bias: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return x.to(self.weight) @ self.weight.T + self.bias


class Spectrum(NamedTuple):
    mean: Tensor
    u: Tensor
    sigma: Tensor
    v: Tensor
    norm: Tensor

    def normalized(self) -> Tensor:
        return self.sigma / (self.sigma.norm() + EPS)


def effective_rank(s: Tensor) -> Tensor:
    p = s / s.sum().clamp_min(EPS)
    return torch.where(s.sum() > 0, (-torch.special.xlogy(p, p).sum()).exp(), 0.0)


def decompose(x: Tensor, rank: int) -> Spectrum:
    x = x.double()
    mean = x.mean(0)
    z = x - mean
    u, s, vt = torch.linalg.svd(z, full_matrices=False)
    # A cut inside a repeated block cannot pick a canonical subspace.
    # Suppress that entire boundary block, along with numerical null modes.
    tol = torch.finfo(x.dtype).eps * max(x.shape) * s[0]
    threshold = s[rank] + tol if rank < s.numel() else tol
    s = torch.where(s[:rank] > threshold, s[:rank], 0.0)
    return Spectrum(mean, u[:, :rank], s, vt[:rank].T, z.norm())


def spectra(a: Tensor, b: Tensor) -> tuple[Spectrum, Spectrum]:
    if a.ndim != 2 or b.ndim != 2 or len(a) != len(b):
        raise ValueError("Expected paired matrices")
    r = min(len(a) - 1, a.size(1), b.size(1))
    if r < 1 or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Expected finite, non-empty anchors with K >= 2")
    return decompose(a, r), decompose(b, r)


def affine(a: Spectrum, b: Spectrum, w: Tensor) -> Affine:
    return Affine(w, b.mean - a.mean @ w.T)


class SpectralAnchorGrafter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_ridge = nn.Parameter(torch.tensor(-6.0, dtype=torch.float64))
        self.net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, a: Spectrum, b: Spectrum, x: Tensor, y: Tensor) -> Tensor:
        k = len(a.u)
        return torch.stack(
            (
                y, x, (x - y).abs(), x.new_full(x.shape, math.log(k) / 6),
                (effective_rank(a.sigma) / k).expand_as(x),
                (effective_rank(b.sigma) / k).expand_as(x),
            ),
            dim=-1,
        )

    def kernel(self, a: Spectrum, b: Spectrum) -> Tensor:
        x, y = torch.broadcast_tensors(a.normalized()[None], b.normalized()[:, None])
        base = x * y / (x.square() + self.log_ridge.exp())
        delta = self.net(self.features(a, b, x, y)).squeeze(-1)
        # Null modes must vanish for invariance to arbitrary null-space bases.
        return base * delta.tanh().exp()

    def core(self, a: Spectrum, b: Spectrum) -> Tensor:
        scale = b.norm / (a.norm + EPS)
        return scale * self.kernel(a, b) * (b.u.T @ a.u)

    def assemble(self, a: Spectrum, b: Spectrum) -> Affine:
        return affine(a, b, b.v @ self.core(a, b) @ a.v.T)

    def forward(self, a: Tensor, b: Tensor) -> Affine:
        return self.assemble(*spectra(a, b))


class CoordinateAblation(SpectralAnchorGrafter):
    """Same capacity, with the global summaries replaced by basis coordinates."""

    def features(self, a: Spectrum, b: Spectrum, x: Tensor, y: Tensor) -> Tensor:
        i = torch.linspace(0, 1, x.size(1), device=x.device, dtype=x.dtype)
        return torch.stack(
            (
                y, x, (x - y).abs(), i.expand_as(x),
                a.v[0].expand_as(x), b.v[0, :, None].expand_as(x),
            ),
            dim=-1,
        )


def ridge(a: Tensor, b: Tensor) -> Affine:
    """Exact leave-one-out residuals with an unpenalized intercept."""
    a, b = a.double(), b.double()
    x, y = a - a.mean(0), b - b.mean(0)
    k = len(a)
    u, s, vt = torch.linalg.svd(x, full_matrices=False)
    grid = torch.logspace(-6, 1, 15, device=x.device, dtype=x.dtype)
    lambdas = grid * s.square().sum().clamp_min(EPS) / k
    denom = s.square() + lambdas[:, None]
    shrink = s.square() / denom
    leverage = 1 / k + shrink @ u.square().T
    fit = u @ (shrink[:, :, None] * (u.T @ y))
    loo = (y - fit) / (1 - leverage).clamp_min(EPS)[:, :, None]
    best = loo.square().mean((1, 2)).argmin()
    w = ((y.T @ u) * (s / denom[best])) @ vt
    return Affine(w, b.mean(0) - a.mean(0) @ w.T)


def procrustes(a: Spectrum, b: Spectrum) -> Affine:
    cross = b.sigma[:, None] * (b.u.T @ a.u) * a.sigma
    u, s, vt = torch.linalg.svd(cross)
    tol = (
        torch.finfo(cross.dtype).eps * max(cross.shape) * s[0]
        if s.numel() and s[0] > 0 else 0.0
    )
    keep = s > tol
    polar = u[:, keep] @ vt[keep, :] if keep.any() else torch.zeros_like(cross)
    scale = s[keep].sum() / a.sigma.square().sum().clamp_min(EPS)
    return affine(a, b, scale * (b.v @ polar @ a.v.T))


def random_projection(w: Tensor, seed: int) -> Tensor:
    m, n = w.shape
    rng = torch.Generator(device=w.device).manual_seed(seed)
    z = torch.randn(max(m, n), min(m, n), generator=rng, device=w.device,
                    dtype=w.dtype)
    q, r = torch.linalg.qr(z)
    q = q * r.diagonal().sign()
    return (q if m >= n else q.T) * (w.norm() / math.sqrt(min(m, n)))


@torch.no_grad()
def comparisons(
    model: SpectralAnchorGrafter, ablation: CoordinateAblation, x: Tensor, y: Tensor
) -> dict[str, Affine]:
    a, b = spectra(x, y)
    learned = model.assemble(a, b)
    _, perm = assignments(1, len(y))
    return dict(zip(ARMS, (
        learned,
        ridge(x, y),
        procrustes(a, b),
        ablation.assemble(a, b),
        model.assemble(a, b._replace(u=b.u[perm])),
        affine(a, b, random_projection(learned.weight, SEED)),
        Affine(torch.zeros_like(learned.weight), b.mean),
    ), strict=True))
