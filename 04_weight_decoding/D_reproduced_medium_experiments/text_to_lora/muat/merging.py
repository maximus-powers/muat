"""Weight-update operators and merge baselines for the generalist.

All functions act on one linear module at a time:
- `protected_operator`: exact rank-`r` covariance-protected update
  `E_prot(tau) = (s B) X^T` with `X = (Sigma + tau I)^{-1} Sigma A^T`, solved
  through a Cholesky factor of `Sigma + tau I`. It equals the unfiltered
  `s B A` as `tau -> 0` and shrinks input directions the calibration
  distribution rarely excites.
- `norm_matched_shrinkage`: isotropic rescaling of `s B A` to the Frobenius
  norm of a reference operator (separates direction from magnitude).
- `task_arithmetic`, `ties_merge`, `dare_ties_merge`, `knots_merge`: dense
  multi-adapter merges over the single-pillar specialists.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _torch() -> Any:
    import torch

    return torch


def lora_dense(a: Any, b: Any, scale: float) -> Any:
    """`s * B @ A` in float32."""
    return float(scale) * (b.float() @ a.float())


def protected_cholesky(sigma: Any, tau: float, device: Any = None) -> Any:
    """Cholesky factor of `Sigma + tau I` in float64."""
    t = _torch()
    if tau <= 0.0:
        raise ValueError("tau must be positive.")
    sig = sigma.to(device=device or sigma.device, dtype=t.float64)
    eye = t.eye(sig.shape[0], dtype=t.float64, device=sig.device)
    return t.linalg.cholesky(sig + float(tau) * eye)


def protected_operator(
    a: Any,
    b: Any,
    scale: float,
    sigma: Any,
    tau: float,
    *,
    chol: Any = None,
) -> tuple[Any, Any]:
    """Return low-rank factors `(B_eff, A_eff)` of `E_prot(tau)`.

    `sigma` is the trace-normalized calibration covariance `[in, in]`, so
    `tau` is relative to the mean eigenvalue. Pass `chol` (from
    `protected_cholesky`) to reuse one factorization across modules that
    read the same input.
    """
    t = _torch()
    if chol is None:
        chol = protected_cholesky(sigma, tau, a.device)
    sig = sigma.to(device=chol.device, dtype=t.float64)
    rhs = sig @ a.to(device=chol.device, dtype=t.float64).T
    x = t.cholesky_solve(rhs, chol)
    b_eff = float(scale) * b.float()
    return b_eff, x.T.to(device=a.device, dtype=t.float32).contiguous()


def norm_matched_shrinkage(a: Any, b: Any, scale: float, ref_norm: float) -> Any:
    """`s B A` rescaled to Frobenius norm `ref_norm`."""
    dense = lora_dense(a, b, scale)
    norm = float(dense.norm().item())
    if norm <= 0.0:
        return dense
    return dense * (float(ref_norm) / norm)


def task_arithmetic(deltas: Sequence[Any], lam: float) -> Any:
    """`lam * sum_k dW_k`."""
    t = _torch()
    return float(lam) * t.stack([d.float() for d in deltas], dim=0).sum(dim=0)


def _trim(delta: Any, density: float) -> Any:
    t = _torch()
    if not 0.0 < density <= 1.0:
        raise ValueError("density must be in (0, 1].")
    if density >= 1.0:
        return delta
    flat = delta.abs().flatten()
    k = max(1, int(round(density * flat.numel())))
    thresh = t.topk(flat, k, sorted=False).values.min()
    return t.where(delta.abs() >= thresh, delta, t.zeros_like(delta))


def _sign_elect_merge(stacked: Any) -> Any:
    t = _torch()
    elected = t.sign(stacked.sum(dim=0))
    agree = (t.sign(stacked) == elected.unsqueeze(0)) & (stacked != 0)
    num = (stacked * agree).sum(dim=0)
    cnt = agree.sum(dim=0).clamp_min(1)
    return num / cnt


def ties_merge(deltas: Sequence[Any], *, density: float, lam: float) -> Any:
    """TIES: trim to top-`density` magnitude, elect signs, disjoint mean."""
    t = _torch()
    stacked = t.stack([_trim(d.float(), density) for d in deltas], dim=0)
    return float(lam) * _sign_elect_merge(stacked)


def dare_ties_merge(
    deltas: Sequence[Any], *, density: float, lam: float, seed: int
) -> Any:
    """DARE-TIES: random drop with `1/density` rescale, then TIES election."""
    t = _torch()
    if not 0.0 < density <= 1.0:
        raise ValueError("density must be in (0, 1].")
    gen = t.Generator(device="cpu").manual_seed(int(seed))
    kept = []
    for d in deltas:
        mask = (t.rand(d.shape, generator=gen) < density).to(d.device)
        kept.append(d.float() * mask / density)
    return float(lam) * _sign_elect_merge(t.stack(kept, dim=0))


def knots_merge(
    factors: Sequence[tuple[Any, Any, float]], *, density: float, lam: float
) -> Any:
    """KnOTS: align updates in one shared SVD basis, TIES-merge the blocks.

    With `M = [dW_1, ..., dW_K] = U S [V_1; ...; V_K]^T`, every update is
    `U S V_k^T`; the `V_k` blocks are merged with TIES and the result is
    `U S V_merged^T`. The SVD is taken in the `K r`-dimensional span of the
    stacked `B` factors, so no `out x K in` matrix is formed.
    """
    t = _torch()
    b_cat = t.cat([float(s) * b.float() for _, b, s in factors], dim=1)
    q, r = t.linalg.qr(b_cat, mode="reduced")
    rank = sum(int(a.shape[0]) for a, _, _ in factors)
    in_dim = int(factors[0][0].shape[1])
    blocks = []
    offset = 0
    for a, _, _ in factors:
        width = int(a.shape[0])
        blocks.append(r[:, offset : offset + width] @ a.float())
        offset += width
    small = t.cat(blocks, dim=1)
    u_small, svals, vh = t.linalg.svd(small, full_matrices=False)
    u = q @ u_small
    v_blocks = [
        vh[:, k * in_dim : (k + 1) * in_dim].T for k in range(len(factors))
    ]
    if offset != rank:
        raise AssertionError("factor rank bookkeeping mismatch")
    v_merged = ties_merge(v_blocks, density=density, lam=1.0)
    return float(lam) * (u * svals.unsqueeze(0)) @ v_merged.T
