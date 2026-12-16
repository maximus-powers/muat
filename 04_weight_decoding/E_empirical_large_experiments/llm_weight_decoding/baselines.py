"""Full-rank parameter-merging baselines, applied one tensor at a time.

Clean-room implementations of published algorithms (see UPSTREAM_ORIGIN.md):

* Task Arithmetic (Ilharco et al., ICLR 2023): `W0 + lam * sum_k delta_k`.
* TIES-Merging (Yadav et al., NeurIPS 2023): trim each task vector to its
  top-`density` magnitudes, elect a sign per entry from the summed trimmed
  values, average only the entries that agree with it, scale by `lam`.
* DARE (Yu et al., ICML 2024): drop each delta entry with probability `p`
  and rescale survivors by `1 / (1 - p)`; DARE-TIES feeds the result to TIES.
* RegMean (Jin et al., ICLR 2023): for a linear map `y = W x` with input Gram
  `G_k = X_k^T X_k`, `W* = (sum_k W_k G~_k)(sum_k G~_k)^{-1}` where
  `G~ = alpha * G + (1 - alpha) * diag(G)`. Non-linear tensors are averaged.

No rank truncation is applied anywhere: every output is a dense tensor of the
original shape.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def task_arithmetic(deltas: Sequence[torch.Tensor], lam: float) -> torch.Tensor:
    if not deltas:
        raise ValueError("need at least one delta")
    acc = torch.zeros_like(deltas[0], dtype=torch.float32)
    for d in deltas:
        acc += d.to(torch.float32)
    return lam * acc


def trim_top_magnitude(delta: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the `density` fraction of entries with the largest magnitude."""
    if not 0.0 < density <= 1.0:
        raise ValueError("density must be in (0, 1]")
    flat = delta.reshape(-1).to(torch.float32)
    k = max(1, int(round(density * flat.numel())))
    if k >= flat.numel():
        return delta.to(torch.float32).clone()
    # kthvalue on |x| gives the threshold for the top-k entries.
    thresh = flat.abs().kthvalue(flat.numel() - k + 1).values
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta)).float()


def ties_merge(
    deltas: Sequence[torch.Tensor], *, density: float, lam: float
) -> torch.Tensor:
    trimmed = torch.stack([trim_top_magnitude(d, density) for d in deltas])
    elected = torch.sign(trimmed.sum(dim=0))
    agree = (torch.sign(trimmed) == elected.unsqueeze(0)) & (trimmed != 0)
    num = (trimmed * agree).sum(dim=0)
    cnt = agree.sum(dim=0).clamp_min(1)
    return lam * num / cnt


def dare(delta: torch.Tensor, p: float, generator: torch.Generator) -> torch.Tensor:
    if not 0.0 <= p < 1.0:
        raise ValueError("drop probability must be in [0, 1)")
    keep = torch.rand(delta.shape, generator=generator, device="cpu") >= p
    keep = keep.to(delta.device)
    return torch.where(keep, delta.float() / (1.0 - p), torch.zeros_like(delta).float())


def dare_ties(
    deltas: Sequence[torch.Tensor],
    *,
    p: float,
    density: float,
    lam: float,
    generator: torch.Generator,
) -> torch.Tensor:
    return ties_merge([dare(d, p, generator) for d in deltas], density=density, lam=lam)


def regmean_linear(
    weights: Sequence[torch.Tensor],
    grams: Sequence[torch.Tensor],
    *,
    alpha: float = 0.9,
    jitter_rel: float = 1e-6,
) -> torch.Tensor:
    """RegMean merge of full linear weights `W_k` (`[d_out, d_in]`) in FP64."""
    if len(weights) != len(grams) or not weights:
        raise ValueError("need matching non-empty weights and grams")
    d_in = weights[0].shape[1]
    lhs = torch.zeros(d_in, d_in, dtype=torch.float64)
    rhs = torch.zeros(weights[0].shape[0], d_in, dtype=torch.float64)
    for w, g in zip(weights, grams, strict=True):
        g64 = g.to(torch.float64).cpu()
        g_tilde = alpha * g64 + (1.0 - alpha) * torch.diag(torch.diagonal(g64))
        lhs += g_tilde
        rhs += w.to(torch.float64).cpu() @ g_tilde
    jitter = jitter_rel * float(torch.trace(lhs)) / d_in
    lhs += jitter * torch.eye(d_in, dtype=lhs.dtype)
    chol = torch.linalg.cholesky(lhs)
    # W* lhs = rhs  <=>  lhs W*^T = rhs^T (lhs symmetric).
    return torch.cholesky_solve(rhs.T, chol).T


def regmean_delta(
    anchor: torch.Tensor,
    weights: Sequence[torch.Tensor],
    grams: Sequence[torch.Tensor] | None,
    *,
    alpha: float = 0.9,
) -> torch.Tensor:
    """RegMean expressed as a delta from the anchor.

    2-D tensors with Grams use the closed form; everything else is averaged.
    """
    if anchor.dim() == 2 and grams is not None:
        merged = regmean_linear(weights, grams, alpha=alpha)
    else:
        merged = torch.stack([w.to(torch.float64) for w in weights]).mean(dim=0)
    return merged - anchor.to(device=merged.device, dtype=torch.float64)


def baseline_grid() -> dict[str, list[dict[str, float]]]:
    """Hyper-parameter grid (14 configurations) searched on dev items only."""
    return {
        "task_arithmetic": [{"lam": x} for x in (0.3, 0.5, 0.7, 1.0)],
        "ties": [{"density": d, "lam": x} for d in (0.2, 0.5) for x in (0.5, 1.0)],
        "dare_ties": [
            {"p": p, "density": 0.5, "lam": x} for p in (0.5, 0.9) for x in (0.5, 1.0)
        ],
        "regmean": [{"alpha": a} for a in (0.5, 0.9)],
    }


def apply_baseline(
    name: str,
    hp: dict[str, float],
    *,
    anchor: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    grams: Sequence[torch.Tensor] | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Merged delta for one tensor under one baseline configuration."""
    if name == "task_arithmetic":
        return task_arithmetic(deltas, hp["lam"])
    if name == "ties":
        return ties_merge(deltas, density=hp["density"], lam=hp["lam"])
    if name == "dare_ties":
        gen = torch.Generator().manual_seed(seed)
        return dare_ties(
            deltas, p=hp["p"], density=hp["density"], lam=hp["lam"], generator=gen
        )
    if name == "regmean":
        weights = [anchor.to(torch.float64) + d.to(torch.float64) for d in deltas]
        return regmean_delta(anchor, weights, grams, alpha=hp["alpha"])
    raise KeyError(f"unknown baseline {name!r}")
