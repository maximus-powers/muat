"""Streaming dense task vectors and activation-covariant protected operators.

Every function works on one tensor at a time so a 1.5B trunk never has to be
resident: peak memory is a handful of `[d_out, d_in]` matrices plus one
`[d_in, d_in]` covariance.

Notation: `W0` is the anchor, `Wk` a fine-tuned checkpoint, `delta = Wk - W0`.
RMSNorm scales are differenced with their sign intact (no clamping).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import torch

from .census import root_shard_files
from .qwen2_spec import (
    QWEN2P5_1P5B,
    trunk_bias_entries,
    trunk_linear_entries,
    trunk_norm_entries,
)

Reader = Callable[[str], torch.Tensor]

# Which activation feeds each linear role. q, k, v share the attention input;
# gate and up share the MLP input.
INPUT_GROUP = {
    "q": "attn_in",
    "k": "attn_in",
    "v": "attn_in",
    "o": "o_in",
    "gate": "mlp_in",
    "up": "mlp_in",
    "down": "down_in",
}


class SafetensorsReader:
    """Lazy tensor reader over the root-level shards of one checkpoint.

    Sub-folders (training checkpoints, adapters) are never opened; a
    `model.safetensors.index.json` weight map is followed when present.
    """

    def __init__(self, directory: str | Path) -> None:
        from safetensors import safe_open

        self.directory = Path(directory)
        self._index: dict[str, Path] = {}
        self._handles: dict[Path, object] = {}
        for shard in root_shard_files(self.directory):
            handle = safe_open(str(shard), framework="pt", device="cpu")
            self._handles[shard] = handle
            for name in handle.keys():
                self._index[name] = shard
        if not self._index:
            raise FileNotFoundError(f"no safetensors shards in {self.directory}")

    def names(self) -> list[str]:
        return sorted(self._index)

    def __call__(self, name: str) -> torch.Tensor:
        return self._handles[self._index[name]].get_tensor(name)


def trunk_entries(
    spec: dict[str, int] = QWEN2P5_1P5B, *, include_bias: bool = True
) -> list[tuple[str, int, str, str]]:
    """`(name, layer, role, kind)` with kind in {linear, norm, bias}."""
    out = [(n, i, r, "linear") for n, i, r, _ in trunk_linear_entries(spec)]
    out += [(n, i, r, "norm") for n, i, r, _ in trunk_norm_entries(spec)]
    if include_bias:
        out += [(n, i, r, "bias") for n, i, r, _ in trunk_bias_entries(spec)]
    return out


def iter_deltas(
    anchor: Reader,
    checkpoint: Reader,
    entries: Sequence[tuple[str, int, str, str]],
    dtype: torch.dtype = torch.float64,
) -> Iterator[tuple[str, int, str, str, torch.Tensor]]:
    """Yield `(name, layer, role, kind, Wk - W0)` one tensor at a time."""
    for name, layer, role, kind in entries:
        w0 = anchor(name).to(dtype)
        wk = checkpoint(name).to(dtype)
        if w0.shape != wk.shape:
            raise ValueError(f"{name}: shape {tuple(wk.shape)} != {tuple(w0.shape)}")
        yield name, layer, role, kind, wk - w0


class CovarianceAccumulator:
    """Running uncentred second moment `E[x x^T]` in FP64."""

    def __init__(self, dim: int, device: str | torch.device = "cpu") -> None:
        self.sum = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        self.count = 0

    def update(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Add rows of `x` (`[..., dim]`); `mask` selects rows to keep."""
        flat = x.reshape(-1, x.shape[-1])
        if mask is not None:
            flat = flat[mask.reshape(-1).to(device=flat.device, dtype=torch.bool)]
        flat = flat.to(device=self.sum.device, dtype=torch.float64)
        self.sum.addmm_(flat.T, flat)
        self.count += flat.shape[0]

    def value(self) -> torch.Tensor:
        if self.count == 0:
            raise ValueError("covariance accumulator saw no rows")
        return self.sum / self.count


def _ridge_scale(sigma: torch.Tensor, lam_rel: float) -> float:
    return lam_rel * float(torch.trace(sigma)) / sigma.shape[0]


def protected_factor(
    sigma_d: torch.Tensor,
    sigma_not_d: torch.Tensor,
    *,
    tau: float,
    lam_rel: float = 1e-4,
    allow_fallback: bool = False,
    on_fallback: Callable[[dict], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(S_d, chol(S_d + tau * S_notd + lam * I))` in FP64, reusable per atom.

    Preserve the original solve on success. If enabled, retry failed solves
    with a symmetric system and a ridge floor, then at most four increases.
    """
    s_d = sigma_d.to(torch.float64)
    s_n = sigma_not_d.to(device=s_d.device, dtype=torch.float64)
    eye = torch.eye(s_d.shape[0], dtype=s_d.dtype, device=s_d.device)
    original = _ridge_scale(s_d, lam_rel)
    chol, info = torch.linalg.cholesky_ex(s_d + tau * s_n + original * eye)
    minor = int(info)
    if not minor:
        return s_d, chol
    if not allow_fallback:
        raise RuntimeError(f"protected Cholesky failed at tau={tau}, minor={minor}")
    del chol
    base = s_d + tau * s_n
    base = 0.5 * (base + base.T)
    lam = max(_ridge_scale(base, lam_rel), 1e-5 * float(base.diagonal().max()), 1e-12)
    for step in range(5):
        chol, info = torch.linalg.cholesky_ex(base + lam * eye)
        if int(info) == 0:
            event = dict(tau=tau, minor=minor, ridge=lam, escalations=step)
            logging.getLogger(__name__).warning("Protected fallback %s", event)
            if on_fallback is not None:
                on_fallback(event)
            return s_d, chol
        del chol
        if step < 4:
            lam *= 10
    raise RuntimeError(f"protected Cholesky failed at tau={tau}, ridge={lam}")


def apply_protected(
    delta: torch.Tensor, s_d: torch.Tensor, chol: torch.Tensor
) -> torch.Tensor:
    """`delta @ S_d @ A^{-1}` given `chol(A)`; A and S_d are symmetric, so
    `E^T = A^{-1} S_d delta^T`."""
    d = delta.to(device=s_d.device, dtype=torch.float64)
    return torch.cholesky_solve(s_d @ d.T, chol).T


def protected_operator(
    delta: torch.Tensor,
    sigma_d: torch.Tensor,
    sigma_not_d: torch.Tensor,
    *,
    tau: float,
    lam_rel: float = 1e-4,
) -> torch.Tensor:
    """`delta @ S_d @ (S_d + tau * S_notd + lam * I)^{-1}` via FP64 Cholesky.

    Uses the original ridge without fallback.
    """
    s_d, chol = protected_factor(sigma_d, sigma_not_d, tau=tau, lam_rel=lam_rel)
    return apply_protected(delta, s_d, chol)


def norm_matched_shrinkage(delta: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scalar control `c * delta` with `||c * delta||_F = ||target||_F`."""
    num = torch.linalg.vector_norm(target.to(torch.float64))
    den = torch.linalg.vector_norm(delta.to(torch.float64))
    if float(den) == 0.0:
        return torch.zeros_like(delta, dtype=torch.float64)
    return delta.to(torch.float64) * (num / den)


def sigma_inner(
    a: torch.Tensor, b: torch.Tensor, sigma: torch.Tensor | None = None
) -> torch.Tensor:
    """`tr(A S B^T)` (Frobenius inner product when `sigma` is None).

    Vectors (norm scales, biases) use the plain dot product.
    """
    a64, b64 = a.to(torch.float64), b.to(device=a.device, dtype=torch.float64)
    if sigma is None or a64.dim() == 1:
        return (a64 * b64).sum()
    return ((a64 @ sigma.to(device=a.device, dtype=torch.float64)) * b64).sum()


def sigma_cosine(
    a: torch.Tensor, b: torch.Tensor, sigma: torch.Tensor | None = None
) -> float:
    num = sigma_inner(a, b, sigma)
    den = torch.sqrt(sigma_inner(a, a, sigma) * sigma_inner(b, b, sigma))
    return float(num / den) if float(den) > 0 else 0.0


def gram_block(
    left: Sequence[torch.Tensor],
    right: Sequence[torch.Tensor],
    sigma: torch.Tensor | None = None,
) -> torch.Tensor:
    """Matrix of `sigma_inner(left[i], right[j])` for one weight tensor."""
    out = torch.zeros(len(left), len(right), dtype=torch.float64)
    weighted = [
        (x.to(torch.float64) @ sigma.to(device=x.device, dtype=torch.float64))
        if sigma is not None and x.dim() == 2
        else x.to(torch.float64)
        for x in left
    ]
    for i, wx in enumerate(weighted):
        for j, y in enumerate(right):
            out[i, j] = (wx * y.to(device=wx.device, dtype=torch.float64)).sum()
    return out


def delta_screen(
    delta: torch.Tensor, anchor: torch.Tensor, *, top_k: int = 64
) -> dict[str, float]:
    """Relative size, stable rank and top-k spectral energy of one delta.

    A merged low-rank adapter shows top-k energy near 1 on every matrix; a
    numerical clone of the anchor shows relative norm near 0.
    """
    d = delta.to(torch.float32)
    rel = float(torch.linalg.vector_norm(d) / torch.linalg.vector_norm(anchor.float()))
    if d.dim() != 2 or rel == 0.0:
        return {"relative_norm": rel, "stable_rank": 0.0, "top_k_energy": 1.0}
    sv = torch.linalg.svdvals(d).to(torch.float64)
    energy = sv.pow(2)
    return {
        "relative_norm": rel,
        "stable_rank": float(energy.sum() / energy[0]),
        "top_k_energy": float(energy[:top_k].sum() / energy.sum()),
    }


def classify_screen(
    screens: Sequence[dict[str, float]],
    *,
    clone_tol: float = 1e-6,
    low_rank_energy: float = 0.999,
) -> str:
    """`numerical_clone`, `low_rank_delta` or `dense` over all linear screens."""
    if all(s["relative_norm"] < clone_tol for s in screens):
        return "numerical_clone"
    if all(s["top_k_energy"] > low_rank_energy for s in screens):
        return "low_rank_delta"
    return "dense"
