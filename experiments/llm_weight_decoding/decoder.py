"""Zero-origin full-weight behavioral decoder and its anti-collapse gate.

The decoder maps an anchor-centred behavioral coordinate `b` to a dense delta
for every trunk tensor `g` (196 linear matrices, 57 RMSNorm scales, 84 q/k/v
biases):

    dW_g(b) = sum_k alpha_{g,k}(b) * E_{g,k},     alpha_g(b) = gain A_g (b / s)

`E_{g,k}` are full-rank dictionary atoms built from training checkpoints
(raw dense deltas or protected operators), `s` is a frozen positive scale and
there is no bias, so `b = 0` returns exactly the anchor.

All fitting and diagnostics only need inner products between atoms and true
deltas under the per-tensor metric `<A, B>_S = tr(A S B^T)`, collected once by
streaming into a `GramBank`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch import nn

from .calibration import lineage_weights
from .stats import group_permutation_test


@dataclass
class GramBank:
    """Per-tensor inner products.

    `G[g]`: atoms x atoms (`K x K`). `H[g]`: atoms x targets (`K x N`).
    `T[g]`: targets x targets (`N x N`). Targets are the true dense deltas of
    all checkpoints (train and held out) in a fixed order.
    """

    names: list[str]
    G: torch.Tensor
    H: torch.Tensor
    T: torch.Tensor

    def __post_init__(self) -> None:
        n_g, k, n = self.H.shape
        if self.G.shape != (n_g, k, k) or self.T.shape != (n_g, n, n):
            raise ValueError("inconsistent GramBank shapes")
        if len(self.names) != n_g:
            raise ValueError("names must match the number of tensors")


class FeatureScale(nn.Module):
    """Frozen positive per-feature scale; no centring keeps `0 -> 0`."""

    def __init__(self, scale: torch.Tensor) -> None:
        super().__init__()
        if (scale <= 0).any():
            raise ValueError("scales must be positive")
        self.register_buffer("scale", scale.to(torch.float64))

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        b = b.to(device=self.scale.device, dtype=self.scale.dtype)
        return b / self.scale

    @classmethod
    def from_training(cls, b_train: torch.Tensor, floor: float = 1e-8) -> FeatureScale:
        """Root-mean-square of each feature over training checkpoints."""
        rms = b_train.to(torch.float64).pow(2).mean(dim=0).sqrt()
        return cls(rms.clamp_min(floor))


class ZeroOriginDecoder(nn.Module):
    """`alpha_g(b) = gain A_g (b / s)` for every tensor `g`; no bias term."""

    def __init__(
        self, n_tensors: int, n_atoms: int, scale: FeatureScale,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(output_gain) or output_gain < 0:
            raise ValueError("gain must be finite and nonnegative")
        self.register_buffer("output_gain", scale.scale.new_tensor(output_gain))
        self.scale = scale
        n_feat = scale.scale.shape[0]
        init = torch.zeros(n_tensors, n_atoms, n_feat, dtype=torch.float64)
        self.A = nn.Parameter(init)

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        """`b`: `[n, p]` -> coefficients `[n, n_tensors, n_atoms]`."""
        z = self.scale(b)
        return self.output_gain * torch.einsum("gkp,np->ngk", self.A, z)


def coefficient_targets(bank: GramBank, train_idx: list[int], eps_rel: float = 1e-8):
    """Metric projection of each training target onto the atom span.

    Returns `[n_tensors, K, n_train]`.
    """
    k = bank.G.shape[1]
    eps = eps_rel * bank.G.diagonal(dim1=1, dim2=2).sum(-1) / k + 1e-30
    eye = torch.eye(k, dtype=bank.G.dtype, device=bank.G.device)
    reg = bank.G + eps[:, None, None] * eye
    return torch.linalg.solve(reg, bank.H[:, :, train_idx])


def target_norms(bank: GramBank, indices: list[int]) -> torch.Tensor:
    """One action norm per target, summed over the entire trunk."""
    return bank.T[:, indices, indices].sum(0).clamp_min(1e-300).sqrt()


def prediction_sq(bank: GramBank, alpha: torch.Tensor) -> torch.Tensor:
    a = alpha.to(torch.float64)
    return torch.einsum("ngk,gkl,ngl->n", a, bank.G, a)


def ridge_dual(z: torch.Tensor, lam: float, weights: torch.Tensor) -> torch.Tensor:
    """Transpose of the weighted ridge map from training values to slopes."""
    root = weights.sqrt()[:, None]
    x = root * z
    eye = torch.eye(len(z), dtype=z.dtype, device=z.device)
    return root * torch.linalg.solve(x @ x.T + lam * eye, x)


def fit_ridge_decoder(
    bank: GramBank,
    b_train: torch.Tensor,
    train_idx: list[int],
    *,
    lam: float = 1e-2,
    target_mode: str = "raw",
    groups: list[str] | None = None,
    lineage_weighted: bool | None = None,
    output_gain: float = 1.0,
) -> ZeroOriginDecoder:
    """Fit projected targets, optionally normalized before regression.

    Groups, like the columns of H, are indexed by global checkpoint index.
    """
    if target_mode not in ("raw", "unit"):
        raise ValueError(f"unknown target mode {target_mode}")
    scale = FeatureScale.from_training(b_train)
    z = scale(b_train)
    w = coefficient_targets(bank, train_idx)
    if target_mode == "unit":
        w = w / target_norms(bank, train_idx)[None, None, :]
    if lineage_weighted is None:
        lineage_weighted = target_mode == "unit"
    weights = z.new_ones(len(train_idx))
    if lineage_weighted:
        if groups is None:
            raise ValueError("weighted fitting requires checkpoint lineages")
        mass = lineage_weights([groups[i] for i in train_idx])
        weights = z.new_tensor(mass) * len(train_idx)
    dual = ridge_dual(z, lam, weights)
    dec = ZeroOriginDecoder(*bank.G.shape[:2], scale, output_gain)
    with torch.no_grad():
        dec.A.copy_(torch.einsum("gkn,np->gkp", w, dual))
    return dec


def cosine_matrix(
    bank: GramBank, alpha: torch.Tensor, targets: list[int]
) -> torch.Tensor:
    """`M[i, j] = cos_S(dW_hat_i, dW_j)` aggregated over all tensors.

    `alpha`: `[n_cond, n_tensors, K]`.
    """
    a = alpha.to(torch.float64)
    num = torch.einsum("ngk,gkj->nj", a, bank.H[:, :, targets])
    pred_sq = prediction_sq(bank, a)
    den = pred_sq.clamp_min(1e-300).sqrt()[:, None] * target_norms(bank, targets)
    return num / den


def output_cosines(bank: GramBank, alpha: torch.Tensor) -> torch.Tensor:
    a = alpha.to(torch.float64)
    inner = torch.einsum("ngk,gkl,mgl->nm", a, bank.G, a)
    d = inner.diagonal().clamp_min(1e-300).sqrt()
    return inner / (d[:, None] * d[None, :])


def action_errors(
    bank: GramBank, alpha: torch.Tensor, targets: list[int], train_idx: list[int]
) -> dict[str, torch.Tensor]:
    """Normalised squared error of decoder, no-op and training mean."""
    a = alpha.to(torch.float64)
    pred_sq = prediction_sq(bank, a)
    cross = torch.stack(
        [torch.einsum("gk,gk->", a[n], bank.H[:, :, j]) for n, j in enumerate(targets)]
    )
    true_sq = bank.T[:, targets, targets].sum(0).clamp_min(1e-300)
    mean_sq = bank.T[:, train_idx][:, :, train_idx].sum(0).mean()
    mean_cross = bank.T[:, train_idx][:, :, targets].sum(0).mean(0)
    return {
        "decoder": (pred_sq - 2 * cross + true_sq) / true_sq,
        "noop": torch.ones_like(true_sq),
        "train_mean": (mean_sq - 2 * mean_cross + true_sq) / true_sq,
    }


def subset_atoms(bank: GramBank, keep: list[int]) -> GramBank:
    """The same targets against a sub-dictionary of atoms `keep`."""
    return GramBank(bank.names, bank.G[:, keep][:, :, keep], bank.H[:, keep], bank.T)


def anti_collapse_gate(
    bank: GramBank,
    decoder: ZeroOriginDecoder,
    b_all: torch.Tensor,
    *,
    train_idx: list[int],
    heldout_idx: list[int],
    groups: list[str],
    n_perm: int = 10_000,
    alpha_level: float = 0.01,
    collapse_cos: float = 0.99,
    seed: int = 0,
) -> dict[str, object]:
    """Hard gate evaluated once per frozen decoder before any benchmark.

    The permutation test averages `M` to independent lineage groups and ranks
    the matched statistic against all bijections of `S_G` (exact for
    `G <= 8`). A group count too small to reach `p < alpha_level` fails.
    """
    report: dict[str, object] = {}
    checks: dict[str, bool] = {}
    with torch.no_grad():
        for split, idx in (("in_sample", train_idx), ("heldout", heldout_idx)):
            alpha = decoder(b_all[idx])
            m = cosine_matrix(bank, alpha, idx)
            sub_groups = [groups[i] for i in idx]
            try:
                perm = group_permutation_test(
                    m.tolist(), sub_groups, n_perm=n_perm, seed=seed
                )
            except ValueError as exc:
                perm = {"error": str(exc), "p_value": 1.0, "group_contrast": 0.0}
            errs = action_errors(bank, alpha, idx, train_idx)
            outc = output_cosines(bank, alpha)
            off = outc[~torch.eye(len(idx), dtype=torch.bool)]
            mean_diag = float(m.diagonal().mean())
            report[split] = {
                "mean_m_ii": mean_diag,
                "permutation": perm,
                "action_error": {k: float(v.mean()) for k, v in errs.items()},
                "mean_offdiag_output_cosine": float(off.mean()) if off.numel() else 0.0,
                "m": m.tolist(),
            }
            pred_sq = prediction_sq(bank, alpha)
            checks[f"{split}_nonzero_edit"] = bool((pred_sq > 1e-30).all())
            checks[f"{split}_positive_m_ii"] = mean_diag > 0
            checks[f"{split}_beats_group_permutations"] = (
                float(perm["p_value"]) < alpha_level
                and float(perm["group_contrast"]) > 0
            )
            if split == "heldout":
                dec_err = float(errs["decoder"].mean())
                checks["heldout_beats_noop"] = dec_err < 1.0
                checks["heldout_beats_train_mean"] = dec_err < float(
                    errs["train_mean"].mean()
                )
                checks["no_constant_collapse"] = (
                    not off.numel() or float(off.mean()) < collapse_cos
                )
    report["checks"] = checks
    report["passed"] = all(checks.values())
    return report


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


def routed_target_behavior(
    b_train: torch.Tensor,
    domain_dims: dict[str, list[int]],
    best_teacher: dict[str, int],
) -> torch.Tensor:
    """Concatenate each domain's coordinates from that domain's best teacher."""
    target = torch.zeros(b_train.shape[1], dtype=torch.float64)
    for domain, dims in domain_dims.items():
        target[dims] = b_train[best_teacher[domain], dims].to(torch.float64)
    return target


def hull_control_coefficients(
    w_star: torch.Tensor, n_tensors: int, *, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Coefficients `[n_tensors, K]` for the three dense-atom controls.

    `static_hull_sum` uses `w*` itself, `task_shuffled` a seeded derangement of
    it and `constant_mean` the uniform average of training deltas.
    """
    k = w_star.numel()
    rng = random.Random(seed)
    perm = list(range(k))
    while k > 1 and any(perm[i] == i for i in range(k)):
        rng.shuffle(perm)
    shuffled = w_star[perm]
    uniform = torch.full_like(w_star, 1.0 / k)
    return {
        "static_hull_sum": w_star.expand(n_tensors, k).clone(),
        "task_shuffled": shuffled.expand(n_tensors, k).clone(),
        "constant_mean": uniform.expand(n_tensors, k).clone(),
    }
