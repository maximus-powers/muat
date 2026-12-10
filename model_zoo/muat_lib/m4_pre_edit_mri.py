"""M4 Pre-Edit MRI Diagnostics: Subspace Overlap, Residual Rank, & Gram Conditioning.

Computes pre-edit feasibility diagnostics before touching model weights:
1. Principal-angle cosine overlap cos(theta_max) between target & protected spans.
2. Residual logit-shift projection ||DeltaY_perp||_F and singular rank tail.
3. Effective ridge degrees of freedom df_eff(lambda) and width-clone diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreEditMRIReport:
    """Pre-edit structural feasibility and interference diagnostics."""

    max_subspace_cosine: float
    mean_subspace_cosine: float
    target_rank: int
    protected_rank: int
    nullspace_available_dim: int
    residual_perp_frobenius: float
    residual_rank_gt_1e4: int
    effective_df: float
    gram_condition_number: float


def orthonormal_span(h_mat: torch.Tensor, svd_tol: float = 1e-6) -> torch.Tensor:
    """Return orthonormal column basis for hidden feature matrix (N_prompts, d_hid)."""
    h64 = h_mat.to(torch.float64)
    _, s_vals, vh = torch.linalg.svd(h64, full_matrices=False)
    if s_vals.numel() == 0:
        return vh.transpose(0, 1)[:, :0]
    thresh = max(svd_tol, float(s_vals[0].item()) * svd_tol)
    keep = int((s_vals > thresh).sum().item())
    return vh[:keep, :].transpose(0, 1)


def subspace_principal_cosines(
    h_target: torch.Tensor,
    h_protected: torch.Tensor,
    svd_tol: float = 1e-6,
) -> torch.Tensor:
    """Compute principal cosines in [0, 1] between target and protected spans."""
    q_tgt = orthonormal_span(h_target, svd_tol=svd_tol)
    q_prot = orthonormal_span(h_protected, svd_tol=svd_tol)
    if q_tgt.shape[1] == 0 or q_prot.shape[1] == 0:
        return torch.zeros(1, dtype=torch.float64, device=h_target.device)
    cross = q_tgt.transpose(0, 1) @ q_prot
    cosines = torch.linalg.svdvals(cross).clamp(0.0, 1.0)
    return cosines


def target_residual_span_spectrum(
    h_target: torch.Tensor,
    delta_y: torch.Tensor,
    include_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project desired logit shift DeltaY onto H_target and return (DeltaY_perp, svdvals).

    When ``||DeltaY_perp||_F > 0`` or ``rank(DeltaY) > r``, a pure head edit or
    rank-r LoRA adapter on ``H_target`` faces an algebraic error floor.
    """
    h64 = h_target.to(torch.float64)
    y64 = delta_y.to(torch.float64)
    if include_bias:
        ones = torch.ones((h64.shape[0], 1), dtype=torch.float64, device=h64.device)
        design = torch.cat([h64, ones], dim=1)
    else:
        design = h64
    w_pinv = torch.linalg.lstsq(design, y64).solution
    y_hat = design @ w_pinv
    y_perp = y64 - y_hat
    s_perp = torch.linalg.svdvals(y_perp)
    return y_perp, s_perp


def effective_ridge_degrees_of_freedom(
    h_features: torch.Tensor,
    feature_ridge: float,
    bias_ridge: float | None = 0.35,
) -> tuple[float, float]:
    """Compute (df_eff, cond_number) of regularized Gram matrix in FP64."""
    h64 = h_features.to(torch.float64)
    gram = (h64 @ h64.transpose(0, 1)) / max(feature_ridge, 1e-12)
    if bias_ridge is not None and bias_ridge > 0:
        gram = gram + (1.0 / bias_ridge)
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    df_eff = float((eigvals / (eigvals + 1.0)).sum().item())
    max_ev = float(eigvals[-1].item()) if eigvals.numel() > 0 else 0.0
    cond = (max_ev + 1.0) / 1.0
    return df_eff, cond


def run_pre_edit_mri(
    h_target: torch.Tensor,
    h_protected: torch.Tensor,
    delta_y_target: torch.Tensor,
    feature_ridge: float = 0.35,
    bias_ridge: float = 0.35,
    svd_tol: float = 1e-6,
) -> PreEditMRIReport:
    """Run full M4 Pre-Edit MRI diagnostic suite prior to compilation."""
    d_hid = int(h_target.shape[1])
    q_tgt = orthonormal_span(h_target, svd_tol=svd_tol)
    q_prot = orthonormal_span(h_protected, svd_tol=svd_tol)
    cosines = subspace_principal_cosines(h_target, h_protected, svd_tol=svd_tol)
    y_perp, s_perp = target_residual_span_spectrum(h_target, delta_y_target)
    df_eff, cond = effective_ridge_degrees_of_freedom(
        h_target, feature_ridge=feature_ridge, bias_ridge=bias_ridge
    )
    prot_rank = int(q_prot.shape[1])
    return PreEditMRIReport(
        max_subspace_cosine=float(cosines[0].item()),
        mean_subspace_cosine=float(cosines.mean().item()),
        target_rank=int(q_tgt.shape[1]),
        protected_rank=prot_rank,
        nullspace_available_dim=max(0, d_hid - prot_rank),
        residual_perp_frobenius=float(torch.linalg.norm(y_perp).item()),
        residual_rank_gt_1e4=int((s_perp > 1e-4).sum().item()),
        effective_df=df_eff,
        gram_condition_number=cond,
    )
