"""M5 Compilation Engine: Dual-Gram Local Ridge, AlphaEdit Nullspace, & Balanced LoRA.

Provides width-invariant O(m^3) FP64 dual-Gram ridge head compilation (0.28125 MiB
for m=192 regardless of width d), ROME/MEMIT/AlphaEdit nullspace-projected updates,
and balanced-gauge rank-r LoRA compilation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .m2_tokenization_gauge import canonical_balanced_lora_factors


@dataclass(frozen=True)
class HeadEditSolution:
    """Compiled linear head update (delta_weight, delta_bias) and solver telemetry."""

    delta_weight: torch.Tensor
    delta_bias: torch.Tensor
    dual_gram_bytes: int
    feature_ridge_used: float
    bias_ridge_used: float


def solve_dual_gram_ridge_head(
    h_features: torch.Tensor,
    delta_y: torch.Tensor,
    base_feature_ridge: float = 0.35,
    bias_ridge: float = 0.35,
    width_clone_factor: float = 1.0,
    sample_weights: torch.Tensor | None = None,
) -> HeadEditSolution:
    """Solve weighted/unweighted dual-Gram ridge head compilation in FP64.

    Minimizes ``sum_i w_i ||h_i dW^T + db^T - dy_i||_2^2 + (k*lambda_0)||dW||_F^2
    + lambda_b||db||_2^2`` via the m x m FP64 dual kernel, agreeing with primal
    ridge to ~1e-13 while keeping bias penalty fixed under k-fold feature cloning.
    """
    orig_dtype = h_features.dtype
    h64 = h_features.to(torch.float64)
    y64 = delta_y.to(torch.float64)
    n_prompts = int(h64.shape[0])
    lam_f = float(base_feature_ridge * width_clone_factor)
    lam_b = float(bias_ridge)
    if lam_f <= 0.0 or lam_b <= 0.0:
        raise ValueError("Feature and bias ridge penalties must be strictly positive.")

    if sample_weights is None:
        gram_m = (h64 @ h64.transpose(0, 1)) / lam_f
        gram_m = gram_m + (1.0 / lam_b)
        eye_m = torch.eye(n_prompts, dtype=torch.float64, device=h64.device)
        alpha = torch.linalg.solve(gram_m + eye_m, y64)
        dw = (alpha.transpose(0, 1) @ h64) / lam_f
        db = alpha.sum(dim=0) / lam_b
    else:
        w64 = sample_weights.to(device=h64.device, dtype=torch.float64).reshape(
            n_prompts
        )
        if torch.any(w64 <= 0.0):
            raise ValueError("sample_weights must be strictly positive.")
        s64 = torch.sqrt(w64)
        h_tilde = h64 * s64.unsqueeze(1)
        y_tilde = y64 * s64.unsqueeze(1)
        gram_m = (h_tilde @ h_tilde.transpose(0, 1)) / lam_f
        gram_m = gram_m + torch.outer(s64, s64) / lam_b
        eye_m = torch.eye(n_prompts, dtype=torch.float64, device=h64.device)
        alpha_tilde = torch.linalg.solve(gram_m + eye_m, y_tilde)
        dw = (alpha_tilde.transpose(0, 1) @ h_tilde) / lam_f
        db = (alpha_tilde.transpose(0, 1) @ s64) / lam_b

    return HeadEditSolution(
        delta_weight=dw.to(orig_dtype),
        delta_bias=db.to(orig_dtype),
        dual_gram_bytes=n_prompts * n_prompts * 8,
        feature_ridge_used=lam_f,
        bias_ridge_used=lam_b,
    )


def solve_primal_ridge_head(
    h_features: torch.Tensor,
    delta_y: torch.Tensor,
    base_feature_ridge: float = 0.35,
    bias_ridge: float = 0.35,
    width_clone_factor: float = 1.0,
    sample_weights: torch.Tensor | None = None,
) -> HeadEditSolution:
    """Reference O(d^3) primal ridge solver for numerical primal-dual parity checks."""
    orig_dtype = h_features.dtype
    h64 = h_features.to(torch.float64)
    y64 = delta_y.to(torch.float64)
    n_prompts, d_hid = int(h64.shape[0]), int(h64.shape[1])
    lam_f = float(base_feature_ridge * width_clone_factor)
    lam_b = float(bias_ridge)

    ones = torch.ones((n_prompts, 1), dtype=torch.float64, device=h64.device)
    design = torch.cat([h64, ones], dim=1)
    if sample_weights is not None:
        w64 = sample_weights.to(device=h64.device, dtype=torch.float64).reshape(
            n_prompts
        )
        if torch.any(w64 <= 0.0):
            raise ValueError("sample_weights must be strictly positive.")
        s_col = torch.sqrt(w64).unsqueeze(1)
        design = design * s_col
        y64 = y64 * s_col
    reg_diag = torch.cat(
        [
            torch.full((d_hid,), lam_f, dtype=torch.float64, device=h64.device),
            torch.tensor([lam_b], dtype=torch.float64, device=h64.device),
        ]
    )
    lhs = design.transpose(0, 1) @ design + torch.diag(reg_diag)
    sol = torch.linalg.solve(lhs, design.transpose(0, 1) @ y64)
    dw = sol[:d_hid, :].transpose(0, 1)
    db = sol[d_hid, :]
    return HeadEditSolution(
        delta_weight=dw.to(orig_dtype),
        delta_bias=db.to(orig_dtype),
        dual_gram_bytes=(d_hid + 1) * (d_hid + 1) * 8,
        feature_ridge_used=lam_f,
        bias_ridge_used=lam_b,
    )


def compute_nullspace_projector(
    h_protected: torch.Tensor,
    svd_tol: float = 1e-6,
) -> torch.Tensor:
    """Compute AlphaEdit orthogonal projector P_null onto ker(H_protected)."""
    h64 = h_protected.to(torch.float64)
    d_hid = int(h64.shape[1])
    eye = torch.eye(d_hid, dtype=torch.float64, device=h64.device)
    if h64.shape[0] == 0:
        return eye
    _, s_vals, vh = torch.linalg.svd(h64, full_matrices=False)
    if s_vals.numel() == 0:
        return eye
    thresh = max(svd_tol, float(s_vals[0].item()) * svd_tol)
    keep = int((s_vals > thresh).sum().item())
    v_prot = vh[:keep, :].transpose(0, 1)
    return eye - (v_prot @ v_prot.transpose(0, 1))


def solve_alphaedit_nullspace_update(
    h_target: torch.Tensor,
    delta_y_target: torch.Tensor,
    h_protected: torch.Tensor,
    ridge: float = 1e-2,
    svd_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve AlphaEdit nullspace-projected linear update DeltaW = M @ P_null.

    Guarantees DeltaW @ H_protected^T == 0 on all retained protected modes while
    fitting DeltaY_target along H_target @ P_null.
    """
    orig_dtype = h_target.dtype
    h_t64 = h_target.to(torch.float64)
    y_t64 = delta_y_target.to(torch.float64)
    p_null = compute_nullspace_projector(h_protected, svd_tol=svd_tol)

    h_proj = h_t64 @ p_null
    n_tgt = int(h_proj.shape[0])
    gram = h_proj @ h_proj.transpose(0, 1)
    reg = max(ridge, 1e-12) * torch.eye(n_tgt, dtype=torch.float64, device=h_t64.device)
    alpha = torch.linalg.solve(gram + reg, y_t64)
    delta_w = (alpha.transpose(0, 1) @ h_proj) @ p_null
    return delta_w.to(orig_dtype), p_null.to(orig_dtype)


def compile_balanced_lora_from_update(
    delta_w: torch.Tensor,
    rank: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile a local-frame update DeltaW into canonical balanced LoRA factors (B, A, s)."""
    return canonical_balanced_lora_factors(delta_w, rank=rank)
