"""Closed-loop progressive residual block boosting and Hungarian SwiGLU neuron fusion.

All operators in this module are closed-form algebraic or combinatorial solvers
(float64 covariance-weighted Cholesky ridge, Hungarian linear_sum_assignment neuron
alignment, clipped scalar ALS gain calibration and orthogonal rotary plane partitioning)
operating with zero post-compilation weight gradient steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class ResidualBoostResult:
    """Closed-loop residual sublayer readout fit and running hidden-state diagnostic."""

    readout_weight: Tensor
    updated_hidden: Tensor
    pre_boost_rel_error: float
    post_boost_rel_error: float
    applied_gain: float


def _out_dtype(tensor: Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float64


def solve_covariance_weighted_cholesky_ridge(
    features: Tensor,
    targets: Tensor,
    *,
    ridge: float = 1e-2,
    sample_weights: Tensor | None = None,
    prior_weight: Tensor | None = None,
) -> Tensor:
    """Solve W in R^{d_out x d_in} minimizing weighted ||X W^T - Y||_F^2 + lambda ||W - W_0||_F^2.

    Uses float64 trace-scaled Cholesky factorization over the empirical feature
    covariance (OBS/probe-importance weighted Gram matrix).
    """
    if features.ndim != 2 or targets.ndim != 2 or features.shape[0] != targets.shape[0]:
        raise ValueError("features and targets must be 2D with matching sample count")
    if features.shape[0] < 1 or features.shape[1] < 1 or targets.shape[1] < 1:
        raise ValueError("features and targets must be non-empty")
    if ridge <= 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and strictly positive")
    if not bool(torch.isfinite(features).all()) or not bool(
        torch.isfinite(targets).all()
    ):
        raise ValueError("Non-finite features or targets")

    n_samples, d_in = features.shape
    d_out = targets.shape[1]
    x = features.double()
    y = targets.double()

    if sample_weights is not None:
        if sample_weights.shape != (n_samples,) or not bool(
            torch.isfinite(sample_weights).all()
        ):
            raise ValueError(
                "sample_weights must be a finite 1D vector of length n_samples"
            )
        w = sample_weights.double()
        if bool((w <= 0.0).any()):
            raise ValueError("sample_weights must be strictly positive")
        w = w * (float(n_samples) / float(w.sum()))
        xw = x * w.unsqueeze(1)
    else:
        xw = x

    if prior_weight is not None:
        if prior_weight.shape != (d_out, d_in) or not bool(
            torch.isfinite(prior_weight).all()
        ):
            raise ValueError("prior_weight must be finite with shape (d_out, d_in)")
        w0 = prior_weight.double()
    else:
        w0 = None

    gram = x.T @ xw
    mean_diag = max(float(torch.trace(gram)) / float(d_in), 1e-12)
    lam = ridge * mean_diag
    eye = torch.eye(d_in, dtype=torch.float64, device=x.device)
    rhs = xw.T @ y
    if w0 is not None:
        rhs = rhs + lam * w0.T

    reg = gram + lam * eye
    chol, info = torch.linalg.cholesky_ex(reg)
    if int(info.item()) != 0:
        reg = gram + (lam + 1e-6 * mean_diag) * eye
        sol: Tensor = torch.linalg.solve(reg, rhs)
    else:
        sol = torch.cholesky_solve(rhs, chol)
    return sol.T.contiguous().to(_out_dtype(features))


def match_and_fuse_swiglu_neurons(
    reference_gate: Tensor,
    reference_up: Tensor,
    reference_down: Tensor,
    donor_gate: Tensor,
    donor_up: Tensor,
    donor_down: Tensor,
    probe_inputs: Tensor,
    *,
    blend: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Align donor SwiGLU hidden neurons to reference via Hungarian assignment and fuse.

    Matches neurons by maximizing joint post-SiLU activation correlation times down_proj
    column cosine similarity (which is invariant to the (up_j, down_j) -> (-up_j, -down_j)
    SwiGLU sign gauge), resolves any negative sign flips before convex blending, and
    returns (fused_gate, fused_up, fused_down, permutation).
    """
    from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

    if reference_gate.ndim != 2 or probe_inputs.ndim != 2:
        raise ValueError("Expected 2D SwiGLU matrices and 2D probe_inputs")
    hidden, d_model = reference_gate.shape
    if (
        reference_up.shape != (hidden, d_model)
        or reference_down.shape != (d_model, hidden)
        or donor_gate.shape != (hidden, d_model)
        or donor_up.shape != (hidden, d_model)
        or donor_down.shape != (d_model, hidden)
        or probe_inputs.shape[1] != d_model
        or probe_inputs.shape[0] < 1
    ):
        raise ValueError("Inconsistent SwiGLU or probe_inputs dimensions")
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must lie in [0.0, 1.0]")

    dtype = _out_dtype(reference_gate)
    rg, ru, rd = reference_gate.double(), reference_up.double(), reference_down.double()
    dg, du, dd = donor_gate.double(), donor_up.double(), donor_down.double()
    x = probe_inputs.double()

    act_ref = F.silu(x @ rg.T) * (x @ ru.T)
    act_don = F.silu(x @ dg.T) * (x @ du.T)
    act_ref_u = act_ref / act_ref.norm(dim=0, keepdim=True).clamp_min(1e-12)
    act_don_u = act_don / act_don.norm(dim=0, keepdim=True).clamp_min(1e-12)
    act_corr = act_ref_u.T @ act_don_u

    rd_u = rd / rd.norm(dim=0, keepdim=True).clamp_min(1e-12)
    dd_u = dd / dd.norm(dim=0, keepdim=True).clamp_min(1e-12)
    down_cos = rd_u.T @ dd_u

    # Joint similarity is invariant to simultaneous sign flips on (up_j, down_j).
    joint_score = 0.7 * (act_corr * down_cos) + 0.3 * (
        (rg / rg.norm(dim=1, keepdim=True).clamp_min(1e-12))
        @ (dg / dg.norm(dim=1, keepdim=True).clamp_min(1e-12)).T
    )
    _, col_ind = linear_sum_assignment((-joint_score).detach().cpu().numpy())
    perm = torch.as_tensor(col_ind, dtype=torch.long, device=rg.device)

    dg_perm = dg.index_select(0, perm)
    du_perm = du.index_select(0, perm)
    dd_perm = dd.index_select(1, perm)

    matched_down_cos = (rd_u * dd_u.index_select(1, perm)).sum(dim=0)
    matched_act_corr = (act_ref_u * act_don_u.index_select(1, perm)).sum(dim=0)
    signs = torch.where(
        (matched_down_cos + matched_act_corr) < 0.0,
        torch.full((hidden,), -1.0, dtype=torch.float64, device=rg.device),
        torch.ones(hidden, dtype=torch.float64, device=rg.device),
    )
    du_aligned = du_perm * signs.unsqueeze(1)
    dd_aligned = dd_perm * signs.unsqueeze(0)

    w_ref = 1.0 - blend
    fused_gate = (w_ref * rg + blend * dg_perm).to(dtype)
    fused_up = (w_ref * ru + blend * du_aligned).to(dtype)
    fused_down = (w_ref * rd + blend * dd_aligned).to(dtype)
    return fused_gate, fused_up, fused_down, perm


def boost_residual_sublayer_closed_loop(
    live_student_inputs: Tensor,
    sublayer_features: Tensor,
    teacher_target_states: Tensor,
    *,
    ridge: float = 1e-2,
    sample_weights: Tensor | None = None,
    step_shrinkage: float = 1.0,
    max_gain_clip: float = 2.5,
) -> ResidualBoostResult:
    """Fit a closed-loop residual sublayer readout on live running student hidden states."""
    if (
        live_student_inputs.ndim != 2
        or sublayer_features.ndim != 2
        or teacher_target_states.ndim != 2
        or live_student_inputs.shape != teacher_target_states.shape
        or live_student_inputs.shape[0] != sublayer_features.shape[0]
    ):
        raise ValueError("Incompatible shapes for closed-loop residual boosting")
    if not (0.0 < step_shrinkage <= 1.0) or max_gain_clip <= 0.0:
        raise ValueError("Invalid step_shrinkage or max_gain_clip")

    dtype = _out_dtype(live_student_inputs)
    h_cur = live_student_inputs.double()
    phi = sublayer_features.double()
    h_tgt = teacher_target_states.double()

    raw_gap = h_tgt - h_cur
    tgt_norm = max(float(torch.linalg.norm(h_tgt)), 1e-12)
    pre_err = float(torch.linalg.norm(raw_gap)) / tgt_norm

    desired_delta = step_shrinkage * raw_gap
    w_base = solve_covariance_weighted_cholesky_ridge(
        phi, desired_delta, ridge=ridge, sample_weights=sample_weights
    ).double()
    pred_delta = phi @ w_base.T
    denom = float(pred_delta.square().sum())
    if denom <= 1e-18:
        gain = 0.0
    else:
        numer = float((pred_delta * desired_delta).sum())
        gain = max(0.0, min(max_gain_clip, numer / denom))

    w_final = gain * w_base
    h_next = h_cur + gain * pred_delta
    post_err = float(torch.linalg.norm(h_tgt - h_next)) / tgt_norm
    return ResidualBoostResult(
        readout_weight=w_final.to(dtype),
        updated_hidden=h_next.to(dtype),
        pre_boost_rel_error=pre_err,
        post_boost_rel_error=post_err,
        applied_gain=gain,
    )


def project_rope_frequencies_orthogonal(
    head_dim: int,
    target_theta: float,
    donor_thetas: Sequence[float],
) -> tuple[Tensor, ...]:
    """Partition target half-split 2D rotary planes across donors without plane collisions.

    Returns K partial-isometry matrices P_k in R^{head_dim x head_dim} such that
    P_j^T P_k = 0 for j != k (disjoint target rotary plane subspaces), sum_k P_k P_k^T = I,
    and each P_k maps a donor's closest log-frequency 2D rotary planes onto its assigned
    target planes.
    """
    from scipy.optimize import linear_sum_assignment

    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    if target_theta <= 1.0 or not donor_thetas or any(t <= 1.0 for t in donor_thetas):
        raise ValueError("All rotary theta bases must exceed 1.0")

    n_planes = head_dim // 2
    half = n_planes
    k_donors = len(donor_thetas)
    if k_donors > n_planes:
        raise ValueError("Number of donors cannot exceed number of 2D rotary planes")

    plane_idx = torch.arange(n_planes, dtype=torch.float64)
    target_log_freq = -(2.0 * plane_idx / float(head_dim)) * math.log(target_theta)
    donor_log_freqs = [
        -(2.0 * plane_idx / float(head_dim)) * math.log(theta) for theta in donor_thetas
    ]

    projectors = [
        torch.zeros((head_dim, head_dim), dtype=torch.float64) for _ in range(k_donors)
    ]
    for k_idx in range(k_donors):
        tgt_slots = list(range(k_idx, n_planes, k_donors))
        if not tgt_slots:
            continue
        cost = torch.abs(
            target_log_freq[tgt_slots].unsqueeze(1)
            - donor_log_freqs[k_idx].unsqueeze(0)
        )
        row_ind, col_ind = linear_sum_assignment(cost.numpy())
        p_mat = projectors[k_idx]
        for r_pos, d_plane in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            t_plane = tgt_slots[r_pos]
            p_mat[t_plane, d_plane] = 1.0
            p_mat[half + t_plane, half + d_plane] = 1.0

    return tuple(projectors)
