"""Orthogonal gauge recovery, equivariant Riemannian alignment and rectangular subspace audits.

Separates closed-form algebraic gauge recovery steps (shared-vocabulary generalized
Procrustes, tied-endpoint polar bridges and two-ended boundary-zipper transport) from
gradient-assisted Riemannian gauge alignment on O(d) via scalar-RMS tangent momentum
in so(d) (which evaluates Riemannian gradients during gauge alignment while taking zero
post-compilation weight gradient steps on assembled model weights). Also provides
rectangular Stiefel Procrustes similarity and transported operator verification across
mismatched hidden dimensions with explicit "UNVERIFIABLE" reporting on missing or
incomparable inputs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

AuditStatus = Literal["OK", "UNVERIFIABLE"]


@dataclass(frozen=True)
class EquivariantRiemannianGaugeState:
    """Left-trivialized so(d) momentum state with O(d)-equivariant scalar RMS variance."""

    step: int
    skew_momentum: Tensor
    mean_square_scalar: float


@dataclass(frozen=True)
class RectangularProcrustesAudit:
    """Rectangular Stiefel similarity s_rect(A, B) = ||A^T B||_* / (||A||_F ||B||_F) and coverage."""

    status: AuditStatus
    reason: str | None
    uncentered_similarity: float | None = None
    centered_similarity: float | None = None
    uncentered_energy_coverage: float | None = None
    centered_energy_coverage: float | None = None
    uncentered_projected_similarity: float | None = None
    centered_projected_similarity: float | None = None
    semantic_uncentered_similarity: float | None = None
    semantic_centered_similarity: float | None = None
    semantic_energy_share: float | None = None
    stiefel_frame: Tensor | None = None
    centered_stiefel_frame: Tensor | None = None


@dataclass(frozen=True)
class TransportedOperatorAudit:
    """Subspace-transported block operator comparison V_out^T M_c V_in against donor M_d."""

    status: AuditStatus
    reason: str | None
    projected_frobenius_cosine: float | None = None
    ambient_frobenius_cosine: float | None = None
    operator_energy_coverage: float | None = None
    transported_operator: Tensor | None = None


def _out_dtype(tensor: Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float64


def _np_qr_reduced_pos(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduced float64 QR in NumPy/OpenBLAS with deterministic nonnegative R diagonal."""
    q_arr, r_arr = np.linalg.qr(arr, mode="reduced")
    if r_arr.size == 0:
        return q_arr, r_arr
    diag = np.diag(r_arr)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    return (
        np.asarray(q_arr * signs[None, :], dtype=np.float64),
        np.asarray(r_arr * signs[:, None], dtype=np.float64),
    )


def _np_complete_orthonormal_cols(
    q_base: NDArray[np.float64], target_cols: int, seed: int = 1729
) -> NDArray[np.float64]:
    """Extend [n_rows, r_cur] orthonormal columns to [n_rows, target_cols] via reduced QR."""
    n_rows, r_cur = q_base.shape
    rem = target_cols - r_cur
    if rem <= 0:
        return np.asarray(q_base[:, :target_cols], dtype=np.float64)
    rng = np.random.default_rng(seed)
    fill = np.asarray(rng.standard_normal((n_rows, rem)), dtype=np.float64)
    if r_cur > 0:
        fill = fill - q_base @ (q_base.T @ fill)
        fill = fill - q_base @ (q_base.T @ fill)
    q_fill, _ = _np_qr_reduced_pos(fill)
    if r_cur > 0:
        q_fill = q_fill - q_base @ (q_base.T @ q_fill)
        q_fill, _ = _np_qr_reduced_pos(q_fill)
    return np.asarray(np.concatenate((q_base, q_fill), axis=1), dtype=np.float64)


def _np_svd_fallback(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Deterministic float64 SVD via reduced QR + symmetric eigh if dgesdd fails to converge."""
    rows, cols = arr.shape
    transposed = rows > cols
    work = arr.T if transposed else arr
    k_dim = work.shape[0]
    q_r, r_r = _np_qr_reduced_pos(work.T)
    small = r_r.T
    gram = 0.5 * (small @ small.T + (small @ small.T).T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    u_s = eigvecs[:, order]
    s_est = np.sqrt(np.maximum(eigvals[order], 0.0))
    tol = max(float(s_est[0]) if s_est.size > 0 else 0.0, 1.0) * 1e-12
    n_pos = int(np.sum(s_est > tol))
    if n_pos > 0:
        v_raw = (u_s[:, :n_pos].T @ small).T / s_est[:n_pos][None, :]
        v_pos, _ = _np_qr_reduced_pos(v_raw)
    else:
        v_pos = np.empty((k_dim, 0), dtype=np.float64)
    v_s = _np_complete_orthonormal_cols(v_pos, k_dim, seed=1729)
    diag_s = np.diag(u_s.T @ small @ v_s)
    v_s = v_s * np.where(diag_s >= 0.0, 1.0, -1.0)[None, :]
    s_vals = np.abs(diag_s)
    s_ord = np.argsort(s_vals)[::-1]
    u_s = np.asarray(u_s[:, s_ord], dtype=np.float64)
    v_cols = np.asarray(q_r @ v_s[:, s_ord], dtype=np.float64)
    s_out = np.asarray(s_vals[s_ord], dtype=np.float64)
    if transposed:
        return v_cols, s_out, np.asarray(u_s.T, dtype=np.float64)
    return u_s, s_out, np.asarray(v_cols.T, dtype=np.float64)


def _robust_svd_reduced(matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute reduced float64 SVD via NumPy/OpenBLAS LAPACK (avoiding Apple Accelerate torch dgesdd/qr bugs)."""
    m64 = matrix.double()
    rows, cols = int(m64.shape[0]), int(m64.shape[1])
    if rows == 0 or cols == 0:
        k_empty = min(rows, cols)
        return (
            torch.empty((rows, k_empty), dtype=torch.float64, device=m64.device),
            torch.empty((k_empty,), dtype=torch.float64, device=m64.device),
            torch.empty((k_empty, cols), dtype=torch.float64, device=m64.device),
        )
    arr = np.ascontiguousarray(m64.detach().cpu().numpy(), dtype=np.float64)
    try:
        u_np, s_np, vh_np = np.linalg.svd(arr, full_matrices=False)
    except np.linalg.LinAlgError:
        u_np, s_np, vh_np = _np_svd_fallback(arr)
    u_t = torch.from_numpy(np.ascontiguousarray(u_np)).to(
        device=m64.device, dtype=torch.float64
    )
    s_t = torch.clamp(
        torch.from_numpy(np.ascontiguousarray(s_np)).to(
            device=m64.device, dtype=torch.float64
        ),
        min=0.0,
    )
    vh_t = torch.from_numpy(np.ascontiguousarray(vh_np)).to(
        device=m64.device, dtype=torch.float64
    )
    return u_t, s_t, vh_t


def _robust_svdvals(matrix: Tensor) -> Tensor:
    """Compute float64 singular values via NumPy/OpenBLAS compute_uv=False."""
    m64 = matrix.double()
    rows, cols = int(m64.shape[0]), int(m64.shape[1])
    if rows == 0 or cols == 0:
        return torch.empty((0,), dtype=torch.float64, device=m64.device)
    arr = np.ascontiguousarray(m64.detach().cpu().numpy(), dtype=np.float64)
    try:
        s_np = np.linalg.svd(arr, compute_uv=False)
    except np.linalg.LinAlgError:
        _, s_np, _ = _np_svd_fallback(arr)
    return torch.clamp(
        torch.from_numpy(np.ascontiguousarray(s_np)).to(
            device=m64.device, dtype=torch.float64
        ),
        min=0.0,
    )


def polar_orthogonal_factor(matrix: Tensor) -> Tensor:
    """Closed-form nearest orthogonal matrix U V^T in O(d) via float64 SVD."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("Expected a non-empty square 2D matrix")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("Matrix contains non-finite entries")
    u, _, vh = _robust_svd_reduced(matrix)
    orth: Tensor = u @ vh
    return orth.to(_out_dtype(matrix))


def generalized_shared_vocab_procrustes(
    embeddings: Sequence[Tensor],
    *,
    weights: Sequence[float] | None = None,
    n_iters: int = 8,
) -> tuple[tuple[Tensor, ...], Tensor]:
    """Closed-form iterative generalized orthogonal Procrustes alignment on a shared vocabulary.

    Returns (gauges, canonical_barycenter) where each R_i in O(d) maps embeddings[i] @ R_i
    into a shared canonical residual frame.
    """
    if len(embeddings) < 2:
        raise ValueError(
            "Generalized Procrustes requires at least two embedding matrices"
        )
    if n_iters < 1:
        raise ValueError("n_iters must be at least 1")
    shape = embeddings[0].shape
    if len(shape) != 2 or shape[0] < shape[1] or shape[1] < 1:
        raise ValueError(
            "Expected 2D embedding matrices with vocab_size >= d_model >= 1"
        )
    for emb in embeddings:
        if emb.shape != shape or not bool(torch.isfinite(emb).all()):
            raise ValueError(
                "All embeddings must be finite and share identical (V, d) shape"
            )

    k = len(embeddings)
    if weights is None:
        w = [1.0 / k] * k
    else:
        if len(weights) != k or any(
            val <= 0.0 or not math.isfinite(val) for val in weights
        ):
            raise ValueError(
                "Weights must be finite, positive and match len(embeddings)"
            )
        total = sum(weights)
        w = [float(val) / total for val in weights]

    dtype = _out_dtype(embeddings[0])
    device = embeddings[0].device
    mats = [emb.double() for emb in embeddings]
    unit_mats: list[Tensor] = []
    for m in mats:
        frob = float(torch.linalg.norm(m))
        if frob <= 1e-12:
            raise ValueError("Embedding matrix has near-zero Frobenius norm")
        unit_mats.append(m / frob)

    ref = unit_mats[0].clone()
    gauges = [torch.eye(shape[1], dtype=torch.float64, device=device) for _ in range(k)]
    for _ in range(n_iters):
        bary = torch.zeros_like(ref)
        for idx, m_u in enumerate(unit_mats):
            r_idx = polar_orthogonal_factor(m_u.T @ ref)
            gauges[idx] = r_idx
            bary = bary + w[idx] * (m_u @ r_idx)
        ref_norm = float(torch.linalg.norm(bary))
        if ref_norm <= 1e-12:
            raise ValueError("Degenerate Procrustes barycenter")
        ref = bary / ref_norm

    # Fix an order-stable symmetric Gram eigenframe for the canonical barycenter.
    evals, evecs = torch.linalg.eigh(ref.T @ ref)
    _ = evals
    canonical_rot = polar_orthogonal_factor(evecs)
    final_gauges = tuple((g @ canonical_rot).to(dtype) for g in gauges)
    barycenter = torch.zeros_like(mats[0])
    for idx, m in enumerate(mats):
        barycenter = barycenter + w[idx] * (m @ gauges[idx] @ canonical_rot)
    return final_gauges, barycenter.to(dtype)


def recover_tied_endpoint_polar_gauge(
    scrambled_embedding: Tensor,
    scrambled_unembedding: Tensor,
    *,
    ridge: float = 1e-4,
) -> Tensor:
    """Closed-form polar bridge polar((E^T E + lambda I)^{-1} E^T L) between tied endpoints.

    When E_scr = E Q_0^T and L_scr = E Q_L^T share tied underlying token weights E,
    returns Q_0 Q_L^T in O(d).
    """
    if (
        scrambled_embedding.ndim != 2
        or scrambled_embedding.shape != scrambled_unembedding.shape
        or scrambled_embedding.shape[0] < scrambled_embedding.shape[1]
        or scrambled_embedding.shape[1] < 1
    ):
        raise ValueError(
            "Expected matching 2D (V, d) endpoint matrices with V >= d >= 1"
        )
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")
    e_mat = scrambled_embedding.double()
    l_mat = scrambled_unembedding.double()
    d = e_mat.shape[1]
    gram = e_mat.T @ e_mat
    scale = max(float(torch.trace(gram)) / float(d), 1e-12)
    reg = gram + (ridge * scale) * torch.eye(
        d, dtype=torch.float64, device=e_mat.device
    )
    bridge = torch.linalg.solve(reg, e_mat.T @ l_mat)
    return polar_orthogonal_factor(bridge).to(_out_dtype(scrambled_embedding))


def backward_boundary_zipper_gauges(
    layer_operators: Sequence[Tensor],
    start_gauge: Tensor,
    end_gauge: Tensor,
    *,
    reference_operators: Sequence[Tensor] | None = None,
) -> tuple[Tensor, ...]:
    """Closed-form two-ended boundary-zipper O(d) transport from boundary gauges (R_0, R_L).

    Given scrambled residual operators M_l = Q_{l+1} M_l^{ref} Q_l^T for l = 0..L-1,
    propagates forward from R_0 and backward from R_L and fuses interior estimates via
    depth-interpolated polar retraction.
    """
    depth = len(layer_operators)
    if depth < 1:
        raise ValueError("Expected at least one layer operator")
    d = start_gauge.shape[0]
    if start_gauge.shape != (d, d) or end_gauge.shape != (d, d):
        raise ValueError("Boundary gauges must be matching (d, d) matrices")
    for op in layer_operators:
        if op.shape != (d, d) or not bool(torch.isfinite(op).all()):
            raise ValueError("Every layer operator must be a finite (d, d) matrix")
    if reference_operators is not None:
        if len(reference_operators) != depth:
            raise ValueError("reference_operators must match len(layer_operators)")
        for ref in reference_operators:
            if ref.shape != (d, d) or not bool(torch.isfinite(ref).all()):
                raise ValueError(
                    "Every reference operator must be a finite (d, d) matrix"
                )

    dtype = _out_dtype(start_gauge)
    device = start_gauge.device
    r0 = polar_orthogonal_factor(start_gauge.double())
    r_end = polar_orthogonal_factor(end_gauge.double())
    ops = [op.double() for op in layer_operators]
    refs = (
        [ref.double() for ref in reference_operators]
        if reference_operators is not None
        else [torch.eye(d, dtype=torch.float64, device=device) for _ in range(depth)]
    )

    fwd: list[Tensor] = [r0]
    for idx in range(depth):
        fwd.append(polar_orthogonal_factor(ops[idx] @ fwd[idx] @ refs[idx].T))

    bwd: list[Tensor] = [r_end] * (depth + 1)
    for idx in range(depth - 1, -1, -1):
        bwd[idx] = polar_orthogonal_factor(ops[idx].T @ bwd[idx + 1] @ refs[idx])

    fused: list[Tensor] = [r0.to(dtype)]
    for idx in range(1, depth):
        alpha = float(idx) / float(depth)
        blend = (1.0 - alpha) * fwd[idx] + alpha * bwd[idx]
        fused.append(polar_orthogonal_factor(blend).to(dtype))
    fused.append(r_end.to(dtype))
    return tuple(fused)


def riemannian_scalar_rms_step(
    gauge: Tensor,
    euclidean_grad: Tensor,
    state: EquivariantRiemannianGaugeState | None = None,
    *,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-8,
) -> tuple[Tensor, EquivariantRiemannianGaugeState]:
    """Gradient-assisted O(d)-equivariant scalar-RMS Riemannian step on O(d).

    Uses a single scalar Frobenius mean-square normalizer in so(d) rather than
    coordinate-wise Adam second moments, preserving exact conjugation equivariance
    under arbitrary Haar orthogonal basis rotations during gauge alignment.
    """
    if (
        gauge.ndim != 2
        or gauge.shape[0] != gauge.shape[1]
        or gauge.shape != euclidean_grad.shape
    ):
        raise ValueError("gauge and euclidean_grad must be matching square 2D matrices")
    if lr <= 0.0 or not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0) or eps <= 0.0:
        raise ValueError("Invalid Riemannian optimizer hyperparameters")
    if not bool(torch.isfinite(gauge).all()) or not bool(
        torch.isfinite(euclidean_grad).all()
    ):
        raise ValueError("Non-finite gauge or gradient")

    r_cur = gauge.double()
    g_cur = euclidean_grad.double()
    d = r_cur.shape[0]

    # Left-trivialized Riemannian gradient in so(d): Omega = 0.5 * (R^T G - G^T R).
    r_t_g = r_cur.T @ g_cur
    omega = 0.5 * (r_t_g - r_t_g.T)

    if state is None:
        step_num = 1
        m_prev = torch.zeros_like(omega)
        v_prev = 0.0
    else:
        if state.skew_momentum.shape != (d, d):
            raise ValueError("State skew_momentum shape mismatch")
        step_num = state.step + 1
        m_prev = state.skew_momentum.double()
        v_prev = state.mean_square_scalar

    m_raw = beta1 * m_prev + (1.0 - beta1) * omega
    m_skew = 0.5 * (m_raw - m_raw.T)
    omega_ms = float(omega.square().mean())
    v_scalar = beta2 * v_prev + (1.0 - beta2) * omega_ms

    m_hat = m_skew / (1.0 - beta1**step_num)
    v_hat = v_scalar / (1.0 - beta2**step_num)
    delta = -lr * m_hat / (math.sqrt(max(v_hat, 0.0)) + eps)

    eye = torch.eye(d, dtype=torch.float64, device=r_cur.device)
    delta2 = delta @ delta
    delta3 = delta2 @ delta
    delta4 = delta2 @ delta2
    exp_approx = (
        eye + delta + 0.5 * delta2 + (1.0 / 6.0) * delta3 + (1.0 / 24.0) * delta4
    )
    r_next = polar_orthogonal_factor(r_cur @ exp_approx)

    out_dtype = _out_dtype(gauge)
    next_state = EquivariantRiemannianGaugeState(
        step=step_num,
        skew_momentum=m_skew.to(out_dtype),
        mean_square_scalar=v_scalar,
    )
    return r_next.to(out_dtype), next_state


def _s_rect_pair(
    mat_a: Tensor,
    mat_b: Tensor,
    *,
    compute_frame: bool = True,
) -> tuple[float, float, float, Tensor | None] | None:
    """Return (s_rect, energy_coverage, projected_s_rect, V) in float64 or None if degenerate.

    For mat_a in R^{N x d_c} and mat_b in R^{N x d_d}, computes the reduced SVD
    mat_a^T mat_b = U Sigma W^T with k = min(d_c, d_d), U in St(k, d_c), W in St(k, d_d),
    and partial isometry V = U W^T in R^{d_c x d_d} (V^T V = I_{d_d} when d_c >= d_d;
    V V^T = I_{d_c} when d_c < d_d). Projecting onto the rank-k matched subspace
    P_k = mat_a U (isometric to P = mat_a V = P_k W^T since W^T W = I_k) guarantees
    ||P||_F = ||P_k||_F, ||P^T mat_b||_* = ||P_k^T (mat_b W)||_* = ||mat_a^T mat_b||_*,
    and the exact identity s_rect == projected_s_rect * sqrt(energy_coverage) for all
    shapes (N, d_c) and (N, d_d).
    """
    na = float(torch.linalg.norm(mat_a))
    nb = float(torch.linalg.norm(mat_b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    rows, d_c = int(mat_a.shape[0]), int(mat_a.shape[1])
    d_d = int(mat_b.shape[1])
    k = min(d_c, d_d)
    if rows < k:
        # Factor wide inputs via reduced float64 QR in NumPy/OpenBLAS so the core SVD is
        # [rows, rows] rather than rank-deficient [d_c, d_d], while preserving exact Stiefel
        # completion on the (k - rows)-dimensional nullspace where mat_a and mat_b vanish.
        arr_a_t = np.ascontiguousarray(mat_a.T.detach().cpu().numpy(), dtype=np.float64)
        arr_b_t = np.ascontiguousarray(mat_b.T.detach().cpu().numpy(), dtype=np.float64)
        q_a_red, r_a = _np_qr_reduced_pos(arr_a_t)
        q_b_red, r_b = _np_qr_reduced_pos(arr_b_t)
        core = r_a @ r_b.T
        try:
            u_core, s_core, wh_core = np.linalg.svd(core, full_matrices=False)
        except np.linalg.LinAlgError:
            u_core, s_core, wh_core = _np_svd_fallback(core)
        s_core = np.maximum(s_core, 0.0)
        u_pos_np = np.asarray(q_a_red @ u_core, dtype=np.float64)
        u_pos = torch.from_numpy(np.ascontiguousarray(u_pos_np)).to(
            device=mat_a.device, dtype=torch.float64
        )
        if compute_frame:
            w_pos_np = np.asarray(q_b_red @ wh_core.T, dtype=np.float64)
            u_np = _np_complete_orthonormal_cols(u_pos_np, k, seed=1729)
            w_np = _np_complete_orthonormal_cols(w_pos_np, k, seed=1733)
            u = torch.from_numpy(np.ascontiguousarray(u_np)).to(
                device=mat_a.device, dtype=torch.float64
            )
            wh = torch.from_numpy(np.ascontiguousarray(w_np.T)).to(
                device=mat_a.device, dtype=torch.float64
            )
            v_frame: Tensor | None = u @ wh
        else:
            v_frame = None
        nuc = float(s_core.sum())
        proj_k = mat_a @ u_pos
    else:
        cross = mat_a.T @ mat_b
        u, svals, wh = _robust_svd_reduced(cross)
        v_frame = (u @ wh) if compute_frame else None
        nuc = float(svals.sum())
        proj_k = mat_a @ u
    s_rect = max(0.0, min(1.0, nuc / (na * nb)))
    # Project onto the k-dimensional orthonormal columns U in St(k, d_c); since W = wh^T
    # has orthonormal columns (W^T W = I_k), ||mat_a @ V||_F == ||mat_a @ U||_F and
    # ||(mat_a @ V)^T mat_b||_* == ||(mat_a @ U)^T (mat_b @ W)||_*.
    proj_norm = float(torch.linalg.norm(proj_k))
    coverage = max(0.0, min(1.0, (proj_norm * proj_norm) / (na * na)))
    if proj_norm <= 1e-12:
        proj_sim = 0.0
    else:
        proj_sim = max(0.0, min(1.0, nuc / (proj_norm * nb)))
    return s_rect, coverage, proj_sim, v_frame


def _resolve_semantic_slice(
    semantic_cols: int | slice | Sequence[int], width: int, device: torch.device
) -> Tensor | slice | None:
    if isinstance(semantic_cols, int):
        if not 1 <= semantic_cols <= width:
            return None
        return slice(0, semantic_cols)
    if isinstance(semantic_cols, slice):
        indices = range(*semantic_cols.indices(width))
        if len(indices) < 1:
            return None
        return semantic_cols
    idx_list = [int(i) for i in semantic_cols]
    if not idx_list or any(i < 0 or i >= width for i in idx_list):
        return None
    return torch.tensor(idx_list, dtype=torch.long, device=device)


def audit_rectangular_procrustes(
    candidate: Tensor | None,
    donor: Tensor | None,
    *,
    semantic_cols: int | slice | Sequence[int] | None = None,
    return_frames: bool = True,
) -> RectangularProcrustesAudit:
    """Verify rectangular Procrustes similarity s_rect(A, B) = ||A^T B||_* / (||A||_F ||B||_F).

    Reports both uncentered and row-centered similarity, candidate-to-donor Stiefel
    energy coverage ||A V||_F^2 / ||A||_F^2, projected subspace similarity and optional
    semantic-subspace scores. Missing, non-finite, zero-norm or row-mismatched inputs
    return status="UNVERIFIABLE" rather than a passing 0.0 score.
    """
    if candidate is None or donor is None:
        return RectangularProcrustesAudit(
            "UNVERIFIABLE", "Missing candidate or donor tensor"
        )
    if candidate.ndim != 2 or donor.ndim != 2:
        return RectangularProcrustesAudit("UNVERIFIABLE", "Inputs must be 2D matrices")
    if candidate.numel() == 0 or donor.numel() == 0:
        return RectangularProcrustesAudit("UNVERIFIABLE", "Empty matrix input")
    if candidate.shape[0] != donor.shape[0]:
        return RectangularProcrustesAudit(
            "UNVERIFIABLE",
            f"Shared row count mismatch: {candidate.shape[0]} vs {donor.shape[0]}",
        )
    if candidate.shape[0] < 2:
        return RectangularProcrustesAudit(
            "UNVERIFIABLE", "Centered audit requires at least 2 rows"
        )
    if not bool(torch.isfinite(candidate).all()) or not bool(
        torch.isfinite(donor).all()
    ):
        return RectangularProcrustesAudit("UNVERIFIABLE", "Non-finite matrix entries")

    a = candidate.double()
    b = donor.double()
    unc = _s_rect_pair(a, b, compute_frame=return_frames)
    if unc is None:
        return RectangularProcrustesAudit(
            "UNVERIFIABLE", "Zero Frobenius norm before centering"
        )
    a_c = a - a.mean(dim=0, keepdim=True)
    b_c = b - b.mean(dim=0, keepdim=True)
    cen = _s_rect_pair(a_c, b_c, compute_frame=return_frames)
    if cen is None:
        return RectangularProcrustesAudit(
            "UNVERIFIABLE", "Degenerate constant rows after centering"
        )

    sem_unc: float | None = None
    sem_cen: float | None = None
    sem_share: float | None = None
    if semantic_cols is not None:
        sel = _resolve_semantic_slice(semantic_cols, a.shape[1], a.device)
        if sel is None:
            return RectangularProcrustesAudit(
                "UNVERIFIABLE", "Invalid or out-of-bounds semantic_cols specification"
            )
        a_sem = a[:, sel] if isinstance(sel, slice) else a.index_select(1, sel)
        sem_u = _s_rect_pair(a_sem, b, compute_frame=False)
        sem_c = _s_rect_pair(
            a_sem - a_sem.mean(dim=0, keepdim=True), b_c, compute_frame=False
        )
        if sem_u is None or sem_c is None:
            return RectangularProcrustesAudit(
                "UNVERIFIABLE", "Degenerate semantic subspace slice"
            )
        sem_unc = sem_u[0]
        sem_cen = sem_c[0]
        total_e = float(a.square().sum())
        sem_share = max(
            0.0, min(1.0, float(a_sem.square().sum()) / max(total_e, 1e-24))
        )

    return RectangularProcrustesAudit(
        status="OK",
        reason=None,
        uncentered_similarity=unc[0],
        centered_similarity=cen[0],
        uncentered_energy_coverage=unc[1],
        centered_energy_coverage=cen[1],
        uncentered_projected_similarity=unc[2],
        centered_projected_similarity=cen[2],
        semantic_uncentered_similarity=sem_unc,
        semantic_centered_similarity=sem_cen,
        semantic_energy_share=sem_share,
        stiefel_frame=unc[3],
        centered_stiefel_frame=cen[3],
    )


def _is_valid_stiefel_frame(frame: Tensor, *, tol: float = 1e-3) -> bool:
    """Verify non-zero partial-isometry Stiefel frame (V^T V = I_{cols} if rows >= cols else V V^T = I_{rows})."""
    if frame.ndim != 2 or min(frame.shape) < 1:
        return False
    f64 = frame.double()
    if not bool(torch.isfinite(f64).all()):
        return False
    if float(torch.linalg.norm(f64)) <= 1e-12:
        return False
    rows, cols = int(f64.shape[0]), int(f64.shape[1])
    if rows >= cols:
        gram = f64.T @ f64
        eye = torch.eye(cols, dtype=torch.float64, device=f64.device)
    else:
        gram = f64 @ f64.T
        eye = torch.eye(rows, dtype=torch.float64, device=f64.device)
    return float(torch.linalg.norm(gram - eye)) <= tol


def compare_transported_operator(
    candidate_op: Tensor | None,
    donor_op: Tensor | None,
    v_in: Tensor | None,
    v_out: Tensor | None = None,
) -> TransportedOperatorAudit:
    """Compare candidate block operator M_c against donor M_d via V_out^T M_c V_in.

    Returns status="UNVERIFIABLE" whenever any input is missing, non-finite, zero-norm,
    non-orthonormal (||V||_F == 0 or Stiefel Gram drift > 1e-3), or dimensionally incompatible.
    """
    v_left = v_in if v_out is None else v_out
    if candidate_op is None or donor_op is None or v_in is None or v_left is None:
        return TransportedOperatorAudit(
            "UNVERIFIABLE", "Missing operator or Stiefel frame"
        )
    if (
        candidate_op.ndim != 2
        or donor_op.ndim != 2
        or v_in.ndim != 2
        or v_left.ndim != 2
    ):
        return TransportedOperatorAudit(
            "UNVERIFIABLE", "Operators and frames must be 2D"
        )
    if (
        v_left.shape[0] != candidate_op.shape[0]
        or v_in.shape[0] != candidate_op.shape[1]
        or v_left.shape[1] != donor_op.shape[0]
        or v_in.shape[1] != donor_op.shape[1]
    ):
        return TransportedOperatorAudit(
            "UNVERIFIABLE", "Incompatible shapes for V_out^T M_c V_in vs M_d"
        )
    if not all(
        bool(torch.isfinite(x).all()) for x in (candidate_op, donor_op, v_in, v_left)
    ):
        return TransportedOperatorAudit(
            "UNVERIFIABLE", "Non-finite operator or frame entries"
        )
    if not _is_valid_stiefel_frame(v_in) or not _is_valid_stiefel_frame(v_left):
        return TransportedOperatorAudit(
            "UNVERIFIABLE",
            "Zero-norm or non-orthonormal Stiefel transport frame",
        )

    mc = candidate_op.double()
    md = donor_op.double()
    vi = v_in.double()
    vo = v_left.double()
    norm_mc = float(torch.linalg.norm(mc))
    norm_md = float(torch.linalg.norm(md))
    if norm_mc <= 1e-12 or norm_md <= 1e-12:
        return TransportedOperatorAudit("UNVERIFIABLE", "Zero Frobenius norm operator")

    transported = vo.T @ mc @ vi
    norm_tr = float(torch.linalg.norm(transported))
    if norm_tr <= 1e-12:
        return TransportedOperatorAudit(
            "UNVERIFIABLE", "Transported operator vanished in projected subspace"
        )
    coverage = max(0.0, min(1.0, (norm_tr * norm_tr) / (norm_mc * norm_mc)))
    inner = abs(float((transported * md).sum()))
    ambient_cos = max(0.0, min(1.0, inner / (norm_mc * norm_md)))
    proj_cos = max(0.0, min(1.0, inner / (norm_tr * norm_md)))
    return TransportedOperatorAudit(
        status="OK",
        reason=None,
        projected_frobenius_cosine=proj_cos,
        ambient_frobenius_cosine=ambient_cos,
        operator_energy_coverage=coverage,
        transported_operator=transported,
    )
