"""Closed-form nonlinear SiLU seam stitching and 2-gram 2D-RoPE induction circuits.

Provides closed-form float64 Cholesky ridge plus damped alternating least-squares (ALS)
SwiGLU micro-expert seam layers alongside linear orthogonal Procrustes seam baselines,
with zero post-compilation weight gradient steps.

Also constructs analytical half-split 2D-RoPE relative-lag shift heads (Delta in {1, 2})
and low-frequency 2-gram (A, B) copy heads. Under rotary frequency omega_i =
theta**(-2*i/head_dim), a content match across distance Delta incurs exact planar phase
drift Delta * omega_i and inner-product attenuation cos(Delta * omega_i): for head_dim=64,
at i=20, Delta=511, theta=50000, cos(Delta * omega_20) is ~0.8304 (reaching ~0.999897 at
i=31), whereas at i=16, Delta=100, theta=100000, the phase drift is ~0.3162 rad
(cos ~0.9504). Placing 2-gram copy coordinates in upper plane indices (e.g. i >= 20)
keeps cos(Delta * omega_i) strictly positive across moderate context windows while
reserving high-frequency planes (i < 8) for sharp relative-lag shift kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .orthogonal_gauge_recovery import polar_orthogonal_factor


@dataclass(frozen=True)
class NonlinearSiluSeamResult:
    """Compiled SwiGLU micro-expert seam weights and stage-boundary fit errors."""

    gate_weight: Tensor
    up_weight: Tensor
    down_weight: Tensor
    updated_states: Tensor
    cholesky_rel_error: float
    als_rel_error: float


def _out_dtype(tensor: Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float64


def _rms_norm(x: Tensor, eps: float = 1e-5) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def fit_linear_procrustes_seam(
    source_states: Tensor,
    target_states: Tensor,
) -> tuple[Tensor, float]:
    """Closed-form orthogonal Procrustes seam R in O(d) and relative L2 error ||Y - X R||_F / ||Y||_F."""
    if (
        source_states.ndim != 2
        or source_states.shape != target_states.shape
        or source_states.shape[0] < 1
        or source_states.shape[1] < 1
    ):
        raise ValueError(
            "source_states and target_states must be matching non-empty 2D matrices"
        )
    if not bool(torch.isfinite(source_states).all()) or not bool(
        torch.isfinite(target_states).all()
    ):
        raise ValueError("Non-finite seam states")

    x = source_states.double()
    y = target_states.double()
    r_mat = polar_orthogonal_factor(x.T @ y)
    y_norm = max(float(torch.linalg.norm(y)), 1e-12)
    rel_err = float(torch.linalg.norm(y - x @ r_mat)) / y_norm
    return r_mat.to(_out_dtype(source_states)), rel_err


def fit_nonlinear_silu_seam(
    source_states: Tensor,
    target_states: Tensor,
    *,
    hidden_dim: int = 256,
    active_cols: int | None = None,
    ridge: float = 1e-2,
    als_iters: int = 2,
    als_up_ridge: float = 20.0,
    donor_gates: Tensor | None = None,
    donor_ups: Tensor | None = None,
    rms_eps: float = 1e-5,
    seed: int = 0,
) -> NonlinearSiluSeamResult:
    """Fit a closed-form Cholesky + damped ALS SwiGLU micro-expert seam layer.

    Maps source_states X toward target_states Y via X + (SiLU(RMSNorm(X) W_g^T) *
    (RMSNorm(X) W_u^T)) W_d^T while leaving inactive carrier/bus columns [active_cols:]
    untouched.
    """
    if (
        source_states.ndim != 2
        or source_states.shape != target_states.shape
        or source_states.shape[0] < 2
        or source_states.shape[1] < 2
    ):
        raise ValueError(
            "source_states and target_states must be matching (N >= 2, d >= 2) matrices"
        )
    if hidden_dim < 4 or ridge <= 0.0 or als_iters < 0 or als_up_ridge <= 0.0:
        raise ValueError("Invalid nonlinear seam hyperparameters")

    dtype = _out_dtype(source_states)
    device = source_states.device
    x = source_states.double()
    y = target_states.double()
    n_samples, d_model = x.shape
    sem_dim = d_model if active_cols is None else active_cols
    if not 1 <= sem_dim <= d_model:
        raise ValueError("active_cols must lie in [1, d_model]")

    delta = torch.zeros_like(x)
    delta[:, :sem_dim] = y[:, :sem_dim] - x[:, :sem_dim]
    y_eval = x + delta
    y_norm = max(float(torch.linalg.norm(y_eval[:, :sem_dim])), 1e-12)

    n_in = _rms_norm(x, eps=rms_eps)
    n_sem = n_in[:, :sem_dim]

    gen = torch.Generator(device="cpu").manual_seed(seed)
    wg = torch.zeros((hidden_dim, d_model), dtype=torch.float64, device=device)
    wu = torch.zeros((hidden_dim, d_model), dtype=torch.float64, device=device)

    n_anchor = min(hidden_dim // 3, n_samples)
    if n_anchor > 0:
        perm = torch.randperm(n_samples, generator=gen)[:n_anchor].to(device)
        anch = n_sem.index_select(0, perm)
        anch = anch / anch.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        wg[:n_anchor, :sem_dim] = anch * 0.5
        rand_u = torch.randn(
            (n_anchor, sem_dim), generator=gen, dtype=torch.float64
        ).to(device)
        wu[:n_anchor, :sem_dim] = (
            rand_u / rand_u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ) * 0.5

    cursor = n_anchor
    if donor_gates is not None and donor_ups is not None:
        if (
            donor_gates.ndim != 2
            or donor_gates.shape != donor_ups.shape
            or donor_gates.shape[1] < sem_dim
        ):
            raise ValueError("Invalid donor_gates or donor_ups shape")
        take = min(hidden_dim // 3, donor_gates.shape[0], hidden_dim - cursor)
        if take > 0:
            dg = donor_gates[:take, :sem_dim].double().to(device)
            du = donor_ups[:take, :sem_dim].double().to(device)
            wg[cursor : cursor + take, :sem_dim] = dg * 0.5
            wu[cursor : cursor + take, :sem_dim] = du * 0.5
            cursor += take

    while cursor < hidden_dim:
        block = min(sem_dim, hidden_dim - cursor)
        g_blk = polar_orthogonal_factor(
            torch.randn((sem_dim, sem_dim), generator=gen, dtype=torch.float64).to(
                device
            )
        )[:block]
        u_blk = polar_orthogonal_factor(
            torch.randn((sem_dim, sem_dim), generator=gen, dtype=torch.float64).to(
                device
            )
        )[:block]
        wg[cursor : cursor + block, :sem_dim] = g_blk * 0.4
        wu[cursor : cursor + block, :sem_dim] = u_blk * 0.4
        cursor += block

    wu_init_sem = wu[:, :sem_dim].clone()

    def solve_down(wg_cur: Tensor, wu_cur: Tensor) -> tuple[Tensor, Tensor]:
        phi_cur = F.silu(n_in @ wg_cur.T) * (n_in @ wu_cur.T)
        if n_samples <= hidden_dim:
            gram_k = phi_cur @ phi_cur.T
            scale = max(float(torch.trace(gram_k)) / float(n_samples), 1e-12)
            reg_k = gram_k + (ridge * scale) * torch.eye(
                n_samples, dtype=torch.float64, device=device
            )
            alpha = torch.linalg.solve(reg_k, delta[:, :sem_dim])
            wd_sem = alpha.T @ phi_cur
        else:
            gram_p = phi_cur.T @ phi_cur
            scale = max(float(torch.trace(gram_p)) / float(hidden_dim), 1e-12)
            reg_p = gram_p + (ridge * scale) * torch.eye(
                hidden_dim, dtype=torch.float64, device=device
            )
            wd_sem = torch.linalg.solve(reg_p, phi_cur.T @ delta[:, :sem_dim]).T
        wd_full = torch.zeros((d_model, hidden_dim), dtype=torch.float64, device=device)
        wd_full[:sem_dim, :] = wd_sem
        return wd_full, phi_cur

    wd, phi = solve_down(wg, wu)
    chol_err = (
        float(
            torch.linalg.norm(
                y_eval[:, :sem_dim] - (x[:, :sem_dim] + phi @ wd[:sem_dim].T)
            )
        )
        / y_norm
    )

    n_gram = n_sem.T @ n_sem
    n_scale = max(float(torch.trace(n_gram)) / float(sem_dim), 1e-12)
    reg_up = n_gram + (als_up_ridge * n_scale) * torch.eye(
        sem_dim, dtype=torch.float64, device=device
    )

    for _ in range(als_iters):
        gates = F.silu(n_in @ wg.T)
        resid_sem = delta[:, :sem_dim] - phi @ wd[:sem_dim].T
        wd_sem = wd[:sem_dim]
        wd_gram = wd_sem @ wd_sem.T
        wd_scale = max(float(torch.trace(wd_gram)) / float(sem_dim), 1e-12)
        reg_wd = wd_gram + (0.25 * wd_scale + 1e-6) * torch.eye(
            sem_dim, dtype=torch.float64, device=device
        )
        step_act = torch.linalg.solve(reg_wd, resid_sem.T).T @ wd_sem
        a_star = phi + 0.5 * step_act
        cur_up = n_in @ wu.T
        mu_gate = 0.25
        u_target = (gates * a_star + mu_gate * cur_up) / (gates * gates + mu_gate)

        rhs_up = (n_sem.T @ u_target) + (als_up_ridge * n_scale) * wu_init_sem.T
        wu_sem_next = torch.linalg.solve(reg_up, rhs_up).T
        wd_cand, phi_cand = solve_down(
            wg,
            torch.cat(
                (
                    wu_sem_next,
                    torch.zeros(
                        (hidden_dim, d_model - sem_dim),
                        dtype=torch.float64,
                        device=device,
                    ),
                ),
                dim=1,
            ),
        )
        cand_err = (
            float(
                torch.linalg.norm(
                    y_eval[:, :sem_dim]
                    - (x[:, :sem_dim] + phi_cand @ wd_cand[:sem_dim].T)
                )
            )
            / y_norm
        )
        cur_err = (
            float(
                torch.linalg.norm(
                    y_eval[:, :sem_dim] - (x[:, :sem_dim] + phi @ wd[:sem_dim].T)
                )
            )
            / y_norm
        )
        if cand_err <= cur_err:
            wu[:, :sem_dim] = wu_sem_next
            wu[:, sem_dim:] = 0.0
            wd, phi = wd_cand, phi_cand

    h_post = x + phi @ wd.T
    als_err = (
        float(torch.linalg.norm(y_eval[:, :sem_dim] - h_post[:, :sem_dim])) / y_norm
    )
    return NonlinearSiluSeamResult(
        gate_weight=wg.to(dtype),
        up_weight=wu.to(dtype),
        down_weight=wd.to(dtype),
        updated_states=h_post.to(dtype),
        cholesky_rel_error=chol_err,
        als_rel_error=als_err,
    )


def synthesize_bigram_rope_shift_heads(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    carrier_col: int,
    lexical_slice: slice,
    lag1_out_slice: slice,
    lag2_out_slice: slice,
    rope_theta: float = 50000.0,
    active_planes: int = 8,
    sharpness: float = 4.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Synthesize half-split 2D-RoPE relative-lag (Delta=1 and Delta=2) lexical shift heads.

    Uses multi-frequency rotary phase interference sum_i cos((t - s - Delta) * omega_i)
    over a constant carrier column so head 0 shifts lexical features by Delta=1 into
    lag1_out_slice and head_group 1 shifts lexical features by Delta=2 into lag2_out_slice.
    """
    if (
        d_model < 4
        or num_heads < 2
        or num_kv_heads < 2
        or num_heads % num_kv_heads != 0
        or head_dim < 4
        or head_dim % 2 != 0
    ):
        raise ValueError("Require at least 2 KV groups and even head_dim >= 4")
    if not 0 <= carrier_col < d_model:
        raise ValueError("carrier_col out of bounds")
    half = head_dim // 2
    if not 1 <= active_planes <= half or rope_theta <= 1.0 or sharpness <= 0.0:
        raise ValueError("Invalid active_planes, rope_theta or sharpness")

    lex_idx = range(*lexical_slice.indices(d_model))
    lag1_idx = range(*lag1_out_slice.indices(d_model))
    lag2_idx = range(*lag2_out_slice.indices(d_model))
    width = len(lex_idx)
    if (
        width < 1
        or width > head_dim
        or len(lag1_idx) != width
        or len(lag2_idx) != width
    ):
        raise ValueError(
            "Lexical and lag output slices must share identical width <= head_dim"
        )
    if (
        carrier_col in lag1_idx
        or carrier_col in lag2_idx
        or set(lag1_idx) & set(lag2_idx)
    ):
        raise ValueError("Lag output slices must be disjoint and exclude carrier_col")

    wq = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
    wk = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
    wv = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
    wo = torch.zeros((d_model, num_heads * head_dim), dtype=torch.float64)

    group_size = num_heads // num_kv_heads
    scale = math.sqrt(sharpness * math.sqrt(float(head_dim)) / float(active_planes))

    for group_id, lag, out_slice in (
        (0, 1.0, lag1_out_slice),
        (1, 2.0, lag2_out_slice),
    ):
        q_head = group_id * group_size
        q_base = q_head * head_dim
        kv_base = group_id * head_dim
        for plane in range(active_planes):
            omega = rope_theta ** (-2.0 * float(plane) / float(head_dim))
            angle = lag * omega
            # Half-split RoPE maps (x, y) at pos t to (x cos t*w - y sin t*w, x sin t*w + y cos t*w),
            # so q_rot(t) . k_rot(s) with k=(1, 0) and q=(cos(lag*w), -sin(lag*w)) equals cos((t - s - lag)*w).
            wk[kv_base + plane, carrier_col] = scale
            wq[q_base + plane, carrier_col] = scale * math.cos(angle)
            wq[q_base + half + plane, carrier_col] = -scale * math.sin(angle)

        eye_w = torch.eye(width, dtype=torch.float64)
        wv[kv_base : kv_base + width, lexical_slice] = eye_w
        wo[out_slice, q_base : q_base + width] = eye_w

    return wq, wk, wv, wo


def synthesize_bigram_rope_copy_head(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    current_lex_slice: slice,
    lag1_lex_slice: slice,
    lag2_lex_slice: slice,
    copy_out_slice: slice,
    low_freq_start_plane: int = 20,
    b_weight: float = 0.82,
    a_weight: float = 0.18,
    qk_gain: float = 12.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Synthesize a phase-coherent low-frequency 2-gram (A, B) 2D-RoPE induction copy head.

    Places 2-gram query (B_t, A_{t-1}) and historical key (B_{s-1}, A_{s-2}) coordinates
    exclusively in low-frequency half-split rotary planes i >= low_freq_start_plane,
    where relative distance Delta attenuates QK similarity by cos(Delta * theta**(-2*i/head_dim))
    (e.g. ~0.8304 at i=20, Delta=511, theta=50000; phase drift ~0.3162 rad at i=16,
    Delta=100, theta=100000), copying current_lex_slice[s] (token C_s following A_{s-2}, B_{s-1})
    into copy_out_slice.
    """
    if (
        d_model < 4
        or num_heads < 1
        or num_kv_heads < 1
        or num_heads % num_kv_heads != 0
        or head_dim < 4
        or head_dim % 2 != 0
    ):
        raise ValueError("Invalid GQA or head_dim configuration")
    half = head_dim // 2
    if not 0 <= low_freq_start_plane < half:
        raise ValueError("low_freq_start_plane must lie in [0, head_dim // 2)")
    if b_weight <= 0.0 or a_weight < 0.0 or qk_gain <= 0.0:
        raise ValueError("Invalid 2-gram induction weights or qk_gain")

    cur_idx = range(*current_lex_slice.indices(d_model))
    l1_idx = range(*lag1_lex_slice.indices(d_model))
    l2_idx = range(*lag2_lex_slice.indices(d_model))
    out_idx = range(*copy_out_slice.indices(d_model))
    lex_dim = len(cur_idx)
    avail_coords = 2 * (half - low_freq_start_plane)
    if (
        lex_dim < 1
        or len(l1_idx) != lex_dim
        or len(l2_idx) != lex_dim
        or len(out_idx) != lex_dim
        or 2 * lex_dim > avail_coords
        or lex_dim > head_dim
    ):
        raise ValueError(
            f"2 * lex_dim ({2 * lex_dim}) exceeds available low-frequency coordinates ({avail_coords})"
        )

    wq = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
    wk = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
    wv = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
    wo = torch.zeros((d_model, num_heads * head_dim), dtype=torch.float64)

    coord_slots: list[int] = []
    for plane in range(low_freq_start_plane, half):
        coord_slots.append(plane)
        coord_slots.append(half + plane)

    gain_b = math.sqrt(qk_gain * b_weight * math.sqrt(float(head_dim)))
    gain_a = math.sqrt(qk_gain * a_weight * math.sqrt(float(head_dim)))

    for j in range(lex_dim):
        slot_b = coord_slots[j]
        wq[slot_b, cur_idx[j]] = gain_b
        wk[slot_b, l1_idx[j]] = gain_b

        slot_a = coord_slots[lex_dim + j]
        wq[slot_a, l1_idx[j]] = gain_a
        wk[slot_a, l2_idx[j]] = gain_a

    eye_w = torch.eye(lex_dim, dtype=torch.float64)
    wv[:lex_dim, current_lex_slice] = eye_w
    wo[copy_out_slice, :lex_dim] = eye_w
    return wq, wk, wv, wo
