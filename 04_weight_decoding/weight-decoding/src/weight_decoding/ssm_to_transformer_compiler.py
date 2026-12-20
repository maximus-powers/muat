"""Cross-species SSM-to-Transformer trajectory and attention kernel compilation primitives.

Provides 1:1 and block-grouped residual-stream layer-delta decomposition, long-horizon
(1024-lag) half-split rotary Fourier SVD attention kernel synthesis from discrete-time
state-space decay spectra and selective bilinear interactions, covariance-regularized
Bayesian Cholesky ridge projection fitting for attention output and MLP down projections,
cross-shape rectangular singular-value spectrum diagnostics with explicit "UNVERIFIABLE"
reporting on missing or incompatible inputs, and optional phase-preserving soft-teacher
KL calibration that freezes rotary query/key biases at zero drift.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from .orthogonal_gauge_recovery import _robust_svd_reduced, _robust_svdvals

SpectrumAuditStatus = Literal["OK", "UNVERIFIABLE"]


@dataclass(frozen=True)
class LayerDeltaDecomposition:
    """1:1 or block-grouped residual increment decomposition across an SSM trajectory."""

    student_layer_count: int
    blocks_per_layer: int
    is_one_to_one: bool
    target_deltas: tuple[Tensor, ...]
    delta_norms: tuple[float, ...]
    state_cosines: tuple[float, ...]
    delta_r2_scores: tuple[float, ...]


@dataclass(frozen=True)
class RotaryAttentionKernel:
    """Synthesized half-split rotary Q/K weights and biases from an SSM mixer block."""

    q_weight: Tensor
    q_bias: Tensor
    k_weight: Tensor
    k_bias: Tensor
    decay_rates: tuple[float, ...]
    selective_singular_values: Tensor
    head_roles: tuple[str, ...]


@dataclass(frozen=True)
class BayesianProjectionFit:
    """Covariance-regularized Bayesian Cholesky ridge fit for o_proj or down_proj."""

    weight: Tensor
    bias: Tensor
    effective_ridge: float
    explained_variance_r2: float
    prior_distance_frobenius: float


@dataclass(frozen=True)
class RectangularSpectrumDiagnostic:
    """Cross-shape singular-value spectrum summary for rectangular matrix pairs."""

    status: SpectrumAuditStatus
    reason: str | None
    candidate_shape: tuple[int, int] | None = None
    reference_shape: tuple[int, int] | None = None
    uncentered_singular_values: tuple[float, ...] | None = None
    centered_singular_values: tuple[float, ...] | None = None
    uncentered_nuclear_similarity: float | None = None
    centered_nuclear_similarity: float | None = None
    uncentered_top_singular_value: float | None = None
    centered_top_singular_value: float | None = None
    uncentered_effective_rank: float | None = None
    centered_effective_rank: float | None = None


@dataclass(frozen=True)
class PhasePreservingKLCalibrationResult:
    """Soft-teacher KL calibration output with verified zero rotary Q/K bias drift."""

    updated_o_weight: Tensor
    updated_down_weight: Tensor
    updated_lm_norm_weight: Tensor
    q_bias: Tensor
    k_bias: Tensor
    max_rotary_bias_drift: float
    initial_objective: float
    final_objective: float
    steps_executed: int


def _out_dtype(tensor: Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float64


def decompose_ssm_layer_deltas(
    ssm_trajectory: Sequence[Tensor],
    *,
    student_trajectory: Sequence[Tensor] | None = None,
    blocks_per_layer: int = 1,
) -> LayerDeltaDecomposition:
    """Decompose an SSM residual stream into 1:1 or grouped Transformer layer targets.

    Given SSM states (h_0, h_1, ..., h_M) where M is divisible by blocks_per_layer,
    computes target residual increments Delta_l = h_{(l+1)*g} - s_l where s_l is the
    running student state (or h_{l*g} in teacher-forced decomposition). When
    student_trajectory has length L + 1, evaluates realized student increments
    (s_{l+1} - s_l) against Delta_l.
    """
    if blocks_per_layer < 1:
        raise ValueError("blocks_per_layer must be at least 1")
    if len(ssm_trajectory) < 1 + blocks_per_layer:
        raise ValueError("ssm_trajectory must contain h_0 and at least one layer group")
    m_blocks = len(ssm_trajectory) - 1
    if m_blocks % blocks_per_layer != 0:
        raise ValueError("SSM block count must be divisible by blocks_per_layer")

    shape = ssm_trajectory[0].shape
    if len(shape) < 2 or shape[-1] < 1:
        raise ValueError("Expected trajectory tensors with shape (..., d_model)")
    for state in ssm_trajectory:
        if state.shape != shape or not bool(torch.isfinite(state).all()):
            raise ValueError(
                "All ssm_trajectory tensors must be finite and share shape"
            )

    n_layers = m_blocks // blocks_per_layer
    if student_trajectory is not None:
        if len(student_trajectory) not in (n_layers, n_layers + 1):
            raise ValueError("student_trajectory must have length L or L + 1")
        for state in student_trajectory:
            if state.shape != shape or not bool(torch.isfinite(state).all()):
                raise ValueError(
                    "All student_trajectory tensors must be finite and match shape"
                )

    dtype = _out_dtype(ssm_trajectory[0])
    d_model = shape[-1]
    deltas: list[Tensor] = []
    norms: list[float] = []
    cosines: list[float] = []
    r2_scores: list[float] = []

    has_realized_next = (
        student_trajectory is not None and len(student_trajectory) == n_layers + 1
    )
    for l_idx in range(n_layers):
        m_start = l_idx * blocks_per_layer
        m_end = m_start + blocks_per_layer
        h_target_next = ssm_trajectory[m_end].double().reshape(-1, d_model)
        s_curr = (
            student_trajectory[l_idx].double().reshape(-1, d_model)
            if student_trajectory is not None
            else ssm_trajectory[m_start].double().reshape(-1, d_model)
        )
        delta = h_target_next - s_curr
        d_norm = float(torch.linalg.norm(delta))
        deltas.append(delta.reshape(shape).to(dtype))
        norms.append(d_norm)

        if has_realized_next and student_trajectory is not None:
            s_next = student_trajectory[l_idx + 1].double().reshape(-1, d_model)
            realized = s_next - s_curr
            err = float(torch.linalg.norm(delta - realized))
            r2 = 1.0 - (err / max(d_norm, 1e-12)) ** 2
            cos = float(F.cosine_similarity(h_target_next, s_next, dim=-1).mean())
        else:
            r2 = 1.0
            cos = float(F.cosine_similarity(h_target_next, s_curr, dim=-1).mean())
        r2_scores.append(r2)
        cosines.append(cos)

    return LayerDeltaDecomposition(
        student_layer_count=n_layers,
        blocks_per_layer=blocks_per_layer,
        is_one_to_one=(blocks_per_layer == 1),
        target_deltas=tuple(deltas),
        delta_norms=tuple(norms),
        state_cosines=tuple(cosines),
        delta_r2_scores=tuple(r2_scores),
    )


def fit_long_horizon_rope_fourier_bias(
    target_relative_logits: Tensor,
    *,
    lag_weights: Tensor | None = None,
    head_dim: int = 64,
    n_pos_pairs: int = 20,
    rope_theta: float = 10000.0,
    ridge: float = 1.5e-2,
) -> tuple[Tensor, Tensor]:
    """Fit half-split 2D-RoPE biases (b_q, b_k) matching a relative-lag logit kernel.

    Solves a weighted Fourier ridge regression on fast rotary plane frequencies
    [0, n_pos_pairs) over horizons up to 1024+ tokens so that the inner product
    <RoPE(b_q, t), RoPE(b_k, t - delta)> / sqrt(head_dim) reproduces
    target_relative_logits[delta] shift-invariantly.
    """
    if target_relative_logits.ndim != 1 or target_relative_logits.numel() < 2:
        raise ValueError("target_relative_logits must be a 1D tensor of length >= 2")
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    half = head_dim // 2
    if not (1 <= n_pos_pairs <= half):
        raise ValueError("n_pos_pairs must lie in [1, head_dim // 2]")
    if rope_theta <= 1.0 or ridge <= 0.0 or not math.isfinite(ridge):
        raise ValueError("Invalid rope_theta or ridge penalty")
    if not bool(torch.isfinite(target_relative_logits).all()):
        raise ValueError("target_relative_logits contains non-finite values")

    max_lag = int(target_relative_logits.numel())
    device = target_relative_logits.device
    dtype = _out_dtype(target_relative_logits)

    if lag_weights is None:
        w = torch.ones(max_lag, dtype=torch.float64, device=device)
        w[0] = 8.0
        if max_lag > 1:
            w[1 : min(8, max_lag)] = 4.0
        if max_lag > 8:
            w[8 : min(32, max_lag)] = 2.0
    else:
        if lag_weights.shape != (max_lag,) or not bool(
            torch.isfinite(lag_weights).all()
        ):
            raise ValueError("lag_weights must be finite and match target length")
        if bool((lag_weights <= 0.0).any()):
            raise ValueError("lag_weights must be strictly positive")
        w = lag_weights.double()

    lags = torch.arange(max_lag, dtype=torch.float64, device=device)
    plane_idx = torch.arange(0, head_dim, 2, dtype=torch.float64, device=device)
    inv_freq = 1.0 / (rope_theta ** (plane_idx / float(head_dim)))
    freqs = inv_freq[:n_pos_pairs]

    angles = lags.unsqueeze(1) * freqs.unsqueeze(0)
    phi = torch.cat((torch.cos(angles), torch.sin(angles)), dim=1)

    w_sqrt = w.clamp_min(1e-8).sqrt()
    phi_w = phi * w_sqrt.unsqueeze(1)
    tgt_w = target_relative_logits.double() * w_sqrt

    gram = phi_w.T @ phi_w + ridge * torch.eye(
        2 * n_pos_pairs, dtype=torch.float64, device=device
    )
    coef = torch.linalg.solve(gram, phi_w.T @ tgt_w)

    scale = math.sqrt(float(head_dim))
    c_j = coef[:n_pos_pairs] * scale
    s_j = coef[n_pos_pairs:] * scale

    bq = torch.zeros(head_dim, dtype=torch.float64, device=device)
    bk = torch.zeros(head_dim, dtype=torch.float64, device=device)
    mag = (c_j.square() + s_j.square()).pow(0.25) + 1e-6
    bk[:n_pos_pairs] = mag
    bq[:n_pos_pairs] = c_j / mag
    bq[half : half + n_pos_pairs] = -s_j / mag
    return bq.to(dtype), bk.to(dtype)


def extract_selective_ssm_qk_svd(
    in_proj_x_weight: Tensor,
    conv1d_weight: Tensor,
    x_proj_weight: Tensor,
    *,
    dt_rank: int,
    ssm_state_size: int,
    content_pairs: int = 12,
    conv_gain_scale: float = 0.6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Factor Mamba's selective C_t^T B_s bilinear map via float64 SVD into Q/K content rows."""
    if in_proj_x_weight.ndim != 2 or x_proj_weight.ndim != 2:
        raise ValueError("in_proj_x_weight and x_proj_weight must be 2D")
    d_inner, d_model = in_proj_x_weight.shape
    if dt_rank < 1 or ssm_state_size < 1 or content_pairs < 1:
        raise ValueError("dt_rank, ssm_state_size and content_pairs must be >= 1")
    if x_proj_weight.shape != (dt_rank + 2 * ssm_state_size, d_inner):
        raise ValueError(
            "x_proj_weight must have shape (dt_rank + 2 * ssm_state_size, d_inner)"
        )
    if conv1d_weight.ndim == 3:
        if conv1d_weight.shape[0] != d_inner or conv1d_weight.shape[1] != 1:
            raise ValueError("3D conv1d_weight must have shape (d_inner, 1, kernel)")
        conv_2d = conv1d_weight.squeeze(1)
    elif conv1d_weight.ndim == 2 and conv1d_weight.shape[0] == d_inner:
        conv_2d = conv1d_weight
    else:
        raise ValueError(
            "conv1d_weight must have shape (d_inner, 1, k) or (d_inner, k)"
        )
    if not all(
        bool(torch.isfinite(t).all())
        for t in (in_proj_x_weight, conv_2d, x_proj_weight)
    ):
        raise ValueError("Non-finite selective SSM projection weights")

    dtype = _out_dtype(in_proj_x_weight)
    device = in_proj_x_weight.device
    w_in_x = in_proj_x_weight.double()
    w_conv_gain = conv_2d.double().sum(dim=-1)
    eff_x = (conv_gain_scale * w_conv_gain).unsqueeze(1) * w_in_x

    x_pw = x_proj_weight.double()
    w_b = x_pw[dt_rank : dt_rank + ssm_state_size] @ eff_x
    w_c = x_pw[dt_rank + ssm_state_size : dt_rank + 2 * ssm_state_size] @ eff_x

    bilinear = w_c.T @ w_b
    u_mat, svals, vh_mat = _robust_svd_reduced(bilinear)
    max_r = min(2 * content_pairs, int(svals.numel()))
    s_norm = (svals[:max_r] / svals[0].clamp_min(1e-8)).sqrt()

    q_fac = torch.zeros(
        (2 * content_pairs, d_model), dtype=torch.float64, device=device
    )
    k_fac = torch.zeros(
        (2 * content_pairs, d_model), dtype=torch.float64, device=device
    )
    q_fac[:max_r] = s_norm.unsqueeze(1) * u_mat[:, :max_r].T
    k_fac[:max_r] = s_norm.unsqueeze(1) * vh_mat[:max_r, :]
    return q_fac.to(dtype), k_fac.to(dtype), svals[:max_r].to(dtype)


def synthesize_ssm_rotary_attention_kernels(
    a_log: Tensor,
    dt_bias: Tensor,
    in_proj_x_weight: Tensor,
    conv1d_weight: Tensor,
    x_proj_weight: Tensor,
    *,
    dt_rank: int,
    ssm_state_size: int,
    num_heads: int,
    head_dim: int = 64,
    n_pos_pairs: int = 20,
    num_shift_heads: int = 3,
    max_fit_lag: int = 1024,
    rope_theta: float = 10000.0,
    selective_gain: float = 0.55,
    induction_q_factors: Tensor | None = None,
    induction_k_factors: Tensor | None = None,
) -> RotaryAttentionKernel:
    """Synthesize long-horizon (1024-lag) rotary attention Q/K weights and biases from an SSM mixer.

    Partitions each head's half-split 2D rotary planes into fast positional Fourier
    planes [0, n_pos_pairs) encoding exact conv1d shifts and discrete-time SSM decay
    rates softplus(dt_bias) * exp(A_log), and slow content planes [n_pos_pairs, head_dim // 2)
    carrying SVD factors of selective C_t^T B_s bilinear interactions (plus optional
    data-calibrated long-horizon induction heads).
    """
    if head_dim < 4 or head_dim % 2 != 0:
        raise ValueError("head_dim must be an even integer >= 4")
    half = head_dim // 2
    if not (1 <= n_pos_pairs < half):
        raise ValueError("n_pos_pairs must lie strictly between 1 and head_dim // 2")
    if num_heads < 1 or num_shift_heads < 0 or max_fit_lag < 16:
        raise ValueError("Invalid head counts or max_fit_lag")

    d_inner, d_model = in_proj_x_weight.shape
    if a_log.shape != (d_inner, ssm_state_size) or dt_bias.shape != (d_inner,):
        raise ValueError(
            "a_log must be (d_inner, ssm_state_size) and dt_bias (d_inner,)"
        )
    if not bool(torch.isfinite(a_log).all()) or not bool(torch.isfinite(dt_bias).all()):
        raise ValueError("Non-finite a_log or dt_bias")

    has_ind = induction_q_factors is not None or induction_k_factors is not None
    if has_ind:
        if induction_q_factors is None or induction_k_factors is None:
            raise ValueError(
                "Both induction_q_factors and induction_k_factors are required"
            )
        if (
            induction_q_factors.ndim != 2
            or induction_q_factors.shape != induction_k_factors.shape
            or induction_q_factors.shape[1] != d_model
        ):
            raise ValueError("Invalid induction factor dimensions")
        n_ind_heads = min(2, max(0, num_heads - num_shift_heads - 1))
    else:
        n_ind_heads = 0

    if num_shift_heads + n_ind_heads >= num_heads:
        raise ValueError("num_heads must exceed num_shift_heads + induction heads")

    n_content_pairs = half - n_pos_pairs
    n_decay_heads = num_heads - num_shift_heads - n_ind_heads
    dtype = _out_dtype(in_proj_x_weight)
    device = in_proj_x_weight.device

    q_sel, k_sel, svals = extract_selective_ssm_qk_svd(
        in_proj_x_weight,
        conv1d_weight,
        x_proj_weight,
        dt_rank=dt_rank,
        ssm_state_size=ssm_state_size,
        content_pairs=n_content_pairs,
    )
    q_sel_d = q_sel.double()
    k_sel_d = k_sel.double()

    rates = (
        F.softplus(dt_bias.double()).unsqueeze(1) * torch.exp(a_log.double())
    ).reshape(-1)
    rates = rates.clamp(min=0.006, max=1.20)
    quantiles = torch.linspace(
        0.08, 0.92, steps=n_decay_heads, dtype=torch.float64, device=device
    )
    decay_vals = tuple(float(v) for v in torch.quantile(rates, quantiles).tolist())

    wq = torch.zeros(
        (num_heads * head_dim, d_model), dtype=torch.float64, device=device
    )
    wk = torch.zeros(
        (num_heads * head_dim, d_model), dtype=torch.float64, device=device
    )
    bq = torch.zeros((num_heads * head_dim,), dtype=torch.float64, device=device)
    bk = torch.zeros((num_heads * head_dim,), dtype=torch.float64, device=device)

    lags = torch.arange(max_fit_lag, dtype=torch.float64, device=device)
    roles: list[str] = []

    for h_idx in range(num_heads):
        sl = slice(h_idx * head_dim, (h_idx + 1) * head_dim)
        w_fit = torch.ones(max_fit_lag, dtype=torch.float64, device=device)
        w_fit[0] = 8.0
        w_fit[1 : min(8, max_fit_lag)] = 4.0
        if max_fit_lag > 8:
            w_fit[8 : min(32, max_fit_lag)] = 2.0

        if h_idx < num_shift_heads:
            lag_k = min(h_idx + 1, max_fit_lag - 1)
            tgt = torch.full((max_fit_lag,), -7.5, dtype=torch.float64, device=device)
            tgt[lag_k] = 7.5
            w_fit[lag_k] = 14.0
            b_qh, b_kh = fit_long_horizon_rope_fourier_bias(
                tgt,
                lag_weights=w_fit,
                head_dim=head_dim,
                n_pos_pairs=n_pos_pairs,
                rope_theta=rope_theta,
            )
            bq[sl] = b_qh
            bk[sl] = b_kh
            roles.append(f"conv_shift_lag{lag_k}")
        elif h_idx < num_shift_heads + n_decay_heads:
            d_idx = h_idx - num_shift_heads
            lam = decay_vals[d_idx]
            tgt = (-lam * (lags - 1.0).clamp_min(0.0)).clamp_min(-9.0)
            tgt[0] = -7.5
            b_qh, b_kh = fit_long_horizon_rope_fourier_bias(
                tgt,
                lag_weights=w_fit,
                head_dim=head_dim,
                n_pos_pairs=n_pos_pairs,
                rope_theta=rope_theta,
            )
            bq[sl] = b_qh
            bk[sl] = b_kh

            perm = [
                (d_idx * 3 + r_idx) % (2 * n_content_pairs)
                for r_idx in range(2 * n_content_pairs)
            ]
            qh_c = selective_gain * q_sel_d[perm]
            kh_c = selective_gain * k_sel_d[perm]

            wq_h = torch.zeros((head_dim, d_model), dtype=torch.float64, device=device)
            wk_h = torch.zeros((head_dim, d_model), dtype=torch.float64, device=device)
            wq_h[n_pos_pairs:half] = qh_c[:n_content_pairs]
            wq_h[half + n_pos_pairs : head_dim] = qh_c[n_content_pairs:]
            wk_h[n_pos_pairs:half] = kh_c[:n_content_pairs]
            wk_h[half + n_pos_pairs : head_dim] = kh_c[n_content_pairs:]
            wq[sl] = wq_h
            wk[sl] = wk_h
            roles.append(f"ssm_decay_{lam:.4f}")
        else:
            ind_slot = h_idx - (num_shift_heads + n_decay_heads)
            tgt = torch.zeros(max_fit_lag, dtype=torch.float64, device=device)
            tgt[0] = -11.0
            tgt[1] = -3.0
            if ind_slot == 0:
                tgt[2:] = (-0.012 * (lags[2:] - 2.0)).clamp_min(-3.0)
                sharp = 4.2
            else:
                tgt[2:] = 0.0
                sharp = 5.2
            b_qh, b_kh = fit_long_horizon_rope_fourier_bias(
                tgt,
                lag_weights=w_fit,
                head_dim=head_dim,
                n_pos_pairs=n_pos_pairs,
                rope_theta=rope_theta,
            )
            bq[sl] = b_qh
            bk[sl] = b_kh

            assert induction_q_factors is not None and induction_k_factors is not None
            q_ind_d = induction_q_factors.double()
            k_ind_d = induction_k_factors.double()
            r_use = min(2 * n_content_pairs, int(q_ind_d.shape[0]))
            half_r = r_use // 2
            wq_h = torch.zeros((head_dim, d_model), dtype=torch.float64, device=device)
            wk_h = torch.zeros((head_dim, d_model), dtype=torch.float64, device=device)
            if half_r > 0:
                wq_h[n_pos_pairs : n_pos_pairs + half_r] = sharp * q_ind_d[:half_r]
                wq_h[half + n_pos_pairs : half + n_pos_pairs + half_r] = (
                    sharp * q_ind_d[half_r : 2 * half_r]
                )
                wk_h[n_pos_pairs : n_pos_pairs + half_r] = sharp * k_ind_d[:half_r]
                wk_h[half + n_pos_pairs : half + n_pos_pairs + half_r] = (
                    sharp * k_ind_d[half_r : 2 * half_r]
                )
            wq[sl] = wq_h
            wk[sl] = wk_h
            roles.append(f"calibrated_rope_induction_{ind_slot}")

    return RotaryAttentionKernel(
        q_weight=wq.to(dtype),
        q_bias=bq.to(dtype),
        k_weight=wk.to(dtype),
        k_bias=bk.to(dtype),
        decay_rates=decay_vals,
        selective_singular_values=svals.to(dtype),
        head_roles=tuple(roles),
    )


def fit_covariance_bayesian_projection(
    features: Tensor,
    targets: Tensor,
    *,
    rel_ridge: float = 5e-2,
    prior_weight: Tensor | None = None,
    sample_weights: Tensor | None = None,
) -> BayesianProjectionFit:
    """Solve min_{W, b} ||X W^T + 1 b^T - Y||_F^2 + lambda ||W - W_prior||_F^2 via float64 Cholesky.

    Provides Bayesian shrinkage toward an analytic SSM operator prior (such as Mamba's
    out_proj for SwiGLU down_proj) under the empirical feature covariance Gram matrix.
    """
    if features.ndim != 2 or targets.ndim != 2 or features.shape[0] != targets.shape[0]:
        raise ValueError("features and targets must be 2D with matching sample count")
    n_samples, p_dim = features.shape
    q_dim = targets.shape[1]
    if n_samples < 1 or p_dim < 1 or q_dim < 1:
        raise ValueError("features and targets must be non-empty")
    if rel_ridge <= 0.0 or not math.isfinite(rel_ridge):
        raise ValueError("rel_ridge must be finite and positive")
    if not bool(torch.isfinite(features).all()) or not bool(
        torch.isfinite(targets).all()
    ):
        raise ValueError("Non-finite features or targets")

    dtype = _out_dtype(features)
    device = features.device
    x = features.double()
    y = targets.double()

    if prior_weight is not None:
        if prior_weight.shape != (q_dim, p_dim) or not bool(
            torch.isfinite(prior_weight).all()
        ):
            raise ValueError("prior_weight must be finite with shape (d_out, d_in)")
        w_prior = prior_weight.double()
        y_residual = y - (x @ w_prior.T)
    else:
        w_prior = None
        y_residual = y

    if sample_weights is not None:
        if sample_weights.shape != (n_samples,) or not bool(
            torch.isfinite(sample_weights).all()
        ):
            raise ValueError("sample_weights must be finite with shape (n_samples,)")
        if bool((sample_weights <= 0.0).any()):
            raise ValueError("sample_weights must be strictly positive")
        w_s = sample_weights.double()
        w_s = w_s * (float(n_samples) / float(w_s.sum()))
    else:
        w_s = None

    ones = torch.ones((n_samples, 1), dtype=torch.float64, device=device)
    xa = torch.cat((x, ones), dim=1)
    xaw = xa * w_s.unsqueeze(1) if w_s is not None else xa
    gram = xa.T @ xaw
    rhs = xaw.T @ y_residual

    mean_diag = float(torch.diagonal(gram)[:p_dim].mean())
    lam = max(rel_ridge * mean_diag, 1e-6)
    reg = torch.zeros(p_dim + 1, dtype=torch.float64, device=device)
    reg[:p_dim] = lam
    reg[p_dim] = 1e-8 * max(mean_diag, 1.0)
    gram_reg = gram + torch.diag(reg)

    chol, info = torch.linalg.cholesky_ex(gram_reg)
    if int(info.item()) == 0:
        sol = torch.cholesky_solve(rhs, chol)
    else:
        sol = torch.linalg.lstsq(gram_reg, rhs).solution

    w_delta = sol[:p_dim].T.contiguous()
    w_full = w_delta + w_prior if w_prior is not None else w_delta
    bias = sol[p_dim].contiguous()

    pred = (x @ w_full.T) + bias.unsqueeze(0)
    err_sq = float((y - pred).square().sum())
    y_centered = y - y.mean(dim=0, keepdim=True)
    tot_sq = max(float(y_centered.square().sum()), float(y.square().sum()), 1e-18)
    r2 = 1.0 - (err_sq / tot_sq)
    prior_dist = float(torch.linalg.norm(w_delta))

    return BayesianProjectionFit(
        weight=w_full.to(dtype),
        bias=bias.to(dtype),
        effective_ridge=lam,
        explained_variance_r2=r2,
        prior_distance_frobenius=prior_dist,
    )


def _normalized_cross_spectrum(
    mat_a: Tensor, mat_b: Tensor
) -> tuple[tuple[float, ...], float, float, float] | None:
    norm_a = float(torch.linalg.norm(mat_a))
    norm_b = float(torch.linalg.norm(mat_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return None
    cross = (mat_a / norm_a).T @ (mat_b / norm_b)
    svals = _robust_svdvals(cross)
    s_list = tuple(float(v) for v in svals.tolist())
    nuc = max(0.0, min(1.0, float(svals.sum())))
    top = max(0.0, min(1.0, float(svals[0])))
    energy = svals.square()
    total_e = float(energy.sum())
    if total_e <= 1e-24:
        eff_rank = 0.0
    else:
        probs = (energy / total_e).clamp_min(1e-24)
        entropy = -float((probs * probs.log()).sum())
        eff_rank = math.exp(entropy)
    return s_list, nuc, top, eff_rank


def diagnose_rectangular_singular_spectrum(
    candidate: Tensor | None,
    reference: Tensor | None,
) -> RectangularSpectrumDiagnostic:
    """Compute cross-shape normalized singular-value diagnostics across rectangular tensors.

    Returns status="UNVERIFIABLE" whenever candidate or reference is missing, non-2D,
    empty, non-finite, zero-norm, has fewer than 2 shared rows, or mismatches on row count.
    """
    if candidate is None or reference is None:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Missing candidate or reference tensor",
        )
    if candidate.ndim != 2 or reference.ndim != 2:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Inputs must be 2D matrices",
        )
    if candidate.numel() == 0 or reference.numel() == 0:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Empty matrix input",
        )
    if candidate.shape[0] != reference.shape[0]:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason=f"Shared row count mismatch: {candidate.shape[0]} vs {reference.shape[0]}",
        )
    if candidate.shape[0] < 2:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Centered singular spectrum requires at least 2 shared rows",
        )
    if not bool(torch.isfinite(candidate).all()) or not bool(
        torch.isfinite(reference).all()
    ):
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Non-finite matrix entries",
        )

    a = candidate.double()
    b = reference.double()
    unc = _normalized_cross_spectrum(a, b)
    if unc is None:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Zero Frobenius norm before centering",
        )
    cen = _normalized_cross_spectrum(
        a - a.mean(dim=0, keepdim=True),
        b - b.mean(dim=0, keepdim=True),
    )
    if cen is None:
        return RectangularSpectrumDiagnostic(
            status="UNVERIFIABLE",
            reason="Degenerate constant rows after centering",
        )

    return RectangularSpectrumDiagnostic(
        status="OK",
        reason=None,
        candidate_shape=(int(a.shape[0]), int(a.shape[1])),
        reference_shape=(int(b.shape[0]), int(b.shape[1])),
        uncentered_singular_values=unc[0],
        centered_singular_values=cen[0],
        uncentered_nuclear_similarity=unc[1],
        centered_nuclear_similarity=cen[1],
        uncentered_top_singular_value=unc[2],
        centered_top_singular_value=cen[2],
        uncentered_effective_rank=unc[3],
        centered_effective_rank=cen[3],
    )


def calibrate_phase_preserving_soft_teacher_kl(
    attn_context: Tensor,
    residual_base: Tensor,
    swiglu_features: Tensor,
    lm_head_weight: Tensor,
    teacher_topk_logits: Tensor,
    teacher_topk_indices: Tensor,
    target_tokens: Tensor,
    o_weight: Tensor,
    down_weight: Tensor,
    lm_norm_weight: Tensor,
    q_bias: Tensor,
    k_bias: Tensor,
    *,
    steps: int = 8,
    lr: float = 1e-2,
    kl_weight: float = 0.84,
    rms_norm_eps: float = 1e-5,
) -> PhasePreservingKLCalibrationResult:
    """Calibrate o_proj, down_proj and final RMSNorm via sparse soft-teacher KL with frozen RoPE biases.

    Strictly detaches and freezes rotary query/key phase biases (q_bias, k_bias) so that
    analytical 1024-lag rotary relative-position kernels incur zero phase drift during
    functional teacher KL calibration.
    """
    if steps < 0 or lr <= 0.0 or not (0.0 <= kl_weight <= 1.0) or rms_norm_eps <= 0.0:
        raise ValueError("Invalid calibration hyperparameters")
    if (
        attn_context.ndim != 2
        or residual_base.ndim != 2
        or swiglu_features.ndim != 2
        or lm_head_weight.ndim != 2
    ):
        raise ValueError("Expected 2D feature and weight tensors")
    n_tok, d_attn = attn_context.shape
    _, d_model = residual_base.shape
    _, d_inter = swiglu_features.shape
    vocab_size, d_head = lm_head_weight.shape
    if (
        n_tok < 1
        or residual_base.shape != (n_tok, d_model)
        or swiglu_features.shape[0] != n_tok
        or d_head != d_model
        or o_weight.shape != (d_model, d_attn)
        or down_weight.shape != (d_model, d_inter)
        or lm_norm_weight.shape != (d_model,)
    ):
        raise ValueError("Incompatible projection or hidden-state shapes")
    if (
        teacher_topk_logits.ndim != 2
        or teacher_topk_logits.shape != teacher_topk_indices.shape
        or teacher_topk_logits.shape[0] != n_tok
        or teacher_topk_logits.shape[1] < 1
        or teacher_topk_logits.shape[1] > vocab_size
        or target_tokens.shape != (n_tok,)
    ):
        raise ValueError("Incompatible teacher top-K or target token shapes")
    if q_bias.ndim != 1 or k_bias.ndim != 1 or q_bias.shape != k_bias.shape:
        raise ValueError("q_bias and k_bias must be matching 1D rotary bias vectors")

    dtype = _out_dtype(o_weight)
    q_bias_frozen = q_bias.detach().clone()
    k_bias_frozen = k_bias.detach().clone()
    q_bias_frozen.requires_grad_(False)
    k_bias_frozen.requires_grad_(False)

    z_attn = attn_context.detach().to(torch.float32)
    h_base = residual_base.detach().to(torch.float32)
    z_mlp = swiglu_features.detach().to(torch.float32)
    w_head = lm_head_weight.detach().to(torch.float32)
    t_vals = teacher_topk_logits.detach().to(torch.float32)
    t_idx = teacher_topk_indices.detach().to(torch.long)
    tgt = target_tokens.detach().to(torch.long)

    t_probs = F.softmax(t_vals, dim=-1)
    t_ent = (t_probs * t_probs.clamp_min(1e-12).log()).sum(dim=-1).mean()

    wo_param = torch.nn.Parameter(o_weight.detach().to(torch.float32).clone())
    wd_param = torch.nn.Parameter(down_weight.detach().to(torch.float32).clone())
    wn_param = torch.nn.Parameter(lm_norm_weight.detach().to(torch.float32).clone())

    def _objective() -> Tensor:
        h_out = h_base + (z_attn @ wo_param.T) + (z_mlp @ wd_param.T)
        rms = torch.rsqrt(h_out.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
        h_norm = (h_out * rms) * wn_param.unsqueeze(0)
        logits = h_norm @ w_head.T
        logp = F.log_softmax(logits, dim=-1)
        gathered = torch.gather(logp, dim=-1, index=t_idx)
        kl_term = -(t_probs * gathered).sum(dim=-1).mean() + t_ent
        nll_term = F.nll_loss(logp, tgt)
        return kl_weight * kl_term + (1.0 - kl_weight) * nll_term

    with torch.no_grad():
        init_obj = float(_objective().item())

    if steps > 0:
        params = (wo_param, wd_param, wn_param)
        opt = torch.optim.AdamW(list(params), lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = _objective()
            grads = torch.autograd.grad(loss, params)
            for param, grad in zip(params, grads, strict=True):
                param.grad = grad.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    with torch.no_grad():
        final_obj = float(_objective().item())
        q_drift = float((q_bias_frozen.double() - q_bias.detach().double()).abs().max())
        k_drift = float((k_bias_frozen.double() - k_bias.detach().double()).abs().max())
        max_drift = max(q_drift, k_drift)

    return PhasePreservingKLCalibrationResult(
        updated_o_weight=wo_param.detach().to(dtype),
        updated_down_weight=wd_param.detach().to(dtype),
        updated_lm_norm_weight=wn_param.detach().to(dtype),
        q_bias=q_bias_frozen.to(_out_dtype(q_bias)),
        k_bias=k_bias_frozen.to(_out_dtype(k_bias)),
        max_rotary_bias_drift=max_drift,
        initial_objective=init_obj,
        final_objective=final_obj,
        steps_executed=steps,
    )
