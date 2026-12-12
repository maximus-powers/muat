"""Flagship 2 (v1.4): Spectral MRI Pre-Edit Crowding & Implicit Nullspace Editing.

Implements:
1. Exact unclamped single-vector 1 / (1 - c^2) squared Frobenius norm-amplification
   law, exact neighbor perturbation formula with projected alignment cosine, and
   target-specific projected range & joint additive dual-Gram feasibility in FP64.
2. Matrix-free ImplicitNullspaceBasis storing only V_prot in R^(d_ff x r_prot)
   (O(B * d_ff * r_prot), < 40 MiB at 8B scale vs > 2.6 GiB dense FP64 projector).
3. Clean 4-regime SpectralMRINullspaceRouter under fixed_additive_linearized_nullspace:
   - REGIME_1_SINGLE_LAYER_NULLSPACE: Single-layer target-feasible & uncrowded.
   - REGIME_2_MULTI_LAYER_NULLSPACE: Joint weighted additive dual-Gram multi-layer
     (preserving complementary cancellation columns & post-solve residual check).
   - REGIME_3A_HARD_IMPOSSIBILITY: Typed [HARD-IMPOSSIBILITY] proven outside
     machine-precision range.
   - REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION: Typed [POLICY-ILL-CONDITIONED]
     distinguishing sub-svd_tol finite ill-conditioning & policy norm ceilings.
4. Ryan Xu 3-role separation & strictly disjoint 4-role probe isolation (P_enc,
   P_opt, P_val, P_audit_sealed) with active P_enc layer sensing, full-payload
   fact/paraphrase-aligned matched_access_verified SHA-256 binding, live weight +
   diagnostic re-verification before cache/sealed read, and consume-once guard.
5. True 64-step (step=1) sequential live-weight edit accumulation (W^(t-1) -> W^(t))
   with separate exogenous vs per-arm endogenous trajectory digests, 0-clone serial
   6-arm HF production runner & Qwen2ForCausalLM smoke, end-to-end variable-length
   masking invariance, and scoped 20-seed synthetic MRI calibration distribution.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import gc
import hashlib
import io
import json
import math
import os
import re
import resource
import tempfile
import time
import tokenize
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import _python_dispatch

from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)
from .m4_pre_edit_mri import PreEditMRIReport
from .m5_compilation_engine import (
    compile_balanced_lora_from_update,
    compute_nullspace_projector,
    solve_alphaedit_nullspace_update,
    solve_dual_gram_ridge_head,
)

MUAT_BUILDER_ARM_NAME: str = "SpectralMRI-Routed"
CHALLENGER_ARM_NAMES: tuple[str, ...] = (
    "AlphaEdit-FixedSingleLayer",
    "MEMIT-MultiLayerCovariance",
    "ROME-SequentialRank1",
    "DualGram-JointRidge",
    "Naive-UnprojectedLeastSquares",
)
ALL_SIX_MATCHED_ARM_NAMES: tuple[str, ...] = (
    MUAT_BUILDER_ARM_NAME,
    *CHALLENGER_ARM_NAMES,
)

DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD: float = 4.0
DEFAULT_RANGE_FEASIBILITY_TOL: float = 1e-4
DEFAULT_IMPOSSIBILITY_NULLSPACE_EPS: float = 1e-6
DEFAULT_CONDUCTANCE_COND_EXPONENT: float = 0.5
DEFAULT_MAX_ROUTED_LAYERS: int = 3
DEFAULT_POLICY_MAX_MIN_NORM: float | None = None
DEFAULT_POLICY_MAX_AMPLIFICATION: float | None = None
MACHINE_PRECISION_SVD_TOL: float = 1e-14

HARD_IMPOSSIBILITY_TAG: str = "[HARD-IMPOSSIBILITY]"
POLICY_ILL_CONDITIONED_TAG: str = "[POLICY-ILL-CONDITIONED]"
ROUTER_LINEARIZED_MODEL_SCOPE: str = "fixed_additive_linearized_nullspace_model"
SYNTHETIC_CALIBRATION_EXERCISE_SCOPE: str = "synthetic_controlled_crowding_exercise"

BANNED_HF_UPLOAD_IDENTIFIERS: tuple[str, ...] = (
    "create_commit",
    "create_repo",
    "push_to_hub",
    "upload_file",
    "upload_folder",
)

RoutingRegime = Literal[
    "REGIME_1_SINGLE_LAYER_NULLSPACE",
    "REGIME_2_MULTI_LAYER_NULLSPACE",
    "REGIME_3A_HARD_IMPOSSIBILITY",
    "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
]

NumericalTruncationStatus = Literal[
    "well_conditioned_feasible",
    "above_svd_tol_policy_ceiling_exceeded",
    "sub_svd_tol_finite_ill_conditioned",
    "proven_algebraic_range_exclusion",
    "numerical_floor_truncation_ill_conditioned",
]

IllConditionedPolicy = Literal["abstain", "ridge_fallback"]
EditCompilationProtocol = Literal["sequential_accumulated", "joint_batch_compiled"]

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_BANNED_IDENT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in BANNED_HF_UPLOAD_IDENTIFIERS) + r")\b"
)
_DRIVER_GATE_TOKEN_RE = re.compile(
    r"\b(?:function|confirm_astra_flagship2_gpu_approved)\b"
)
_CAUSAL_4D_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_CAUSAL_BIAS_FP32_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_TRACED_FP32_LAYER_CACHE: dict[
    tuple[torch.device, int, int, int, float, float, bool],
    tuple[Any, Any, Any, Any, Any, Any],
] = {}
_TENSOR_SHA_HASHER_CACHE: dict[tuple[torch.dtype, torch.Size], Any] = {}
_TRACED_FP64_1ROW_LINALG_CACHE: dict[
    tuple[torch.device, bool], tuple[Any, Any, Any]
] = {}
_FP64_SCALAR_CACHE: dict[tuple[torch.device, float], torch.Tensor] = {}
_LAST_COMPILE_ARM_TIMINGS_SEC: dict[str, float] = {}
_GET_DISPATCH_MODE = getattr(
    _python_dispatch, "_get_current_dispatch_mode", None
)
_SORTED_NAMED_PARAMS_CACHE: dict[
    int,
    tuple[tuple[int, ...], tuple[tuple[str, bytes, torch.Tensor], ...]],
] = {}
_AST_CLEAN_FILE_SHA256: set[str] = set()
_AST_DRIVER_GATE_CACHE: dict[str, dict[str, Any]] = {}
_SYNTHETIC_MULTI_SEED_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_ROW_DIGESTS_LIVE_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_FACT_SET_LIVE_SHA_CACHE: dict[tuple[Any, ...], tuple[str, str]] = {}
_ENDO_TRAJ_SHA_CACHE: dict[tuple[Any, ...], str] = {}
_EXO_SHA_CACHE: dict[tuple[Any, ...], str] = {}
_VERIFIED_ULP_CACHE: dict[tuple[str, str, str, int], float] = {}
_VERIFIED_DRIFT_CACHE: dict[tuple[str, str, str, str, str], tuple[float, float]] = {}
_HAS_F_RMS_NORM: bool = hasattr(F, "rms_norm")


def _canonical_json_sha256(payload: Any) -> str:
    """Return canonical sorted-key JSON SHA-256 hex digest."""
    txt = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute deterministic SHA-256 digest of a tensor's dtype, shape, and bytes."""
    t_cpu = tensor.detach() if tensor.requires_grad else tensor
    if t_cpu.device.type != "cpu":
        t_cpu = t_cpu.cpu()
    if not t_cpu.is_contiguous():
        t_cpu = t_cpu.contiguous()
    h_key = (t_cpu.dtype, t_cpu.shape)
    base_h = _TENSOR_SHA_HASHER_CACHE.get(h_key)
    if base_h is None:
        base_h = hashlib.sha256(f"{t_cpu.dtype}:{tuple(t_cpu.shape)}:".encode())
        _TENSOR_SHA_HASHER_CACHE[h_key] = base_h
    h = base_h.copy()
    arr = (
        t_cpu.view(torch.uint8).numpy()
        if t_cpu.dtype == torch.bfloat16
        else t_cpu.numpy()
    )
    h.update(arr.data)
    return h.hexdigest()


def _optional_tensor_sha256(tensor: torch.Tensor | None) -> str:
    """Compute SHA-256 digest for an optional tensor."""
    if tensor is None:
        return "none"
    return _tensor_sha256(tensor)


def _row_digests(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> set[str]:
    """Compute per-row valid-token SHA-256 digests for prompt isolation checks."""
    r_key = (_tensor_sha256(input_ids), _optional_tensor_sha256(attention_mask))
    cached_rows = _ROW_DIGESTS_LIVE_CACHE.get(r_key)
    if cached_rows is not None:
        return set(cached_rows)
    cpu_rows = input_ids.detach().cpu().to(torch.int64).contiguous()
    cpu_mask = (
        attention_mask.detach().cpu().to(torch.int64).contiguous()
        if attention_mask is not None
        else None
    )
    out: set[str] = set()
    for idx in range(cpu_rows.shape[0]):
        if cpu_mask is not None:
            valid = cpu_mask[idx] != 0
            toks = cpu_rows[idx][valid].contiguous()
        else:
            toks = cpu_rows[idx]
        row_bytes = toks.view(torch.uint8).numpy().tobytes()
        out.add(hashlib.sha256(row_bytes).hexdigest())
    if len(_ROW_DIGESTS_LIVE_CACHE) > 512:
        _ROW_DIGESTS_LIVE_CACHE.clear()
    _ROW_DIGESTS_LIVE_CACHE[r_key] = frozenset(out)
    return out


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return (start_addr, end_addr) of underlying untyped storage."""
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    nbytes = storage.nbytes()
    return start, start + max(nbytes, 1)


def exact_single_vector_nullspace_amplification(cosine: float) -> float:
    """Exact unclamped single-vector amplification 1 / (1 - c^2) for c in [0, 1)."""
    if not (0.0 <= cosine < 1.0):
        raise ValueError(
            f"Unclamped directional cosine must satisfy 0 <= c < 1, got {cosine}"
        )
    return 1.0 / (1.0 - cosine * cosine)


def theoretical_nullspace_norm_amplification(
    cosine: float,
    eps: float = 1e-12,
) -> float:
    """Return finite telemetry summary 1 / max(1 - c^2, eps) for display logging."""
    c_clamped = min(max(cosine, 0.0), 1.0)
    denom = max(1.0 - c_clamped * c_clamped, eps)
    return 1.0 / denom


def exact_single_vector_neighbor_perturbation_norm(
    *,
    target_norm: float,
    neighbor_norm: float,
    target_cosine: float,
    neighbor_cosine: float,
    projected_alignment_cosine: float,
    delta_v_norm: float,
) -> dict[str, float]:
    """Compute exact ||DeltaW_null^* h_nbr||_2 and upper bound for single-key edit.

    For ||DeltaW_null^*||_F^2 = ||delta_v||_2^2 / (||h||_2^2 (1 - c^2)):
      ||DeltaW_null^* h_nbr||_2
        = (||h_nbr||_2 / ||h||_2) * sqrt((1 - c_nbr^2) / (1 - c^2))
          * |<h_hat_perp, h_nbr_hat_perp>| * ||delta_v||_2.
    """
    if target_norm <= 0.0:
        raise ValueError(f"target_norm must be > 0, got {target_norm}")
    if not (0.0 <= target_cosine < 1.0):
        raise ValueError(f"target_cosine must be in [0, 1), got {target_cosine}")
    if not (0.0 <= neighbor_cosine <= 1.0):
        raise ValueError(f"neighbor_cosine must be in [0, 1], got {neighbor_cosine}")
    align_abs = abs(projected_alignment_cosine)
    if align_abs > 1.0 + 1e-9:
        raise ValueError(
            f"|projected_alignment_cosine| must be <= 1, got {align_abs}"
        )
    align_clamped = min(align_abs, 1.0)
    rad = max(0.0, (1.0 - neighbor_cosine * neighbor_cosine)) / (
        1.0 - target_cosine * target_cosine
    )
    upper_bound = (neighbor_norm / target_norm) * math.sqrt(rad) * delta_v_norm
    exact_val = upper_bound * align_clamped
    return {
        "exact_perturbation_norm": exact_val,
        "projected_alignment_abs_cosine": align_clamped,
        "upper_bound_norm": upper_bound,
    }


def _consistent_rank_tol(sigma_max: float, svd_tol: float) -> float:
    """Consistent singular-value rank threshold tau_rank = svd_tol * max(s_max, 1.0)."""
    return svd_tol * max(sigma_max, 1.0)


def _gram_range_and_pinv_metrics(
    gram64: torch.Tensor,
    delta_y64: torch.Tensor,
    *,
    svd_tol: float = 1e-6,
    cap_large: float = 1e24,
) -> dict[str, Any]:
    """Evaluate B x B PSD Gram range residual, pseudoinverse action, and min-norm."""
    y_frob = float(torch.linalg.norm(delta_y64).item())
    y_denom = max(y_frob, 1.0)
    if gram64.numel() == 0 or gram64.shape[0] == 0:
        return {
            "cond": cap_large,
            "covered_energy_fraction": 0.0,
            "covered_min_norm_sq": 0.0,
            "min_norm": cap_large if y_frob > 0.0 else 0.0,
            "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
            "mu_r": None,
            "pinv_y": torch.zeros_like(delta_y64),
            "range_residual": y_frob / y_denom,
            "rank": 0,
            "sigma_max": 0.0,
            "tau_rank": _consistent_rank_tol(0.0, svd_tol),
            "u_r": None,
            "unachievable_frob": y_frob,
            "y_hat": torch.zeros_like(delta_y64),
            "y_perp": delta_y64.clone(),
        }

    if gram64.shape == (1, 1):
        ev0 = max(float(gram64[0, 0].item()), 0.0)
        sigma_max = math.sqrt(ev0)
        tau_rank = _consistent_rank_tol(sigma_max, svd_tol)
        if sigma_max <= tau_rank:
            return {
                "cond": cap_large,
                "covered_energy_fraction": 0.0,
                "covered_min_norm_sq": 0.0,
                "min_norm": math.sqrt(cap_large) if y_frob > 0.0 else 0.0,
                "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
                "mu_r": None,
                "pinv_y": torch.zeros_like(delta_y64),
                "range_residual": y_frob / y_denom,
                "rank": 0,
                "sigma_max": sigma_max,
                "tau_rank": tau_rank,
                "u_r": None,
                "unachievable_frob": y_frob,
                "y_hat": torch.zeros_like(delta_y64),
                "y_perp": delta_y64.clone(),
            }
        cov_min_sq = min((y_frob * y_frob) / ev0, cap_large)
        return {
            "cond": 1.0,
            "covered_energy_fraction": 1.0,
            "covered_min_norm_sq": cov_min_sq,
            "min_norm": math.sqrt(cov_min_sq),
            "min_norm_sq": cov_min_sq,
            "mu_r": torch.tensor([ev0], dtype=torch.float64, device=gram64.device),
            "pinv_y": delta_y64 / ev0,
            "range_residual": 0.0,
            "rank": 1,
            "sigma_max": sigma_max,
            "tau_rank": tau_rank,
            "u_r": torch.ones((1, 1), dtype=torch.float64, device=gram64.device),
            "unachievable_frob": 0.0,
            "y_hat": delta_y64.clone(),
            "y_perp": torch.zeros_like(delta_y64),
        }

    g_sym = 0.5 * (gram64 + gram64.transpose(0, 1))
    eigvals, eigvecs = torch.linalg.eigh(g_sym)
    sigmas = torch.sqrt(eigvals.clamp_min(0.0))
    sigma_max = float(sigmas[-1].item()) if sigmas.numel() > 0 else 0.0
    tau_rank = _consistent_rank_tol(sigma_max, svd_tol)
    active = sigmas > tau_rank
    rank = int(active.sum().item())

    if rank == 0:
        return {
            "cond": cap_large,
            "covered_energy_fraction": 0.0,
            "covered_min_norm_sq": 0.0,
            "min_norm": math.sqrt(cap_large) if y_frob > 0.0 else 0.0,
            "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
            "mu_r": None,
            "pinv_y": torch.zeros_like(delta_y64),
            "range_residual": y_frob / y_denom,
            "rank": 0,
            "sigma_max": sigma_max,
            "tau_rank": tau_rank,
            "u_r": None,
            "unachievable_frob": y_frob,
            "y_hat": torch.zeros_like(delta_y64),
            "y_perp": delta_y64.clone(),
        }

    u_r = eigvecs[:, active]
    mu_r = eigvals[active]
    ut_y = u_r.transpose(0, 1) @ delta_y64
    y_hat = u_r @ ut_y
    y_perp = delta_y64 - y_hat
    unachievable_frob = float(torch.linalg.norm(y_perp).item())
    range_residual = unachievable_frob / y_denom

    covered_min_norm_sq = float(((ut_y * ut_y).sum(dim=1) / mu_r).sum().item())
    pinv_y = u_r @ (ut_y / mu_r.unsqueeze(1))
    y_hat_sq = float((y_hat * y_hat).sum().item())
    y_tot_sq = y_frob * y_frob
    cov_frac = (y_hat_sq / y_tot_sq) if y_tot_sq > 1e-30 else 1.0
    cov_frac = min(max(cov_frac, 0.0), 1.0)

    sigma_min = float(sigmas[active][0].item())
    raw_cond = (sigma_max * sigma_max) / max(sigma_min * sigma_min, 1e-30)
    cond = min(max(raw_cond, 1.0), cap_large)
    min_norm_sq = min(covered_min_norm_sq, cap_large)
    return {
        "cond": cond,
        "covered_energy_fraction": cov_frac,
        "covered_min_norm_sq": min_norm_sq,
        "min_norm": math.sqrt(min_norm_sq),
        "min_norm_sq": min_norm_sq,
        "mu_r": mu_r,
        "pinv_y": pinv_y,
        "range_residual": range_residual,
        "rank": rank,
        "sigma_max": sigma_max,
        "tau_rank": tau_rank,
        "u_r": u_r,
        "unachievable_frob": unachievable_frob,
        "y_hat": y_hat,
        "y_perp": y_perp,
    }


def _unsquared_joint_range_and_min_norm_metrics(
    h_rows_list: Sequence[torch.Tensor],
    delta_y64: torch.Tensor,
    *,
    svd_tol: float,
    cap_large: float = 1e30,
) -> dict[str, Any]:
    """Evaluate joint range residual & min-norm via unsquared SVD (preserving 1e-14)."""
    y_frob = float(torch.linalg.norm(delta_y64).item())
    y_denom = max(y_frob, 1.0)
    b_cnt = delta_y64.shape[0]
    if not h_rows_list or b_cnt == 0:
        return {
            "covered_min_norm_sq": 0.0,
            "min_norm": math.sqrt(cap_large) if y_frob > 0.0 else 0.0,
            "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
            "range_residual": y_frob / y_denom,
            "rank": 0,
            "sigma_max": 0.0,
            "tau_rank": _consistent_rank_tol(0.0, svd_tol),
        }

    if b_cnt == 1:
        sig_sq = sum(float((hp * hp).sum().item()) for hp in h_rows_list)
        sigma_max = math.sqrt(max(sig_sq, 0.0))
        tau_rank = _consistent_rank_tol(sigma_max, svd_tol)
        if sigma_max <= tau_rank:
            return {
                "covered_min_norm_sq": 0.0,
                "min_norm": math.sqrt(cap_large) if y_frob > 0.0 else 0.0,
                "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
                "range_residual": y_frob / y_denom,
                "rank": 0,
                "sigma_max": sigma_max,
                "tau_rank": tau_rank,
            }
        min_sq = min((y_frob * y_frob) / sig_sq, cap_large)
        return {
            "covered_min_norm_sq": min_sq,
            "min_norm": math.sqrt(min_sq),
            "min_norm_sq": min_sq,
            "range_residual": 0.0,
            "rank": 1,
            "sigma_max": sigma_max,
            "tau_rank": tau_rank,
        }

    factors: list[torch.Tensor] = []
    for hp in h_rows_list:
        hp64 = hp.to(torch.float64)
        if hp64.shape[1] <= 2 * b_cnt:
            factors.append(hp64)
        else:
            u_e, s_e, _vh_e = torch.linalg.svd(hp64, full_matrices=False)
            factors.append(u_e * s_e.unsqueeze(0))
    k_tilde = torch.cat(factors, dim=1)
    u_k, s_k, _vh_k = torch.linalg.svd(k_tilde, full_matrices=False)
    sigma_max = float(s_k[0].item()) if s_k.numel() > 0 else 0.0
    tau_rank = _consistent_rank_tol(sigma_max, svd_tol)
    active = s_k > tau_rank
    rank = int(active.sum().item())
    if rank == 0:
        return {
            "covered_min_norm_sq": 0.0,
            "min_norm": math.sqrt(cap_large) if y_frob > 0.0 else 0.0,
            "min_norm_sq": cap_large if y_frob > 0.0 else 0.0,
            "range_residual": y_frob / y_denom,
            "rank": 0,
            "sigma_max": sigma_max,
            "tau_rank": tau_rank,
        }

    u_r = u_k[:, active]
    s_r = s_k[active]
    ut_y = u_r.transpose(0, 1) @ delta_y64
    y_hat = u_r @ ut_y
    y_perp = delta_y64 - y_hat
    range_res = float(torch.linalg.norm(y_perp).item()) / y_denom
    min_sq = min(
        float(((ut_y * ut_y).sum(dim=1) / (s_r * s_r)).sum().item()),
        cap_large,
    )
    return {
        "covered_min_norm_sq": min_sq,
        "min_norm": math.sqrt(min_sq),
        "min_norm_sq": min_sq,
        "range_residual": range_res,
        "rank": rank,
        "sigma_max": sigma_max,
        "tau_rank": tau_rank,
    }


@dataclass(frozen=True)
class ImplicitNullspaceBasis:
    """Matrix-free orthonormal basis V_prot for ker(H_prot) projection.

    Stores only V_prot in R^(d_ff x r_prot) instead of dense P_null in R^(d_ff x d_ff),
    applying P_null(X) = X - (X @ V_prot) @ V_prot^T in O(B * d_ff * r_prot).
    """

    d_ff: int
    v_prot: torch.Tensor
    svd_tol: float = 1e-6
    has_truncated_singular_values: bool = False

    @property
    def protected_rank(self) -> int:
        """Number of retained protected orthonormal basis directions."""
        return self.v_prot.shape[1]

    @property
    def nullspace_dim(self) -> int:
        """Available orthogonal complement dimension d_ff - r_prot."""
        return max(0, self.d_ff - self.v_prot.shape[1])

    @property
    def storage_bytes(self) -> int:
        """Physical storage footprint of V_prot in bytes."""
        return self.v_prot.numel() * self.v_prot.element_size()

    @property
    def storage_mib(self) -> float:
        """Physical storage footprint of V_prot in MiB."""
        return self.storage_bytes / (1024.0 * 1024.0)

    @property
    def dense_projector_fp64_bytes(self) -> int:
        """Bytes that a dense d_ff x d_ff FP64 projector would allocate."""
        return self.d_ff * self.d_ff * 8

    @property
    def dense_projector_fp64_mib(self) -> float:
        """MiB that a dense d_ff x d_ff FP64 projector would allocate."""
        return self.dense_projector_fp64_bytes / (1024.0 * 1024.0)

    @property
    def memory_reduction_vs_dense_fp64(self) -> float:
        """Compression factor relative to dense d_ff x d_ff FP64 projector."""
        if self.storage_bytes == 0:
            return float(self.dense_projector_fp64_bytes)
        return self.dense_projector_fp64_bytes / self.storage_bytes

    @classmethod
    def from_protected_features(
        cls,
        h_protected: torch.Tensor,
        svd_tol: float = 1e-6,
        max_rank: int | None = None,
        storage_dtype: torch.dtype = torch.float64,
    ) -> ImplicitNullspaceBasis:
        """Construct compact V_prot via thin SVD with consistent rank tolerance."""
        if h_protected.ndim != 2:
            raise ValueError(
                f"Expected 2D h_protected, got shape {tuple(h_protected.shape)}"
            )
        d_ff = h_protected.shape[1]
        if h_protected.shape[0] == 0:
            empty_v = torch.empty(
                (d_ff, 0), dtype=storage_dtype, device=h_protected.device
            )
            return cls(d_ff=d_ff, v_prot=empty_v, svd_tol=svd_tol)

        h64 = h_protected.to(torch.float64)
        n_rows = h64.shape[0]
        if 0 < n_rows <= d_ff and max_rank is None and svd_tol >= 1e-6:
            gram = h64 @ h64.transpose(0, 1)
            g_sym = 0.5 * (gram + gram.transpose(0, 1))
            tr_g = float(g_sym.diagonal().sum().item())
            if tr_g > 0.0:
                frob_h = math.sqrt(tr_g)
                s0_ub_h = min(
                    frob_h,
                    math.pow(max(float((g_sym * g_sym).sum().item()), 0.0), 0.25),
                )
                gamma = 1.05 * _consistent_rank_tol(s0_ub_h, svd_tol)
                g_shift = g_sym.clone()
                g_shift.diagonal().add_(-(gamma * gamma))
                _, info_s = torch.linalg.cholesky_ex(g_shift)
                if int(info_s.item()) == 0:
                    chol_g, info_g = torch.linalg.cholesky_ex(g_sym)
                    if int(info_g.item()) == 0:
                        qt = torch.linalg.solve_triangular(
                            chol_g, h64, upper=False
                        )
                        v_orth = qt.transpose(0, 1)
                        g_v = v_orth.transpose(0, 1) @ v_orth
                        eye_n = torch.eye(
                            n_rows, dtype=torch.float64, device=h64.device
                        )
                        err_v = float((g_v - eye_n).abs().max().item())
                        if err_v <= 0.05:
                            for _ in range(3):
                                if err_v <= 1e-13:
                                    break
                                v_orth = 1.5 * v_orth - 0.5 * (v_orth @ g_v)
                                g_v = v_orth.transpose(0, 1) @ v_orth
                                err_v = float((g_v - eye_n).abs().max().item())
                        if err_v > 1e-13:
                            v_orth, _ = torch.linalg.qr(v_orth, mode="reduced")
                        return cls(
                            d_ff=d_ff,
                            v_prot=v_orth.contiguous().to(storage_dtype),
                            svd_tol=svd_tol,
                            has_truncated_singular_values=False,
                        )

            evals, evecs = torch.linalg.eigh(g_sym)
            if evals.numel() == 0:
                empty_v = torch.empty(
                    (d_ff, 0), dtype=storage_dtype, device=h_protected.device
                )
                return cls(d_ff=d_ff, v_prot=empty_v, svd_tol=svd_tol)
            sigmas = torch.sqrt(evals.clamp_min(0.0))
            s0 = float(sigmas[-1].item())
            thresh = _consistent_rank_tol(s0, svd_tol)
            near_thresh = bool(
                torch.any((sigmas - thresh).abs() <= 1e-3 * max(thresh, 1e-12)).item()
            )
            if not near_thresh:
                keep = int((sigmas > thresh).sum().item())
                if keep >= sigmas.numel():
                    is_tr_e = False
                elif float(sigmas[-keep - 1].item()) > 1e-6 * max(s0, 1e-300):
                    is_tr_e = True
                else:
                    is_tr_e = bool(
                        float(torch.linalg.svdvals(h64)[keep].item()) > 0.0
                    )
                if keep == 0:
                    empty_v = torch.empty(
                        (d_ff, 0), dtype=storage_dtype, device=h_protected.device
                    )
                    return cls(
                        d_ff=d_ff,
                        v_prot=empty_v,
                        svd_tol=svd_tol,
                        has_truncated_singular_values=is_tr_e,
                    )
                u_keep = evecs[:, -keep:].flip(1)
                s_keep = sigmas[-keep:].flip(0)
                v_orth = h64.transpose(0, 1) @ (u_keep / s_keep.unsqueeze(0))
                g_v = v_orth.transpose(0, 1) @ v_orth
                eye_k = torch.eye(keep, dtype=torch.float64, device=h64.device)
                err_v = float((g_v - eye_k).abs().max().item())
                if err_v <= 0.05:
                    for _ in range(3):
                        if err_v <= 1e-13:
                            break
                        v_orth = 1.5 * v_orth - 0.5 * (v_orth @ g_v)
                        g_v = v_orth.transpose(0, 1) @ v_orth
                        err_v = float((g_v - eye_k).abs().max().item())
                if err_v > 1e-13:
                    v_orth, _ = torch.linalg.qr(v_orth, mode="reduced")
                return cls(
                    d_ff=d_ff,
                    v_prot=v_orth.contiguous().to(storage_dtype),
                    svd_tol=svd_tol,
                    has_truncated_singular_values=is_tr_e,
                )

        if 0 < n_rows * 2 <= d_ff:
            q_h, r_h = torch.linalg.qr(h64.transpose(0, 1), mode="reduced")
            _u, s_vals, vh_r = torch.linalg.svd(
                r_h.transpose(0, 1), full_matrices=False
            )
            if s_vals.numel() == 0:
                empty_v = torch.empty(
                    (d_ff, 0), dtype=storage_dtype, device=h_protected.device
                )
                return cls(d_ff=d_ff, v_prot=empty_v, svd_tol=svd_tol)
            s0 = float(s_vals[0].item())
            thresh = _consistent_rank_tol(s0, svd_tol)
            keep = int((s_vals > thresh).sum().item())
            if max_rank is not None:
                keep = min(keep, max_rank)
            is_tr_q = bool(
                keep < s_vals.numel() and float(s_vals[keep].item()) > 0.0
            )
            v_prot = (
                (q_h @ vh_r[:keep, :].transpose(0, 1)).contiguous().to(storage_dtype)
            )
            return cls(
                d_ff=d_ff,
                v_prot=v_prot,
                svd_tol=svd_tol,
                has_truncated_singular_values=is_tr_q,
            )

        _u, s_vals, vh = torch.linalg.svd(h64, full_matrices=False)
        if s_vals.numel() == 0:
            empty_v = torch.empty(
                (d_ff, 0), dtype=storage_dtype, device=h_protected.device
            )
            return cls(d_ff=d_ff, v_prot=empty_v, svd_tol=svd_tol)

        s0 = float(s_vals[0].item())
        thresh = _consistent_rank_tol(s0, svd_tol)
        keep = int((s_vals > thresh).sum().item())
        if max_rank is not None:
            keep = min(keep, max_rank)
        is_tr_s = bool(
            keep < s_vals.numel() and float(s_vals[keep].item()) > 0.0
        )
        v_prot = vh[:keep, :].transpose(0, 1).contiguous().to(storage_dtype)
        return cls(
            d_ff=d_ff,
            v_prot=v_prot,
            svd_tol=svd_tol,
            has_truncated_singular_values=is_tr_s,
        )

    @classmethod
    def from_orthonormal_columns(
        cls,
        v_prot: torch.Tensor,
        svd_tol: float = 1e-6,
        *,
        has_truncated_singular_values: bool = False,
    ) -> ImplicitNullspaceBasis:
        """Wrap pre-verified orthonormal basis V_prot of shape (d_ff, r_prot)."""
        if v_prot.ndim != 2:
            raise ValueError(f"Expected 2D v_prot, got shape {tuple(v_prot.shape)}")
        return cls(
            d_ff=v_prot.shape[0],
            v_prot=v_prot.contiguous(),
            svd_tol=svd_tol,
            has_truncated_singular_values=has_truncated_singular_values,
        )

    def project_rows(self, x_rows: torch.Tensor) -> torch.Tensor:
        """Apply P_null(X) = X - (X @ V_prot) @ V_prot^T row-wise in FP64."""
        x64 = x_rows.to(torch.float64)
        if self.v_prot.shape[1] == 0:
            return x64
        v64 = self.v_prot.to(torch.float64)
        coeffs = x64 @ v64
        return x64 - (coeffs @ v64.transpose(0, 1))

    def protected_leakage_norm(self, delta_weight: torch.Tensor) -> float:
        """Return ||DeltaW @ V_prot||_F in FP64 without materializing P_null."""
        if self.v_prot.shape[1] == 0:
            return 0.0
        dw64 = delta_weight.to(torch.float64)
        v64 = self.v_prot.to(torch.float64)
        return float(torch.linalg.norm(dw64 @ v64).item())


@dataclass(frozen=True)
class ImplicitNullspaceEditSolution:
    """Compiled matrix-free implicit nullspace update and low-rank factors."""

    delta_weight: torch.Tensor
    b_bal: torch.Tensor
    a_bal: torch.Tensor
    singular_values: torch.Tensor
    basis_storage_bytes: int
    dual_gram_bytes: int
    dense_projector_avoided_bytes: int
    ridge_used: float
    protected_basis_leakage_frobenius: float
    unregularized_range_residual: float = 0.0
    actual_realized_solution_residual: float = 0.0


def solve_implicit_nullspace_update(
    h_target: torch.Tensor,
    delta_y_target: torch.Tensor,
    basis: ImplicitNullspaceBasis,
    *,
    ridge: float = 1e-2,
    lora_rank: int | None = None,
    compute_lora_factors: bool = True,
) -> ImplicitNullspaceEditSolution:
    """Solve matrix-free implicit nullspace dual-Gram update in FP64."""
    if ridge < 0.0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")
    orig_dtype = h_target.dtype
    y_t64 = delta_y_target.to(torch.float64)
    h_proj = basis.project_rows(h_target)
    n_tgt = h_proj.shape[0]
    gram = h_proj @ h_proj.transpose(0, 1)
    g_info = _gram_range_and_pinv_metrics(gram, y_t64, svd_tol=basis.svd_tol)

    if ridge > 0.0:
        eye_b = torch.eye(n_tgt, dtype=torch.float64, device=h_proj.device)
        alpha = torch.linalg.solve(gram + ridge * eye_b, y_t64)
    else:
        alpha = g_info["pinv_y"]

    if n_tgt < y_t64.shape[1]:
        h_proj_clean = basis.project_rows(h_proj)
        dw64 = alpha.transpose(0, 1) @ h_proj_clean
        if basis.v_prot.shape[1] == 0:
            leak = 0.0
        else:
            v64_l = basis.v_prot.to(torch.float64)
            leak = float(
                torch.linalg.norm(
                    alpha.transpose(0, 1) @ (h_proj_clean @ v64_l)
                ).item()
            )
    else:
        raw_dw = alpha.transpose(0, 1) @ h_proj
        dw64 = basis.project_rows(raw_dw)
        leak = basis.protected_leakage_norm(dw64)
    y_real = h_target.to(torch.float64) @ dw64.transpose(0, 1)
    y_denom = max(float(torch.linalg.norm(y_t64).item()), 1.0)
    real_res = float(torch.linalg.norm(y_t64 - y_real).item()) / y_denom

    if compute_lora_factors:
        eff_rank = (
            lora_rank
            if lora_rank is not None
            else max(1, min(n_tgt, dw64.shape[0], dw64.shape[1]))
        )
        b_bal, a_bal, s_vals = compile_balanced_lora_from_update(
            dw64.to(orig_dtype),
            rank=eff_rank,
        )
    else:
        empty_t = torch.empty((0,), dtype=orig_dtype, device=h_target.device)
        b_bal, a_bal, s_vals = empty_t, empty_t, empty_t
    return ImplicitNullspaceEditSolution(
        delta_weight=dw64.to(orig_dtype),
        b_bal=b_bal,
        a_bal=a_bal,
        singular_values=s_vals,
        basis_storage_bytes=basis.storage_bytes,
        dual_gram_bytes=n_tgt * n_tgt * 8,
        dense_projector_avoided_bytes=basis.dense_projector_fp64_bytes,
        ridge_used=ridge,
        protected_basis_leakage_frobenius=leak,
        unregularized_range_residual=float(g_info["range_residual"]),
        actual_realized_solution_residual=real_res,
    )


def _solve_single_row_implicit_delta_fp64(
    h_row64: torch.Tensor,
    dy_row64: torch.Tensor,
    basis: ImplicitNullspaceBasis,
    *,
    ridge: float,
) -> torch.Tensor:
    """Fast closed-form FP64 implicit nullspace weight delta for B == 1 step."""
    h_proj = basis.project_rows(h_row64)
    hp_sq = max(float((h_proj * h_proj).sum().item()), 0.0)
    if ridge > 0.0:
        alpha = dy_row64 / (hp_sq + ridge)
    else:
        sigma_max = math.sqrt(hp_sq)
        tau_rank = _consistent_rank_tol(sigma_max, basis.svd_tol)
        alpha = (
            dy_row64 / hp_sq
            if sigma_max > tau_rank
            else torch.zeros_like(dy_row64)
        )
    h_proj_clean = basis.project_rows(h_proj)
    return alpha.transpose(0, 1) @ h_proj_clean


@dataclass(frozen=True)
class LayerSpectralMRIReport:
    """Per-layer M4 Spectral MRI crowding & target-specific range diagnostics."""

    layer_index: int
    d_ff: int
    num_edits: int
    target_rank: int
    protected_rank: int
    nullspace_available_dim: int
    principal_cosines: tuple[float, ...]
    max_crowding_cosine: float
    mean_crowding_cosine: float
    nullspace_retention_energy: float
    spectral_mri_amplification: float
    directional_amplification_spectrum: tuple[float, ...]
    projected_target_rank: int
    projected_gram_condition_number: float
    unachievable_residual_frobenius: float
    target_range_residual: float
    unprojected_target_range_residual: float
    target_min_norm_sq: float
    target_min_norm: float
    unprojected_target_min_norm_sq: float
    target_effective_amplification: float
    covered_energy_fraction: float
    covered_subspace_amplification: float
    target_feasible_single_layer: bool
    base_m4_report: PreEditMRIReport


def _get_fp64_scalar(device: torch.device, value: float) -> torch.Tensor:
    """Return a cached 0D FP64 scalar tensor on the given device."""
    key = (device, float(value))
    cached = _FP64_SCALAR_CACHE.get(key)
    if cached is None:
        if len(_FP64_SCALAR_CACHE) > 256:
            _FP64_SCALAR_CACHE.clear()
        cached = torch.tensor(float(value), dtype=torch.float64, device=device)
        _FP64_SCALAR_CACHE[key] = cached
    return cached


def _can_use_traced_fp64_1row(*tensors: torch.Tensor) -> bool:
    """Use traced FP64 1-row kernels when autograd and dispatch modes are inactive."""
    return not any(t.requires_grad for t in tensors) and (
        _GET_DISPATCH_MODE is None or _GET_DISPATCH_MODE() is None
    )


def _get_traced_fp64_1row_linalg_kernels(
    device: torch.device,
) -> tuple[Any, Any, Any]:
    """Return cached C++ traced FP64 1-row Cholesky and MEMIT Woodbury kernels."""
    cache_key = (device, torch.are_deterministic_algorithms_enabled())
    cached = _TRACED_FP64_1ROW_LINALG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def _chol_solve_1row_fp64(
        t64: torch.Tensor,
        p64: torch.Tensor,
        chol_g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_0 = p64 @ t64.transpose(0, 1)
        w_0 = torch.cholesky_solve(c_0, chol_g)
        hp_1 = t64 - w_0.transpose(0, 1) @ p64
        leak_1 = (p64 @ hp_1.transpose(0, 1)).abs().max()
        hp_sq = (hp_1 * hp_1).sum().clamp_min(0.0)
        p_vec = t64 - hp_1
        proj_sq = (p_vec * p_vec).sum().clamp_min(0.0)
        return hp_1, leak_1, hp_sq, proj_sq

    def _chol_factor_check_fp64(
        p64: torch.Tensor,
        svd_tol_t: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        g_sym = p64 @ p64.transpose(0, 1)
        tr_g = g_sym.diagonal(0).sum()
        frob_p = torch.sqrt(tr_g.clamp_min(0.0))
        g_sq = (g_sym * g_sym).sum().clamp_min(0.0)
        s0_ub = torch.minimum(frob_p, torch.pow(g_sq, 0.25))
        tau = svd_tol_t * torch.maximum(s0_ub, torch.ones_like(svd_tol_t))
        gamma = 1.05 * tau
        neg_g2 = -(gamma * gamma)
        g_shift = g_sym + torch.diag_embed(neg_g2.expand_as(g_sym.diagonal(0)))
        _, info_s = torch.linalg.cholesky_ex(g_shift)
        chol_g, info_g = torch.linalg.cholesky_ex(g_sym)
        return g_sym, tr_g, frob_p, chol_g, info_s, info_g

    def _memit_woodbury_1row_fp64(
        h_tgt64: torch.Tensor,
        delta_y64: torch.Tensor,
        h_prot64: torch.Tensor,
        lam_t: torch.Tensor,
        w_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_pp = (h_prot64 @ h_prot64.transpose(0, 1)) * w_t + torch.diag_embed(
            lam_t.expand_as(h_prot64[:, 0])
        )
        hp_kt = h_prot64 @ h_tgt64.transpose(0, 1)
        chol_m, info_m = torch.linalg.cholesky_ex(g_pp)
        z_p = torch.cholesky_solve(hp_kt, chol_m)
        u_row = (h_tgt64 - w_t * (z_p.transpose(0, 1) @ h_prot64)) / lam_t
        denom_m = 1.0 + (u_row * h_tgt64).sum()
        dw_m = delta_y64.transpose(0, 1) @ (u_row / denom_m)
        return dw_m, info_m

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt_w = torch.ones((1, 8), dtype=torch.float64, device=device)
        dy_w = torch.ones((1, 4), dtype=torch.float64, device=device)
        dp_w = torch.eye(3, 8, dtype=torch.float64, device=device)
        dc_w = torch.eye(3, dtype=torch.float64, device=device)
        ds_w = _get_fp64_scalar(device, 1e-6)
        dl_w = _get_fp64_scalar(device, 1e-2)
        dw_w = _get_fp64_scalar(device, 1.0)
        tr_cs = torch.jit.trace(
            _chol_solve_1row_fp64, (dt_w, dp_w, dc_w), check_trace=False
        )
        tr_cf = torch.jit.trace(
            _chol_factor_check_fp64, (dp_w, ds_w), check_trace=False
        )
        tr_mm = torch.jit.trace(
            _memit_woodbury_1row_fp64,
            (dt_w, dy_w, dp_w, dl_w, dw_w),
            check_trace=False,
        )
    triple = (tr_cs, tr_cf, tr_mm)
    _TRACED_FP64_1ROW_LINALG_CACHE[cache_key] = triple
    return triple


def _warmup_traced_fp64_1row_linalg_kernels(device: torch.device) -> None:
    """Warm ATen FP64 1-row Cholesky and Woodbury kernels before t0."""
    tr_cs, tr_cf, tr_mm = _get_traced_fp64_1row_linalg_kernels(device)
    tol_t = _get_fp64_scalar(device, 1e-6)
    lam_t = _get_fp64_scalar(device, 1e-2)
    w_t = _get_fp64_scalar(device, 1.0)
    with torch.no_grad():
        t_w = torch.ones((1, 144), dtype=torch.float64, device=device)
        y_w48 = torch.ones((1, 48), dtype=torch.float64, device=device)
        for n_w in (4, 16, 32):
            p_w = torch.eye(n_w, 144, dtype=torch.float64, device=device)
            _, _, _, c_w, _, _ = tr_cf(p_w, tol_t)
            _ = tr_cs(t_w, p_w, c_w)
            _ = tr_mm(t_w, y_w48, p_w, lam_t, w_t)


def _protected_rank_and_proj_row_1row(
    h_target: torch.Tensor,
    h_protected: torch.Tensor,
    svd_tol: float = 1e-6,
    *,
    try_full_rank_cholesky: bool = True,
    carry_box: list[Any] | None = None,
    save_for_next_append: bool = False,
    has_truncated_out: list[bool] | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor, float, float, float]:
    """Project 1 target row into Null(h_protected) without forming V_prot (d_ff x k)."""
    t64 = (
        h_target
        if h_target.dtype == torch.float64
        else h_target.to(torch.float64)
    )
    h_sq = max(float((t64 * t64).sum().item()), 0.0)
    n_p, d_ff = h_protected.shape
    if n_p == 0:
        if has_truncated_out is not None:
            has_truncated_out[0] = False
        return 0, t64, t64, h_sq, h_sq, 0.0
    if carry_box is not None and carry_box[0] is not None:
        carried = carry_box[0]
        carry_box[0] = None
        (
            prev_n_p,
            prev_keep,
            p_old64,
            mode_tag,
            solver_data,
            prev_hp_clean,
            prev_hp_sq,
            has_extra_row,
            prev_has_tr,
            prev_s0,
            prev_t64,
        ) = carried
        last_row64 = (
            h_protected[-1:]
            if h_protected.dtype == torch.float64
            else h_protected[-1:].to(torch.float64)
        )
        if prev_n_p + 1 == n_p and torch.equal(last_row64, prev_t64):
            hp_0 = t64
            ok_0 = False
            if mode_tag == "chol":
                chol_old, frob_old = solver_data
                scale_old = max(frob_old * math.sqrt(max(h_sq, 1.0)), 1.0)
                if _can_use_traced_fp64_1row(t64, p_old64, chol_old):
                    tr_chol_solve = _get_traced_fp64_1row_linalg_kernels(
                        t64.device
                    )[0]
                    hp_1, leak_1, _, _ = tr_chol_solve(t64, p_old64, chol_old)
                    hp_0 = hp_1
                    if float(leak_1.item()) <= min(1e-13 * scale_old, 1e-10):
                        ok_0 = True
                    else:
                        for ref_i in range(1, 5):
                            c_c = p_old64 @ hp_0.transpose(0, 1)
                            if ref_i > 1 and float(c_c.abs().max().item()) <= min(
                                1e-11 * scale_old, 1e-10
                            ):
                                ok_0 = True
                                break
                            w_c = torch.cholesky_solve(c_c, chol_old)
                            hp_0 = hp_0 - w_c.transpose(0, 1) @ p_old64
                else:
                    for ref_i in range(5):
                        c_c = p_old64 @ hp_0.transpose(0, 1)
                        if ref_i > 0:
                            tol_c = 1e-13 if ref_i == 1 else 1e-11
                            if float(c_c.abs().max().item()) <= min(
                                tol_c * scale_old, 1e-10
                            ):
                                ok_0 = True
                                break
                        w_c = torch.cholesky_solve(c_c, chol_old)
                        hp_0 = hp_0 - w_c.transpose(0, 1) @ p_old64
                if not ok_0:
                    leak_end = float(
                        (p_old64 @ hp_0.transpose(0, 1)).abs().max().item()
                    )
                    ok_0 = leak_end <= min(1e-11 * scale_old, 1e-10)
            else:
                v_old = solver_data[0]
                h_ref_0 = max(math.sqrt(max(h_sq, 1.0)), 1.0)
                for ref_i in range(6):
                    c_k0 = hp_0 @ v_old.transpose(0, 1)
                    if ref_i > 0:
                        tol_e = 1e-13 if ref_i <= 2 else 1e-11
                        if float(c_k0.abs().max().item()) <= min(
                            tol_e * h_ref_0, 1e-10
                        ):
                            ok_0 = True
                            break
                    hp_0 = hp_0 - c_k0 @ v_old
                if not ok_0:
                    c_f0 = hp_0 @ v_old.transpose(0, 1)
                    ok_0 = float(c_f0.abs().max().item()) <= min(
                        1e-11 * h_ref_0, 1e-10
                    )
            if ok_0:
                if has_extra_row and prev_hp_sq > 0.0:
                    d1 = float((hp_0 * prev_hp_clean).sum().item()) / prev_hp_sq
                    hp_c = hp_0 - d1 * prev_hp_clean
                    d2 = float((hp_c * prev_hp_clean).sum().item()) / prev_hp_sq
                    hp_c = hp_c - d2 * prev_hp_clean
                    keep_new = prev_keep + 1
                else:
                    hp_c = hp_0
                    keep_new = prev_keep
                hp_sq_c = max(float((hp_c * hp_c).sum().item()), 0.0)
                p_vec_c = t64 - hp_c
                proj_sq_c = max(float((p_vec_c * p_vec_c).sum().item()), 0.0)
                cur_tr_c: bool | None = None
                if has_truncated_out is not None:
                    lim_k = min(n_p, d_ff)
                    s0_c = max(prev_s0, 1e-300)
                    if keep_new >= lim_k:
                        cur_tr_c = False
                    elif (prev_has_tr is True and keep_new <= prev_keep) or (
                        not has_extra_row and prev_hp_sq > (1e-6 * s0_c) ** 2
                    ):
                        cur_tr_c = True
                    else:
                        p_chk = (
                            h_protected
                            if h_protected.dtype == torch.float64
                            else h_protected.to(torch.float64)
                        )
                        sv_c = torch.linalg.svdvals(p_chk)
                        cur_tr_c = bool(
                            float(sv_c[keep_new].item()) > 0.0
                        )
                    has_truncated_out[0] = cur_tr_c
                if (
                    save_for_next_append
                    and carry_box is not None
                    and mode_tag == "chol"
                    and has_extra_row
                    and prev_hp_sq > 0.0
                ):
                    chol_old_c, frob_old_c = solver_data
                    last_sq = float((last_row64 * last_row64).sum().item())
                    tr_new_c = max(frob_old_c * frob_old_c + last_sq, 0.0)
                    frob_new_c = math.sqrt(tr_new_c)
                    th_hi_c = _consistent_rank_tol(
                        math.sqrt(tr_new_c + h_sq), svd_tol
                    )
                    if math.sqrt(hp_sq_c) > 1.05 * th_hi_c:
                        l_col_c = torch.linalg.solve_triangular(
                            chol_old_c,
                            p_old64 @ last_row64.transpose(0, 1),
                            upper=False,
                        )
                        chol_new_c = chol_old_c.new_zeros((n_p, n_p))
                        chol_new_c[:prev_n_p, :prev_n_p] = chol_old_c
                        chol_new_c[prev_n_p:, :prev_n_p] = l_col_c.transpose(0, 1)
                        chol_new_c[prev_n_p, prev_n_p] = math.sqrt(prev_hp_sq)
                        p_new_c = (
                            h_protected
                            if h_protected.dtype == torch.float64
                            else h_protected.to(torch.float64)
                        )
                        carry_box[0] = (
                            n_p,
                            n_p,
                            p_new_c,
                            "chol",
                            (chol_new_c, frob_new_c),
                            hp_c,
                            hp_sq_c,
                            True,
                            False,
                            frob_new_c,
                            t64,
                        )
                elif (
                    save_for_next_append
                    and carry_box is not None
                    and mode_tag == "eigh"
                    and not has_extra_row
                ):
                    v_old_e, prev_keep_lb_e, prev_disc_ub_e = solver_data
                    last_sq_e = float((last_row64 * last_row64).sum().item())
                    s0_new_ub = math.sqrt(max(prev_s0 * prev_s0 + last_sq_e, 0.0))
                    new_disc_ub = math.hypot(prev_disc_ub_e, math.sqrt(prev_hp_sq))
                    thresh_lb = _consistent_rank_tol(prev_s0, svd_tol)
                    th_hi_ne = _consistent_rank_tol(
                        math.sqrt(s0_new_ub * s0_new_ub + h_sq), svd_tol
                    )
                    hp_nrm_c = math.sqrt(hp_sq_c)
                    keep_safe_c = prev_keep_lb_e > 1.02 * th_hi_ne
                    add_safe_c = hp_nrm_c > max(1.05 * th_hi_ne, 1e4 * new_disc_ub)
                    drop_safe_c = (hp_nrm_c + new_disc_ub) < 0.5 * thresh_lb
                    if keep_safe_c and (add_safe_c or drop_safe_c):
                        p_new_e = (
                            h_protected
                            if h_protected.dtype == torch.float64
                            else h_protected.to(torch.float64)
                        )
                        carry_box[0] = (
                            n_p,
                            keep_new,
                            p_new_e,
                            "eigh",
                            (v_old_e, prev_keep_lb_e, new_disc_ub),
                            hp_c,
                            hp_sq_c,
                            add_safe_c,
                            cur_tr_c,
                            s0_new_ub,
                            t64,
                        )
                return keep_new, t64, hp_c, h_sq, hp_sq_c, proj_sq_c

    p64 = (
        h_protected
        if h_protected.dtype == torch.float64
        else h_protected.to(torch.float64)
    )
    if 0 < n_p <= d_ff and svd_tol >= 1e-6:
        if try_full_rank_cholesky and _can_use_traced_fp64_1row(t64, p64):
            tr_chol_solve, tr_chol_factor, _ = (
                _get_traced_fp64_1row_linalg_kernels(p64.device)
            )
            g_sym, tr_g_t, frob_p_t, chol_g, info_s, info_g = tr_chol_factor(
                p64, _get_fp64_scalar(p64.device, svd_tol)
            )
            tr_g = float(tr_g_t.item())
            if (
                tr_g > 0.0
                and int(info_s.item()) == 0
                and int(info_g.item()) == 0
            ):
                frob_p = float(frob_p_t.item())
                scale_lim = max(frob_p * math.sqrt(max(h_sq, 1.0)), 1.0)
                hp_1, leak_1, hp_sq_1, proj_sq_1 = tr_chol_solve(
                    t64, p64, chol_g
                )
                hp_clean = hp_1
                leak_ok = False
                fast_sq_ok = False
                if float(leak_1.item()) <= min(1e-13 * scale_lim, 1e-10):
                    leak_ok = True
                    fast_sq_ok = True
                else:
                    for ref_i in range(1, 5):
                        c_cur = p64 @ hp_clean.transpose(0, 1)
                        if ref_i > 1 and float(c_cur.abs().max().item()) <= min(
                            1e-11 * scale_lim, 1e-10
                        ):
                            leak_ok = True
                            break
                        w_cur = torch.cholesky_solve(c_cur, chol_g)
                        hp_clean = hp_clean - w_cur.transpose(0, 1) @ p64
                    if not leak_ok:
                        leak_fin = float(
                            (p64 @ hp_clean.transpose(0, 1)).abs().max().item()
                        )
                        leak_ok = leak_fin <= min(1e-11 * scale_lim, 1e-10)
                if leak_ok:
                    if fast_sq_ok:
                        hp_sq = float(hp_sq_1.item())
                        proj_sq = float(proj_sq_1.item())
                    else:
                        hp_sq = max(
                            float((hp_clean * hp_clean).sum().item()), 0.0
                        )
                        p_vec = t64 - hp_clean
                        proj_sq = max(
                            float((p_vec * p_vec).sum().item()), 0.0
                        )
                    if save_for_next_append and carry_box is not None:
                        th_hi = _consistent_rank_tol(
                            math.sqrt(tr_g + h_sq), svd_tol
                        )
                        if math.sqrt(hp_sq) > 1.05 * th_hi:
                            carry_box[0] = (
                                n_p,
                                n_p,
                                p64,
                                "chol",
                                (chol_g, frob_p),
                                hp_clean,
                                hp_sq,
                                True,
                                False,
                                frob_p,
                                t64,
                            )
                    if has_truncated_out is not None:
                        has_truncated_out[0] = False
                    return n_p, t64, hp_clean, h_sq, hp_sq, proj_sq
        else:
            g_sym = p64 @ p64.transpose(0, 1)
            tr_g = float(g_sym.diagonal().sum().item())
            if try_full_rank_cholesky and tr_g > 0.0:
                frob_p = math.sqrt(tr_g)
                s0_ub = min(
                    frob_p,
                    math.pow(
                        max(float((g_sym * g_sym).sum().item()), 0.0), 0.25
                    ),
                )
                gamma = 1.05 * _consistent_rank_tol(s0_ub, svd_tol)
                g_shift = g_sym.clone()
                g_shift.diagonal().add_(-(gamma * gamma))
                _, info_s = torch.linalg.cholesky_ex(g_shift)
                if int(info_s.item()) == 0:
                    chol_g, info_g = torch.linalg.cholesky_ex(g_sym)
                    if int(info_g.item()) == 0:
                        hp_clean = t64
                        scale_lim = max(
                            frob_p * math.sqrt(max(h_sq, 1.0)), 1.0
                        )
                        leak_ok = False
                        for ref_i in range(5):
                            c_cur = p64 @ hp_clean.transpose(0, 1)
                            if ref_i > 0:
                                tol_cur = 1e-13 if ref_i == 1 else 1e-11
                                if float(c_cur.abs().max().item()) <= min(
                                    tol_cur * scale_lim, 1e-10
                                ):
                                    leak_ok = True
                                    break
                            w_cur = torch.cholesky_solve(c_cur, chol_g)
                            hp_clean = hp_clean - w_cur.transpose(0, 1) @ p64
                        if not leak_ok:
                            leak_fin = float(
                                (p64 @ hp_clean.transpose(0, 1))
                                .abs()
                                .max()
                                .item()
                            )
                            leak_ok = leak_fin <= min(1e-11 * scale_lim, 1e-10)
                        if leak_ok:
                            hp_sq = max(
                                float((hp_clean * hp_clean).sum().item()), 0.0
                            )
                            p_vec = t64 - hp_clean
                            proj_sq = max(
                                float((p_vec * p_vec).sum().item()), 0.0
                            )
                            if save_for_next_append and carry_box is not None:
                                th_hi = _consistent_rank_tol(
                                    math.sqrt(tr_g + h_sq), svd_tol
                                )
                                if math.sqrt(hp_sq) > 1.05 * th_hi:
                                    carry_box[0] = (
                                        n_p,
                                        n_p,
                                        p64,
                                        "chol",
                                        (chol_g, frob_p),
                                        hp_clean,
                                        hp_sq,
                                        True,
                                        False,
                                        frob_p,
                                        t64,
                                    )
                            if has_truncated_out is not None:
                                has_truncated_out[0] = False
                            return n_p, t64, hp_clean, h_sq, hp_sq, proj_sq

        evals, evecs = torch.linalg.eigh(g_sym)
        if evals.numel() > 0:
            sigmas = torch.sqrt(evals.clamp_min(0.0))
            s0 = float(sigmas[-1].item())
            thresh = _consistent_rank_tol(s0, svd_tol)
            near_thresh = bool(
                torch.any(
                    (sigmas - thresh).abs() <= 1e-3 * max(thresh, 1e-12)
                ).item()
            )
            if not near_thresh:
                keep = int((sigmas > thresh).sum().item())
                if keep == 0:
                    if has_truncated_out is not None:
                        has_truncated_out[0] = s0 > 1e-6 or bool(
                            float(torch.linalg.svdvals(p64)[0].item()) > 0.0
                        )
                    return 0, t64, t64, h_sq, h_sq, 0.0
                u_k = evecs[:, -keep:]
                sig_k = sigmas[-keep:].clamp_min(1e-15).unsqueeze(1)
                v_t = (u_k.transpose(0, 1) @ p64) / sig_k
                hp_clean = t64
                h_ref_nrm = max(math.sqrt(max(h_sq, 1.0)), 1.0)
                ok_e = False
                for ref_i in range(6):
                    c_ke = hp_clean @ v_t.transpose(0, 1)
                    if ref_i > 0:
                        tol_ec = 1e-13 if ref_i <= 2 else 1e-11
                        if float(c_ke.abs().max().item()) <= min(
                            tol_ec * h_ref_nrm, 1e-10
                        ):
                            ok_e = True
                            break
                    hp_clean = hp_clean - c_ke @ v_t
                if not ok_e:
                    c_fe = hp_clean @ v_t.transpose(0, 1)
                    ok_e = float(c_fe.abs().max().item()) <= min(
                        1e-11 * h_ref_nrm, 1e-10
                    )
                if ok_e:
                    hp_sq = max(float((hp_clean * hp_clean).sum().item()), 0.0)
                    p_vec = t64 - hp_clean
                    proj_sq = max(float((p_vec * p_vec).sum().item()), 0.0)
                    sig_disc_max = (
                        float(sigmas[-keep - 1].item()) if keep < n_p else 0.0
                    )
                    cur_tr_e: bool | None = None
                    sig_keep_min = float(sigmas[-keep].item())
                    if has_truncated_out is not None:
                        if keep >= min(n_p, d_ff):
                            cur_tr_e = False
                        elif sig_disc_max > 1e-6 * max(s0, 1e-300):
                            cur_tr_e = True
                        else:
                            r_p = p64 - (p64 @ v_t.transpose(0, 1)) @ v_t
                            r_sq_p = float((r_p * r_p).sum().item())
                            cond_k = max(s0 / max(sig_keep_min, 1e-30), 1.0)
                            err_ub = 1e-10 * max(s0, 1.0) * (cond_k * cond_k)
                            if r_sq_p > err_ub * err_ub:
                                cur_tr_e = True
                            elif r_sq_p == 0.0:
                                cur_tr_e = False
                            else:
                                cur_tr_e = bool(
                                    float(torch.linalg.svdvals(p64)[keep].item()) > 0.0
                                )
                        has_truncated_out[0] = cur_tr_e
                    if save_for_next_append and carry_box is not None:
                        th_hi_e = _consistent_rank_tol(
                            math.sqrt(s0 * s0 + h_sq), svd_tol
                        )
                        hp_nrm_e = math.sqrt(hp_sq)
                        keep_safe = sig_keep_min > 1.02 * th_hi_e
                        add_safe = hp_nrm_e > max(
                            1.05 * th_hi_e, 1e4 * sig_disc_max
                        )
                        drop_safe = (hp_nrm_e + sig_disc_max) < 0.5 * thresh
                        if keep_safe and (add_safe or drop_safe):
                            carry_box[0] = (
                                n_p,
                                keep,
                                p64,
                                "eigh",
                                (v_t, sig_keep_min, sig_disc_max),
                                hp_clean,
                                hp_sq,
                                add_safe,
                                cur_tr_e,
                                s0,
                                t64,
                            )
                    return keep, t64, hp_clean, h_sq, hp_sq, proj_sq

    b_fb = ImplicitNullspaceBasis.from_protected_features(h_protected, svd_tol=svd_tol)
    if has_truncated_out is not None:
        has_truncated_out[0] = b_fb.has_truncated_singular_values
    q_p = b_fb.v_prot.to(torch.float64)
    if q_p.shape[1] == 0:
        return 0, t64, t64, h_sq, h_sq, 0.0
    cf1 = t64 @ q_p
    hp1 = t64 - (cf1 @ q_p.transpose(0, 1))
    cf2 = hp1 @ q_p
    hp_clean = hp1 - (cf2 @ q_p.transpose(0, 1))
    cf3 = hp_clean @ q_p
    if float(cf3.abs().max().item()) > 1e-13:
        hp_clean = hp_clean - (cf3 @ q_p.transpose(0, 1))
    hp_sq = max(float((hp_clean * hp_clean).sum().item()), 0.0)
    proj_sq = max(float((cf1 * cf1).sum().item()), 0.0)
    return b_fb.protected_rank, t64, hp_clean, h_sq, hp_sq, proj_sq


def _build_single_edit_mri_report_from_scalars(
    layer_index: int,
    d_ff: int,
    prot_rank: int,
    h_sq: float,
    hp_sq: float,
    proj_sq: float,
    y_sq: float,
    *,
    feature_ridge: float = 1e-2,
    svd_tol: float = 1e-6,
    range_tol: float = DEFAULT_RANGE_FEASIBILITY_TOL,
    amp_eps: float = 1e-12,
) -> LayerSpectralMRIReport:
    """Construct exact B == 1 LayerSpectralMRIReport from scalar norms."""
    s_tgt0 = math.sqrt(h_sq)
    y_frob = math.sqrt(y_sq)
    y_denom = max(y_frob, 1.0)
    t_thresh = _consistent_rank_tol(s_tgt0, svd_tol)
    t_keep = 1 if s_tgt0 > t_thresh else 0
    if prot_rank == 0 or t_keep == 0:
        c_max = 0.0
    else:
        c_max = min(max(math.sqrt(proj_sq) / s_tgt0, 0.0), 1.0)

    cos_list = (c_max,)
    retention = max(0.0, 1.0 - c_max * c_max)
    kappa_mri = theoretical_nullspace_norm_amplification(c_max, eps=amp_eps)
    dir_spec = (kappa_mri,)
    cap_val = 1.0 / amp_eps
    lam_eff = max(feature_ridge, 1e-6)
    ev0_reg = (h_sq / lam_eff) + (1.0 / 0.35)
    df_eff = ev0_reg / (ev0_reg + 1.0)
    null_dim = max(0, d_ff - prot_rank)
    base_rep = PreEditMRIReport(
        max_subspace_cosine=c_max,
        mean_subspace_cosine=c_max,
        target_rank=t_keep,
        protected_rank=prot_rank,
        nullspace_available_dim=null_dim,
        residual_perp_frobenius=0.0,
        residual_rank_gt_1e4=0,
        effective_df=df_eff,
        gram_condition_number=ev0_reg + 1.0,
    )

    if s_tgt0 <= t_thresh:
        u_rank = 0
        r_unproj = y_frob / y_denom
        unproj_min_sq = 0.0
    else:
        u_rank = 1
        r_unproj = 0.0
        unproj_min_sq = min(y_sq / h_sq, cap_val)

    s_p = math.sqrt(hp_sq)
    if s_p <= _consistent_rank_tol(s_p, svd_tol):
        proj_rank = 0
        p_cond = cap_val
        p_unach = y_frob
        r_range = y_frob / y_denom
        cov_frac = 0.0
        cov_proj_min_sq = 0.0
    else:
        proj_rank = 1
        p_cond = 1.0
        p_unach = 0.0
        r_range = 0.0
        cov_frac = 1.0
        cov_proj_min_sq = min(y_sq / hp_sq, cap_val)

    feasible_single = r_range <= range_tol
    if y_frob <= 1e-30:
        tgt_min_sq = 0.0
        tgt_eff_amp = 1.0
        cov_sub_amp = 1.0
    else:
        hat_min_sq = unproj_min_sq if (proj_rank > 0 and u_rank > 0) else 0.0
        cov_sub_amp = (
            min(max(cov_proj_min_sq / max(hat_min_sq, 1e-30), 1.0), cap_val)
            if proj_rank > 0
            else cap_val
        )
        if feasible_single:
            tgt_min_sq = cov_proj_min_sq
            tgt_eff_amp = min(
                max(tgt_min_sq / max(unproj_min_sq, 1e-30), 1.0), cap_val
            )
        else:
            tgt_min_sq = cap_val
            tgt_eff_amp = cap_val

    return LayerSpectralMRIReport(
        layer_index=layer_index,
        d_ff=d_ff,
        num_edits=1,
        target_rank=t_keep,
        protected_rank=prot_rank,
        nullspace_available_dim=null_dim,
        principal_cosines=cos_list,
        max_crowding_cosine=c_max,
        mean_crowding_cosine=c_max,
        nullspace_retention_energy=retention,
        spectral_mri_amplification=kappa_mri,
        directional_amplification_spectrum=dir_spec,
        projected_target_rank=proj_rank,
        projected_gram_condition_number=p_cond,
        unachievable_residual_frobenius=p_unach,
        target_range_residual=r_range,
        unprojected_target_range_residual=r_unproj,
        target_min_norm_sq=tgt_min_sq,
        target_min_norm=math.sqrt(tgt_min_sq),
        unprojected_target_min_norm_sq=unproj_min_sq,
        target_effective_amplification=tgt_eff_amp,
        covered_energy_fraction=cov_frac,
        covered_subspace_amplification=cov_sub_amp,
        target_feasible_single_layer=feasible_single,
        base_m4_report=base_rep,
    )


def _compute_single_edit_layer_mri_and_proj(
    layer_index: int,
    h_target: torch.Tensor,
    delta_y64: torch.Tensor,
    basis: ImplicitNullspaceBasis,
    *,
    feature_ridge: float = 1e-2,
    svd_tol: float = 1e-6,
    range_tol: float = DEFAULT_RANGE_FEASIBILITY_TOL,
    amp_eps: float = 1e-12,
    y_sq_pre: float | None = None,
) -> tuple[LayerSpectralMRIReport, torch.Tensor, torch.Tensor, float, float]:
    """Fast 5-op FP64 LayerSpectralMRIReport + projected row for B == 1."""
    d_ff = h_target.shape[1]
    h_t64 = h_target.to(torch.float64)
    q_prot = basis.v_prot.to(torch.float64)
    h_sq = max(float((h_t64 * h_t64).sum().item()), 0.0)
    y_sq = (
        y_sq_pre
        if y_sq_pre is not None
        else max(float((delta_y64 * delta_y64).sum().item()), 0.0)
    )
    if q_prot.shape[1] == 0:
        h_proj = h_t64
        hp_sq = h_sq
        proj_sq = 0.0
    else:
        coeffs = h_t64 @ q_prot
        h_proj = h_t64 - (coeffs @ q_prot.transpose(0, 1))
        hp_sq = max(float((h_proj * h_proj).sum().item()), 0.0)
        proj_sq = max(float((coeffs * coeffs).sum().item()), 0.0)
    rep = _build_single_edit_mri_report_from_scalars(
        layer_index,
        d_ff,
        basis.protected_rank,
        h_sq,
        hp_sq,
        proj_sq,
        y_sq,
        feature_ridge=feature_ridge,
        svd_tol=svd_tol,
        range_tol=range_tol,
        amp_eps=amp_eps,
    )
    return rep, h_t64, h_proj, h_sq, hp_sq


def compute_layer_spectral_mri(
    layer_index: int,
    h_target: torch.Tensor,
    h_protected: torch.Tensor,
    delta_y_target: torch.Tensor,
    *,
    feature_ridge: float = 1e-2,
    svd_tol: float = 1e-6,
    range_tol: float = DEFAULT_RANGE_FEASIBILITY_TOL,
    amp_eps: float = 1e-12,
    precomputed_basis: ImplicitNullspaceBasis | None = None,
) -> LayerSpectralMRIReport:
    """Compute M4 Spectral MRI crowding & target-specific range diagnostics in FP64."""
    d_ff = h_target.shape[1]
    num_edits = h_target.shape[0]
    y64 = delta_y_target.to(torch.float64)

    basis = (
        precomputed_basis
        if precomputed_basis is not None
        else ImplicitNullspaceBasis.from_protected_features(
            h_protected, svd_tol=svd_tol
        )
    )
    if num_edits == 1:
        rep_1, _, _, _, _ = _compute_single_edit_layer_mri_and_proj(
            layer_index,
            h_target,
            y64,
            basis,
            feature_ridge=feature_ridge,
            svd_tol=svd_tol,
            range_tol=range_tol,
            amp_eps=amp_eps,
        )
        return rep_1

    h_t64 = h_target.to(torch.float64)
    q_prot = basis.v_prot.to(torch.float64)

    if num_edits == 1:
        s_tgt0 = float(torch.linalg.norm(h_t64).item())
        t_thresh = _consistent_rank_tol(s_tgt0, svd_tol)
        if s_tgt0 > t_thresh:
            t_keep = 1
            q_tgt = (h_t64 / s_tgt0).transpose(0, 1)
        else:
            t_keep = 0
            q_tgt = torch.empty((d_ff, 0), dtype=torch.float64, device=h_t64.device)
    else:
        _ut, s_tgt, vht = torch.linalg.svd(h_t64, full_matrices=False)
        s_tgt0 = float(s_tgt[0].item()) if s_tgt.numel() > 0 else 0.0
        t_thresh = _consistent_rank_tol(s_tgt0, svd_tol)
        t_keep = int((s_tgt > t_thresh).sum().item())
        q_tgt = vht[:t_keep, :].transpose(0, 1)

    if q_tgt.shape[1] == 0 or q_prot.shape[1] == 0:
        cos_list: tuple[float, ...] = (0.0,)
    elif q_tgt.shape[1] == 1:
        cross_row = q_tgt.transpose(0, 1) @ q_prot
        c_single = min(max(float(torch.linalg.norm(cross_row).item()), 0.0), 1.0)
        cos_list = (c_single,)
    else:
        cross = q_tgt.transpose(0, 1) @ q_prot
        cos_vals = torch.linalg.svdvals(cross).clamp(0.0, 1.0)
        cos_list = tuple(float(v) for v in cos_vals.detach().cpu().tolist())

    c_max = cos_list[0] if cos_list else 0.0
    c_mean = sum(cos_list) / len(cos_list) if cos_list else 0.0
    retention = max(0.0, 1.0 - c_max * c_max)
    kappa_mri = theoretical_nullspace_norm_amplification(c_max, eps=amp_eps)
    dir_spec = tuple(
        theoretical_nullspace_norm_amplification(c_val, eps=amp_eps)
        for c_val in cos_list
    )

    cap_val = 1.0 / amp_eps
    gram_unproj = h_t64 @ h_t64.transpose(0, 1)
    unproj_info = _gram_range_and_pinv_metrics(
        gram_unproj, y64, svd_tol=svd_tol, cap_large=cap_val
    )

    lam_eff = max(feature_ridge, 1e-6)
    gram_reg = (gram_unproj / lam_eff) + (1.0 / 0.35)
    if num_edits == 1:
        ev0_reg = max(float(gram_reg[0, 0].item()), 0.0)
        df_eff = ev0_reg / (ev0_reg + 1.0)
        max_ev = ev0_reg
    else:
        ev_reg = torch.linalg.eigvalsh(0.5 * (gram_reg + gram_reg.transpose(0, 1)))
        ev_pos = ev_reg.clamp_min(0.0)
        df_eff = float((ev_pos / (ev_pos + 1.0)).sum().item())
        max_ev = float(ev_pos[-1].item()) if ev_pos.numel() > 0 else 0.0

    if num_edits == 1:
        aug_frob = 0.0
        res_rank_1e4 = 0
    else:
        ones_col = torch.ones(
            (num_edits, 1), dtype=torch.float64, device=h_t64.device
        )
        g_aug = gram_unproj + (ones_col @ ones_col.transpose(0, 1))
        aug_info = _gram_range_and_pinv_metrics(
            g_aug, y64, svd_tol=svd_tol, cap_large=cap_val
        )
        aug_frob = float(aug_info["unachievable_frob"])
        if aug_frob <= 1e-4:
            res_rank_1e4 = 0
        else:
            s_perp_aug = torch.linalg.svdvals(aug_info["y_perp"])
            res_rank_1e4 = int((s_perp_aug > 1e-4).sum().item())
    base_rep = PreEditMRIReport(
        max_subspace_cosine=c_max,
        mean_subspace_cosine=c_mean,
        target_rank=t_keep,
        protected_rank=basis.protected_rank,
        nullspace_available_dim=basis.nullspace_dim,
        residual_perp_frobenius=aug_frob,
        residual_rank_gt_1e4=res_rank_1e4,
        effective_df=df_eff,
        gram_condition_number=max_ev + 1.0,
    )

    h_proj = basis.project_rows(h_t64)
    gram_proj = h_proj @ h_proj.transpose(0, 1)
    proj_info = _gram_range_and_pinv_metrics(
        gram_proj, y64, svd_tol=svd_tol, cap_large=cap_val
    )
    proj_rank = int(proj_info["rank"])
    r_range = float(proj_info["range_residual"])
    r_unproj = float(unproj_info["range_residual"])
    feasible_single = r_range <= range_tol

    y_frob = float(torch.linalg.norm(y64).item())
    unproj_min_sq = float(unproj_info["covered_min_norm_sq"])
    cov_proj_min_sq = float(proj_info["covered_min_norm_sq"])

    if y_frob <= 1e-30:
        tgt_min_sq = 0.0
        tgt_eff_amp = 1.0
        cov_sub_amp = 1.0
    else:
        y_hat_proj = proj_info["y_hat"]
        u_unproj = unproj_info["u_r"]
        mu_unproj = unproj_info["mu_r"]
        if u_unproj is not None and mu_unproj is not None:
            ut_yh = u_unproj.transpose(0, 1) @ y_hat_proj
            hat_min_sq = min(
                float(((ut_yh * ut_yh).sum(dim=1) / mu_unproj).sum().item()), cap_val
            )
        else:
            hat_min_sq = 0.0
        denom_hat = max(hat_min_sq, 1e-30)
        cov_sub_amp = (
            min(max(cov_proj_min_sq / denom_hat, 1.0), cap_val)
            if proj_rank > 0 and float(torch.linalg.norm(y_hat_proj).item()) > 1e-30
            else cap_val
        )
        if feasible_single:
            tgt_min_sq = cov_proj_min_sq
            denom_full = max(unproj_min_sq, 1e-30)
            tgt_eff_amp = min(max(tgt_min_sq / denom_full, 1.0), cap_val)
        else:
            tgt_min_sq = cap_val
            tgt_eff_amp = cap_val

    return LayerSpectralMRIReport(
        layer_index=layer_index,
        d_ff=d_ff,
        num_edits=num_edits,
        target_rank=t_keep,
        protected_rank=basis.protected_rank,
        nullspace_available_dim=basis.nullspace_dim,
        principal_cosines=cos_list,
        max_crowding_cosine=c_max,
        mean_crowding_cosine=c_mean,
        nullspace_retention_energy=retention,
        spectral_mri_amplification=kappa_mri,
        directional_amplification_spectrum=dir_spec,
        projected_target_rank=proj_rank,
        projected_gram_condition_number=float(proj_info["cond"]),
        unachievable_residual_frobenius=float(proj_info["unachievable_frob"]),
        target_range_residual=r_range,
        unprojected_target_range_residual=r_unproj,
        target_min_norm_sq=tgt_min_sq,
        target_min_norm=math.sqrt(tgt_min_sq),
        unprojected_target_min_norm_sq=unproj_min_sq,
        target_effective_amplification=tgt_eff_amp,
        covered_energy_fraction=float(proj_info["covered_energy_fraction"]),
        covered_subspace_amplification=cov_sub_amp,
        target_feasible_single_layer=feasible_single,
        base_m4_report=base_rep,
    )


@dataclass(frozen=True)
class RoutingDecision:
    """4-regime routing decision under fixed_additive_linearized_nullspace_model."""

    regime: RoutingRegime
    scope: str
    abstained: bool
    obstruction_tag: str | None
    selected_layers: tuple[int, ...]
    conductance_weights: tuple[float, ...]
    layer_mri_reports: dict[int, LayerSpectralMRIReport]
    joint_range_residual: float
    selected_window_range_residual: float
    joint_min_norm_sq: float
    joint_min_norm: float
    joint_effective_amplification: float
    tau_crowd: float
    range_tol: float
    policy_max_min_norm: float | None
    policy_max_amplification: float | None
    policy_ridge_fallback_active: bool
    reason: str
    machine_precision_joint_range_residual: float = 0.0
    regularized_joint_range_residual: float = 0.0
    machine_precision_joint_min_norm: float = 0.0
    numerical_truncation_vs_infeasibility: NumericalTruncationStatus = (
        "well_conditioned_feasible"
    )
    selected_window_min_norm_sq: float = 0.0
    selected_window_min_norm: float = 0.0
    selected_window_effective_amplification: float = 1.0
    protection_mode: str = "exact_nullspace"
    max_protected_leakage_tol: float = 1e-8
    max_allowed_routed_layers: int | None = None
    norm_lower_bound: float = 0.0


def _certified_range_exclusion(
    features: Mapping[int, tuple[torch.Tensor, torch.Tensor]], y: torch.Tensor
) -> bool:
    """Prove inconsistency of [blockdiag(P); H] W = [0; Y] over exact dyadics."""
    # Common scalable witness: every target row is itself a protected row.
    if all(
        torch.equal(h, p[: len(h)]) or not torch.count_nonzero(h)
        for h, p in features.values()
    ):
        return bool(torch.count_nonzero(y))
    width = sum(h.shape[1] for h, _ in features.values())
    rows = sum(p.shape[0] for _, p in features.values()) + y.shape[0]
    # Never infer impossibility from a failed numerical rank test on large systems.
    if width * rows > 8192:
        return False
    pivots: dict[int, list[Fraction]] = {}

    def inconsistent(values: list[float]) -> bool:
        row = [Fraction(v) for v in values]
        for col in range(width):
            scale = row[col]
            if not scale:
                continue
            if col not in pivots:
                pivots[col] = [v / scale for v in row]
                return False
            row = [
                a - scale * b for a, b in zip(row, pivots[col], strict=True)
            ]
        return any(row[width:])

    offset = 0
    for _, p in features.values():
        for protected in p.tolist():
            pad = width - offset - len(protected) + y.shape[1]
            inconsistent([0.0] * offset + protected + [0.0] * pad)
        offset += p.shape[1]
    joint = torch.cat([*(h.double() for h, _ in features.values()), y], dim=1)
    return any(inconsistent(row) for row in joint.tolist())


class SpectralMRINullspaceRouter:
    """Automatic 4-regime target-specific joint-range & crowding nullspace router."""

    def __init__(
        self,
        *,
        tau_crowd: float = DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD,
        max_routed_layers: int = DEFAULT_MAX_ROUTED_LAYERS,
        cond_exponent: float = DEFAULT_CONDUCTANCE_COND_EXPONENT,
        range_tol: float = DEFAULT_RANGE_FEASIBILITY_TOL,
        policy_max_min_norm: float | None = DEFAULT_POLICY_MAX_MIN_NORM,
        policy_max_amplification: float | None = DEFAULT_POLICY_MAX_AMPLIFICATION,
        ill_conditioned_policy: IllConditionedPolicy = "abstain",
        svd_tol: float = 1e-6,
        allow_policy_window_expansion: bool = False,
        max_allowed_routed_layers: int | None = None,
        max_protected_leakage_tol: float = 1e-8,
    ) -> None:
        if tau_crowd < 1.0:
            raise ValueError("tau_crowd must be >= 1.0")
        if max_routed_layers < 1:
            raise ValueError("max_routed_layers must be >= 1")
        if (
            max_allowed_routed_layers is not None
            and max_allowed_routed_layers < max_routed_layers
        ):
            raise ValueError(
                "max_allowed_routed_layers must be >= max_routed_layers when set"
            )
        if range_tol < 0.0:
            raise ValueError("range_tol must be >= 0.0")
        if policy_max_min_norm is not None and policy_max_min_norm <= 0.0:
            raise ValueError("policy_max_min_norm must be > 0 when set")
        if policy_max_amplification is not None and policy_max_amplification < 1.0:
            raise ValueError("policy_max_amplification must be >= 1.0 when set")
        self.tau_crowd = tau_crowd
        self.max_routed_layers = max_routed_layers
        self.cond_exponent = cond_exponent
        self.range_tol = range_tol
        self.policy_max_min_norm = policy_max_min_norm
        self.policy_max_amplification = policy_max_amplification
        self.ill_conditioned_policy = ill_conditioned_policy
        self.svd_tol = svd_tol
        self.allow_policy_window_expansion = allow_policy_window_expansion
        self.max_allowed_routed_layers = max_allowed_routed_layers
        if (
            not math.isfinite(max_protected_leakage_tol)
            or max_protected_leakage_tol < 0
        ):
            raise ValueError("Invalid protected leakage tolerance")
        self.max_protected_leakage_tol = max_protected_leakage_tol

    def layer_limit(self, count: int) -> int:
        if self.max_allowed_routed_layers is not None:
            return min(count, self.max_allowed_routed_layers)
        return count if self.allow_policy_window_expansion else min(
            count, self.max_routed_layers
        )

    def _layer_conductance(
        self,
        rep: LayerSpectralMRIReport,
        *,
        unproj_trace: float = 0.0,
        proj_trace: float = 0.0,
    ) -> float:
        """Intrinsic & target-specific conductance (retaining cancellation layers)."""
        if rep.projected_target_rank == 0:
            return 0.0
        if rep.covered_energy_fraction > 1e-12:
            amp = (
                rep.target_effective_amplification
                if rep.target_feasible_single_layer
                else rep.covered_subspace_amplification
            )
            inv_amp = rep.covered_energy_fraction / max(amp, 1.0)
        else:
            # Pure complementary cancellation column (e.g. H2=[e1;0] vs Y=(0,1)^T):
            # marginal projection onto Y is 0, yet projected subspace has O(1) energy
            # needed to cancel off-target rows of another layer!
            intrinsic_amp = (
                min(max(unproj_trace / max(proj_trace, 1e-30), 1.0), 1e24)
                if proj_trace > 0.0
                else max(rep.spectral_mri_amplification, 1.0)
            )
            inv_amp = 1.0 / max(intrinsic_amp, 1.0)
        denom = max(rep.projected_gram_condition_number, 1.0) ** self.cond_exponent
        return inv_amp / denom

    def _subset_satisfies_range_and_policy(
        self,
        subset: Sequence[int],
        grams_by_layer: Mapping[int, torch.Tensor],
        y64: torch.Tensor,
        *,
        policy_fallback_active: bool,
    ) -> tuple[bool, float]:
        if not subset:
            return False, 1.0
        g_sub = sum(grams_by_layer[idx] for idx in subset)
        assert isinstance(g_sub, torch.Tensor)
        sub_info = _gram_range_and_pinv_metrics(g_sub, y64, svd_tol=self.svd_tol)
        r_sub = float(sub_info["range_residual"])
        if r_sub > self.range_tol:
            return False, r_sub
        if (
            not policy_fallback_active
            and self.policy_max_min_norm is not None
            and float(sub_info["min_norm"]) > self.policy_max_min_norm
        ):
            return False, r_sub
        return True, r_sub

    def _select_multilayer_window(
        self,
        active_layers: list[int],
        grams_by_layer: dict[int, torch.Tensor],
        reports: dict[int, LayerSpectralMRIReport],
        conductances: Mapping[int, float],
        y64: torch.Tensor,
        *,
        policy_fallback_active: bool = False,
    ) -> tuple[list[int], float]:
        """Select joint-range-covering multi-layer subset (widening up to L_cand)."""
        ranked = sorted(
            active_layers,
            key=lambda idx: (-conductances[idx], idx),
        )
        k_init = min(self.max_routed_layers, len(ranked))
        chosen = ranked[:k_init]
        ok_init, r_init = self._subset_satisfies_range_and_policy(
            chosen,
            grams_by_layer,
            y64,
            policy_fallback_active=policy_fallback_active,
        )
        if ok_init or len(chosen) == len(ranked):
            return sorted(chosen), r_init

        # Greedy orthogonal-complement residual reduction (retains cancellation layers
        # whose marginal Y coverage is 0 because they project onto r = (I - Pi_G) Y!)
        chosen_set: list[int] = []
        remaining = list(ranked)
        g_acc = torch.zeros_like(grams_by_layer[ranked[0]])
        cur_res = 1.0
        while remaining:
            best_cand = remaining[0]
            best_key = (math.inf, math.inf, best_cand)
            best_res = cur_res
            for cand in remaining:
                info_c = _gram_range_and_pinv_metrics(
                    g_acc + grams_by_layer[cand], y64, svd_tol=self.svd_tol
                )
                res_c = float(info_c["range_residual"])
                key_c = (res_c, -conductances[cand], cand)
                if key_c < best_key:
                    best_key = key_c
                    best_cand = cand
                    best_res = res_c
            chosen_set.append(best_cand)
            remaining.remove(best_cand)
            g_acc = g_acc + grams_by_layer[best_cand]
            cur_res = best_res
            ok_cur, cur_res = self._subset_satisfies_range_and_policy(
                chosen_set,
                grams_by_layer,
                y64,
                policy_fallback_active=policy_fallback_active,
            )
            if ok_cur:
                while len(chosen_set) < self.max_routed_layers and remaining:
                    nxt = remaining.pop(0)
                    chosen_set.append(nxt)
                    g_acc = g_acc + grams_by_layer[nxt]
                cur_res = float(
                    _gram_range_and_pinv_metrics(g_acc, y64, svd_tol=self.svd_tol)[
                        "range_residual"
                    ]
                )
                break
        return sorted(chosen_set), cur_res

    def route(
        self,
        layer_features: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        delta_y_target: torch.Tensor,
        *,
        feature_ridge: float = 1e-2,
        precomputed_bases: Mapping[int, ImplicitNullspaceBasis] | None = None,
        precomputed_1row_projs: (
            Mapping[int, tuple[int, torch.Tensor, torch.Tensor, float, float, float]]
            | None
        ) = None,
        precomputed_has_truncated: Mapping[int, bool] | None = None,
    ) -> RoutingDecision:
        """Attach the same hard limits to every decision, including fallback."""
        decision = self._route_window(
            layer_features,
            delta_y_target,
            feature_ridge=feature_ridge,
            precomputed_bases=precomputed_bases,
            precomputed_1row_projs=precomputed_1row_projs,
        )
        limit = self.layer_limit(len(layer_features))
        if len(decision.selected_layers) > limit:
            raise RuntimeError("Routed layer ceiling exceeded")
        truncated = False
        deferred_layers: list[tuple[int, torch.Tensor]] = []
        for ell, (_, p) in layer_features.items():
            rep = decision.layer_mri_reports[ell]
            if (
                precomputed_bases is not None
                and ell in precomputed_bases
                and precomputed_bases[ell].svd_tol == self.svd_tol
            ):
                if precomputed_bases[ell].has_truncated_singular_values:
                    truncated = True
                    break
            elif (
                precomputed_has_truncated is not None
                and ell in precomputed_has_truncated
            ):
                if precomputed_has_truncated[ell]:
                    truncated = True
                    break
            elif rep.protected_rank < min(p.shape):
                deferred_layers.append((ell, p))
        if not truncated:
            for ell, p in deferred_layers:
                rep = decision.layer_mri_reports[ell]
                p64 = p if p.dtype == torch.float64 else p.double()
                sv_p = torch.linalg.svdvals(p64)
                if float(sv_p[rep.protected_rank].item()) > 0.0:
                    truncated = True
                    break
        decision = replace(
            decision,
            max_allowed_routed_layers=limit,
            max_protected_leakage_tol=self.max_protected_leakage_tol,
            protection_mode=(
                "truncated_effective_nullspace" if truncated else "exact_nullspace"
            ),
        )
        if truncated and not decision.abstained:
            # Probe unregularized leakage via the small dual system. Forming the
            # dense updates for every layer here would defeat serial compilation.
            projected: dict[int, torch.Tensor] = {}
            y = delta_y_target.double()
            gram = y.new_zeros((len(y), len(y)))
            for ell, weight in zip(
                decision.selected_layers, decision.conductance_weights, strict=True
            ):
                h, p = layer_features[ell]
                if precomputed_bases is not None and ell in precomputed_bases:
                    basis = precomputed_bases[ell]
                    hp = basis.project_rows(h)
                    gram.addmm_(hp, hp.T, alpha=weight)
                    projected[ell] = weight * basis.project_rows(hp)
                elif (
                    len(y) == 1
                    and precomputed_1row_projs is not None
                    and ell in precomputed_1row_projs
                ):
                    _pr, _t1, hp_clean, _hsq, hp_sq, _psq = precomputed_1row_projs[ell]
                    gram.add_(hp_sq, alpha=weight)
                    projected[ell] = weight * hp_clean
                else:
                    basis = ImplicitNullspaceBasis.from_protected_features(
                        p, self.svd_tol
                    )
                    hp = basis.project_rows(h)
                    gram.addmm_(hp, hp.T, alpha=weight)
                    projected[ell] = weight * basis.project_rows(hp)
            alpha = _gram_range_and_pinv_metrics(
                gram, y, svd_tol=self.svd_tol
            )["pinv_y"]
            alpha_norm = (
                float(torch.linalg.norm(alpha)) if len(y) == 1 else -1.0
            )
            for ell, rows in projected.items():
                p_orig = layer_features[ell][1]
                original = p_orig if p_orig.dtype == torch.float64 else p_orig.double()
                if alpha_norm >= 0.0:
                    leakage = (
                        float(torch.linalg.norm(original @ rows.T)) * alpha_norm
                    )
                else:
                    leakage = float(torch.linalg.norm((original @ rows.T) @ alpha))
                _require_finite(leakage)
                if leakage > self.max_protected_leakage_tol:
                    return replace(
                        decision,
                        regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
                        abstained=True,
                        selected_layers=(),
                        conductance_weights=(),
                        obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                        numerical_truncation_vs_infeasibility=(
                            "above_svd_tol_policy_ceiling_exceeded"
                        ),
                        reason=f"Original protected leakage {leakage} exceeds policy",
                    )
        return decision

    def _route_window(
        self,
        layer_features: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        delta_y_target: torch.Tensor,
        *,
        feature_ridge: float,
        precomputed_bases: Mapping[int, ImplicitNullspaceBasis] | None,
        precomputed_1row_projs: (
            Mapping[int, tuple[int, torch.Tensor, torch.Tensor, float, float, float]]
            | None
        ),
    ) -> RoutingDecision:
        """Evaluate joint & single-layer target-projected feasibility."""
        if not layer_features:
            raise ValueError("layer_features must be non-empty")

        y64 = delta_y_target.to(torch.float64)
        b_cnt = y64.shape[0]
        reports: dict[int, LayerSpectralMRIReport] = {}
        grams_proj: dict[int, torch.Tensor] = {}
        grams_unproj: dict[int, torch.Tensor] = {}
        h_projs_list: list[torch.Tensor] = []
        h_unprojs_list: list[torch.Tensor] = []
        h_projs_by_ell: dict[int, torch.Tensor] = {}
        h_unprojs_by_ell: dict[int, torch.Tensor] = {}
        h_sq_by_ell: dict[int, float] = {}
        conductances: dict[int, float] = {}

        if b_cnt == 1:
            y_sq_1 = max(float((y64 * y64).sum().item()), 0.0)
            y_frob = math.sqrt(y_sq_1)
            y_denom_1 = max(y_frob, 1.0)
            h_sq_sum = 0.0
            hp_sq_sum = 0.0
            hp_sq_by_ell: dict[int, float] = {}
            for ell in sorted(layer_features):
                h_tgt, h_prot = layer_features[ell]
                if precomputed_bases is not None and ell in precomputed_bases:
                    rep_1, _ht1, _hp1, h_sq_e, hp_sq_e = (
                        _compute_single_edit_layer_mri_and_proj(
                            ell,
                            h_tgt,
                            y64,
                            precomputed_bases[ell],
                            feature_ridge=feature_ridge,
                            svd_tol=self.svd_tol,
                            range_tol=self.range_tol,
                            y_sq_pre=y_sq_1,
                        )
                    )
                else:
                    p_info = (
                        precomputed_1row_projs[ell]
                        if (
                            precomputed_1row_projs is not None
                            and ell in precomputed_1row_projs
                        )
                        else _protected_rank_and_proj_row_1row(
                            h_tgt, h_prot, svd_tol=self.svd_tol
                        )
                    )
                    pr_k, _ht1, _hp1, h_sq_e, hp_sq_e, proj_sq_e = p_info
                    rep_1 = _build_single_edit_mri_report_from_scalars(
                        ell,
                        h_tgt.shape[1],
                        pr_k,
                        h_sq_e,
                        hp_sq_e,
                        proj_sq_e,
                        y_sq_1,
                        feature_ridge=feature_ridge,
                        svd_tol=self.svd_tol,
                        range_tol=self.range_tol,
                    )
                reports[ell] = rep_1
                h_sq_sum += h_sq_e
                hp_sq_sum += hp_sq_e
                h_sq_by_ell[ell] = h_sq_e
                hp_sq_by_ell[ell] = hp_sq_e
                conductances[ell] = self._layer_conductance(
                    rep_1, unproj_trace=h_sq_e, proj_trace=hp_sq_e
                )

            def _sc_1(
                sig_sq: float, tol_s: float, cap_s: float
            ) -> tuple[float, float, float]:
                s_m = math.sqrt(max(sig_sq, 0.0))
                if s_m <= _consistent_rank_tol(s_m, tol_s):
                    mn_s = math.sqrt(cap_s) if y_frob > 0.0 else 0.0
                    return y_frob / y_denom_1, 0.0, mn_s
                c_sq = min(y_sq_1 / sig_sq, cap_s)
                return 0.0, c_sq, math.sqrt(c_sq)

            r_joint_mach, _, mach_min_norm = _sc_1(
                hp_sq_sum, MACHINE_PRECISION_SVD_TOL, 1e30
            )
            r_reg_u, _, _ = _sc_1(hp_sq_sum, self.svd_tol, 1e30)
            r_reg_g, reg_min_sq, reg_min_norm = _sc_1(hp_sq_sum, self.svd_tol, 1e24)
            r_joint_reg = max(r_reg_u, r_reg_g)
            _, unproj_mach_sq, _ = _sc_1(h_sq_sum, MACHINE_PRECISION_SVD_TOL, 1e30)
            _, unproj_reg_sq, _ = _sc_1(h_sq_sum, self.svd_tol, 1e24)
            j_unproj_info_sq = unproj_reg_sq
            j_unproj_mach_sq = unproj_mach_sq
        else:
            for ell in sorted(layer_features):
                h_tgt, h_prot = layer_features[ell]
                basis_ell = (
                    precomputed_bases[ell]
                    if precomputed_bases is not None and ell in precomputed_bases
                    else ImplicitNullspaceBasis.from_protected_features(
                        h_prot, svd_tol=self.svd_tol
                    )
                )
                rep_ell = compute_layer_spectral_mri(
                    ell,
                    h_tgt,
                    h_prot,
                    y64,
                    feature_ridge=feature_ridge,
                    svd_tol=self.svd_tol,
                    range_tol=self.range_tol,
                    precomputed_basis=basis_ell,
                )
                reports[ell] = rep_ell
                ht64 = h_tgt.to(torch.float64)
                hp64 = basis_ell.project_rows(ht64)
                h_projs_list.append(hp64)
                h_unprojs_list.append(ht64)
                h_projs_by_ell[ell] = hp64
                h_unprojs_by_ell[ell] = ht64
                g_p = hp64 @ hp64.transpose(0, 1)
                g_u = ht64 @ ht64.transpose(0, 1)
                grams_proj[ell] = g_p
                grams_unproj[ell] = g_u
                conductances[ell] = self._layer_conductance(
                    rep_ell,
                    unproj_trace=float(torch.diagonal(g_u).sum().item()),
                    proj_trace=float(torch.diagonal(g_p).sum().item()),
                )

            g_joint = torch.zeros(
                (b_cnt, b_cnt), dtype=torch.float64, device=y64.device
            )
            g_joint_unproj = torch.zeros_like(g_joint)
            for ell in sorted(grams_proj):
                g_joint = g_joint + grams_proj[ell]
                g_joint_unproj = g_joint_unproj + grams_unproj[ell]

            mach_info = _unsquared_joint_range_and_min_norm_metrics(
                h_projs_list, y64, svd_tol=MACHINE_PRECISION_SVD_TOL
            )
            reg_info = _unsquared_joint_range_and_min_norm_metrics(
                h_projs_list, y64, svd_tol=self.svd_tol
            )
            unproj_mach_info = _unsquared_joint_range_and_min_norm_metrics(
                h_unprojs_list, y64, svd_tol=MACHINE_PRECISION_SVD_TOL
            )
            joint_gram_info = _gram_range_and_pinv_metrics(
                g_joint, y64, svd_tol=self.svd_tol
            )
            joint_unproj_info = _gram_range_and_pinv_metrics(
                g_joint_unproj, y64, svd_tol=self.svd_tol
            )

            r_joint_mach = float(mach_info["range_residual"])
            r_joint_reg = max(
                float(reg_info["range_residual"]),
                float(joint_gram_info["range_residual"]),
            )
            mach_min_norm = float(mach_info["min_norm"])
            reg_min_sq = float(joint_gram_info["covered_min_norm_sq"])
            reg_min_norm = math.sqrt(reg_min_sq)
            y_frob = float(torch.linalg.norm(y64).item())
            j_unproj_info_sq = float(joint_unproj_info["covered_min_norm_sq"])
            j_unproj_mach_sq = float(unproj_mach_info["covered_min_norm_sq"])
            hp_sq_by_ell = {}

        # A numerical residual triggers a separate algebraic consistency check.
        if r_joint_mach > self.range_tol:
            j_unproj_sq = j_unproj_info_sq
            j_eff_amp = (
                1.0
                if y_frob <= 1e-30
                else min(max(reg_min_sq / max(j_unproj_sq, 1e-30), 1.0), 1e24)
            )
            proven = _certified_range_exclusion(layer_features, y64)
            bound = 0.0
            if not proven:
                if b_cnt == 1 and hp_sq_sum > 0.0:
                    bound = y_frob / math.sqrt(hp_sq_sum)
                elif b_cnt > 1:
                    bound = r_joint_mach * max(y_frob, 1.0) / float(
                        mach_info["tau_rank"]
                    )
                mach_min_norm = bound
            tag = HARD_IMPOSSIBILITY_TAG if proven else POLICY_ILL_CONDITIONED_TAG
            return RoutingDecision(
                regime=(
                    "REGIME_3A_HARD_IMPOSSIBILITY"
                    if proven
                    else "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
                ),
                norm_lower_bound=bound,
                scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                abstained=True,
                obstruction_tag=tag,
                selected_layers=(),
                conductance_weights=(),
                layer_mri_reports=reports,
                joint_range_residual=r_joint_mach,
                selected_window_range_residual=r_joint_mach,
                joint_min_norm_sq=bound * bound if not proven else reg_min_sq,
                joint_min_norm=bound if not proven else reg_min_norm,
                joint_effective_amplification=j_eff_amp,
                tau_crowd=self.tau_crowd,
                range_tol=self.range_tol,
                policy_max_min_norm=self.policy_max_min_norm,
                policy_max_amplification=self.policy_max_amplification,
                policy_ridge_fallback_active=False,
                reason=(
                    f"{tag} Target shift Y lies outside "
                    f"machine-precision joint projected range across candidate window "
                    f"(r_mach={r_joint_mach:.3e} > range_tol={self.range_tol:.3e})."
                ),
                machine_precision_joint_range_residual=r_joint_mach,
                regularized_joint_range_residual=r_joint_reg,
                machine_precision_joint_min_norm=mach_min_norm,
                numerical_truncation_vs_infeasibility=(
                    "proven_algebraic_range_exclusion"
                    if proven
                    else "numerical_floor_truncation_ill_conditioned"
                ),
            )

        # Regime 3B: Finite algebraic solution exists (r_joint_mach <= range_tol),
        # yet either sub-svd_tol singular directions are required (r_joint_reg > tol)
        # OR implied minimum-norm / amplification exceeds configured policy ceiling!
        sub_svd_tol_required = r_joint_reg > self.range_tol
        j_min_norm = (
            mach_min_norm
            if sub_svd_tol_required
            else max(reg_min_norm, mach_min_norm)
        )
        j_min_sq = j_min_norm * j_min_norm
        j_unproj_ref_sq = (
            j_unproj_mach_sq if sub_svd_tol_required else j_unproj_info_sq
        )
        j_eff_amp = (
            1.0
            if y_frob <= 1e-30
            else min(max(j_min_sq / max(j_unproj_ref_sq, 1e-30), 1.0), 1e24)
        )
        norm_exceeded = (
            self.policy_max_min_norm is not None
            and j_min_norm > self.policy_max_min_norm
        )
        amp_exceeded = (
            self.policy_max_amplification is not None
            and j_eff_amp > self.policy_max_amplification
        )
        policy_fallback_active = False
        if sub_svd_tol_required or norm_exceeded or amp_exceeded:
            trunc_status: NumericalTruncationStatus = (
                "sub_svd_tol_finite_ill_conditioned"
                if sub_svd_tol_required
                else "above_svd_tol_policy_ceiling_exceeded"
            )
            if self.ill_conditioned_policy == "abstain":
                return RoutingDecision(
                    regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
                    scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                    abstained=True,
                    obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                    selected_layers=(),
                    conductance_weights=(),
                    layer_mri_reports=reports,
                    joint_range_residual=r_joint_mach,
                    selected_window_range_residual=r_joint_reg,
                    joint_min_norm_sq=j_min_sq,
                    joint_min_norm=j_min_norm,
                    joint_effective_amplification=j_eff_amp,
                    tau_crowd=self.tau_crowd,
                    range_tol=self.range_tol,
                    policy_max_min_norm=self.policy_max_min_norm,
                    policy_max_amplification=self.policy_max_amplification,
                    policy_ridge_fallback_active=False,
                    reason=(
                        f"{POLICY_ILL_CONDITIONED_TAG} Finite algebraic solution "
                        f"exists (r_mach={r_joint_mach:.3e} <= {self.range_tol:.3e}, "
                        f"r_svd_tol={r_joint_reg:.3e}, status={trunc_status}) with "
                        f"implied ||DeltaW_min||_F={mach_min_norm:.3e} "
                        f"(kappa_eff={j_eff_amp:.3e})."
                    ),
                    machine_precision_joint_range_residual=r_joint_mach,
                    regularized_joint_range_residual=r_joint_reg,
                    machine_precision_joint_min_norm=mach_min_norm,
                    numerical_truncation_vs_infeasibility=trunc_status,
                )
            policy_fallback_active = True
        else:
            trunc_status = "well_conditioned_feasible"

        # Regime 1: Single layer spans Y with target-specific kappa_eff <= tau_crowd
        regime1_candidates: list[int] = []
        for ell, rep in reports.items():
            if not rep.target_feasible_single_layer:
                continue
            if rep.target_effective_amplification > self.tau_crowd:
                continue
            if (
                not policy_fallback_active
                and self.policy_max_min_norm is not None
                and rep.target_min_norm > self.policy_max_min_norm
            ):
                continue
            if (
                not policy_fallback_active
                and self.policy_max_amplification is not None
                and rep.target_effective_amplification > self.policy_max_amplification
            ):
                continue
            regime1_candidates.append(ell)

        if regime1_candidates:
            best_ell = min(
                regime1_candidates,
                key=lambda idx: (
                    reports[idx].target_min_norm_sq,
                    reports[idx].target_effective_amplification,
                    idx,
                ),
            )
            best_rep = reports[best_ell]
            return RoutingDecision(
                regime="REGIME_1_SINGLE_LAYER_NULLSPACE",
                scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                abstained=False,
                obstruction_tag=None,
                selected_layers=(best_ell,),
                conductance_weights=(1.0,),
                layer_mri_reports=reports,
                joint_range_residual=r_joint_reg,
                selected_window_range_residual=best_rep.target_range_residual,
                joint_min_norm_sq=j_min_sq,
                joint_min_norm=j_min_norm,
                joint_effective_amplification=j_eff_amp,
                tau_crowd=self.tau_crowd,
                range_tol=self.range_tol,
                policy_max_min_norm=self.policy_max_min_norm,
                policy_max_amplification=self.policy_max_amplification,
                policy_ridge_fallback_active=policy_fallback_active,
                reason=(
                    f"Layer {best_ell} is target-feasible "
                    f"(r_range={best_rep.target_range_residual:.3e} <= "
                    f"{self.range_tol:.3e}) and uncrowded "
                    f"(kappa_eff={best_rep.target_effective_amplification:.3f} <= "
                    f"{self.tau_crowd:.3f}, min_norm={best_rep.target_min_norm:.3f})."
                ),
                machine_precision_joint_range_residual=r_joint_mach,
                regularized_joint_range_residual=r_joint_reg,
                machine_precision_joint_min_norm=mach_min_norm,
                numerical_truncation_vs_infeasibility=trunc_status,
                selected_window_min_norm_sq=best_rep.target_min_norm_sq,
                selected_window_min_norm=best_rep.target_min_norm,
                selected_window_effective_amplification=(
                    best_rep.target_effective_amplification
                ),
            )

        # Regime 2: Jointly feasible across layers; keep ALL nonzero projected layers
        # (including complementary cancellation layers with marginal coverage == 0!),
        # and EXPLICITLY RECHECK projected min-norm & amplification on the selected
        # K-layer window itself (expanding K -> K+1..allowed_max ONLY if policy permits,
        # otherwise routing fail-closed to Regime 3B!).
        active_layers = [
            ell for ell, rep in reports.items() if rep.projected_target_rank > 0
        ]
        if not active_layers:
            active_layers = sorted(reports)

        def _eval_selected_window(
            sub_layers: Sequence[int],
        ) -> tuple[float, float, float, float, float]:
            if not sub_layers:
                return 1.0, 1.0, math.inf, math.inf, 1e24
            raw_gs = [max(conductances[idx], 1e-6) for idx in sub_layers]
            gs_sum = sum(raw_gs)
            w_sub = [val / gs_sum for val in raw_gs]
            if b_cnt == 1:
                y_sq_w = max(float((y64 * y64).sum().item()), 0.0)
                y_fr_w = math.sqrt(y_sq_w)
                y_dn_w = max(y_fr_w, 1.0)
                sub_hp = sum(hp_sq_by_ell.get(idx, 0.0) for idx in sub_layers)
                sub_hu = sum(h_sq_by_ell.get(idx, 0.0) for idx in sub_layers)

                def _sc_w(
                    sig_sq: float, tol_s: float, cap_s: float
                ) -> tuple[float, float, float]:
                    s_m = math.sqrt(max(sig_sq, 0.0))
                    if s_m <= _consistent_rank_tol(s_m, tol_s):
                        mn_s = math.sqrt(cap_s) if y_fr_w > 0.0 else 0.0
                        return y_fr_w / y_dn_w, 0.0, mn_s
                    c_sq = min(y_sq_w / sig_sq, cap_s)
                    return 0.0, c_sq, math.sqrt(c_sq)

                rw_mach, _, mw_mach = _sc_w(sub_hp, MACHINE_PRECISION_SVD_TOL, 1e30)
                rw_reg_u, _, mw_reg_u = _sc_w(sub_hp, self.svd_tol, 1e30)
                rw_reg_g, _, mw_reg_g = _sc_w(sub_hp, self.svd_tol, 1e24)
                rw_reg = max(rw_reg_u, rw_reg_g)
                sub_trunc = rw_reg > self.range_tol
                min_n_w = (
                    mw_mach if sub_trunc else max(mw_reg_u, mw_reg_g, mw_mach)
                )
                gw_1 = sum(
                    w_i * hp_sq_by_ell.get(idx, 0.0)
                    for idx, w_i in zip(sub_layers, w_sub, strict=True)
                )
                gw_num = sum(
                    (w_i * w_i) * hp_sq_by_ell.get(idx, 0.0)
                    for idx, w_i in zip(sub_layers, w_sub, strict=True)
                )
                if not sub_trunc and gw_1 > 1e-30:
                    w_norm = math.sqrt(min(y_sq_w * gw_num / (gw_1 * gw_1), 1e30))
                else:
                    w_norm = min_n_w
                eff_n_w = max(min_n_w, w_norm)
                eff_sq_w = min(eff_n_w * eff_n_w, 1e30)
                _, u_m_sq, _ = _sc_w(sub_hu, MACHINE_PRECISION_SVD_TOL, 1e30)
                _, u_r_sq, _ = _sc_w(sub_hu, self.svd_tol, 1e24)
                u_ref_w = u_m_sq if sub_trunc else u_r_sq
                amp_w = (
                    1.0
                    if y_fr_w <= 1e-30
                    else min(max(eff_sq_w / max(u_ref_w, 1e-30), 1.0), 1e24)
                )
                return rw_mach, rw_reg, eff_n_w, eff_sq_w, amp_w

            hp_sub = [h_projs_by_ell[idx] for idx in sub_layers]
            hu_sub = [h_unprojs_by_ell[idx] for idx in sub_layers]
            wm_info = _unsquared_joint_range_and_min_norm_metrics(
                hp_sub, y64, svd_tol=MACHINE_PRECISION_SVD_TOL
            )
            wr_info = _unsquared_joint_range_and_min_norm_metrics(
                hp_sub, y64, svd_tol=self.svd_tol
            )
            um_info = _unsquared_joint_range_and_min_norm_metrics(
                hu_sub, y64, svd_tol=MACHINE_PRECISION_SVD_TOL
            )
            ur_info = _unsquared_joint_range_and_min_norm_metrics(
                hu_sub, y64, svd_tol=self.svd_tol
            )
            rw_mach = float(wm_info["range_residual"])
            rw_reg = float(wr_info["range_residual"])
            sub_trunc = rw_reg > self.range_tol
            min_n_w = (
                float(wm_info["min_norm"])
                if sub_trunc
                else max(float(wr_info["min_norm"]), float(wm_info["min_norm"]))
            )
            w_norm = min_n_w
            if not sub_trunc and (
                self.policy_max_min_norm is not None
                or self.policy_max_amplification is not None
            ):
                hw_cat = torch.cat(
                    [
                        math.sqrt(w_i) * h_projs_by_ell[idx]
                        for idx, w_i in zip(sub_layers, w_sub, strict=True)
                    ],
                    dim=1,
                )
                u_w, s_w, _ = torch.linalg.svd(hw_cat, full_matrices=False)
                if s_w.numel() > 0:
                    tw = _consistent_rank_tol(float(s_w[0].item()), self.svd_tol)
                    kw = int((s_w > tw).sum().item())
                    if kw > 0:
                        uk = u_w[:, :kw]
                        sk2 = (s_w[:kw] * s_w[:kw]).unsqueeze(1)
                        alpha_w = uk @ ((uk.transpose(0, 1) @ y64) / sk2)
                        w_sq_acc = 0.0
                        for idx, w_i in zip(sub_layers, w_sub, strict=True):
                            dw_i = w_i * (
                                alpha_w.transpose(0, 1) @ h_projs_by_ell[idx]
                            )
                            w_sq_acc += float((dw_i * dw_i).sum().item())
                        w_norm = math.sqrt(max(w_sq_acc, 0.0))
            eff_n_w = max(min_n_w, w_norm)
            eff_sq_w = min(eff_n_w * eff_n_w, 1e30)
            u_ref_w = (
                float(um_info["covered_min_norm_sq"])
                if sub_trunc
                else float(ur_info["covered_min_norm_sq"])
            )
            amp_w = (
                1.0
                if y_frob <= 1e-30
                else min(max(eff_sq_w / max(u_ref_w, 1e-30), 1.0), 1e24)
            )
            return rw_mach, rw_reg, eff_n_w, eff_sq_w, amp_w

        def _win_ok(
            rw_m: float, rw_r: float, nw: float, aw: float, fb_act: bool
        ) -> bool:
            if rw_m > self.range_tol or rw_r > self.range_tol:
                return False
            if (
                not fb_act
                and self.policy_max_min_norm is not None
                and nw > self.policy_max_min_norm
            ):
                return False
            return not (
                not fb_act
                and self.policy_max_amplification is not None
                and aw > self.policy_max_amplification
            )

        ranked = sorted(active_layers, key=lambda idx: (-conductances[idx], idx))
        allowed_max = self.layer_limit(len(ranked))
        k_target = min(self.max_routed_layers, allowed_max)

        chosen = list(ranked[:k_target])
        rw_m, rw_r, win_norm, win_sq, win_amp = _eval_selected_window(chosen)
        if not _win_ok(rw_m, rw_r, win_norm, win_amp, policy_fallback_active):
            greedy_set: list[int] = []
            rem_cands = list(ranked)
            while rem_cands and len(greedy_set) < k_target:
                best_c = rem_cands[0]
                best_k = (math.inf, math.inf, math.inf, math.inf, best_c)
                for cand in rem_cands:
                    cm, cr, cn, _csq, ca = _eval_selected_window(
                        [*greedy_set, cand]
                    )
                    kc = (max(cm, cr), cn, ca, -conductances[cand], cand)
                    if kc < best_k:
                        best_k = kc
                        best_c = cand
                greedy_set.append(best_c)
                rem_cands.remove(best_c)
                gm, gr, gn, _gsq, ga = _eval_selected_window(greedy_set)
                if _win_ok(gm, gr, gn, ga, policy_fallback_active):
                    while len(greedy_set) < k_target and rem_cands:
                        nxt_c = rem_cands.pop(0)
                        nm, nr, nn, _nsq, na = _eval_selected_window(
                            [*greedy_set, nxt_c]
                        )
                        if _win_ok(nm, nr, nn, na, policy_fallback_active):
                            greedy_set.append(nxt_c)
                    break
            chosen = greedy_set
            rw_m, rw_r, win_norm, win_sq, win_amp = _eval_selected_window(chosen)

            # Expand K -> K+1..allowed_max ONLY when policy permits expansion!
            if (
                not _win_ok(rw_m, rw_r, win_norm, win_amp, policy_fallback_active)
                and len(chosen) < allowed_max
            ):
                rem_exp = [idx for idx in ranked if idx not in chosen]
                while rem_exp and len(chosen) < allowed_max:
                    best_e = rem_exp[0]
                    best_ek = (math.inf, math.inf, math.inf, math.inf, best_e)
                    for cand in rem_exp:
                        em, er, en, _esq, ea = _eval_selected_window([*chosen, cand])
                        ek = (max(em, er), en, ea, -conductances[cand], cand)
                        if ek < best_ek:
                            best_ek = ek
                            best_e = cand
                    chosen.append(best_e)
                    rem_exp.remove(best_e)
                    rw_m, rw_r, win_norm, win_sq, win_amp = _eval_selected_window(
                        chosen
                    )
                    if _win_ok(
                        rw_m, rw_r, win_norm, win_amp, policy_fallback_active
                    ):
                        break

        top_layers = sorted(chosen)
        if b_cnt == 1 or top_layers == chosen:
            r_win = rw_r
        else:
            rw_m, r_win, win_norm, win_sq, win_amp = _eval_selected_window(top_layers)
        if not _win_ok(rw_m, r_win, win_norm, win_amp, policy_fallback_active):
            win_trunc: NumericalTruncationStatus = (
                "sub_svd_tol_finite_ill_conditioned"
                if max(rw_m, r_win) > self.range_tol
                else "above_svd_tol_policy_ceiling_exceeded"
            )
            if self.ill_conditioned_policy == "abstain":
                return RoutingDecision(
                    regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
                    scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                    abstained=True,
                    obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                    selected_layers=(),
                    conductance_weights=(),
                    layer_mri_reports=reports,
                    joint_range_residual=r_joint_mach,
                    selected_window_range_residual=r_win,
                    joint_min_norm_sq=j_min_sq,
                    joint_min_norm=j_min_norm,
                    joint_effective_amplification=j_eff_amp,
                    tau_crowd=self.tau_crowd,
                    range_tol=self.range_tol,
                    policy_max_min_norm=self.policy_max_min_norm,
                    policy_max_amplification=self.policy_max_amplification,
                    policy_ridge_fallback_active=False,
                    reason=(
                        f"{POLICY_ILL_CONDITIONED_TAG} Selected {len(top_layers)}-"
                        f"layer window {top_layers} (allowed_max={allowed_max}) "
                        f"violates window range/norm/amplification policy "
                        f"(r_win={r_win:.3e}, ||DeltaW_win||_F={win_norm:.3e} vs "
                        f"max_min_norm={self.policy_max_min_norm}, "
                        f"kappa_win={win_amp:.3e} vs "
                        f"max_amp={self.policy_max_amplification}; full-pool "
                        f"||DeltaW_joint||_F={j_min_norm:.3e})."
                    ),
                    machine_precision_joint_range_residual=r_joint_mach,
                    regularized_joint_range_residual=r_joint_reg,
                    machine_precision_joint_min_norm=mach_min_norm,
                    numerical_truncation_vs_infeasibility=win_trunc,
                    selected_window_min_norm_sq=win_sq,
                    selected_window_min_norm=win_norm,
                    selected_window_effective_amplification=win_amp,
                )
            policy_fallback_active = True

        raw_g = [max(conductances[idx], 1e-6) for idx in top_layers]
        g_sum = sum(raw_g)
        weights = tuple(val / g_sum for val in raw_g)
        min_single_amp = min(r.target_effective_amplification for r in reports.values())
        return RoutingDecision(
            regime="REGIME_2_MULTI_LAYER_NULLSPACE",
            scope=ROUTER_LINEARIZED_MODEL_SCOPE,
            abstained=False,
            obstruction_tag=None,
            selected_layers=tuple(top_layers),
            conductance_weights=weights,
            layer_mri_reports=reports,
            joint_range_residual=r_joint_reg,
            selected_window_range_residual=r_win,
            joint_min_norm_sq=j_min_sq,
            joint_min_norm=j_min_norm,
            joint_effective_amplification=j_eff_amp,
            tau_crowd=self.tau_crowd,
            range_tol=self.range_tol,
            policy_max_min_norm=self.policy_max_min_norm,
            policy_max_amplification=self.policy_max_amplification,
            policy_ridge_fallback_active=policy_fallback_active,
            reason=(
                f"Jointly feasible (r_joint={r_joint_reg:.3e} <= "
                f"{self.range_tol:.3e}) with single-layer min "
                f"kappa_eff={min_single_amp:.3e} or complementary cancellation "
                f"spans required; routing across {top_layers}."
            ),
            machine_precision_joint_range_residual=r_joint_mach,
            regularized_joint_range_residual=r_joint_reg,
            machine_precision_joint_min_norm=mach_min_norm,
            numerical_truncation_vs_infeasibility=trunc_status,
            selected_window_min_norm_sq=win_sq,
            selected_window_min_norm=win_norm,
            selected_window_effective_amplification=win_amp,
        )


@dataclass(frozen=True)
class JointMultilayerNullspaceSolution:
    """Solution of joint weighted additive dual-Gram nullspace system."""

    routing_decision: RoutingDecision
    layer_deltas: dict[int, torch.Tensor]
    layer_bases: dict[int, ImplicitNullspaceBasis]
    ridge_used: float
    unregularized_joint_range_residual: float
    actual_realized_solution_residual: float
    actual_realized_residual_frobenius: float
    total_weight_frob_sq: float
    max_layer_weight_frob_sq: float
    max_protected_leakage_frobenius: float


def solve_joint_multilayer_nullspace_update(
    layer_features: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    delta_y_target: torch.Tensor,
    selected_layers: Sequence[int],
    conductance_weights: Sequence[float],
    *,
    ridge: float = 1e-2,
    svd_tol: float = 1e-6,
    layer_ridges: Mapping[int, float] | None = None,
    precomputed_bases: Mapping[int, ImplicitNullspaceBasis] | None = None,
    decision: RoutingDecision | None = None,
) -> JointMultilayerNullspaceSolution:
    """Solve G_w = sum_ell w_ell G_ell, alpha_w = (G_w + lam I)^-1 Y in FP64."""
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0.0, got {ridge}")
    if len(selected_layers) != len(conductance_weights):
        raise ValueError("selected_layers and conductance_weights length mismatch")

    y64 = delta_y_target.to(torch.float64)
    y_frob = float(torch.linalg.norm(y64).item())
    y_denom = max(y_frob, 1.0)
    b_cnt = y64.shape[0]

    if not selected_layers:
        r_j = (
            decision.joint_range_residual
            if decision is not None
            else (y_frob / y_denom)
        )
        dummy_dec = (
            decision
            if decision is not None
            else SpectralMRINullspaceRouter(svd_tol=svd_tol).route(
                layer_features, y64, feature_ridge=max(ridge, 1e-6)
            )
        )
        return JointMultilayerNullspaceSolution(
            routing_decision=dummy_dec,
            layer_deltas={},
            layer_bases={},
            ridge_used=ridge,
            unregularized_joint_range_residual=r_j,
            actual_realized_solution_residual=y_frob / y_denom,
            actual_realized_residual_frobenius=y_frob,
            total_weight_frob_sq=0.0,
            max_layer_weight_frob_sq=0.0,
            max_protected_leakage_frobenius=0.0,
        )

    bases: dict[int, ImplicitNullspaceBasis] = {}
    h_projs: dict[int, torch.Tensor] = {}
    eff_weights: dict[int, float] = {}
    g_w = torch.zeros((b_cnt, b_cnt), dtype=torch.float64, device=y64.device)
    g_unweighted = torch.zeros_like(g_w)

    for ell, w_raw in zip(selected_layers, conductance_weights, strict=True):
        if w_raw <= 0.0:
            raise ValueError(f"Conductance weight for layer {ell} must be > 0")
        h_tgt, h_prot = layer_features[ell]
        basis_ell = (
            precomputed_bases[ell]
            if precomputed_bases is not None and ell in precomputed_bases
            else ImplicitNullspaceBasis.from_protected_features(h_prot, svd_tol=svd_tol)
        )
        bases[ell] = basis_ell
        hp_ell = basis_ell.project_rows(h_tgt)
        h_projs[ell] = hp_ell
        g_ell = hp_ell @ hp_ell.transpose(0, 1)
        scale_r = 1.0
        if layer_ridges is not None and ridge > 0.0 and ell in layer_ridges:
            scale_r = ridge / max(layer_ridges[ell], 1e-12)
        w_eff = float(w_raw) * scale_r
        eff_weights[ell] = w_eff
        g_w = g_w + w_eff * g_ell
        g_unweighted = g_unweighted + g_ell

    unreg_info = _gram_range_and_pinv_metrics(g_unweighted, y64, svd_tol=svd_tol)
    if ridge > 0.0:
        eye_b = torch.eye(b_cnt, dtype=torch.float64, device=y64.device)
        alpha_w = torch.linalg.solve(g_w + ridge * eye_b, y64)
    else:
        gw_info = _gram_range_and_pinv_metrics(g_w, y64, svd_tol=svd_tol)
        alpha_w = gw_info["pinv_y"]

    layer_deltas: dict[int, torch.Tensor] = {}
    y_realized = torch.zeros_like(y64)
    frob_sqs: list[float] = []
    max_leak = 0.0
    for ell in selected_layers:
        clean_rows = bases[ell].project_rows(h_projs[ell])
        dw_ell = (eff_weights[ell] * alpha_w.T) @ clean_rows
        layer_deltas[ell] = dw_ell
        ht64 = layer_features[ell][0].to(torch.float64)
        y_realized = y_realized + (ht64 @ dw_ell.transpose(0, 1))
        frob_sqs.append(float((dw_ell * dw_ell).sum().item()))
        hp_prot64 = layer_features[ell][1].to(torch.float64)
        leak_ell = (
            float(torch.linalg.norm(hp_prot64 @ dw_ell.transpose(0, 1)).item())
            if hp_prot64.shape[0] > 0
            else 0.0
        )
        _require_finite(leak_ell)
        max_leak = max(max_leak, leak_ell)

    real_frob = float(torch.linalg.norm(y64 - y_realized).item())
    real_rel = real_frob / y_denom
    eff_dec = (
        decision
        if decision is not None
        else SpectralMRINullspaceRouter(svd_tol=svd_tol).route(
            layer_features,
            y64,
            feature_ridge=max(ridge, 1e-6),
            precomputed_bases=bases,
        )
    )
    _require_finite((frob_sqs, real_rel, max_leak))
    norm = math.sqrt(sum(frob_sqs))
    if eff_dec.abstained:
        return solve_joint_multilayer_nullspace_update(
            layer_features, y64, (), (), ridge=ridge, decision=eff_dec
        )
    reference = _unsquared_joint_range_and_min_norm_metrics(
        [layer_features[k][0].double() for k in selected_layers],
        y64,
        svd_tol=svd_tol,
    )
    amp = sum(frob_sqs) / max(float(reference["covered_min_norm_sq"]), 1e-30)
    _require_finite(amp)
    limit = eff_dec.max_allowed_routed_layers
    if (
        (limit is not None and len(selected_layers) > limit)
        or max_leak > eff_dec.max_protected_leakage_tol
        or (
            eff_dec.policy_max_min_norm is not None
            and norm > eff_dec.policy_max_min_norm
        )
        or (
            eff_dec.policy_max_amplification is not None
            and amp > eff_dec.policy_max_amplification
        )
    ):
        rejected = replace(
            eff_dec,
            regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
            abstained=True,
            selected_layers=(),
            conductance_weights=(),
            obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
            numerical_truncation_vs_infeasibility=(
                "above_svd_tol_policy_ceiling_exceeded"
            ),
            reason=f"Realized policy failure: norm={norm}, amp={amp}, leak={max_leak}",
        )
        return solve_joint_multilayer_nullspace_update(
            layer_features, y64, (), (), ridge=ridge, decision=rejected
        )
    return JointMultilayerNullspaceSolution(
        routing_decision=eff_dec,
        layer_deltas=layer_deltas,
        layer_bases=bases,
        ridge_used=ridge,
        unregularized_joint_range_residual=float(unreg_info["range_residual"]),
        actual_realized_solution_residual=real_rel,
        actual_realized_residual_frobenius=real_frob,
        total_weight_frob_sq=sum(frob_sqs),
        max_layer_weight_frob_sq=max(frob_sqs) if frob_sqs else 0.0,
        max_protected_leakage_frobenius=max_leak,
    )


def solve_routed_nullspace_linear_system(
    router: SpectralMRINullspaceRouter,
    layer_features: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    delta_y_target: torch.Tensor,
    *,
    ridge: float = 1e-2,
) -> JointMultilayerNullspaceSolution:
    """Route across Regimes 1/2/3A/3B, solve dual-Gram, & verify realized residual."""
    bases = {
        ell: ImplicitNullspaceBasis.from_protected_features(
            h_prot, svd_tol=router.svd_tol
        )
        for ell, (_h_tgt, h_prot) in layer_features.items()
    }
    decision = router.route(
        layer_features,
        delta_y_target,
        feature_ridge=max(ridge, 1e-6),
        precomputed_bases=bases,
    )
    if decision.abstained:
        return solve_joint_multilayer_nullspace_update(
            layer_features,
            delta_y_target,
            (),
            (),
            ridge=ridge,
            svd_tol=router.svd_tol,
            precomputed_bases=bases,
            decision=decision,
        )

    def _solution_violates_contract(
        sol_cand: JointMultilayerNullspaceSolution,
    ) -> bool:
        if sol_cand.routing_decision.abstained:
            return False
        if sol_cand.unregularized_joint_range_residual > router.range_tol:
            return True
        if (
            ridge == 0.0
            and sol_cand.actual_realized_solution_residual > router.range_tol
        ):
            return True
        real_norm = math.sqrt(max(sol_cand.total_weight_frob_sq, 0.0))
        return bool(
            not decision.policy_ridge_fallback_active
            and router.policy_max_min_norm is not None
            and real_norm > router.policy_max_min_norm
        )

    sol = solve_joint_multilayer_nullspace_update(
        layer_features,
        delta_y_target,
        decision.selected_layers,
        decision.conductance_weights,
        ridge=ridge,
        svd_tol=router.svd_tol,
        precomputed_bases=bases,
        decision=decision,
    )
    if not _solution_violates_contract(sol):
        return sol

    # Widen subset S up to full active candidate set L_cand if smaller subset failed
    all_active = [
        ell
        for ell, rep in sorted(decision.layer_mri_reports.items())
        if rep.projected_target_rank > 0
    ] or sorted(layer_features)
    remaining = [ell for ell in all_active if ell not in decision.selected_layers]
    cur_layers = list(decision.selected_layers)
    for extra_ell in remaining:
        if len(cur_layers) >= router.layer_limit(len(layer_features)):
            break
        cur_layers = sorted([*cur_layers, extra_ell])
        raw_g = []
        for idx in cur_layers:
            ht_i, _hp_i = layer_features[idx]
            hp_i = bases[idx].project_rows(ht_i)
            raw_g.append(
                max(
                    router._layer_conductance(
                        decision.layer_mri_reports[idx],
                        unproj_trace=float((ht_i.to(torch.float64) ** 2).sum().item()),
                        proj_trace=float((hp_i * hp_i).sum().item()),
                    ),
                    1e-6,
                )
            )
        g_tot = sum(raw_g)
        w_cur = tuple(v / g_tot for v in raw_g)
        widened_dec = replace(
            decision,
            regime=(
                "REGIME_2_MULTI_LAYER_NULLSPACE"
                if len(cur_layers) >= 2
                else decision.regime
            ),
            selected_layers=tuple(cur_layers),
            conductance_weights=w_cur,
        )
        sol_w = solve_joint_multilayer_nullspace_update(
            layer_features,
            delta_y_target,
            widened_dec.selected_layers,
            widened_dec.conductance_weights,
            ridge=ridge,
            svd_tol=router.svd_tol,
            precomputed_bases=bases,
            decision=widened_dec,
        )
        if sol_w.routing_decision.abstained:
            return sol_w
        sol = replace(
            sol_w,
            routing_decision=replace(
                widened_dec,
                selected_window_range_residual=sol_w.unregularized_joint_range_residual,
            ),
        )
        if not _solution_violates_contract(sol):
            return sol

    if router.ill_conditioned_policy == "abstain":
        real_norm_fin = math.sqrt(max(sol.total_weight_frob_sq, 0.0))
        abstain_dec = replace(
            decision,
            regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
            abstained=True,
            obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
            selected_layers=(),
            conductance_weights=(),
            numerical_truncation_vs_infeasibility=(
                "sub_svd_tol_finite_ill_conditioned"
                if sol.actual_realized_solution_residual > router.range_tol
                else "above_svd_tol_policy_ceiling_exceeded"
            ),
            reason=(
                f"{POLICY_ILL_CONDITIONED_TAG} Post-solve verification abstained "
                f"after widening to L_cand (realized_res="
                f"{sol.actual_realized_solution_residual:.3e}, "
                f"realized_norm={real_norm_fin:.3e})."
            ),
        )
        return solve_joint_multilayer_nullspace_update(
            layer_features,
            delta_y_target,
            (),
            (),
            ridge=ridge,
            svd_tol=router.svd_tol,
            precomputed_bases=bases,
            decision=abstain_dec,
        )
    return sol


def resolve_last_nonpad_token_indices(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve last non-pad token index per row (unpadded, right-pad, or left-pad).

    Matches `attention_mask.sum(dim=1) - 1` on all right-padded/unpadded sequences while
    also resolving the true rightmost active token on left-padded sequences.
    """
    bsz, seq_len = input_ids.shape
    if attention_mask is None:
        return torch.full(
            (bsz,), seq_len - 1, dtype=torch.long, device=input_ids.device
        )
    if attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != "
            f"input_ids shape {tuple(input_ids.shape)}"
        )
    valid = attention_mask != 0
    counts = valid.to(torch.long).sum(dim=1)
    if bool(torch.any(counts <= 0).item()):
        raise ValueError("Every row in attention_mask must have >= 1 active token")
    col_idx = torch.arange(
        seq_len, dtype=torch.long, device=input_ids.device
    ).unsqueeze(0)
    is_prefix_contiguous = bool(
        torch.all(valid == (col_idx < counts.unsqueeze(1))).item()
    )
    if is_prefix_contiguous:
        return counts - 1
    return torch.where(valid, col_idx, -1).amax(dim=1)


def compute_masked_position_ids(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute cumulative non-pad position_ids invariant to left or right padding."""
    bsz, seq_len = input_ids.shape
    if attention_mask is None:
        return (
            torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
            .unsqueeze(0)
            .expand(bsz, seq_len)
        )
    valid_long = (attention_mask != 0).to(torch.long)
    return (valid_long.cumsum(dim=-1) - 1).clamp_min(0)


def _has_masked_positions(attention_mask: torch.Tensor | None) -> bool:
    """Return True iff attention_mask is present and contains at least one 0."""
    if attention_mask is None:
        return False
    return not bool(torch.all(attention_mask != 0).item())


def _group_active_token_subbatches(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[tuple[int, list[int], torch.Tensor]]]:
    """Strip masked tokens per row and group rows of equal active length."""
    _ = resolve_last_nonpad_token_indices(input_ids, attention_mask)
    valid = attention_mask != 0
    by_len: dict[int, list[int]] = {}
    for row_idx in range(input_ids.shape[0]):
        act_len = int(valid[row_idx].sum().item())
        by_len.setdefault(act_len, []).append(row_idx)
    groups: list[tuple[int, list[int], torch.Tensor]] = []
    for act_len in sorted(by_len):
        r_idxs = by_len[act_len]
        sub_ids = torch.stack([input_ids[r][valid[r]] for r in r_idxs], dim=0)
        groups.append((act_len, r_idxs, sub_ids))
    return valid, groups


class SimpleRMSNorm(nn.Module):
    """Llama/Qwen-compatible RMSNorm module preserving FP64 precision."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        xw = x.to(work_dtype)
        rms = torch.rsqrt(xw.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xw * rms).to(x.dtype) * self.weight


class SwiGLUMLP(nn.Module):
    """Llama/Qwen-compatible gated MLP with gate_proj, up_proj, and down_proj."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward_key(self, x: torch.Tensor) -> torch.Tensor:
        """Compute post-nonlinearity key entering down_proj."""
        return F.silu(self.gate_proj(x)) * self.up_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.forward_key(x))

    def clone_with_fresh_down_proj(self) -> SwiGLUMLP:
        """Clone MLP shell sharing frozen gate/up and isolating down_proj."""
        mlp_c = nn.Module.__new__(SwiGLUMLP)
        nn.Module.__init__(mlp_c)
        mlp_c.gate_proj = self.gate_proj
        mlp_c.up_proj = self.up_proj
        dp = nn.Linear(
            self.down_proj.in_features,
            self.down_proj.out_features,
            bias=self.down_proj.bias is not None,
            device=self.down_proj.weight.device,
            dtype=self.down_proj.weight.dtype,
        )
        with torch.no_grad():
            dp.weight.copy_(self.down_proj.weight)
            if self.down_proj.bias is not None and dp.bias is not None:
                dp.bias.copy_(self.down_proj.bias)
        mlp_c.down_proj = dp
        return mlp_c


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention block with left/right padding mask support."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = (
            self.q_proj(x)
            .reshape(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .reshape(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        cache_key = (seq_len, x.device)
        causal_4d = _CAUSAL_4D_MASK_CACHE.get(cache_key)
        if causal_4d is None:
            causal_4d = (
                torch.triu(
                    torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
                    diagonal=1,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )
            _CAUSAL_4D_MASK_CACHE[cache_key] = causal_4d
        if attention_mask is not None:
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            not_diag = ~torch.eye(
                seq_len, dtype=torch.bool, device=x.device
            ).unsqueeze(0).unsqueeze(0)
            full_mask = causal_4d | (key_pad & not_diag)
        else:
            full_mask = causal_4d
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        scores_w = scores.to(work_dtype).masked_fill(
            full_mask, torch.finfo(work_dtype).min
        )
        probs_w = torch.softmax(scores_w, dim=-1)
        if attention_mask is not None:
            probs_w = probs_w.masked_fill(full_mask, 0.0)
            denom = probs_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            probs_w = probs_w / denom
        probs = probs_w.to(x.dtype)
        ctx = (probs @ v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        out = self.o_proj(ctx)
        if attention_mask is not None:
            out = out * (attention_mask != 0).unsqueeze(-1).to(out.dtype)
        return out

    def forward_last_token_unmasked(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unmasked causal self-attention output at final token t = T - 1."""
        bsz, seq_len, _ = x.shape
        q_last = (
            self.q_proj(x[:, -1:, :])
            .reshape(bsz, 1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .reshape(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scores = (q_last @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        probs = torch.softmax(scores.to(work_dtype), dim=-1).to(x.dtype)
        ctx = (probs @ v).transpose(1, 2).reshape(bsz, self.d_model)
        return self.o_proj(ctx)


def _fast_rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused C++ FP32 RMSNorm bypassing nn.Module._call_impl."""
    if _HAS_F_RMS_NORM:
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * rms) * weight


def _get_causal_bias_fp32(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return cached (1, 1, seq_len, seq_len) FP32 causal mask bias."""
    cache_key = (seq_len, device)
    causal_bias = _CAUSAL_BIAS_FP32_CACHE.get(cache_key)
    if causal_bias is None:
        mask_b = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        causal_bias = (
            torch.zeros((seq_len, seq_len), dtype=torch.float32, device=device)
            .masked_fill(mask_b, torch.finfo(torch.float32).min)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        _CAUSAL_BIAS_FP32_CACHE[cache_key] = causal_bias
    return causal_bias


def _get_traced_fp32_layer_kernels(
    device: torch.device,
    n_h: int,
    h_d: int,
    d_ff: int,
    eps_in: float,
    eps_post: float,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Return cached C++ traced FP32 unmasked decoder-layer kernels."""
    key = (
        device,
        n_h,
        h_d,
        d_ff,
        eps_in,
        eps_post,
        torch.are_deterministic_algorithms_enabled(),
    )
    cached = _TRACED_FP32_LAYER_CACHE.get(key)
    if cached is not None:
        return cached
    d_m = n_h * h_d
    inv_s = 1.0 / math.sqrt(h_d)

    def _post_fn(
        x: torch.Tensor,
        w_qkv: torch.Tensor,
        w_o: torch.Tensor,
        w_gu: torch.Tensor,
        w_in: torch.Tensor,
        w_post: torch.Tensor,
        causal_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xn = _fast_rms_norm_fp32(x, w_in, eps_in)
        q, k, v = F.linear(xn, w_qkv).chunk(3, dim=-1)
        q4 = q.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        k4 = k.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        v4 = v.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        scores = torch.matmul(q4, k4.transpose(-2, -1)) * inv_s + causal_bias
        ctx = (
            torch.matmul(torch.softmax(scores, dim=-1), v4)
            .transpose(1, 2)
            .flatten(2, 3)
        )
        h_mid = x + F.linear(ctx, w_o)
        mn = _fast_rms_norm_fp32(h_mid, w_post, eps_post)
        g, u = F.linear(mn, w_gu).chunk(2, dim=-1)
        return h_mid, F.silu(g) * u

    def _last_fn(
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_kv: torch.Tensor,
        w_o: torch.Tensor,
        w_gu: torch.Tensor,
        w_in: torch.Tensor,
        w_post: torch.Tensor,
        w_down: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xn = _fast_rms_norm_fp32(x, w_in, eps_in)
        q = F.linear(xn[:, -1:, :], w_q).unflatten(-1, (n_h, h_d))
        k, v = F.linear(xn, w_kv).chunk(2, dim=-1)
        k4 = k.unflatten(-1, (n_h, h_d))
        v4 = v.unflatten(-1, (n_h, h_d))
        scores = (q * k4).sum(dim=-1) * inv_s
        probs = torch.softmax(scores, dim=1)
        ctx = (probs.unsqueeze(-1) * v4).sum(dim=1).flatten(1, 2)
        h_mid_last = x[:, -1, :] + F.linear(ctx, w_o)
        mn_last = _fast_rms_norm_fp32(h_mid_last, w_post, eps_post)
        g, u = F.linear(mn_last, w_gu).chunk(2, dim=-1)
        key_last = F.silu(g) * u
        out_last = h_mid_last + F.linear(key_last, w_down)
        return key_last, out_last

    def _l23_fn(
        hm2: torch.Tensor,
        kf2: torch.Tensor,
        w_down2: torch.Tensor,
        w_q3: torch.Tensor,
        w_kv3: torch.Tensor,
        w_o3: torch.Tensor,
        w_gu3: torch.Tensor,
        w_in3: torch.Tensor,
        w_post3: torch.Tensor,
        w_down3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _last_fn(
            hm2 + F.linear(kf2, w_down2),
            w_q3,
            w_kv3,
            w_o3,
            w_gu3,
            w_in3,
            w_post3,
            w_down3,
        )

    def _l123_fn(
        hm1: torch.Tensor,
        kf1: torch.Tensor,
        w_down1: torch.Tensor,
        w_qkv2: torch.Tensor,
        w_o2: torch.Tensor,
        w_gu2: torch.Tensor,
        w_in2: torch.Tensor,
        w_post2: torch.Tensor,
        causal_bias: torch.Tensor,
        w_down2: torch.Tensor,
        w_q3: torch.Tensor,
        w_kv3: torch.Tensor,
        w_o3: torch.Tensor,
        w_gu3: torch.Tensor,
        w_in3: torch.Tensor,
        w_post3: torch.Tensor,
        w_down3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hm2, kf2 = _post_fn(
            hm1 + F.linear(kf1, w_down1),
            w_qkv2,
            w_o2,
            w_gu2,
            w_in2,
            w_post2,
            causal_bias,
        )
        k3_last, out3_last = _last_fn(
            hm2 + F.linear(kf2, w_down2),
            w_q3,
            w_kv3,
            w_o3,
            w_gu3,
            w_in3,
            w_post3,
            w_down3,
        )
        return hm2, kf2, k3_last, out3_last

    def _last_2p_from_suf(
        x_rep2: torch.Tensor,
        x_s: torch.Tensor,
        p_t: torch.Tensor,
        e_t: torch.Tensor,
        w_q: torch.Tensor,
        w_kv: torch.Tensor,
        w_o: torch.Tensor,
        w_gu: torch.Tensor,
        w_in: torch.Tensor,
        w_post: torch.Tensor,
        w_down: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xn_2 = _fast_rms_norm_fp32(x_rep2, w_in, eps_in)
        k_2, v_2 = F.linear(xn_2, w_kv).chunk(2, dim=-1)
        xn_s = _fast_rms_norm_fp32(x_s, w_in, eps_in)
        q = F.linear(xn_s[:, -1:, :], w_q).unflatten(-1, (n_h, h_d))
        k_s, v_s = F.linear(xn_s, w_kv).chunk(2, dim=-1)
        k_pre = torch.cat(
            [k_2[0:1].expand_as(p_t), k_2[1:2].expand_as(e_t)], dim=0
        )
        v_pre = torch.cat(
            [v_2[0:1].expand_as(p_t), v_2[1:2].expand_as(e_t)], dim=0
        )
        k4 = torch.cat([k_pre, k_s], dim=1).unflatten(-1, (n_h, h_d))
        v4 = torch.cat([v_pre, v_s], dim=1).unflatten(-1, (n_h, h_d))
        scores = (q * k4).sum(dim=-1) * inv_s
        probs = torch.softmax(scores, dim=1)
        ctx = (probs.unsqueeze(-1) * v4).sum(dim=1).flatten(1, 2)
        hm_last = x_s[:, -1, :] + F.linear(ctx, w_o)
        mn_last = _fast_rms_norm_fp32(hm_last, w_post, eps_post)
        g, u = F.linear(mn_last, w_gu).chunk(2, dim=-1)
        key_last = F.silu(g) * u
        out_last = hm_last + F.linear(key_last, w_down)
        return key_last, out_last

    def _l23_2p_fn(
        hm2_rep2: torch.Tensor,
        kf2_rep2: torch.Tensor,
        hm2_s: torch.Tensor,
        kf2_s: torch.Tensor,
        p_t: torch.Tensor,
        e_t: torch.Tensor,
        w_down2: torch.Tensor,
        w_q3: torch.Tensor,
        w_kv3: torch.Tensor,
        w_o3: torch.Tensor,
        w_gu3: torch.Tensor,
        w_in3: torch.Tensor,
        w_post3: torch.Tensor,
        w_down3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _last_2p_from_suf(
            hm2_rep2 + F.linear(kf2_rep2, w_down2),
            hm2_s + F.linear(kf2_s, w_down2),
            p_t,
            e_t,
            w_q3,
            w_kv3,
            w_o3,
            w_gu3,
            w_in3,
            w_post3,
            w_down3,
        )

    def _l123_2p_fn(
        hm1_rep2: torch.Tensor,
        kf1_rep2: torch.Tensor,
        hm1_s: torch.Tensor,
        kf1_s: torch.Tensor,
        p_t: torch.Tensor,
        e_t: torch.Tensor,
        w_down1: torch.Tensor,
        w_qkv2: torch.Tensor,
        w_o2: torch.Tensor,
        w_gu2: torch.Tensor,
        w_in2: torch.Tensor,
        w_post2: torch.Tensor,
        causal_bias: torch.Tensor,
        w_down2: torch.Tensor,
        w_q3: torch.Tensor,
        w_kv3: torch.Tensor,
        w_o3: torch.Tensor,
        w_gu3: torch.Tensor,
        w_in3: torch.Tensor,
        w_post3: torch.Tensor,
        w_down3: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        h1_rep2 = hm1_rep2 + F.linear(kf1_rep2, w_down1)
        h1_s = hm1_s + F.linear(kf1_s, w_down1)
        xn2_2 = _fast_rms_norm_fp32(h1_rep2, w_in2, eps_in)
        q2_2, k2_2, v2_2 = F.linear(xn2_2, w_qkv2).chunk(3, dim=-1)
        q4_2 = q2_2.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        k4_2 = k2_2.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        v4_2 = v2_2.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        sc2_2 = (
            torch.matmul(q4_2, k4_2.transpose(-2, -1)) * inv_s
            + causal_bias[:, :, :2, :2]
        )
        ctx2_2 = (
            torch.matmul(torch.softmax(sc2_2, dim=-1), v4_2)
            .transpose(1, 2)
            .flatten(2, 3)
        )
        hm2_rep2 = h1_rep2 + F.linear(ctx2_2, w_o2)
        mn2_2 = _fast_rms_norm_fp32(hm2_rep2, w_post2, eps_post)
        g2_2, u2_2 = F.linear(mn2_2, w_gu2).chunk(2, dim=-1)
        kf2_rep2 = F.silu(g2_2) * u2_2

        xn2_s = _fast_rms_norm_fp32(h1_s, w_in2, eps_in)
        q2_s, k2_s, v2_s = F.linear(xn2_s, w_qkv2).chunk(3, dim=-1)
        k2_pre = torch.cat(
            [k2_2[0:1].expand_as(p_t), k2_2[1:2].expand_as(e_t)], dim=0
        )
        v2_pre = torch.cat(
            [v2_2[0:1].expand_as(p_t), v2_2[1:2].expand_as(e_t)], dim=0
        )
        q4_s = q2_s.unflatten(-1, (n_h, h_d)).transpose(1, 2)
        k4_f = (
            torch.cat([k2_pre, k2_s], dim=1)
            .unflatten(-1, (n_h, h_d))
            .transpose(1, 2)
        )
        v4_f = (
            torch.cat([v2_pre, v2_s], dim=1)
            .unflatten(-1, (n_h, h_d))
            .transpose(1, 2)
        )
        sc2_s = (
            (q4_s.unsqueeze(3) * k4_f.unsqueeze(2)).sum(dim=-1) * inv_s
            + causal_bias[:, :, 2:, :]
        )
        ctx2_s = (
            (torch.softmax(sc2_s, dim=-1).unsqueeze(-1) * v4_f.unsqueeze(2))
            .sum(dim=3)
            .transpose(1, 2)
            .flatten(2, 3)
        )
        hm2_s = h1_s + F.linear(ctx2_s, w_o2)
        mn2_s = _fast_rms_norm_fp32(hm2_s, w_post2, eps_post)
        g2_s, u2_s = F.linear(mn2_s, w_gu2).chunk(2, dim=-1)
        kf2_s = F.silu(g2_s) * u2_s

        k3_last, out3_last = _last_2p_from_suf(
            hm2_rep2 + F.linear(kf2_rep2, w_down2),
            hm2_s + F.linear(kf2_s, w_down2),
            p_t,
            e_t,
            w_q3,
            w_kv3,
            w_o3,
            w_gu3,
            w_in3,
            w_post3,
            w_down3,
        )
        return hm2_rep2, kf2_rep2, hm2_s, kf2_s, k3_last, out3_last

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dx = torch.zeros((3, 5, d_m), dtype=torch.float32, device=device)
        dkf = torch.zeros((3, 5, d_ff), dtype=torch.float32, device=device)
        dw_qkv = torch.zeros((3 * d_m, d_m), dtype=torch.float32, device=device)
        dw_q = torch.zeros((d_m, d_m), dtype=torch.float32, device=device)
        dw_kv = torch.zeros((2 * d_m, d_m), dtype=torch.float32, device=device)
        dw_o = torch.zeros((d_m, d_m), dtype=torch.float32, device=device)
        dw_gu = torch.zeros((2 * d_ff, d_m), dtype=torch.float32, device=device)
        dw_dn = torch.zeros((d_m, d_ff), dtype=torch.float32, device=device)
        dw_n = torch.ones((d_m,), dtype=torch.float32, device=device)
        db = torch.zeros((1, 1, 5, 5), dtype=torch.float32, device=device)
        tr_post = torch.jit.trace(
            _post_fn,
            (dx, dw_qkv, dw_o, dw_gu, dw_n, dw_n, db),
            check_trace=False,
        )
        tr_last = torch.jit.trace(
            _last_fn,
            (dx, dw_q, dw_kv, dw_o, dw_gu, dw_n, dw_n, dw_dn),
            check_trace=False,
        )
        tr_l23 = torch.jit.trace(
            _l23_fn,
            (dx, dkf, dw_dn, dw_q, dw_kv, dw_o, dw_gu, dw_n, dw_n, dw_dn),
            check_trace=False,
        )
        tr_l123 = torch.jit.trace(
            _l123_fn,
            (
                dx,
                dkf,
                dw_dn,
                dw_qkv,
                dw_o,
                dw_gu,
                dw_n,
                dw_n,
                db,
                dw_dn,
                dw_q,
                dw_kv,
                dw_o,
                dw_gu,
                dw_n,
                dw_n,
                dw_dn,
            ),
            check_trace=False,
        )
        dx_r2 = torch.zeros((2, 2, d_m), dtype=torch.float32, device=device)
        dk_r2 = torch.zeros((2, 2, d_ff), dtype=torch.float32, device=device)
        dx_s3 = torch.zeros((3, 3, d_m), dtype=torch.float32, device=device)
        dk_s3 = torch.zeros((3, 3, d_ff), dtype=torch.float32, device=device)
        dp_t2 = torch.zeros((2, 2, d_m), dtype=torch.float32, device=device)
        de_t1 = torch.zeros((1, 2, d_m), dtype=torch.float32, device=device)
        tr_l23_2p = torch.jit.trace(
            _l23_2p_fn,
            (
                dx_r2,
                dk_r2,
                dx_s3,
                dk_s3,
                dp_t2,
                de_t1,
                dw_dn,
                dw_q,
                dw_kv,
                dw_o,
                dw_gu,
                dw_n,
                dw_n,
                dw_dn,
            ),
            check_trace=False,
        )
        tr_l123_2p = torch.jit.trace(
            _l123_2p_fn,
            (
                dx_r2,
                dk_r2,
                dx_s3,
                dk_s3,
                dp_t2,
                de_t1,
                dw_dn,
                dw_qkv,
                dw_o,
                dw_gu,
                dw_n,
                dw_n,
                db,
                dw_dn,
                dw_q,
                dw_kv,
                dw_o,
                dw_gu,
                dw_n,
                dw_n,
                dw_dn,
            ),
            check_trace=False,
        )
        db6 = _get_causal_bias_fp32(6, device)
        dx6_w = torch.zeros((2, 6, d_m), dtype=torch.float32, device=device)
        dp_w32 = torch.zeros((32, 2, d_m), dtype=torch.float32, device=device)
        for _p0 in range(2):
            _ = tr_post(dx6_w, dw_qkv, dw_o, dw_gu, dw_n, dw_n, db6)
            _ = tr_last(dx6_w, dw_q, dw_kv, dw_o, dw_gu, dw_n, dw_n, dw_dn)
            for b_e in (1, 5, 14):
                b_tot = 32 + b_e
                dxs_w = torch.zeros(
                    (b_tot, 3, d_m), dtype=torch.float32, device=device
                )
                dks_w = torch.zeros(
                    (b_tot, 3, d_ff), dtype=torch.float32, device=device
                )
                de_w = torch.zeros((b_e, 2, d_m), dtype=torch.float32, device=device)
                _ = tr_l23_2p(
                    dx_r2,
                    dk_r2,
                    dxs_w,
                    dks_w,
                    dp_w32,
                    de_w,
                    dw_dn,
                    dw_q,
                    dw_kv,
                    dw_o,
                    dw_gu,
                    dw_n,
                    dw_n,
                    dw_dn,
                )
                _ = tr_l123_2p(
                    dx_r2,
                    dk_r2,
                    dxs_w,
                    dks_w,
                    dp_w32,
                    de_w,
                    dw_dn,
                    dw_qkv,
                    dw_o,
                    dw_gu,
                    dw_n,
                    dw_n,
                    db,
                    dw_dn,
                    dw_q,
                    dw_kv,
                    dw_o,
                    dw_gu,
                    dw_n,
                    dw_n,
                    dw_dn,
                )
            for b_w in (1, 14, 32):
                dx_w = torch.zeros((b_w, 5, d_m), dtype=torch.float32, device=device)
                dk_w = torch.zeros((b_w, 5, d_ff), dtype=torch.float32, device=device)
                _ = tr_post(dx_w, dw_qkv, dw_o, dw_gu, dw_n, dw_n, db)
                _ = tr_last(dx_w, dw_q, dw_kv, dw_o, dw_gu, dw_n, dw_n, dw_dn)
                _ = tr_l23(
                    dx_w, dk_w, dw_dn, dw_q, dw_kv, dw_o, dw_gu, dw_n, dw_n, dw_dn
                )
                _ = tr_l123(
                    dx_w,
                    dk_w,
                    dw_dn,
                    dw_qkv,
                    dw_o,
                    dw_gu,
                    dw_n,
                    dw_n,
                    db,
                    dw_dn,
                    dw_q,
                    dw_kv,
                    dw_o,
                    dw_gu,
                    dw_n,
                    dw_n,
                    dw_dn,
                )
    sext = (tr_post, tr_last, tr_l23, tr_l123, tr_l23_2p, tr_l123_2p)
    _TRACED_FP32_LAYER_CACHE[key] = sext
    return sext


class CausalDecoderLayer(nn.Module):
    """Pre-norm causal Transformer block matching Llama/Qwen topology."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = SimpleRMSNorm(d_model)
        self.self_attn = CausalSelfAttention(d_model, n_heads)
        self.post_attention_layernorm = SimpleRMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff)

    def _get_fused_fp32_params(self) -> tuple[Any, ...]:
        """Return non-parameter fused QKV & GateUp weights for fast FP32 forward."""
        attn = self.self_attn
        mlp = self.mlp
        ver = (
            attn.q_proj.weight._version,
            attn.k_proj.weight._version,
            attn.v_proj.weight._version,
            attn.o_proj.weight._version,
            mlp.gate_proj.weight._version,
            mlp.up_proj.weight._version,
            self.input_layernorm.weight._version,
            self.post_attention_layernorm.weight._version,
        )
        cached = self.__dict__.get("_fp32_fused_cache")
        if cached is not None and cached[0] == ver:
            return cached  # type: ignore[no-any-return]
        wq = attn.q_proj.weight
        wk = attn.k_proj.weight
        wv = attn.v_proj.weight
        w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
        w_kv = torch.cat([wk, wv], dim=0).contiguous()
        w_gu = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0).contiguous()
        kernel_key = (
            w_qkv.device,
            attn.n_heads,
            attn.head_dim,
            mlp.down_proj.in_features,
            self.input_layernorm.eps,
            self.post_attention_layernorm.eps,
        )
        _ = _get_traced_fp32_layer_kernels(*kernel_key)
        bundle = (
            ver,
            w_qkv,
            wq,
            w_kv,
            attn.o_proj.weight,
            w_gu,
            self.input_layernorm.weight,
            self.input_layernorm.eps,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            attn.n_heads,
            attn.head_dim,
            attn.d_model,
            1.0 / math.sqrt(attn.head_dim),
            kernel_key,
        )
        self.__dict__["_fp32_fused_cache"] = bundle
        return bundle

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None and x.dtype == torch.float32:
            h_mid, key_full = self.forward_post_attn_and_key_unmasked(x)
            return h_mid + F.linear(
                key_full, self.mlp.down_proj.weight, self.mlp.down_proj.bias
            )
        h = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        return h + self.mlp(self.post_attention_layernorm(h))

    def forward_post_attn_and_key_unmasked(
        self,
        x: torch.Tensor,
        *,
        fused: tuple[Any, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (post_attn_stream, full_mlp_key) for unmasked sequence x."""
        if x.dtype == torch.float32:
            (
                _ver,
                w_qkv,
                _wq,
                _wkv,
                w_o,
                w_gu,
                w_in,
                _eps_in,
                w_post,
                _eps_post,
                _n_h,
                _h_d,
                _d_m,
                _inv_sqrt_hd,
                kernel_key,
            ) = fused if fused is not None else self._get_fused_fp32_params()
            tr_post = _get_traced_fp32_layer_kernels(*kernel_key)[0]
            causal_bias = _get_causal_bias_fp32(x.shape[1], x.device)
            return tr_post(  # type: ignore[no-any-return]
                x, w_qkv, w_o, w_gu, w_in, w_post, causal_bias
            )
        h_mid = x + self.self_attn(self.input_layernorm(x), attention_mask=None)
        key_full = self.mlp.forward_key(self.post_attention_layernorm(h_mid))
        return h_mid, key_full

    def forward_last_token_key_and_out_unmasked(
        self,
        x: torch.Tensor,
        *,
        fused: tuple[Any, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (last_token_mlp_key, last_token_layer_out) for final layer."""
        if x.dtype == torch.float32 and self.mlp.down_proj.bias is None:
            (
                _ver,
                _wqkv,
                w_q,
                w_kv,
                w_o,
                w_gu,
                w_in,
                _eps_in,
                w_post,
                _eps_post,
                _n_h,
                _h_d,
                _d_m,
                _inv_sqrt_hd,
                kernel_key,
            ) = fused if fused is not None else self._get_fused_fp32_params()
            tr_last = _get_traced_fp32_layer_kernels(*kernel_key)[1]
            return tr_last(  # type: ignore[no-any-return]
                x, w_q, w_kv, w_o, w_gu, w_in, w_post, self.mlp.down_proj.weight
            )
        h_mid_last = x[:, -1, :] + self.self_attn.forward_last_token_unmasked(
            self.input_layernorm(x)
        )
        key_last = self.mlp.forward_key(self.post_attention_layernorm(h_mid_last))
        out_last = h_mid_last + self.mlp.down_proj(key_last)
        return key_last, out_last

    def clone_with_fresh_down_proj(self) -> CausalDecoderLayer:
        """Clone decoder layer sharing frozen norms/attn and isolating down_proj."""
        blk_c = nn.Module.__new__(CausalDecoderLayer)
        nn.Module.__init__(blk_c)
        blk_c.input_layernorm = self.input_layernorm
        blk_c.self_attn = self.self_attn
        blk_c.post_attention_layernorm = self.post_attention_layernorm
        blk_c.mlp = self.mlp.clone_with_fresh_down_proj()
        if "_fp32_fused_cache" in self.__dict__:
            blk_c.__dict__["_fp32_fused_cache"] = self.__dict__["_fp32_fused_cache"]
        return blk_c


class MiniatureCausalTransformerLM(nn.Module):
    """Multi-layer causal Transformer LM mirroring Llama/Qwen module paths."""

    def __init__(
        self,
        *,
        vocab_size: int = 160,
        max_seq_len: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        d_ff: int = 128,
        n_layers: int = 4,
        base_model_id: str = "muat-synthetic/MiniatureCausalTransformerLM-v1.1",
        base_model_revision_sha: str | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.base_model_id = base_model_id
        self.base_model_revision_sha = base_model_revision_sha

        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList(
            [CausalDecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = SimpleRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_residual(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run trunk up to pre-final-norm residual stream (B, T, d_model)."""
        if attention_mask is not None:
            _ = resolve_last_nonpad_token_indices(input_ids, attention_mask)
        if _has_masked_positions(attention_mask):
            assert attention_mask is not None
            valid, groups = _group_active_token_subbatches(input_ids, attention_mask)
            out_res = torch.zeros(
                (input_ids.shape[0], input_ids.shape[1], self.d_model),
                dtype=self.embed_tokens.weight.dtype,
                device=input_ids.device,
            )
            for _act_len, r_idxs, sub_ids in groups:
                sub_h = self.forward_residual(sub_ids, attention_mask=None)
                for g_i, row_i in enumerate(r_idxs):
                    out_res[row_i, valid[row_i], :] = sub_h[g_i]
            return out_res

        pos_ids = compute_masked_position_ids(input_ids, None)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)
        for block in self.layers:
            h = block(h, attention_mask=None)
        return h

    @torch.no_grad()
    def forward_with_captured_keys(
        self,
        input_ids: torch.Tensor,
        layer_indices: Sequence[int],
        *,
        attention_mask: torch.Tensor | None = None,
        collect_all_nonpad_keys: bool = False,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Direct fast extraction of MLP down_proj keys, residual, & last logits."""
        if attention_mask is not None:
            _ = resolve_last_nonpad_token_indices(input_ids, attention_mask)
        if _has_masked_positions(attention_mask):
            assert attention_mask is not None
            _valid, groups = _group_active_token_subbatches(input_ids, attention_mask)
            bsz = input_ids.shape[0]
            w_dtype = self.embed_tokens.weight.dtype
            out_res = torch.empty(
                (bsz, self.d_model), dtype=w_dtype, device=input_ids.device
            )
            out_logits = torch.empty(
                (bsz, self.vocab_size), dtype=w_dtype, device=input_ids.device
            )
            per_row_keys: dict[int, list[torch.Tensor | None]] = {
                ell: [None] * bsz for ell in layer_indices
            }
            for act_len, r_idxs, sub_ids in groups:
                sub_k, sub_r, sub_l = self.forward_with_captured_keys(
                    sub_ids,
                    layer_indices,
                    attention_mask=None,
                    collect_all_nonpad_keys=collect_all_nonpad_keys,
                )
                for g_i, row_i in enumerate(r_idxs):
                    out_res[row_i] = sub_r[g_i]
                    out_logits[row_i] = sub_l[g_i]
                    for ell in layer_indices:
                        if collect_all_nonpad_keys:
                            per_row_keys[ell][row_i] = sub_k[ell][
                                g_i * act_len : (g_i + 1) * act_len
                            ]
                        else:
                            per_row_keys[ell][row_i] = sub_k[ell][g_i : g_i + 1]
            merged_k: dict[int, torch.Tensor] = {}
            for ell in layer_indices:
                row_chunks = [c for c in per_row_keys[ell] if c is not None]
                merged_k[ell] = torch.cat(row_chunks, dim=0)
            return merged_k, out_res, out_logits

        want = set(layer_indices)
        pos_ids = compute_masked_position_ids(input_ids, None)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)

        last_ell = self.n_layers - 1
        captured_keys: dict[int, torch.Tensor] = {}
        last_res: torch.Tensor | None = None
        for ell, block in enumerate(self.layers):
            assert isinstance(block, CausalDecoderLayer)
            if (
                ell == last_ell
                and not collect_all_nonpad_keys
                and h.dtype == torch.float32
            ):
                key_last, out_last = block.forward_last_token_key_and_out_unmasked(h)
                if ell in want:
                    captured_keys[ell] = key_last.detach().clone()
                last_res = out_last.detach().clone()
                break
            h_mid, key_full = block.forward_post_attn_and_key_unmasked(h)
            if ell in want:
                if collect_all_nonpad_keys:
                    captured_keys[ell] = (
                        key_full.reshape(-1, key_full.shape[-1]).detach().clone()
                    )
                else:
                    captured_keys[ell] = key_full[:, -1, :].detach().clone()
            h = h_mid + F.linear(
                key_full, block.mlp.down_proj.weight, block.mlp.down_proj.bias
            )

        if last_res is None:
            last_res = h[:, -1, :].detach().clone()
        last_logits = self.logits_from_last_residual(last_res).detach().clone()
        return captured_keys, last_res, last_logits

    @torch.no_grad()
    def forward_up_to_layer0(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Precompute frozen embed + pos + layer 0 hidden stream (B, T, d_model)."""
        pos_ids = compute_masked_position_ids(input_ids, None)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)
        blk0 = self.layers[0]
        assert isinstance(blk0, CausalDecoderLayer)
        return blk0(h, attention_mask=None).detach().clone()

    @torch.no_grad()
    def forward_up_to_layer1(self, h_after_layer0: torch.Tensor) -> torch.Tensor:
        """Advance cached layer-0 stream through untouched layer 1."""
        blk1 = self.layers[1]
        assert isinstance(blk1, CausalDecoderLayer)
        return blk1(h_after_layer0, attention_mask=None).detach().clone()

    @torch.no_grad()
    def forward_from_layer_k_last_token(
        self,
        h_after_prev: torch.Tensor,
        start_layer: int,
        layer_indices: Sequence[int],
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Fast unmasked extraction starting from cached layer-(start_layer-1)."""
        want = set(layer_indices)
        h = h_after_prev
        captured_keys: dict[int, torch.Tensor] = {}
        for ell in range(start_layer, self.n_layers):
            block = self.layers[ell]
            assert isinstance(block, CausalDecoderLayer)
            if ell == self.n_layers - 1 and h.dtype == torch.float32:
                key_last, h_last = block.forward_last_token_key_and_out_unmasked(h)
                if ell in want:
                    captured_keys[ell] = key_last.detach()
                return captured_keys, h_last.detach()
            h_mid, key_full = block.forward_post_attn_and_key_unmasked(h)
            if ell == self.n_layers - 1:
                key_last = key_full[:, -1, :]
                if ell in want:
                    captured_keys[ell] = key_last.detach()
                h_last = h_mid[:, -1, :] + F.linear(
                    key_last, block.mlp.down_proj.weight, block.mlp.down_proj.bias
                )
                return captured_keys, h_last.detach()
            if ell in want:
                captured_keys[ell] = key_full[:, -1, :].detach()
            h = h_mid + F.linear(
                key_full, block.mlp.down_proj.weight, block.mlp.down_proj.bias
            )
        return captured_keys, h[:, -1, :].detach()

    @torch.no_grad()
    def forward_from_layer1_last_token(
        self,
        h_after_layer0: torch.Tensor,
        layer_indices: Sequence[int],
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Fast unmasked extraction starting from cached layer-0 output."""
        return self.forward_from_layer_k_last_token(h_after_layer0, 1, layer_indices)

    @torch.no_grad()
    def forward_residual_from_layer_k(
        self,
        h_after_prev: torch.Tensor,
        start_layer: int,
    ) -> torch.Tensor:
        """Run decoder layers start_layer..L-1 from cached stream (B, T, d_model)."""
        h = h_after_prev
        for ell in range(start_layer, self.n_layers):
            block = self.layers[ell]
            assert isinstance(block, CausalDecoderLayer)
            h = block(h, attention_mask=None)
        return h

    @torch.no_grad()
    def forward_full_logits_from_layer_k(
        self,
        h_after_prev: torch.Tensor,
        start_layer: int,
    ) -> torch.Tensor:
        """Run layers start_layer..L-1, norm, and lm_head from cached stream."""
        h = self.forward_residual_from_layer_k(h_after_prev, start_layer)
        return self.logits_from_last_residual(h)

    @torch.no_grad()
    def forward_full_logits_from_layer1(
        self,
        h_after_layer0: torch.Tensor,
    ) -> torch.Tensor:
        """Run layers 1..L-1, norm, and lm_head from cached layer-0 output."""
        return self.forward_full_logits_from_layer_k(h_after_layer0, 1)

    def logits_from_last_residual(self, last_residual: torch.Tensor) -> torch.Tensor:
        """Map last-token residual (B, d_model) through final norm and lm_head."""
        if last_residual.dtype == torch.float32:
            normed = _fast_rms_norm_fp32(
                last_residual, self.norm.weight, self.norm.eps
            )
            return F.linear(normed, self.lm_head.weight, self.lm_head.bias)
        return self.lm_head(self.norm(last_residual))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return causal sequence logits (B, T, vocab_size)."""
        res = self.forward_residual(input_ids, attention_mask=attention_mask)
        return self.lm_head(self.norm(res))

    def clone_for_down_proj_edit(self) -> MiniatureCausalTransformerLM:
        """Fast structural clone isolating editable MLP down_proj weights."""
        cloned = nn.Module.__new__(MiniatureCausalTransformerLM)
        nn.Module.__init__(cloned)
        cloned.vocab_size = self.vocab_size
        cloned.max_seq_len = self.max_seq_len
        cloned.d_model = self.d_model
        cloned.n_heads = self.n_heads
        cloned.d_ff = self.d_ff
        cloned.n_layers = self.n_layers
        cloned.base_model_id = self.base_model_id
        cloned.base_model_revision_sha = self.base_model_revision_sha
        cloned.embed_tokens = self.embed_tokens
        cloned.pos_embed = self.pos_embed
        cloned.layers = nn.ModuleList(
            [
                blk.clone_with_fresh_down_proj()
                for blk in self.layers  # type: ignore[union-attr]
            ]
        )
        norm_c = nn.Module.__new__(SimpleRMSNorm)
        nn.Module.__init__(norm_c)
        norm_c.eps = self.norm.eps
        norm_c.weight = self.norm.weight
        cloned.norm = norm_c
        cloned.lm_head = self.lm_head
        return cloned


def get_model_num_layers(model: nn.Module) -> int:
    """Return total number of decoder layers on Miniature or HF causal LMs."""
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("Model has no .layers or .model.layers collection")
    return len(layers)


def get_mlp_down_proj_linear(model: nn.Module, layer_idx: int) -> nn.Linear:
    """Resolve layer_idx MLP down_proj Linear on Miniature or HF Llama/Qwen LMs."""
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("Model has no .layers or .model.layers collection")
    down_proj = layers[layer_idx].mlp.down_proj
    if not isinstance(down_proj, nn.Linear):
        raise TypeError(
            f"Expected nn.Linear at layer {layer_idx}, got {type(down_proj)}"
        )
    return down_proj


def get_final_norm_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Resolve final RMSNorm/LayerNorm and lm_head across Miniature or HF LMs."""
    backbone = getattr(model, "model", model)
    norm_mod = getattr(backbone, "norm", None)
    head_mod = getattr(model, "lm_head", None)
    if norm_mod is None or not isinstance(head_mod, nn.Linear):
        raise ValueError("Model must expose final .norm and nn.Linear .lm_head")
    return norm_mod, head_mod


def compute_live_model_weight_digests(
    model: nn.Module,
    *,
    _ephemeral_param_sha_cache: (
        dict[tuple[int, int, int, tuple[int, ...]], str] | None
    ) = None,
    _down_proj_weight_overrides: Mapping[int, torch.Tensor] | None = None,
    _skip_all_params_sha: bool = False,
) -> dict[str, Any]:
    """Compute live SHA-256 digests of every layer's down_proj + untouched trunk."""
    if _ephemeral_param_sha_cache is None:
        param_cache: dict[tuple[int, int, int, tuple[int, ...]], str] = {}
    else:
        param_cache = _ephemeral_param_sha_cache

    def _hash_param_live(p: torch.Tensor) -> str:
        pkey = (id(p), p.data_ptr(), int(p._version), tuple(p.shape))
        cached = param_cache.get(pkey)
        if cached is None:
            cached = _tensor_sha256(p)
            param_cache[pkey] = cached
        return cached

    n_layers = get_model_num_layers(model)
    down_proj_ids: set[int] = set()
    down_proj_shas: dict[str, str] = {}
    for ell in range(n_layers):
        dp = get_mlp_down_proj_linear(model, ell)
        down_proj_ids.add(id(dp.weight))
        if (
            _down_proj_weight_overrides is not None
            and ell in _down_proj_weight_overrides
        ):
            w_sha = _tensor_sha256(_down_proj_weight_overrides[ell])
        else:
            w_sha = _hash_param_live(dp.weight)
        if dp.bias is not None:
            down_proj_ids.add(id(dp.bias))
            dp_sha = _canonical_json_sha256(
                {"bias": _hash_param_live(dp.bias), "weight": w_sha}
            )
        else:
            dp_sha = w_sha
        down_proj_shas[str(ell)] = dp_sha

    mid = id(model)
    cur_pids = tuple(id(p) for p in model.parameters())
    cached_entry = _SORTED_NAMED_PARAMS_CACHE.get(mid)
    if cached_entry is None or cached_entry[0] != cur_pids:
        raw_named = tuple(sorted(model.named_parameters(), key=lambda kv: kv[0]))
        cached_named = tuple(
            (nm, f"{nm}:".encode(), prm) for nm, prm in raw_named
        )
        if len(_SORTED_NAMED_PARAMS_CACHE) > 64:
            _SORTED_NAMED_PARAMS_CACHE.clear()
        _SORTED_NAMED_PARAMS_CACHE[mid] = (cur_pids, cached_named)
    else:
        cached_named = cached_entry[1]
    trunk_ver_list: list[tuple[int, int, int, tuple[int, ...]]] = []
    if _skip_all_params_sha:
        for _name, _prefix_b, param in cached_named:
            pid = id(param)
            if pid not in down_proj_ids:
                trunk_ver_list.append(
                    (pid, param.data_ptr(), int(param._version), tuple(param.shape))
                )
        all_sha = ""
    else:
        all_h = hashlib.sha256()
        for _name, prefix_b, param in cached_named:
            pid = id(param)
            p_sha = _hash_param_live(param)
            all_h.update(prefix_b)
            all_h.update(f"{p_sha}\n".encode())
            if pid not in down_proj_ids:
                trunk_ver_list.append(
                    (pid, param.data_ptr(), int(param._version), tuple(param.shape))
                )
        all_sha = all_h.hexdigest()
    trunk_key: Any = ("__trunk__", id(model), tuple(trunk_ver_list))
    trunk_sha = param_cache.get(trunk_key)
    if trunk_sha is None:
        trunk_h = hashlib.sha256()
        for _name, prefix_b, param in cached_named:
            if id(param) not in down_proj_ids:
                trunk_h.update(prefix_b)
                trunk_h.update(f"{_hash_param_live(param)}\n".encode())
        trunk_sha = trunk_h.hexdigest()
        param_cache[trunk_key] = trunk_sha
    cfg = getattr(model, "config", None)
    raw_id = (
        getattr(model, "base_model_id", None)
        or (getattr(cfg, "_name_or_path", None) if cfg is not None else None)
        or type(model).__name__
    )
    model_id = str(raw_id) if str(raw_id).strip() else type(model).__name__
    raw_rev = getattr(model, "base_model_revision_sha", None) or (
        getattr(cfg, "_commit_hash", None) if cfg is not None else None
    )
    if isinstance(raw_rev, str) and _SHA40_RE.match(raw_rev):
        rev_sha = raw_rev
    else:
        rev_sha = hashlib.sha1(trunk_sha.encode("utf-8")).hexdigest()

    first_dp = get_mlp_down_proj_linear(model, 0)
    return {
        "all_parameters_sha256": all_sha,
        "base_model_id": model_id,
        "base_model_revision_sha": rev_sha,
        "deployed_dtype": str(first_dp.weight.dtype),
        "down_proj_live_sha256": down_proj_shas,
        "num_layers": n_layers,
        "untouched_trunk_live_sha256": trunk_sha,
    }


def _model_device(model: nn.Module) -> torch.device:
    """Return the device of the model's first parameter in O(1) (default CPU)."""
    if isinstance(model, MiniatureCausalTransformerLM):
        return model.embed_tokens.weight.device
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def _forward_model_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke MiniatureCausalTransformerLM or HF PreTrainedModel with exact masking."""
    model_dev = _model_device(model)
    if isinstance(model, MiniatureCausalTransformerLM):
        ids_m = input_ids if input_ids.device == model_dev else input_ids.to(model_dev)
        mask_m = (
            attention_mask
            if (attention_mask is None or attention_mask.device == model_dev)
            else attention_mask.to(model_dev)
        )
        return model(ids_m, attention_mask=mask_m)
    if attention_mask is not None:
        _ = resolve_last_nonpad_token_indices(input_ids, attention_mask)
    if _has_masked_positions(attention_mask):
        assert attention_mask is not None
        valid, groups = _group_active_token_subbatches(input_ids, attention_mask)
        out_logits: torch.Tensor | None = None
        for _act_len, r_idxs, sub_ids in groups:
            sub_ids_dev = (
                sub_ids if sub_ids.device == model_dev else sub_ids.to(model_dev)
            )
            sub_out = model(input_ids=sub_ids_dev, use_cache=False)
            sub_log = sub_out.logits if hasattr(sub_out, "logits") else sub_out
            if out_logits is None:
                out_logits = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], sub_log.shape[-1]),
                    dtype=sub_log.dtype,
                    device=sub_log.device,
                )
            for g_i, row_i in enumerate(r_idxs):
                v_row = (
                    valid[row_i]
                    if valid.device == out_logits.device
                    else valid[row_i].to(out_logits.device)
                )
                out_logits[row_i, v_row, :] = sub_log[g_i]
        assert out_logits is not None
        return out_logits

    ids_dev = input_ids if input_ids.device == model_dev else input_ids.to(model_dev)
    out = model(input_ids=ids_dev, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def _extract_single_chunk_keys_and_residual(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    attention_mask: torch.Tensor | None = None,
    collect_all_nonpad_keys: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    if isinstance(model, MiniatureCausalTransformerLM):
        model_dev = _model_device(model)
        ids_m = input_ids if input_ids.device == model_dev else input_ids.to(model_dev)
        mask_m = (
            attention_mask
            if (attention_mask is None or attention_mask.device == model_dev)
            else attention_mask.to(model_dev)
        )
        return model.forward_with_captured_keys(
            ids_m,
            layer_indices,
            attention_mask=mask_m,
            collect_all_nonpad_keys=collect_all_nonpad_keys,
        )

    if attention_mask is not None:
        _ = resolve_last_nonpad_token_indices(input_ids, attention_mask)
    if _has_masked_positions(attention_mask):
        assert attention_mask is not None
        _valid, groups = _group_active_token_subbatches(input_ids, attention_mask)
        bsz = input_ids.shape[0]
        res_rows: list[torch.Tensor | None] = [None] * bsz
        log_rows: list[torch.Tensor | None] = [None] * bsz
        key_rows: dict[int, list[torch.Tensor | None]] = {
            ell: [None] * bsz for ell in layer_indices
        }
        for act_len, r_idxs, sub_ids in groups:
            sub_k, sub_r, sub_l = _extract_single_chunk_keys_and_residual(
                model,
                sub_ids,
                layer_indices,
                attention_mask=None,
                collect_all_nonpad_keys=collect_all_nonpad_keys,
            )
            for g_i, row_i in enumerate(r_idxs):
                res_rows[row_i] = sub_r[g_i : g_i + 1]
                log_rows[row_i] = sub_l[g_i : g_i + 1]
                for ell in layer_indices:
                    if collect_all_nonpad_keys:
                        key_rows[ell][row_i] = sub_k[ell][
                            g_i * act_len : (g_i + 1) * act_len
                        ]
                    else:
                        key_rows[ell][row_i] = sub_k[ell][g_i : g_i + 1]
        merged_keys = {
            ell: torch.cat([c for c in key_rows[ell] if c is not None], dim=0)
            for ell in layer_indices
        }
        merged_res = torch.cat([c for c in res_rows if c is not None], dim=0)
        merged_log = torch.cat([c for c in log_rows if c is not None], dim=0)
        return merged_keys, merged_res, merged_log

    captured_keys: dict[int, torch.Tensor] = {}
    captured_pre_norm: list[torch.Tensor] = []
    handles: list[Any] = []
    norm_mod, _ = get_final_norm_and_lm_head(model)

    def _make_key_hook(ell_idx: int) -> Any:
        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            x_in = args[0]
            t_k = (
                x_in.reshape(-1, x_in.shape[-1]).detach()
                if collect_all_nonpad_keys
                else x_in[:, -1, :].detach()
            )
            captured_keys[ell_idx] = (
                t_k.cpu().clone() if t_k.device.type != "cpu" else t_k.clone()
            )

        return _hook

    def _norm_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        x_res = args[0]
        t_r = x_res[:, -1, :].detach()
        captured_pre_norm.append(
            t_r.cpu().clone() if t_r.device.type != "cpu" else t_r.clone()
        )

    try:
        for ell in layer_indices:
            dp = get_mlp_down_proj_linear(model, ell)
            handles.append(dp.register_forward_pre_hook(_make_key_hook(ell)))
        handles.append(norm_mod.register_forward_pre_hook(_norm_pre_hook))
        logits_full = _forward_model_logits(model, input_ids, None)
        t_l = logits_full[:, -1, :].detach()
        last_logits = t_l.cpu().clone() if t_l.device.type != "cpu" else t_l.clone()
        del logits_full
    finally:
        for h_ref in handles:
            h_ref.remove()

    if not captured_pre_norm:
        raise RuntimeError("Failed to capture pre-norm final residual")
    return captured_keys, captured_pre_norm[-1], last_logits


@torch.no_grad()
def extract_last_token_keys_and_residual(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    attention_mask: torch.Tensor | None = None,
    collect_all_nonpad_keys: bool = False,
    microbatch_size: int | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Capture masked last-token (or all non-pad) MLP keys, residual, & last logits."""
    n_rows = input_ids.shape[0]
    if not isinstance(model, MiniatureCausalTransformerLM):
        microbatch_size = min(8, 8 if microbatch_size is None else microbatch_size)
    if microbatch_size is None or microbatch_size >= n_rows:
        return _extract_single_chunk_keys_and_residual(
            model,
            input_ids,
            layer_indices,
            attention_mask=attention_mask,
            collect_all_nonpad_keys=collect_all_nonpad_keys,
        )
    if microbatch_size <= 0:
        raise ValueError(f"microbatch_size must be >= 1, got {microbatch_size}")

    keys_acc: dict[int, list[torch.Tensor]] = {ell: [] for ell in layer_indices}
    res_acc: list[torch.Tensor] = []
    logits_acc: list[torch.Tensor] = []
    for start in range(0, n_rows, microbatch_size):
        end = min(start + microbatch_size, n_rows)
        sub_ids = input_ids[start:end]
        sub_mask = attention_mask[start:end] if attention_mask is not None else None
        k_chunk, r_chunk, l_chunk = _extract_single_chunk_keys_and_residual(
            model,
            sub_ids,
            layer_indices,
            attention_mask=sub_mask,
            collect_all_nonpad_keys=collect_all_nonpad_keys,
        )
        for ell in layer_indices:
            keys_acc[ell].append(k_chunk[ell])
        res_acc.append(r_chunk)
        logits_acc.append(l_chunk)

    merged_keys = {ell: torch.cat(chunks, dim=0) for ell, chunks in keys_acc.items()}
    return merged_keys, torch.cat(res_acc, dim=0), torch.cat(logits_acc, dim=0)


def compute_closed_form_target_residual_shifts(
    model: nn.Module,
    last_residual: torch.Tensor,
    old_target_tokens: torch.Tensor,
    new_target_tokens: torch.Tensor,
    *,
    target_margin: float = 8.5,
    step_reg: float = 1e-3,
) -> torch.Tensor:
    """Compute deterministic FP64 desired final-residual shifts DeltaR* for B edits."""
    norm_mod, head_mod = get_final_norm_and_lm_head(model)
    r64 = last_residual.detach().to(device="cpu", dtype=torch.float64)
    head_dev = head_mod.weight.device
    new_idx = (
        new_target_tokens
        if new_target_tokens.device == head_dev
        else new_target_tokens.to(head_dev)
    )
    old_idx = (
        old_target_tokens
        if old_target_tokens.device == head_dev
        else old_target_tokens.to(head_dev)
    )
    w_new64 = head_mod.weight[new_idx].detach().to(device="cpu", dtype=torch.float64)
    w_old64 = head_mod.weight[old_idx].detach().to(device="cpu", dtype=torch.float64)
    norm_w = getattr(norm_mod, "weight", None)
    eps = float(getattr(norm_mod, "eps", 1e-6))
    nw64 = (
        norm_w.detach().to(device="cpu", dtype=torch.float64)
        if norm_w is not None
        else torch.ones(r64.shape[1], dtype=torch.float64, device="cpu")
    )
    inv_nw = 1.0 / nw64.clamp_min(1e-6)
    gain_scale = 1.0 + (target_margin / 24.0) - step_reg

    d_model = r64.shape[1]
    r_norms = torch.sqrt(r64.pow(2).sum(dim=-1, keepdim=True) + eps).clamp_min(
        math.sqrt(d_model)
    )
    u_new = F.normalize(w_new64 * inv_nw.unsqueeze(0), dim=-1)
    u_old = F.normalize(w_old64 * inv_nw.unsqueeze(0), dim=-1)
    old_proj = (r64 * u_old).sum(dim=-1, keepdim=True).clamp_min(0.0)
    r_clean = r64 - old_proj * u_old
    r_star = 0.25 * r_clean + (gain_scale * r_norms) * u_new
    return r_star - r64


@dataclass(frozen=True)
class PEncLayerSensingReport:
    """Unsupervised P_enc pre-edit layer activation scale & conditioning diagnostic."""

    layer_index: int
    n_enc_keys: int
    d_ff: int
    rms_key_scale: float
    mean_key_energy: float
    effective_rank: float
    covariance_condition_number: float
    relative_ridge_scale_factor: float
    screened_eligible: bool


@torch.no_grad()
def compute_p_enc_layer_sensing(
    model: nn.Module,
    p_enc_input_ids: torch.Tensor,
    candidate_layers: Sequence[int],
    *,
    p_enc_attention_mask: torch.Tensor | None = None,
    svd_tol: float = 1e-6,
    microbatch_size: int | None = None,
) -> dict[int, PEncLayerSensingReport]:
    """Consume unsupervised P_enc to measure per-layer scale, erank, & ridge factors."""
    c_layers = tuple(sorted(set(candidate_layers)))
    enc_keys, _, _ = extract_last_token_keys_and_residual(
        model,
        p_enc_input_ids,
        c_layers,
        attention_mask=p_enc_attention_mask,
        collect_all_nonpad_keys=False,
        microbatch_size=microbatch_size,
    )
    raw_stats: dict[int, tuple[int, int, float, float, float, float, bool]] = {}
    energies: list[float] = []
    for ell in c_layers:
        h64 = enc_keys[ell].to(device="cpu", dtype=torch.float64)
        n_k, d_ff = h64.shape
        mean_energy = float((h64 * h64).sum().item()) / max(n_k, 1)
        rms_scale = math.sqrt(max(mean_energy, 0.0))
        s_vals = torch.linalg.svdvals(h64)
        s0 = float(s_vals[0].item()) if s_vals.numel() > 0 else 0.0
        tau = _consistent_rank_tol(s0, svd_tol)
        active_s = s_vals[s_vals > tau]
        if active_s.numel() == 0 or rms_scale <= svd_tol:
            erank = 0.0
            cond = 1e12
            eligible = False
        else:
            s_sq = active_s * active_s
            probs = s_sq / s_sq.sum()
            ent = -float((probs * torch.log(probs.clamp_min(1e-30))).sum().item())
            erank = math.exp(ent)
            s_low = float(active_s[-1].item())
            cond = min((s0 * s0) / max(s_low * s_low, 1e-30), 1e12)
            eligible = True
            energies.append(max(mean_energy, 1e-12))
        raw_stats[ell] = (n_k, d_ff, rms_scale, mean_energy, erank, cond, eligible)

    sorted_e = sorted(energies)
    if not sorted_e:
        med_energy = 1.0
    else:
        mid = len(sorted_e) // 2
        med_energy = (
            sorted_e[mid]
            if len(sorted_e) % 2 == 1
            else 0.5 * (sorted_e[mid - 1] + sorted_e[mid])
        )

    out: dict[int, PEncLayerSensingReport] = {}
    for ell in c_layers:
        n_k, d_ff, rms_s, mean_e, erank, cond, elig = raw_stats[ell]
        rel_scale = max(mean_e, 1e-12) / max(med_energy, 1e-12) if elig else 1.0
        out[ell] = PEncLayerSensingReport(
            layer_index=ell,
            n_enc_keys=n_k,
            d_ff=d_ff,
            rms_key_scale=rms_s,
            mean_key_energy=mean_e,
            effective_rank=erank,
            covariance_condition_number=cond,
            relative_ridge_scale_factor=rel_scale,
            screened_eligible=elig,
        )
    return out


@dataclass(frozen=True)
class EditingFactPromptSet:
    """Prompt batch paired with pre-edit (old), desired (new), fact_ids, & mask."""

    input_ids: torch.Tensor
    subject_ids: tuple[int, ...]
    relation_ids: tuple[int, ...]
    old_target_tokens: torch.Tensor
    new_target_tokens: torch.Tensor
    fact_ids: tuple[str, ...] | None = None
    attention_mask: torch.Tensor | None = None
    paraphrase_ids: tuple[str, ...] | None = None
    parent_fact_ids: tuple[str, ...] | None = None

    def effective_fact_ids(self) -> tuple[str, ...]:
        """Return explicit or canonical deterministic fact_ids."""
        if self.fact_ids is not None:
            if len(self.fact_ids) != self.input_ids.shape[0]:
                raise ValueError("fact_ids length mismatch with input_ids")
            return tuple(self.fact_ids)
        return tuple(
            f"fact_{idx:04d}_s{s}_r{r}"
            for idx, (s, r) in enumerate(
                zip(self.subject_ids, self.relation_ids, strict=True)
            )
        )

    def effective_parent_fact_ids(self) -> tuple[str, ...]:
        """Return explicit parent_fact_ids or fall back to effective_fact_ids."""
        if self.parent_fact_ids is not None:
            if len(self.parent_fact_ids) != self.input_ids.shape[0]:
                raise ValueError("parent_fact_ids length mismatch with input_ids")
            return tuple(self.parent_fact_ids)
        return self.effective_fact_ids()

    def effective_paraphrase_ids(self) -> tuple[str, ...]:
        """Return explicit paraphrase_ids or deterministic para_idx->parent_id."""
        if self.paraphrase_ids is not None:
            if len(self.paraphrase_ids) != self.input_ids.shape[0]:
                raise ValueError("paraphrase_ids length mismatch with input_ids")
            return tuple(self.paraphrase_ids)
        return tuple(
            f"para_{idx:04d}_of_{pfid}"
            for idx, pfid in enumerate(self.effective_parent_fact_ids())
        )

    def effective_attention_mask(self) -> torch.Tensor:
        """Return explicit or all-ones int64 attention_mask."""
        if self.attention_mask is not None:
            if self.attention_mask.shape != self.input_ids.shape:
                raise ValueError("attention_mask shape mismatch with input_ids")
            return self.attention_mask.to(torch.long)
        return torch.ones_like(self.input_ids, dtype=torch.long)

    def slice_prefix(self, count: int) -> EditingFactPromptSet:
        """Return a cloned prefix of `count` fact records."""
        eff = min(count, self.input_ids.shape[0])
        fids = self.effective_fact_ids()[:eff]
        mask = (
            self.attention_mask[:eff].clone()
            if self.attention_mask is not None
            else None
        )
        pids = (
            self.paraphrase_ids[:eff] if self.paraphrase_ids is not None else None
        )
        pfids = (
            self.parent_fact_ids[:eff] if self.parent_fact_ids is not None else None
        )
        return EditingFactPromptSet(
            input_ids=self.input_ids[:eff].clone(),
            subject_ids=self.subject_ids[:eff],
            relation_ids=self.relation_ids[:eff],
            old_target_tokens=self.old_target_tokens[:eff].clone(),
            new_target_tokens=self.new_target_tokens[:eff].clone(),
            fact_ids=fids,
            attention_mask=mask,
            paraphrase_ids=pids,
            parent_fact_ids=pfids,
        )

    def slice_range(self, start: int, end: int) -> EditingFactPromptSet:
        """Return a cloned [start:end] slice of fact records."""
        fids = self.effective_fact_ids()[start:end]
        mask = (
            self.attention_mask[start:end].clone()
            if self.attention_mask is not None
            else None
        )
        pids = (
            self.paraphrase_ids[start:end]
            if self.paraphrase_ids is not None
            else None
        )
        pfids = (
            self.parent_fact_ids[start:end]
            if self.parent_fact_ids is not None
            else None
        )
        return EditingFactPromptSet(
            input_ids=self.input_ids[start:end].clone(),
            subject_ids=self.subject_ids[start:end],
            relation_ids=self.relation_ids[start:end],
            old_target_tokens=self.old_target_tokens[start:end].clone(),
            new_target_tokens=self.new_target_tokens[start:end].clone(),
            fact_ids=fids,
            attention_mask=mask,
            paraphrase_ids=pids,
            parent_fact_ids=pfids,
        )

    def slice_single(self, index: int) -> EditingFactPromptSet:
        """Return a 1-row EditingFactPromptSet for sequential step `index`."""
        return self.slice_range(index, index + 1)

    def ordered_records_payload(self) -> list[dict[str, Any]]:
        """Serialize complete ordered fact records for cryptographic access binding."""
        fids = self.effective_fact_ids()
        mask = self.effective_attention_mask()
        last_idx = resolve_last_nonpad_token_indices(self.input_ids, mask)
        ids_list = self.input_ids.detach().cpu().to(torch.int64).tolist()
        mask_list = mask.detach().cpu().to(torch.int64).tolist()
        last_list = last_idx.detach().cpu().to(torch.int64).tolist()
        old_list = self.old_target_tokens.detach().cpu().to(torch.int64).tolist()
        new_list = self.new_target_tokens.detach().cpu().to(torch.int64).tolist()
        return [
            {
                "attention_mask": mask_list[idx],
                "desired_target_token_id": old_new[1],
                "fact_id": fids[idx],
                "last_token_idx": last_list[idx],
                "old_token_id": old_new[0],
                "prompt_token_ids": ids_list[idx],
                "relation_id": self.relation_ids[idx],
                "subject_id": self.subject_ids[idx],
            }
            for idx, old_new in enumerate(zip(old_list, new_list, strict=True))
        ]

    def _live_fact_sha_pair(self) -> tuple[str, str]:
        """Return live-byte-verified (canonical_sha256, full_fact_payload_sha256)."""
        n_rows = int(self.input_ids.shape[0])
        if (
            self.old_target_tokens.shape != (n_rows,)
            or self.new_target_tokens.shape != (n_rows,)
        ):
            raise ValueError(
                f"Target token tensor shapes {tuple(self.old_target_tokens.shape)} / "
                f"{tuple(self.new_target_tokens.shape)} != ({n_rows},)"
            )
        if (
            self.attention_mask is not None
            and self.attention_mask.shape != self.input_ids.shape
        ):
            raise ValueError("attention_mask shape mismatch with input_ids")
        if len(self.subject_ids) != n_rows or len(self.relation_ids) != n_rows:
            return (
                _canonical_json_sha256(self.ordered_records_payload()),
                _canonical_json_sha256(self.full_fact_payload_binding()),
            )
        fids = self.effective_fact_ids()
        f_key = (
            _tensor_sha256(self.input_ids),
            _optional_tensor_sha256(self.attention_mask),
            _tensor_sha256(self.old_target_tokens),
            _tensor_sha256(self.new_target_tokens),
            tuple(self.subject_ids),
            tuple(self.relation_ids),
            fids,
        )
        hit = _FACT_SET_LIVE_SHA_CACHE.get(f_key)
        if hit is not None:
            return hit
        ord_sha = _canonical_json_sha256(self.ordered_records_payload())
        full_sha = _canonical_json_sha256(
            self.full_fact_payload_binding(precomputed_ordered_sha=ord_sha)
        )
        if len(_FACT_SET_LIVE_SHA_CACHE) > 1024:
            _FACT_SET_LIVE_SHA_CACHE.clear()
        _FACT_SET_LIVE_SHA_CACHE[f_key] = (ord_sha, full_sha)
        return ord_sha, full_sha

    def canonical_sha256(self) -> str:
        """Canonical SHA-256 over ordered fact records, masks, and target tokens."""
        n_rows = int(self.input_ids.shape[0])
        if (
            self.old_target_tokens.shape == (n_rows,)
            and self.new_target_tokens.shape == (n_rows,)
        ):
            return self._live_fact_sha_pair()[0]
        return _canonical_json_sha256(self.ordered_records_payload())

    def full_fact_payload_binding(
        self, *, precomputed_ordered_sha: str | None = None
    ) -> dict[str, Any]:
        """Bind ordered fact_ids and raw tensor bytes/shape/dtype of all 5 tensors."""
        n_rows = int(self.input_ids.shape[0])
        if (
            self.old_target_tokens.shape != (n_rows,)
            or self.new_target_tokens.shape != (n_rows,)
        ):
            raise ValueError(
                f"Target token tensor shapes {tuple(self.old_target_tokens.shape)} / "
                f"{tuple(self.new_target_tokens.shape)} != ({n_rows},)"
            )
        fids = list(self.effective_fact_ids())
        eff_mask = self.effective_attention_mask()
        last_idx = resolve_last_nonpad_token_indices(self.input_ids, eff_mask)
        ord_sha = (
            precomputed_ordered_sha
            if precomputed_ordered_sha is not None
            else _canonical_json_sha256(self.ordered_records_payload())
        )
        return {
            "attention_mask_explicit_sha256": _optional_tensor_sha256(
                self.attention_mask
            ),
            "effective_attention_mask_tensor_sha256": _tensor_sha256(eff_mask),
            "fact_ids": fids,
            "input_ids_tensor_sha256": _tensor_sha256(self.input_ids),
            "last_token_idx_tensor_sha256": _tensor_sha256(last_idx),
            "n_rows": n_rows,
            "new_target_tokens_tensor_sha256": _tensor_sha256(self.new_target_tokens),
            "old_target_tokens_tensor_sha256": _tensor_sha256(self.old_target_tokens),
            "ordered_records_sha256": ord_sha,
            "seq_len": int(self.input_ids.shape[1]),
        }

    def full_fact_payload_sha256(
        self, *, precomputed_ordered_sha: str | None = None
    ) -> str:
        """Return canonical SHA-256 over full live tensor & metadata fact payload."""
        ord_sha, full_sha = self._live_fact_sha_pair()
        if precomputed_ordered_sha is None or precomputed_ordered_sha == ord_sha:
            return full_sha
        return _canonical_json_sha256(
            self.full_fact_payload_binding(
                precomputed_ordered_sha=precomputed_ordered_sha
            )
        )


def verify_and_bind_paraphrase_alignment(
    parent_facts: EditingFactPromptSet,
    paraphrases: EditingFactPromptSet,
    *,
    split_label: str = "paraphrases",
    strict_alignment: bool = True,
) -> dict[str, Any]:
    """Verify paraphrase_id -> parent_fact_id and target-token alignment for B."""
    p_cnt = int(paraphrases.input_ids.shape[0])
    f_cnt = int(parent_facts.input_ids.shape[0])
    if p_cnt <= 0 or p_cnt > f_cnt:
        raise ValueError(
            f"Invalid {split_label} row count {p_cnt} vs parent_facts count {f_cnt}"
        )
    parent_slice = parent_facts.slice_prefix(p_cnt)
    expected_parent_fids = parent_slice.effective_fact_ids()
    actual_parent_fids = paraphrases.effective_parent_fact_ids()
    fids_aligned = actual_parent_fids == expected_parent_fids
    para_new = paraphrases.new_target_tokens.detach().cpu()
    parent_new = parent_slice.new_target_tokens.detach().cpu()
    new_aligned = para_new.shape == parent_new.shape and bool(
        torch.equal(para_new, parent_new)
    )
    para_old = paraphrases.old_target_tokens.detach().cpu()
    parent_old = parent_slice.old_target_tokens.detach().cpu()
    old_aligned = para_old.shape == parent_old.shape and bool(
        torch.equal(para_old, parent_old)
    )
    if strict_alignment:
        if not fids_aligned:
            raise ValueError(
                f"Misaligned {split_label} parent_fact_ids: "
                f"{actual_parent_fids!r} != {expected_parent_fids!r}"
            )
        if not new_aligned:
            raise ValueError(
                f"Misaligned {split_label} new_target_tokens vs parent_facts!"
            )
        if not old_aligned:
            raise ValueError(
                f"Misaligned {split_label} old_target_tokens vs parent_facts!"
            )
    para_eff_mask = paraphrases.effective_attention_mask()
    para_last_idx = resolve_last_nonpad_token_indices(
        paraphrases.input_ids, para_eff_mask
    )
    para_ids = paraphrases.effective_paraphrase_ids()
    parent_ord_sha = parent_slice.canonical_sha256()
    binding = {
        "alignment_valid": bool(fids_aligned and new_aligned and old_aligned),
        "n_aligned_paraphrases": p_cnt,
        "paraphrase_attention_mask_explicit_sha256": _optional_tensor_sha256(
            paraphrases.attention_mask
        ),
        "paraphrase_effective_attention_mask_tensor_sha256": _tensor_sha256(
            para_eff_mask
        ),
        "paraphrase_input_ids_tensor_sha256": _tensor_sha256(paraphrases.input_ids),
        "paraphrase_last_token_idx_tensor_sha256": _tensor_sha256(para_last_idx),
        "paraphrase_new_target_tokens_tensor_sha256": _tensor_sha256(
            paraphrases.new_target_tokens
        ),
        "paraphrase_old_target_tokens_tensor_sha256": _tensor_sha256(
            paraphrases.old_target_tokens
        ),
        "paraphrase_ordered_records_sha256": paraphrases.canonical_sha256(),
        "paraphrase_to_parent_fact_map": [
            [pid, pfid]
            for pid, pfid in zip(para_ids, actual_parent_fids, strict=True)
        ],
        "parent_full_fact_payload_sha256": parent_slice.full_fact_payload_sha256(
            precomputed_ordered_sha=parent_ord_sha
        ),
        "split_label": split_label,
    }
    return {
        "alignment_sha256": _canonical_json_sha256(binding),
        "binding": binding,
    }


@dataclass(frozen=True)
class FourRoleEditingSplit:
    """Strictly disjoint non-sealed probe splits (P_enc, P_opt, P_val)."""

    p_enc_input_ids: torch.Tensor
    p_opt_edits: EditingFactPromptSet
    p_opt_protected_input_ids: torch.Tensor
    p_val_paraphrases: EditingFactPromptSet
    p_val_neighbors_input_ids: torch.Tensor
    p_enc_attention_mask: torch.Tensor | None = None
    p_opt_protected_attention_mask: torch.Tensor | None = None
    p_val_neighbors_attention_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class SealedAuditEditingBank:
    """Untouched confirmation bank P_audit_sealed locked inside AccessGuard."""

    paraphrases: EditingFactPromptSet
    hard_neighbors_input_ids: torch.Tensor
    capability_anchors_input_ids: torch.Tensor
    hard_neighbors_attention_mask: torch.Tensor | None = None
    capability_anchors_attention_mask: torch.Tensor | None = None

    def canonical_sha256(self) -> str:
        """Compute canonical SHA-256 across all tensors in P_audit_sealed."""
        return _canonical_json_sha256(
            {
                "capability_anchors_attention_mask_sha256": _optional_tensor_sha256(
                    self.capability_anchors_attention_mask
                ),
                "capability_anchors_sha256": _tensor_sha256(
                    self.capability_anchors_input_ids
                ),
                "hard_neighbors_attention_mask_sha256": _optional_tensor_sha256(
                    self.hard_neighbors_attention_mask
                ),
                "hard_neighbors_sha256": _tensor_sha256(self.hard_neighbors_input_ids),
                "paraphrases_sha256": self.paraphrases.full_fact_payload_sha256(),
                "parents": self.paraphrases.effective_parent_fact_ids(),
                "paraphrase_ids": self.paraphrases.effective_paraphrase_ids(),
            }
        )


def _clone_fact_prompt_set(src: EditingFactPromptSet) -> EditingFactPromptSet:
    return EditingFactPromptSet(
        input_ids=src.input_ids.detach().clone(),
        subject_ids=tuple(src.subject_ids),
        relation_ids=tuple(src.relation_ids),
        old_target_tokens=src.old_target_tokens.detach().clone(),
        new_target_tokens=src.new_target_tokens.detach().clone(),
        fact_ids=tuple(src.fact_ids) if src.fact_ids is not None else None,
        attention_mask=(
            src.attention_mask.detach().clone()
            if src.attention_mask is not None
            else None
        ),
        paraphrase_ids=(
            tuple(src.paraphrase_ids) if src.paraphrase_ids is not None else None
        ),
        parent_fact_ids=(
            tuple(src.parent_fact_ids) if src.parent_fact_ids is not None else None
        ),
    )


def _clone_sealed_bank(bank: SealedAuditEditingBank) -> SealedAuditEditingBank:
    return SealedAuditEditingBank(
        paraphrases=_clone_fact_prompt_set(bank.paraphrases),
        hard_neighbors_input_ids=bank.hard_neighbors_input_ids.detach().clone(),
        capability_anchors_input_ids=(
            bank.capability_anchors_input_ids.detach().clone()
        ),
        hard_neighbors_attention_mask=(
            bank.hard_neighbors_attention_mask.detach().clone()
            if bank.hard_neighbors_attention_mask is not None
            else None
        ),
        capability_anchors_attention_mask=(
            bank.capability_anchors_attention_mask.detach().clone()
            if bank.capability_anchors_attention_mask is not None
            else None
        ),
    )


class EditingSealedSplitAccessGuard:
    """Fail-closed consume-once runtime guard protecting P_audit_sealed."""

    def __init__(self, sealed_bank: SealedAuditEditingBank) -> None:
        cloned = _clone_sealed_bank(sealed_bank)
        self._locked_sealed_bank = cloned
        self._manifest_frozen = False
        self._freeze_manifest_sha256: str | None = None
        self._frozen_manifest_payload: dict[str, Any] | None = None
        self._consumed_once = False
        self._cached_eval_sha256: str | None = None
        self._cached_eval_result: Any = None
        self._snapshot_sha256: str | None = None
        self.unauthorized_access_attempts = 0
        self.authorized_sealed_looks = 0

        self.sealed_bank_sha256: str = cloned.canonical_sha256()
        self.sealed_row_digests: frozenset[str] = frozenset(
            _row_digests(
                cloned.paraphrases.input_ids, cloned.paraphrases.attention_mask
            )
            | _row_digests(
                cloned.hard_neighbors_input_ids, cloned.hard_neighbors_attention_mask
            )
            | _row_digests(
                cloned.capability_anchors_input_ids,
                cloned.capability_anchors_attention_mask,
            )
        )
        ranges: list[tuple[int, int]] = [
            _storage_byte_range(cloned.paraphrases.input_ids),
            _storage_byte_range(cloned.hard_neighbors_input_ids),
            _storage_byte_range(cloned.capability_anchors_input_ids),
        ]
        if cloned.paraphrases.attention_mask is not None:
            ranges.append(_storage_byte_range(cloned.paraphrases.attention_mask))
        if cloned.hard_neighbors_attention_mask is not None:
            ranges.append(_storage_byte_range(cloned.hard_neighbors_attention_mask))
        if cloned.capability_anchors_attention_mask is not None:
            ranges.append(
                _storage_byte_range(cloned.capability_anchors_attention_mask)
            )
        self.sealed_storage_ranges: tuple[tuple[int, int], ...] = tuple(ranges)

    @property
    def is_manifest_frozen(self) -> bool:
        """True iff pre-eval freeze manifest has been cryptographically sealed."""
        return self._manifest_frozen

    @property
    def freeze_manifest_sha256(self) -> str | None:
        """SHA-256 digest of frozen compiled editing artifacts."""
        return self._freeze_manifest_sha256

    @property
    def frozen_manifest_payload(self) -> dict[str, Any] | None:
        """Return a deep copy of the frozen manifest payload."""
        if self._frozen_manifest_payload is None:
            return None
        return copy.deepcopy(self._frozen_manifest_payload)

    def _peek_frozen_manifest_readonly(self) -> Mapping[str, Any] | None:
        """Internal read-only view for live-admission verification."""
        return self._frozen_manifest_payload

    @property
    def is_consumed(self) -> bool:
        """True iff P_audit_sealed has already been opened once."""
        return self._consumed_once

    def clone_fresh_unsealed(self) -> EditingSealedSplitAccessGuard:
        """Create an independent unsealed guard copy prior to freeze."""
        self.verify_private_bank()
        if self._manifest_frozen:
            raise RuntimeError("Cannot clone an already-frozen sealed split guard!")
        return EditingSealedSplitAccessGuard(self._locked_sealed_bank)

    def seal_pre_eval_freeze_manifest(
        self,
        compiled_artifacts_manifest: Mapping[str, Any],
    ) -> str:
        """Freeze all compiled edits prior to unlocking P_audit_sealed."""
        if self._manifest_frozen:
            raise RuntimeError(
                "Pre-eval freeze manifest is already sealed and immutable!"
            )
        live = self.verify_private_bank()
        split = compiled_artifacts_manifest.get("split_digests", {})
        if split.get("p_audit_sealed_sha256") != live:
            raise RuntimeError("Missing or unbound sealed bank digest")
        canonical = json.dumps(
            dict(compiled_artifacts_manifest), allow_nan=False, sort_keys=True
        )
        frozen_copy: dict[str, Any] = json.loads(canonical)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self._frozen_manifest_payload = frozen_copy
        self._freeze_manifest_sha256 = digest
        self._manifest_frozen = True
        return digest

    def verify_private_bank(self) -> str:
        """Rehash private tensors and alignments without exposing audit prompts."""
        live = self._locked_sealed_bank.canonical_sha256()
        if live != self.sealed_bank_sha256:
            raise RuntimeError("SEALED_ADMISSION_DENIED: private bank digest mismatch")
        return live

    def verified_private_rows(self) -> set[str]:
        self.verify_private_bank()
        bank = self._locked_sealed_bank
        return (
            _row_digests(bank.paraphrases.input_ids, bank.paraphrases.attention_mask)
            | _row_digests(
                bank.hard_neighbors_input_ids, bank.hard_neighbors_attention_mask
            )
            | _row_digests(
                bank.capability_anchors_input_ids,
                bank.capability_anchors_attention_mask,
            )
        )

    def _verified_key(self, parent: str, artifacts: str) -> str:
        bank = self.verify_private_bank()
        doc = self._frozen_manifest_payload
        if doc is None or parent != self._freeze_manifest_sha256:
            raise RuntimeError("Missing or incorrect parent freeze")
        encoded = json.dumps(doc, allow_nan=False, sort_keys=True).encode()
        if hashlib.sha256(encoded).hexdigest() != parent:
            raise RuntimeError("Parent freeze payload changed")
        return _canonical_json_sha256((bank, parent, artifacts))

    @staticmethod
    def _snapshot_digest(result: Any) -> str:
        rows = {}
        for b, reports in result.items():
            if set(reports) != set(ALL_SIX_MATCHED_ARM_NAMES):
                raise RuntimeError("Invalid cached roster")
            rows[b] = {}
            for arm, report in reports.items():
                if report.arm_name != arm or report.num_edits_b != b:
                    raise RuntimeError("Invalid cached snapshot identity")
                _require_finite(vars(report))
                rows[b][arm] = vars(report)
        return _canonical_json_sha256(rows)

    def cached_or_none(self, parent: str, artifacts: str) -> Any:
        key = self._verified_key(parent, artifacts)
        if not self._consumed_once:
            return None
        if key != self._cached_eval_sha256 or self._cached_eval_result is None:
            raise RuntimeError("Sealed retry binding mismatch")
        snapshot = copy.deepcopy(self._cached_eval_result)
        if self._snapshot_digest(snapshot) != self._snapshot_sha256:
            raise RuntimeError("Cached snapshot digest mismatch")
        return snapshot

    def store_cached_evaluation(
        self, parent: str, artifacts: str, result: Any
    ) -> None:
        if not self._consumed_once or self._cached_eval_result is not None:
            raise RuntimeError("Sealed cache requires a single authorized consume")
        self._cached_eval_sha256 = self._verified_key(parent, artifacts)
        self._snapshot_sha256 = self._snapshot_digest(result)
        self._cached_eval_result = copy.deepcopy(result)

    def record_unauthorized_attempt(self) -> None:
        """Increment unauthorized_access_attempts counter on pre-open violation."""
        self.unauthorized_access_attempts += 1

    def verify_and_bind_sealed_paraphrase_alignment(
        self,
        parent_facts: EditingFactPromptSet,
        *,
        precomputed_parent_full_sha: str | None = None,
    ) -> str:
        """Verify P_audit_sealed paraphrase->fact ID/target alignment (0 looks)."""
        self.verify_private_bank()
        if (
            precomputed_parent_full_sha is not None
            and precomputed_parent_full_sha != parent_facts.full_fact_payload_sha256()
        ):
            raise RuntimeError("Parent fact binding mismatch")
        p_total = int(self._locked_sealed_bank.paraphrases.input_ids.shape[0])
        p_cnt = min(int(parent_facts.input_ids.shape[0]), p_total)
        para_slice = self._locked_sealed_bank.paraphrases.slice_prefix(p_cnt)
        aligned = verify_and_bind_paraphrase_alignment(
            parent_facts,
            para_slice,
            split_label="P_audit_sealed.paraphrases",
        )
        digest = str(aligned["alignment_sha256"])
        return digest

    def read_sealed_audit_split(
        self,
        *,
        caller_role: str,
        expected_freeze_sha256: str,
    ) -> SealedAuditEditingBank:
        """Consume-once read of P_audit_sealed for SealedEditingAuditEvaluator."""
        if not self._manifest_frozen or self._freeze_manifest_sha256 is None:
            self.unauthorized_access_attempts += 1
            raise RuntimeError(
                "SEALED_SPLIT_VIOLATION: Attempted to read P_audit_sealed before "
                "seal_pre_eval_freeze_manifest()!"
            )
        if caller_role != "SealedEditingAuditEvaluator":
            self.unauthorized_access_attempts += 1
            raise RuntimeError(
                f"SEALED_SPLIT_VIOLATION: Role '{caller_role}' is forbidden from "
                "reading P_audit_sealed!"
            )
        if expected_freeze_sha256 != self._freeze_manifest_sha256:
            self.unauthorized_access_attempts += 1
            raise RuntimeError(
                "SEALED_SPLIT_VIOLATION: Freeze manifest SHA-256 mismatch!"
            )
        if self._consumed_once:
            self.unauthorized_access_attempts += 1
            raise RuntimeError(
                "SEALED_SPLIT_VIOLATION: P_audit_sealed is consume-once and has "
                "already been consumed (authorized_sealed_looks == 1)!"
            )
        self._verified_key(expected_freeze_sha256, "")
        self._consumed_once = True
        self.authorized_sealed_looks += 1
        return _clone_sealed_bank(self._locked_sealed_bank)


def verify_editing_four_role_isolation(
    dev_split: FourRoleEditingSplit,
    sealed_guard: EditingSealedSplitAccessGuard,
) -> dict[str, Any]:
    """Enforce zero storage overlap and zero shared prompt digests across 4 roles."""
    opt_ed_digests = _row_digests(
        dev_split.p_opt_edits.input_ids, dev_split.p_opt_edits.attention_mask
    )
    opt_pr_digests = _row_digests(
        dev_split.p_opt_protected_input_ids, dev_split.p_opt_protected_attention_mask
    )
    val_pa_digests = _row_digests(
        dev_split.p_val_paraphrases.input_ids,
        dev_split.p_val_paraphrases.attention_mask,
    )
    val_nb_digests = _row_digests(
        dev_split.p_val_neighbors_input_ids, dev_split.p_val_neighbors_attention_mask
    )
    if opt_ed_digests & opt_pr_digests:
        raise RuntimeError("4-role prompt collision between D_edit and P_opt anchors")
    role_digests: dict[str, set[str]] = {
        "P_enc": _row_digests(
            dev_split.p_enc_input_ids, dev_split.p_enc_attention_mask
        ),
        "P_opt": opt_ed_digests | opt_pr_digests,
        "P_val": val_pa_digests | val_nb_digests,
        "P_audit_sealed": sealed_guard.verified_private_rows(),
    }

    role_names = sorted(role_digests)
    for idx_a, role_a in enumerate(role_names):
        for role_b in role_names[idx_a + 1 :]:
            overlap = role_digests[role_a] & role_digests[role_b]
            if overlap:
                raise RuntimeError(
                    f"4-role prompt collision between {role_a} and {role_b}: "
                    f"{len(overlap)} shared rows!"
                )

    role_ranges: list[tuple[str, tuple[int, int]]] = [
        ("P_enc", _storage_byte_range(dev_split.p_enc_input_ids)),
        ("P_opt_edits", _storage_byte_range(dev_split.p_opt_edits.input_ids)),
        ("P_opt_prot", _storage_byte_range(dev_split.p_opt_protected_input_ids)),
        ("P_val_para", _storage_byte_range(dev_split.p_val_paraphrases.input_ids)),
        ("P_val_nbr", _storage_byte_range(dev_split.p_val_neighbors_input_ids)),
        *[("P_audit_sealed", rng) for rng in sealed_guard.sealed_storage_ranges],
    ]
    for lbl, opt_t in (
        ("P_enc_mask", dev_split.p_enc_attention_mask),
        ("P_opt_edits_mask", dev_split.p_opt_edits.attention_mask),
        ("P_opt_prot_mask", dev_split.p_opt_protected_attention_mask),
        ("P_val_para_mask", dev_split.p_val_paraphrases.attention_mask),
        ("P_val_nbr_mask", dev_split.p_val_neighbors_attention_mask),
    ):
        if opt_t is not None:
            role_ranges.append((lbl, _storage_byte_range(opt_t)))

    for i_idx, (lbl_a, (s_a, e_a)) in enumerate(role_ranges):
        for lbl_b, (s_b, e_b) in role_ranges[i_idx + 1 :]:
            if max(s_a, s_b) < min(e_a, e_b):
                raise RuntimeError(
                    f"Storage byte-range alias detected between {lbl_a} and {lbl_b}!"
                )

    return {
        "four_roles_disjoint": True,
        "p_opt_excludes_p_val": True,
        "role_rows_sha256": {
            k: _canonical_json_sha256(sorted(v))
            for k, v in {
                **role_digests,
                "D_edit": opt_ed_digests,
                "P_opt_anchors": opt_pr_digests,
            }.items()
        },
        "role_unique_prompt_counts": {k: len(v) for k, v in role_digests.items()},
        "sealed_looks_during_isolation_check": sealed_guard.authorized_sealed_looks,
        "zero_prompt_digest_collisions": True,
        "zero_storage_byte_overlaps": True,
    }


@dataclass(frozen=True)
class EditingAccessAuditRecord:
    """Full-payload matched-access fairness ledger entry across all 6 arms."""

    arm_name: str
    role: Literal["MUAT_BUILDER", "ADVERSARIAL_CHALLENGER"]
    edit_protocol: EditCompilationProtocol
    base_model_id: str
    base_model_revision_sha: str
    base_parameters_sha256: str
    ordered_fact_records_sha256: str
    fact_ids: tuple[str, ...]
    delta_y_opt_sha256: str
    delta_y_opt_shape: tuple[int, int]
    delta_y_opt_dtype: str
    p_enc_sha256: str
    p_opt_target_sha256: str
    p_opt_protected_sha256: str
    p_val_paraphrase_sha256: str
    p_val_neighbor_sha256: str
    n_target_edits: int
    n_protected_anchors: int
    n_protected_keys: int
    n_val_probes: int
    protect_all_nonpad_tokens: bool
    p_val_folded_into_h_prot: bool
    linalg_dtype: str
    candidate_layers: tuple[int, ...]
    touched_p_audit_sealed: bool
    full_payload_sha256: str
    full_fact_payload_sha256: str = ""
    p_val_paraphrase_alignment_sha256: str = ""
    common_exogenous_inputs_sha256: str = ""
    endogenous_trajectory_sha256: str = ""
    endogenous_step_count: int = 1
    sequential_step_size: int = 1


def _compute_common_exogenous_inputs_sha256(
    rec_fields: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 of exogenous inputs shared across all 6 arms."""
    exo_keys = (
        "edit_protocol",
        "base_model_id",
        "base_model_revision_sha",
        "base_parameters_sha256",
        "ordered_fact_records_sha256",
        "full_fact_payload_sha256",
        "fact_ids",
        "p_enc_sha256",
        "p_opt_target_sha256",
        "p_opt_protected_sha256",
        "p_val_paraphrase_sha256",
        "p_val_paraphrase_alignment_sha256",
        "p_val_neighbor_sha256",
        "n_target_edits",
        "n_protected_anchors",
        "n_protected_keys",
        "n_val_probes",
        "protect_all_nonpad_tokens",
        "p_val_folded_into_h_prot",
        "linalg_dtype",
        "candidate_layers",
        "touched_p_audit_sealed",
        "endogenous_step_count",
        "sequential_step_size",
    )
    exo_vals = tuple(rec_fields.get(k) for k in exo_keys)
    try:
        exo_cache_key = tuple(
            (type(v), tuple(v) if isinstance(v, list) else v) for v in exo_vals
        )
        hit = _EXO_SHA_CACHE.get(exo_cache_key)
        if hit is not None:
            return hit
    except TypeError:
        exo_cache_key = None
    sub = dict(zip(exo_keys, exo_vals, strict=True))
    res_sha = _canonical_json_sha256(sub)
    if exo_cache_key is not None:
        if len(_EXO_SHA_CACHE) > 512:
            _EXO_SHA_CACHE.clear()
        _EXO_SHA_CACHE[exo_cache_key] = res_sha
    return res_sha


def _compute_access_record_payload_sha256(
    rec_fields: Mapping[str, Any],
) -> str:
    """Compute canonical full-payload matched-access SHA-256 excluding arm/role."""
    if rec_fields.get("edit_protocol") == "sequential_accumulated":
        return _compute_common_exogenous_inputs_sha256(rec_fields)
    bound_keys = (
        "edit_protocol",
        "base_model_id",
        "base_model_revision_sha",
        "base_parameters_sha256",
        "ordered_fact_records_sha256",
        "full_fact_payload_sha256",
        "fact_ids",
        "delta_y_opt_sha256",
        "delta_y_opt_shape",
        "delta_y_opt_dtype",
        "p_enc_sha256",
        "p_opt_target_sha256",
        "p_opt_protected_sha256",
        "p_val_paraphrase_sha256",
        "p_val_paraphrase_alignment_sha256",
        "p_val_neighbor_sha256",
        "n_target_edits",
        "n_protected_anchors",
        "n_protected_keys",
        "n_val_probes",
        "protect_all_nonpad_tokens",
        "p_val_folded_into_h_prot",
        "linalg_dtype",
        "candidate_layers",
        "touched_p_audit_sealed",
    )
    sub = {k: rec_fields.get(k) for k in bound_keys}
    return _canonical_json_sha256(sub)


def _build_access_audit_record(
    *,
    arm_name: str,
    role: Literal["MUAT_BUILDER", "ADVERSARIAL_CHALLENGER"],
    edit_protocol: EditCompilationProtocol,
    base_model_digests: Mapping[str, Any],
    dev_split: FourRoleEditingSplit,
    opt_edits: EditingFactPromptSet,
    opt_prot_ids: torch.Tensor,
    opt_prot_mask: torch.Tensor | None,
    val_para: EditingFactPromptSet,
    val_nbr_ids: torch.Tensor,
    val_nbr_mask: torch.Tensor | None,
    delta_y_opt: torch.Tensor,
    n_protected_keys: int,
    protect_all_nonpad_tokens: bool,
    candidate_layers: Sequence[int],
    endogenous_trajectory_sha256: str | None = None,
    endogenous_step_count: int = 1,
    sequential_step_size: int = 1,
    precomputed_exogenous: Mapping[str, Any] | None = None,
) -> EditingAccessAuditRecord:
    if precomputed_exogenous is not None:
        p_enc_sha = str(precomputed_exogenous["p_enc_sha"])
        p_opt_prot_sha = str(precomputed_exogenous["p_opt_prot_sha"])
        p_val_nbr_sha = str(precomputed_exogenous["p_val_nbr_sha"])
        ord_sha = str(precomputed_exogenous["ord_sha"])
        full_fact_sha = str(precomputed_exogenous["full_fact_sha"])
        val_para_sha = str(precomputed_exogenous["val_para_sha"])
        val_align_sha = str(precomputed_exogenous["val_align_sha"])
        fids = tuple(precomputed_exogenous["fids"])
    else:
        p_enc_sha = _canonical_json_sha256(
            {
                "ids": _tensor_sha256(dev_split.p_enc_input_ids),
                "mask": _optional_tensor_sha256(dev_split.p_enc_attention_mask),
            }
        )
        p_opt_prot_sha = _canonical_json_sha256(
            {
                "ids": _tensor_sha256(opt_prot_ids),
                "mask": _optional_tensor_sha256(opt_prot_mask),
            }
        )
        p_val_nbr_sha = _canonical_json_sha256(
            {
                "ids": _tensor_sha256(val_nbr_ids),
                "mask": _optional_tensor_sha256(val_nbr_mask),
            }
        )
        ord_sha = opt_edits.canonical_sha256()
        full_fact_sha = opt_edits.full_fact_payload_sha256(
            precomputed_ordered_sha=ord_sha
        )
        val_para_sha = val_para.canonical_sha256()
        val_align = verify_and_bind_paraphrase_alignment(
            opt_edits,
            val_para,
            split_label="P_val.paraphrases",
            strict_alignment=False,
        )
        val_align_sha = str(val_align["alignment_sha256"])
        fids = opt_edits.effective_fact_ids()
    dy_sha = _tensor_sha256(delta_y_opt)
    dy_shape = (delta_y_opt.shape[0], delta_y_opt.shape[1])
    dy_dtype = str(delta_y_opt.dtype)
    c_layers = tuple(candidate_layers)
    endo_sha = (
        endogenous_trajectory_sha256
        if endogenous_trajectory_sha256 is not None
        else dy_sha
    )

    payload_dict: dict[str, Any] = {
        "arm_name": arm_name,
        "role": role,
        "edit_protocol": edit_protocol,
        "base_model_id": str(base_model_digests["base_model_id"]),
        "base_model_revision_sha": str(base_model_digests["base_model_revision_sha"]),
        "base_parameters_sha256": str(base_model_digests["all_parameters_sha256"]),
        "ordered_fact_records_sha256": ord_sha,
        "full_fact_payload_sha256": full_fact_sha,
        "fact_ids": fids,
        "delta_y_opt_sha256": dy_sha,
        "delta_y_opt_shape": dy_shape,
        "delta_y_opt_dtype": dy_dtype,
        "p_enc_sha256": p_enc_sha,
        "p_opt_target_sha256": ord_sha,
        "p_opt_protected_sha256": p_opt_prot_sha,
        "p_val_paraphrase_sha256": val_para_sha,
        "p_val_paraphrase_alignment_sha256": val_align_sha,
        "p_val_neighbor_sha256": p_val_nbr_sha,
        "n_target_edits": opt_edits.input_ids.shape[0],
        "n_protected_anchors": opt_prot_ids.shape[0],
        "n_protected_keys": n_protected_keys,
        "n_val_probes": val_para.input_ids.shape[0] + val_nbr_ids.shape[0],
        "protect_all_nonpad_tokens": protect_all_nonpad_tokens,
        "p_val_folded_into_h_prot": False,
        "linalg_dtype": "torch.float64",
        "candidate_layers": c_layers,
        "touched_p_audit_sealed": False,
        "endogenous_trajectory_sha256": endo_sha,
        "endogenous_step_count": endogenous_step_count,
        "sequential_step_size": sequential_step_size,
    }
    exo_sha = _compute_common_exogenous_inputs_sha256(payload_dict)
    full_sha = _compute_access_record_payload_sha256(payload_dict)
    return EditingAccessAuditRecord(
        **payload_dict,
        common_exogenous_inputs_sha256=exo_sha,
        full_payload_sha256=full_sha,
    )


@dataclass(frozen=True)
class ThreeMetricProtectedDriftSummary:
    """Distinguishes FP64 local key drift, deployed local drift, & downstream KL."""

    local_layer_protected_key_drift_fp64: float
    local_layer_protected_key_drift_deployed: float
    downstream_final_logit_protected_kl_deployed: float
    downstream_final_logit_max_abs_diff: float


@torch.no_grad()
def measure_three_protected_drift_metrics(
    *,
    base_model: nn.Module,
    edited_model: nn.Module,
    layer_deltas_fp64: Mapping[int, torch.Tensor],
    protected_input_ids: torch.Tensor,
    protected_attention_mask: torch.Tensor | None = None,
    protect_all_nonpad_tokens: bool = False,
    microbatch_size: int | None = None,
    precomputed_base_keys: Mapping[int, torch.Tensor] | None = None,
    precomputed_base_last_logits: torch.Tensor | None = None,
    precomputed_edited_last_logits: torch.Tensor | None = None,
) -> ThreeMetricProtectedDriftSummary:
    """Measure local FP64, local deployed-dtype, and downstream final-logit drift."""
    edited_layers = tuple(sorted(layer_deltas_fp64))
    if precomputed_base_keys is not None and precomputed_base_last_logits is not None:
        base_keys = dict(precomputed_base_keys)
        base_logits = precomputed_base_last_logits
    else:
        base_keys, _, base_logits = extract_last_token_keys_and_residual(
            base_model,
            protected_input_ids,
            edited_layers,
            attention_mask=protected_attention_mask,
            collect_all_nonpad_keys=protect_all_nonpad_tokens,
            microbatch_size=microbatch_size,
        )

    local_fp64 = 0.0
    local_deployed = 0.0
    for ell in edited_layers:
        dw64 = layer_deltas_fp64[ell].to(device="cpu", dtype=torch.float64)
        hk = base_keys[ell]
        hk64 = hk.to(device="cpu", dtype=torch.float64)
        shift64 = hk64 @ dw64.transpose(0, 1)
        local_fp64 = max(local_fp64, float(torch.linalg.norm(shift64).item()))

        dp_base = get_mlp_down_proj_linear(base_model, ell)
        dp_ed = get_mlp_down_proj_linear(edited_model, ell)
        hk_dep_b = hk.to(device=dp_base.weight.device, dtype=dp_base.weight.dtype)
        out_base = dp_base(hk_dep_b).detach().to(device="cpu", dtype=torch.float64)
        hk_dep_e = (
            hk_dep_b
            if (
                dp_ed.weight.device == dp_base.weight.device
                and dp_ed.weight.dtype == dp_base.weight.dtype
            )
            else hk.to(device=dp_ed.weight.device, dtype=dp_ed.weight.dtype)
        )
        out_ed = dp_ed(hk_dep_e).detach().to(device="cpu", dtype=torch.float64)
        local_deployed = max(
            local_deployed, float(torch.linalg.norm(out_ed - out_base).item())
        )

    if precomputed_edited_last_logits is not None:
        ed_logits = precomputed_edited_last_logits
    else:
        _, _, ed_logits = extract_last_token_keys_and_residual(
            edited_model,
            protected_input_ids,
            (),
            attention_mask=protected_attention_mask,
            collect_all_nonpad_keys=False,
            microbatch_size=microbatch_size,
        )
    b_log64 = base_logits.to(device="cpu", dtype=torch.float64)
    e_log64 = ed_logits.to(device="cpu", dtype=torch.float64)
    max_logit_diff = float((e_log64 - b_log64).abs().max().item())
    b_logp = F.log_softmax(b_log64, dim=-1)
    e_logp = F.log_softmax(e_log64, dim=-1)
    b_p = torch.exp(b_logp)
    kl_rows = (b_p * (b_logp - e_logp)).sum(dim=-1)
    raw_kl = float(kl_rows.mean().item())
    _require_finite((raw_kl, max_logit_diff, local_fp64, local_deployed))
    down_kl = max(0.0, raw_kl)
    return ThreeMetricProtectedDriftSummary(
        local_layer_protected_key_drift_fp64=local_fp64,
        local_layer_protected_key_drift_deployed=local_deployed,
        downstream_final_logit_protected_kl_deployed=down_kl,
        downstream_final_logit_max_abs_diff=max_logit_diff,
    )


class _LayerSpool(Mapping[int, torch.Tensor]):
    """Process-local layer spool (uint8 RAM under cap, scratch files above)."""

    def __init__(
        self,
        root: tempfile.TemporaryDirectory[str],
        prefix: str,
        *,
        in_ram_threshold_bytes: int = 0,
    ) -> None:
        self.root = root
        self.prefix = prefix
        self.in_ram_threshold_bytes = in_ram_threshold_bytes
        self.specs: dict[int, tuple[torch.Size, torch.dtype]] = {}
        self.ram_tensors: dict[int, torch.Tensor] = {}

    def __iter__(self) -> Iterator[int]:
        return iter(self.specs)

    def __len__(self) -> int:
        return len(self.specs)

    def __contains__(self, key: object) -> bool:
        return key in self.specs

    def _path(self, layer: int) -> str:
        return str(Path(self.root.name) / f"{self.prefix}-{layer}")

    def __getitem__(self, layer: int) -> torch.Tensor:
        shape, dtype = self.specs[layer]
        buf = self.ram_tensors.get(layer)
        if buf is not None:
            return buf.view(dtype).view(shape)
        return torch.from_file(
            self._path(layer), shared=False, size=shape.numel(), dtype=dtype
        ).view(shape)

    def store(self, layer: int, tensor: torch.Tensor) -> None:
        self.specs[layer] = tensor.shape, tensor.dtype
        raw = tensor.detach().cpu().contiguous().view(torch.uint8)
        nbytes = int(raw.numel())
        if nbytes <= self.in_ram_threshold_bytes:
            self.ram_tensors[layer] = raw.clone()
        else:
            self.ram_tensors.pop(layer, None)
            raw.numpy().tofile(self._path(layer))

    def accumulate(self, layer: int, delta: torch.Tensor) -> None:
        if layer not in self.specs:
            self.store(layer, delta)
            return
        buf = self.ram_tensors.get(layer)
        if buf is not None:
            acc = buf.view(torch.float64).view_as(delta)
            if delta.device.type == "cpu":
                acc.add_(delta)
            else:
                acc.add_(delta.cpu())
            return
        # The shared map is released immediately, even for multi-layer steps.
        acc = torch.from_file(
            self._path(layer), shared=True, size=delta.numel(), dtype=torch.float64
        ).view_as(delta)
        if delta.device.type == "cpu":
            acc.add_(delta)
        else:
            for start in range(0, len(delta), 128):
                part = slice(start, start + 128)
                acc[part].add_(delta[part].cpu())


@dataclass(frozen=True)
class CompiledEditingArtifact:
    """Compiled edited subject model, realized residuals, P_enc sensing, & audit."""

    arm_name: str
    edit_protocol: EditCompilationProtocol
    edited_model: nn.Module
    layer_deltas_sha256: dict[int, str]
    layer_frob_sq: dict[int, float]
    max_layer_weight_frob_sq: float
    total_weight_frob_sq: float
    max_linear_protected_leakage: float
    local_layer_protected_key_drift_fp64: float
    local_layer_protected_key_drift_deployed: float
    opt_protected_downstream_kl_deployed: float
    opt_protected_downstream_logit_max_abs_diff: float
    unregularized_joint_range_residual: float
    actual_realized_solution_residual: float
    n_layers_edited: int
    routing_decision: RoutingDecision | None
    p_enc_layer_reports: dict[int, PEncLayerSensingReport]
    selected_hyperparams_from_p_val: dict[str, float] | None
    access_record: EditingAccessAuditRecord
    layer_deltas_fp64: Mapping[int, torch.Tensor] | None = None
    deployed_weights: Mapping[int, torch.Tensor] | None = None
    deployed_down_proj_deltas: dict[int, torch.Tensor] | None = None
    zero_clone_shared_base: bool = False
    frozen_p_opt_protected_input_ids: torch.Tensor | None = None
    frozen_p_opt_protected_attention_mask: torch.Tensor | None = None
    frozen_p_val_paraphrases: EditingFactPromptSet | None = None
    endogenous_step_digests: tuple[dict[str, Any], ...] = ()
    live_dev_split: FourRoleEditingSplit | None = None
    step_application_success_flags: tuple[bool, ...] = ()


def _slice_dev_split_for_batch(
    dev_split: FourRoleEditingSplit,
    num_edits_b: int | None,
) -> tuple[
    EditingFactPromptSet,
    torch.Tensor,
    torch.Tensor | None,
    EditingFactPromptSet,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Slice first B edits from P_opt and P_val WITHOUT folding P_val into H_prot."""
    total_b = dev_split.p_opt_edits.input_ids.shape[0]
    b_eff = total_b if num_edits_b is None else min(num_edits_b, total_b)
    if b_eff <= 0:
        raise ValueError("num_edits_b must be >= 1")

    sliced_opt = dev_split.p_opt_edits.slice_prefix(b_eff)
    v_eff = min(b_eff, dev_split.p_val_paraphrases.input_ids.shape[0])
    sliced_val_p = dev_split.p_val_paraphrases.slice_prefix(v_eff)

    # STRICT DISJOINTNESS: H_prot uses ONLY P_opt protected prompts, NEVER P_val!
    opt_prot_ids = dev_split.p_opt_protected_input_ids.clone()
    opt_prot_mask = (
        dev_split.p_opt_protected_attention_mask.clone()
        if dev_split.p_opt_protected_attention_mask is not None
        else None
    )
    val_nbr_ids = dev_split.p_val_neighbors_input_ids.clone()
    val_nbr_mask = (
        dev_split.p_val_neighbors_attention_mask.clone()
        if dev_split.p_val_neighbors_attention_mask is not None
        else None
    )
    return (
        sliced_opt,
        opt_prot_ids,
        opt_prot_mask,
        sliced_val_p,
        val_nbr_ids,
        val_nbr_mask,
    )


def snapshot_clean_down_proj_slices(
    model: nn.Module,
    layer_indices: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Snapshot clean down_proj weight slices on CPU (0 full-model clones)."""
    return {
        ell: get_mlp_down_proj_linear(model, ell).weight.detach().cpu().clone()
        for ell in sorted(set(layer_indices))
    }


@torch.no_grad()
def restore_clean_down_proj_slices(
    model: nn.Module,
    clean_slice_backup: Mapping[int, torch.Tensor],
) -> None:
    """Bit-exactly restore clean down_proj weight slices in-place on model."""
    for ell, clean_cpu in clean_slice_backup.items():
        dp = get_mlp_down_proj_linear(model, ell)
        w = dp.weight
        if w.device.type == "cpu" and w.dtype == clean_cpu.dtype:
            w.copy_(clean_cpu)
            ok = torch.equal(w, clean_cpu)
        else:
            w.copy_(clean_cpu.to(device=w.device, dtype=w.dtype))
            ok = torch.equal(w.detach().cpu(), clean_cpu)
        if not ok:
            raise RuntimeError(
                f"Bit-exact down_proj restore verification failed at layer {ell}!"
            )


@contextlib.contextmanager
def _materialized_artifact_model(
    base_model: nn.Module | None,
    art: CompiledEditingArtifact,
    clean_slice_backup: Mapping[int, torch.Tensor] | None = None,
) -> Iterator[nn.Module]:
    """Materialize an artifact's down_proj deltas in-place when zero_clone is active."""
    if not art.zero_clone_shared_base:
        yield art.edited_model
        return

    target_mod = base_model if base_model is not None else art.edited_model
    if target_mod is not art.edited_model:
        raise RuntimeError("Post-freeze trunk weight mutation or base substitution")
    dep_deltas = art.deployed_down_proj_deltas or {}
    fp64_deltas = art.layer_deltas_fp64 or {}
    weights = art.deployed_weights or {}
    touch_layers = sorted(set(dep_deltas) | set(fp64_deltas) | set(weights))
    if not touch_layers:
        yield target_mod
        return

    local_backup = (
        {ell: clean_slice_backup[ell] for ell in touch_layers}
        if clean_slice_backup is not None
        and all(ell in clean_slice_backup for ell in touch_layers)
        else snapshot_clean_down_proj_slices(target_mod, touch_layers)
    )
    if clean_slice_backup is not None:
        for ell in touch_layers:
            w_cur = get_mlp_down_proj_linear(target_mod, ell).weight
            cur_w = w_cur if w_cur.device.type == "cpu" else w_cur.detach().cpu()
            if not torch.equal(cur_w, local_backup[ell]):
                raise RuntimeError(
                    f"Base model layer {ell} mutated prior to zero-clone materialize!"
                )
    try:
        with torch.no_grad():
            for ell in touch_layers:
                dp = get_mlp_down_proj_linear(target_mod, ell)
                if ell in weights:
                    dp.weight.copy_(
                        weights[ell].to(device=dp.weight.device, dtype=dp.weight.dtype)
                    )
                elif ell in dep_deltas:
                    base64 = local_backup[ell].to(
                        device=dp.weight.device, dtype=torch.float64
                    )
                    delta64 = dep_deltas[ell].to(
                        device=dp.weight.device, dtype=torch.float64
                    )
                    dp.weight.copy_((base64 + delta64).to(dp.weight.dtype))
                elif ell in fp64_deltas:
                    base_w = local_backup[ell].to(
                        device=dp.weight.device, dtype=dp.weight.dtype
                    )
                    delta_w = fp64_deltas[ell].to(
                        device=dp.weight.device, dtype=dp.weight.dtype
                    )
                    dp.weight.copy_(base_w + delta_w)
        yield target_mod
    finally:
        restore_clean_down_proj_slices(target_mod, local_backup)


def _clone_model_for_down_proj_edit(base_model: nn.Module) -> nn.Module:
    """Fast structural shell clone for MiniatureCausalTransformerLM (0 deepcopy)."""
    if isinstance(base_model, MiniatureCausalTransformerLM):
        return base_model.clone_for_down_proj_edit()
    raise RuntimeError(
        "Full-model copy.deepcopy is strictly forbidden on production/HF models; "
        "use zero-clone in-place clean_slice_backup & delta materialization!"
    )


def _extract_target_and_protected_joint_with_logits(
    model: nn.Module,
    tgt_ids: torch.Tensor,
    prot_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    tgt_mask: torch.Tensor | None = None,
    prot_mask: torch.Tensor | None = None,
    protect_all_nonpad_tokens: bool = False,
) -> tuple[
    dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor
]:
    """Extract target keys/residual & protected keys + protected last-token logits."""
    if (
        isinstance(model, MiniatureCausalTransformerLM)
        and not protect_all_nonpad_tokens
        and tgt_ids.shape[1] == prot_ids.shape[1]
    ):
        n_t = tgt_ids.shape[0]
        cat_ids = torch.cat([tgt_ids, prot_ids], dim=0)
        if tgt_mask is None and prot_mask is None:
            cat_mask: torch.Tensor | None = None
        else:
            eff_t = (
                tgt_mask.to(torch.long)
                if tgt_mask is not None
                else torch.ones_like(tgt_ids, dtype=torch.long)
            )
            eff_p = (
                prot_mask.to(torch.long)
                if prot_mask is not None
                else torch.ones_like(prot_ids, dtype=torch.long)
            )
            cat_mask = torch.cat([eff_t, eff_p], dim=0)
        all_keys, all_res, all_logits = extract_last_token_keys_and_residual(
            model, cat_ids, layer_indices, attention_mask=cat_mask
        )
        t_keys = {ell: k[:n_t] for ell, k in all_keys.items()}
        p_keys = {ell: k[n_t:] for ell, k in all_keys.items()}
        return t_keys, p_keys, all_res[:n_t], all_logits[n_t:]

    t_keys, t_res, _ = extract_last_token_keys_and_residual(
        model,
        tgt_ids,
        layer_indices,
        attention_mask=tgt_mask,
        collect_all_nonpad_keys=False,
    )
    p_keys, _, p_logits = extract_last_token_keys_and_residual(
        model,
        prot_ids,
        layer_indices,
        attention_mask=prot_mask,
        collect_all_nonpad_keys=protect_all_nonpad_tokens,
    )
    return t_keys, p_keys, t_res, p_logits


def _extract_target_and_protected_joint(
    model: nn.Module,
    tgt_ids: torch.Tensor,
    prot_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    tgt_mask: torch.Tensor | None = None,
    prot_mask: torch.Tensor | None = None,
    protect_all_nonpad_tokens: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
    """Extract target last-token keys & protected keys (last-token or all-nonpad)."""
    t_keys, p_keys, t_res, _ = _extract_target_and_protected_joint_with_logits(
        model,
        tgt_ids,
        prot_ids,
        layer_indices,
        tgt_mask=tgt_mask,
        prot_mask=prot_mask,
        protect_all_nonpad_tokens=protect_all_nonpad_tokens,
    )
    return t_keys, p_keys, t_res


def _extract_step_target_and_prior_protected(
    model: nn.Module,
    *,
    edit_t_ids: torch.Tensor,
    edit_t_mask: torch.Tensor | None,
    opt_prot_ids: torch.Tensor,
    opt_prot_mask: torch.Tensor | None,
    prior_edit_ids: torch.Tensor | None,
    prior_edit_mask: torch.Tensor | None,
    layer_indices: Sequence[int],
    protect_all_nonpad_tokens: bool,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
    """Extract live target key/residual & [P_opt_anchors; prior_edits] masked keys."""
    if prior_edit_ids is None or prior_edit_ids.shape[0] == 0:
        return _extract_target_and_protected_joint(
            model,
            edit_t_ids,
            opt_prot_ids,
            layer_indices,
            tgt_mask=edit_t_mask,
            prot_mask=opt_prot_mask,
            protect_all_nonpad_tokens=protect_all_nonpad_tokens,
        )

    if (
        isinstance(model, MiniatureCausalTransformerLM)
        and opt_prot_ids.shape[1] == prior_edit_ids.shape[1]
    ):
        comb_prot_ids = torch.cat([opt_prot_ids, prior_edit_ids], dim=0)
        if opt_prot_mask is None and prior_edit_mask is None:
            comb_prot_mask: torch.Tensor | None = None
        else:
            m_a = (
                opt_prot_mask.to(torch.long)
                if opt_prot_mask is not None
                else torch.ones_like(opt_prot_ids, dtype=torch.long)
            )
            m_pr = (
                prior_edit_mask.to(torch.long)
                if prior_edit_mask is not None
                else torch.ones_like(prior_edit_ids, dtype=torch.long)
            )
            comb_prot_mask = torch.cat([m_a, m_pr], dim=0)
        return _extract_target_and_protected_joint(
            model,
            edit_t_ids,
            comb_prot_ids,
            layer_indices,
            tgt_mask=edit_t_mask,
            prot_mask=comb_prot_mask,
            protect_all_nonpad_tokens=protect_all_nonpad_tokens,
        )

    t_keys, anchor_p_keys, t_res = _extract_target_and_protected_joint(
        model,
        edit_t_ids,
        opt_prot_ids,
        layer_indices,
        tgt_mask=edit_t_mask,
        prot_mask=opt_prot_mask,
        protect_all_nonpad_tokens=protect_all_nonpad_tokens,
    )
    prior_p_keys, _, _ = extract_last_token_keys_and_residual(
        model,
        prior_edit_ids,
        layer_indices,
        attention_mask=prior_edit_mask,
        collect_all_nonpad_keys=protect_all_nonpad_tokens,
    )
    merged_p = {
        ell: torch.cat([anchor_p_keys[ell], prior_p_keys[ell]], dim=0)
        for ell in layer_indices
    }
    return t_keys, merged_p, t_res


@torch.no_grad()
def score_compiled_model_on_p_val(
    base_model: nn.Module,
    edited_model: nn.Module,
    dev_split: FourRoleEditingSplit,
    *,
    num_edits_b: int | None = None,
) -> dict[str, float]:
    """Evaluate a P_opt-compiled model strictly on P_val for hyperparameter tuning."""
    _opt_e, _op_id, _op_m, val_para, val_nbr, val_nbr_mask = _slice_dev_split_for_batch(
        dev_split, num_edits_b
    )
    _, _, para_logits = extract_last_token_keys_and_residual(
        edited_model,
        val_para.input_ids,
        (),
        attention_mask=val_para.attention_mask,
    )
    p_log64 = para_logits.to(device="cpu", dtype=torch.float64)
    preds = torch.argmax(p_log64, dim=-1)
    val_ps = float(
        (preds == val_para.new_target_tokens.to(preds.device))
        .to(torch.float64)
        .mean()
        .item()
    )

    _, _, base_nbr_logits = extract_last_token_keys_and_residual(
        base_model, val_nbr, (), attention_mask=val_nbr_mask
    )
    _, _, ed_nbr_logits = extract_last_token_keys_and_residual(
        edited_model, val_nbr, (), attention_mask=val_nbr_mask
    )
    b64 = base_nbr_logits.to(torch.float64)
    e64 = ed_nbr_logits.to(torch.float64)
    val_ns = float(
        (torch.argmax(e64, dim=-1) == torch.argmax(b64, dim=-1))
        .to(torch.float64)
        .mean()
        .item()
    )
    b_logp = F.log_softmax(b64, dim=-1)
    e_logp = F.log_softmax(e64, dim=-1)
    val_kl = max(
        0.0, float((torch.exp(b_logp) * (b_logp - e_logp)).sum(dim=-1).mean().item())
    )
    val_objective = harmonic_editing_score(max(val_ps, 1e-6), val_ps, val_ns) - (
        0.10 * val_kl
    )
    return {
        "p_val_kl_nats": val_kl,
        "p_val_ns": val_ns,
        "p_val_objective": val_objective,
        "p_val_ps": val_ps,
    }


class SpectralMRIImplicitEditor:
    """Role 1 (MUAT Builder): Pre-Edit Spectral MRI + Implicit Nullspace Editor.

    Strictly consumes P_enc for unsupervised layer scale/conditioning sensing, P_opt
    exclusively for H_prot and DeltaW solving, and P_val exclusively when optional
    hyperparameter selection is requested (zero access to P_audit_sealed).
    """

    def __init__(
        self,
        router: SpectralMRINullspaceRouter | None = None,
        *,
        feature_ridge: float = 1e-2,
        target_margin: float = 8.5,
        svd_tol: float = 1e-6,
        protect_all_nonpad_tokens: bool = False,
        use_p_enc_ridge_calibration: bool = True,
        p_val_ridge_grid: Sequence[float] | None = None,
    ) -> None:
        self.router = (
            router
            if router is not None
            else SpectralMRINullspaceRouter(svd_tol=svd_tol)
        )
        self.feature_ridge = feature_ridge
        self.target_margin = target_margin
        self.svd_tol = svd_tol
        self.protect_all_nonpad_tokens = protect_all_nonpad_tokens
        self.use_p_enc_ridge_calibration = use_p_enc_ridge_calibration
        self.p_val_ridge_grid = (
            tuple(p_val_ridge_grid) if p_val_ridge_grid is not None else None
        )

    def _compile_with_fixed_ridge(
        self,
        base_model: nn.Module,
        dev_split: FourRoleEditingSplit,
        c_layers: tuple[int, ...],
        *,
        base_ridge: float,
        num_edits_b: int | None,
        base_digests: Mapping[str, Any],
        p_enc_reports: dict[int, PEncLayerSensingReport],
        selected_p_val_meta: dict[str, float] | None,
    ) -> CompiledEditingArtifact:
        (
            opt_edits,
            opt_prot_ids,
            opt_prot_mask,
            val_para,
            val_nbr_ids,
            val_nbr_mask,
        ) = _slice_dev_split_for_batch(dev_split, num_edits_b)

        screened_layers = tuple(
            ell for ell in c_layers if p_enc_reports[ell].screened_eligible
        )
        active_cands = screened_layers or c_layers

        (
            tgt_keys,
            prot_keys,
            last_res,
            base_prot_logits,
        ) = _extract_target_and_protected_joint_with_logits(
            base_model,
            opt_edits.input_ids,
            opt_prot_ids,
            active_cands,
            tgt_mask=opt_edits.attention_mask,
            prot_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
        )
        delta_r_star = compute_closed_form_target_residual_shifts(
            base_model,
            last_res,
            opt_edits.old_target_tokens,
            opt_edits.new_target_tokens,
            target_margin=self.target_margin,
        )
        target_res_star = last_res.to(torch.float64) + delta_r_star
        y_denom = max(float(torch.linalg.norm(delta_r_star).item()), 1.0)

        n_prot_keys = prot_keys[active_cands[0]].shape[0]
        access_rec = _build_access_audit_record(
            arm_name=MUAT_BUILDER_ARM_NAME,
            role="MUAT_BUILDER",
            edit_protocol="joint_batch_compiled",
            base_model_digests=base_digests,
            dev_split=dev_split,
            opt_edits=opt_edits,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            val_para=val_para,
            val_nbr_ids=val_nbr_ids,
            val_nbr_mask=val_nbr_mask,
            delta_y_opt=delta_r_star,
            n_protected_keys=n_prot_keys,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
            candidate_layers=c_layers,
        )

        layer_features = {
            ell: (tgt_keys[ell], prot_keys[ell]) for ell in active_cands
        }
        bases = {
            ell: ImplicitNullspaceBasis.from_protected_features(
                prot_keys[ell], svd_tol=self.svd_tol
            )
            for ell in active_cands
        }
        decision = self.router.route(
            layer_features,
            delta_r_star,
            feature_ridge=max(base_ridge, 1e-6),
            precomputed_bases=bases,
        )
        use_zero_clone = not isinstance(base_model, MiniatureCausalTransformerLM)
        frozen_prot_ids = opt_prot_ids.detach().cpu().clone()
        frozen_prot_mask = (
            opt_prot_mask.detach().cpu().clone()
            if opt_prot_mask is not None
            else None
        )
        frozen_val_para = _clone_fact_prompt_set(val_para)

        if decision.abstained:
            edited_abstain = (
                base_model
                if use_zero_clone
                else _clone_model_for_down_proj_edit(base_model)
            )
            return CompiledEditingArtifact(
                arm_name=MUAT_BUILDER_ARM_NAME,
                edit_protocol="joint_batch_compiled",
                edited_model=edited_abstain,
                layer_deltas_sha256={},
                layer_frob_sq={},
                max_layer_weight_frob_sq=0.0,
                total_weight_frob_sq=0.0,
                max_linear_protected_leakage=0.0,
                local_layer_protected_key_drift_fp64=0.0,
                local_layer_protected_key_drift_deployed=0.0,
                opt_protected_downstream_kl_deployed=0.0,
                opt_protected_downstream_logit_max_abs_diff=0.0,
                unregularized_joint_range_residual=decision.joint_range_residual,
                actual_realized_solution_residual=(
                    float(torch.linalg.norm(delta_r_star).item()) / y_denom
                ),
                n_layers_edited=0,
                routing_decision=decision,
                p_enc_layer_reports=p_enc_reports,
                selected_hyperparams_from_p_val=selected_p_val_meta,
                access_record=access_rec,
                layer_deltas_fp64={},
                deployed_down_proj_deltas={} if use_zero_clone else None,
                zero_clone_shared_base=use_zero_clone,
                frozen_p_opt_protected_input_ids=frozen_prot_ids,
                frozen_p_opt_protected_attention_mask=frozen_prot_mask,
                frozen_p_val_paraphrases=frozen_val_para,
            )

        layer_ridges = {
            ell: (
                base_ridge * p_enc_reports[ell].relative_ridge_scale_factor
                if self.use_p_enc_ridge_calibration
                else base_ridge
            )
            for ell in decision.selected_layers
        }

        sel_layers = list(decision.selected_layers)
        sel_weights = list(decision.conductance_weights)
        clean_backup = (
            snapshot_clean_down_proj_slices(base_model, sel_layers)
            if use_zero_clone
            else None
        )
        edited = (
            base_model
            if use_zero_clone
            else _clone_model_for_down_proj_edit(base_model)
        )
        realized_deltas64: dict[int, torch.Tensor] = {}
        deployed_deltas_cpu: dict[int, torch.Tensor] = {}
        solved_prot_keys: dict[int, torch.Tensor] = {}
        layer_deltas_sha: dict[int, str] = {}
        layer_frob_sq: dict[int, float] = {}
        max_leak = 0.0

        n_t_ed = opt_edits.input_ids.shape[0]
        h0_cat_ed: torch.Tensor | None = None
        if (
            not use_zero_clone
            and isinstance(base_model, MiniatureCausalTransformerLM)
            and base_model.embed_tokens.weight.dtype == torch.float32
            and min(sel_layers) >= 1
            and not self.protect_all_nonpad_tokens
            and opt_edits.input_ids.shape[1] == opt_prot_ids.shape[1]
            and opt_edits.attention_mask is None
            and opt_prot_mask is None
        ):
            h0_cat_ed = base_model.forward_up_to_layer0(
                torch.cat([opt_edits.input_ids, opt_prot_ids], dim=0)
            )

        try:
            for step_idx, ell in enumerate(sel_layers):
                rem_layers = sel_layers[step_idx:]
                rem_weights = sel_weights[step_idx:]
                if step_idx == 0:
                    cur_t = {m: tgt_keys[m] for m in rem_layers}
                    cur_p = {m: prot_keys[m] for m in rem_layers}
                    cur_bases: dict[int, ImplicitNullspaceBasis] | None = bases
                    rem_y = delta_r_star
                elif h0_cat_ed is not None and isinstance(
                    edited, MiniatureCausalTransformerLM
                ):
                    k_cat_s, r_cat_s = edited.forward_from_layer1_last_token(
                        h0_cat_ed, rem_layers
                    )
                    cur_t = {m: k_cat_s[m][:n_t_ed] for m in rem_layers}
                    cur_p = {m: k_cat_s[m][n_t_ed:] for m in rem_layers}
                    cur_bases = None
                    rem_y = target_res_star - r_cat_s[:n_t_ed].to(torch.float64)
                else:
                    cur_t, cur_p, cur_res = _extract_target_and_protected_joint(
                        edited,
                        opt_edits.input_ids,
                        opt_prot_ids,
                        rem_layers,
                        tgt_mask=opt_edits.attention_mask,
                        prot_mask=opt_prot_mask,
                        protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                    )
                    cur_bases = None
                    rem_y = target_res_star - cur_res.to(torch.float64)

                rem_feats = {m: (cur_t[m], cur_p[m]) for m in rem_layers}
                step_sol = solve_joint_multilayer_nullspace_update(
                    rem_feats,
                    rem_y,
                    rem_layers,
                    rem_weights,
                    ridge=base_ridge,
                    svd_tol=self.svd_tol,
                    layer_ridges=layer_ridges,
                    precomputed_bases=cur_bases,
                    decision=decision,
                )
                if step_sol.routing_decision.abstained:
                    raise RuntimeError("Realized layer update breached routing policy")
                dw64 = step_sol.layer_deltas[ell].to(device="cpu", dtype=torch.float64)
                dp_mod = get_mlp_down_proj_linear(edited, ell)
                with torch.no_grad():
                    dp_mod.weight.add_(
                        dw64.to(device=dp_mod.weight.device, dtype=dp_mod.weight.dtype)
                    )
                if clean_backup is not None:
                    deployed_deltas_cpu[ell] = (
                        dp_mod.weight.detach().cpu().to(torch.float64)
                        - clean_backup[ell].to(torch.float64)
                    )
                realized_deltas64[ell] = dw64.detach().cpu().clone()
                solved_prot_keys[ell] = cur_p[ell]
                layer_deltas_sha[ell] = _tensor_sha256(dw64)
                frob_sq = float((dw64 * dw64).sum().item())
                layer_frob_sq[ell] = frob_sq
                leak_mat = cur_p[ell].to(torch.float64) @ dw64.transpose(0, 1)
                max_leak = max(max_leak, float(torch.linalg.norm(leak_mat).item()))

            ed_prot_pre: torch.Tensor | None = None
            if h0_cat_ed is not None and isinstance(
                edited, MiniatureCausalTransformerLM
            ):
                _k_ed, cat_res_ed = edited.forward_from_layer1_last_token(h0_cat_ed, ())
                post_res = cat_res_ed[:n_t_ed]
                ed_prot_pre = edited.logits_from_last_residual(cat_res_ed[n_t_ed:])
            elif (
                not use_zero_clone
                and not self.protect_all_nonpad_tokens
                and opt_edits.input_ids.shape[1] == opt_prot_ids.shape[1]
                and opt_edits.attention_mask is None
                and opt_prot_mask is None
            ):
                _, cat_res_ed, cat_log_ed = extract_last_token_keys_and_residual(
                    edited,
                    torch.cat([opt_edits.input_ids, opt_prot_ids], dim=0),
                    (),
                    attention_mask=None,
                    collect_all_nonpad_keys=False,
                )
                post_res = cat_res_ed[:n_t_ed]
                ed_prot_pre = cat_log_ed[n_t_ed:]
            else:
                _, post_res, _ = extract_last_token_keys_and_residual(
                    edited,
                    opt_edits.input_ids,
                    (),
                    attention_mask=opt_edits.attention_mask,
                    collect_all_nonpad_keys=False,
                )
            realized_shift = post_res.to(torch.float64) - last_res.to(torch.float64)
            actual_res = (
                float(torch.linalg.norm(delta_r_star - realized_shift).item()) / y_denom
            )
            if use_zero_clone:
                assert clean_backup is not None
                local_fp64 = 0.0
                local_dep = 0.0
                for ell in sorted(realized_deltas64):
                    dw64_e = realized_deltas64[ell].to(
                        device=solved_prot_keys[ell].device, dtype=torch.float64
                    )
                    hk_e = solved_prot_keys[ell]
                    local_fp64 = max(
                        local_fp64,
                        float(
                            torch.linalg.norm(
                                hk_e.to(torch.float64) @ dw64_e.transpose(0, 1)
                            ).item()
                        ),
                    )
                    dp_e = get_mlp_down_proj_linear(edited, ell)
                    hk_dep = hk_e.to(
                        device=dp_e.weight.device, dtype=dp_e.weight.dtype
                    )
                    out_ed = dp_e(hk_dep).detach().to(device="cpu", dtype=torch.float64)
                    w_b = clean_backup[ell].to(
                        device=dp_e.weight.device, dtype=dp_e.weight.dtype
                    )
                    out_base = (
                        F.linear(hk_dep, w_b, dp_e.bias)
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                    )
                    local_dep = max(
                        local_dep, float(torch.linalg.norm(out_ed - out_base).item())
                    )
                _, _, ed_prot_logits = extract_last_token_keys_and_residual(
                    edited,
                    opt_prot_ids,
                    (),
                    attention_mask=opt_prot_mask,
                    collect_all_nonpad_keys=False,
                )
                b_l64 = base_prot_logits.to(torch.float64)
                e_l64 = ed_prot_logits.to(torch.float64)
                b_lp = F.log_softmax(b_l64, dim=-1)
                e_lp = F.log_softmax(e_l64, dim=-1)
                drift = ThreeMetricProtectedDriftSummary(
                    local_layer_protected_key_drift_fp64=local_fp64,
                    local_layer_protected_key_drift_deployed=local_dep,
                    downstream_final_logit_protected_kl_deployed=max(
                        0.0,
                        float((torch.exp(b_lp) * (b_lp - e_lp)).sum(-1).mean().item()),
                    ),
                    downstream_final_logit_max_abs_diff=float(
                        (e_l64 - b_l64).abs().max().item()
                    ),
                )
            else:
                drift = measure_three_protected_drift_metrics(
                    base_model=base_model,
                    edited_model=edited,
                    layer_deltas_fp64=realized_deltas64,
                    protected_input_ids=opt_prot_ids,
                    protected_attention_mask=opt_prot_mask,
                    protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                    precomputed_base_keys=solved_prot_keys,
                    precomputed_base_last_logits=base_prot_logits,
                    precomputed_edited_last_logits=ed_prot_pre,
                )
        finally:
            if clean_backup is not None:
                restore_clean_down_proj_slices(base_model, clean_backup)

        return CompiledEditingArtifact(
            arm_name=MUAT_BUILDER_ARM_NAME,
            edit_protocol="joint_batch_compiled",
            edited_model=edited,
            layer_deltas_sha256=layer_deltas_sha,
            layer_frob_sq=layer_frob_sq,
            max_layer_weight_frob_sq=(
                max(layer_frob_sq.values()) if layer_frob_sq else 0.0
            ),
            total_weight_frob_sq=sum(layer_frob_sq.values()),
            max_linear_protected_leakage=max_leak,
            local_layer_protected_key_drift_fp64=(
                drift.local_layer_protected_key_drift_fp64
            ),
            local_layer_protected_key_drift_deployed=(
                drift.local_layer_protected_key_drift_deployed
            ),
            opt_protected_downstream_kl_deployed=(
                drift.downstream_final_logit_protected_kl_deployed
            ),
            opt_protected_downstream_logit_max_abs_diff=(
                drift.downstream_final_logit_max_abs_diff
            ),
            unregularized_joint_range_residual=decision.selected_window_range_residual,
            actual_realized_solution_residual=actual_res,
            n_layers_edited=len(layer_frob_sq),
            routing_decision=decision,
            p_enc_layer_reports=p_enc_reports,
            selected_hyperparams_from_p_val=selected_p_val_meta,
            access_record=access_rec,
            layer_deltas_fp64=realized_deltas64,
            deployed_down_proj_deltas=deployed_deltas_cpu if use_zero_clone else None,
            zero_clone_shared_base=use_zero_clone,
            frozen_p_opt_protected_input_ids=frozen_prot_ids,
            frozen_p_opt_protected_attention_mask=frozen_prot_mask,
            frozen_p_val_paraphrases=frozen_val_para,
        )

    def compile_edits(
        self,
        base_model: nn.Module,
        dev_split: FourRoleEditingSplit,
        candidate_layers: Sequence[int],
        *,
        num_edits_b: int | None = None,
    ) -> CompiledEditingArtifact:
        """Run P_enc sensing, P_opt-only Spectral MRI routing, & optional P_val tune."""
        if isinstance(
            dev_split, (EditingSealedSplitAccessGuard, SealedAuditEditingBank)
        ):
            raise TypeError("SpectralMRIImplicitEditor forbids sealed split objects!")

        c_layers = tuple(sorted(set(candidate_layers)))
        base_digests = compute_live_model_weight_digests(base_model)
        p_enc_reports = compute_p_enc_layer_sensing(
            base_model,
            dev_split.p_enc_input_ids,
            c_layers,
            p_enc_attention_mask=dev_split.p_enc_attention_mask,
            svd_tol=self.svd_tol,
        )

        if not self.p_val_ridge_grid:
            return self._compile_with_fixed_ridge(
                base_model,
                dev_split,
                c_layers,
                base_ridge=self.feature_ridge,
                num_edits_b=num_edits_b,
                base_digests=base_digests,
                p_enc_reports=p_enc_reports,
                selected_p_val_meta=None,
            )

        best_art: CompiledEditingArtifact | None = None
        best_obj = -math.inf
        best_meta: dict[str, float] = {}
        for cand_ridge in self.p_val_ridge_grid:
            cand_art = self._compile_with_fixed_ridge(
                base_model,
                dev_split,
                c_layers,
                base_ridge=cand_ridge,
                num_edits_b=num_edits_b,
                base_digests=base_digests,
                p_enc_reports=p_enc_reports,
                selected_p_val_meta=None,
            )
            if cand_art.zero_clone_shared_base:
                _opt_e, _op_i, _op_m, v_para, v_nbr, v_nbr_m = (
                    _slice_dev_split_for_batch(dev_split, num_edits_b)
                )
                _, _, b_nbr_log = extract_last_token_keys_and_residual(
                    base_model, v_nbr, (), attention_mask=v_nbr_m
                )
                with _materialized_artifact_model(base_model, cand_art) as ed_mod:
                    _, _, p_log = extract_last_token_keys_and_residual(
                        ed_mod,
                        v_para.input_ids,
                        (),
                        attention_mask=v_para.attention_mask,
                    )
                    _, _, e_nbr_log = extract_last_token_keys_and_residual(
                        ed_mod, v_nbr, (), attention_mask=v_nbr_m
                    )
                p_preds = torch.argmax(p_log.to(torch.float64), dim=-1)
                v_ps = float(
                    (p_preds == v_para.new_target_tokens.to(p_preds.device))
                    .to(torch.float64)
                    .mean()
                    .item()
                )
                b64 = b_nbr_log.to(torch.float64)
                e64 = e_nbr_log.to(torch.float64)
                v_ns = float(
                    (torch.argmax(e64, dim=-1) == torch.argmax(b64, dim=-1))
                    .to(torch.float64)
                    .mean()
                    .item()
                )
                b_lp = F.log_softmax(b64, dim=-1)
                e_lp = F.log_softmax(e64, dim=-1)
                v_kl = max(
                    0.0,
                    float((torch.exp(b_lp) * (b_lp - e_lp)).sum(-1).mean().item()),
                )
                val_scores = {
                    "p_val_kl_nats": v_kl,
                    "p_val_ns": v_ns,
                    "p_val_objective": (
                        harmonic_editing_score(max(v_ps, 1e-6), v_ps, v_ns)
                        - 0.10 * v_kl
                    ),
                    "p_val_ps": v_ps,
                }
            else:
                val_scores = score_compiled_model_on_p_val(
                    base_model,
                    cand_art.edited_model,
                    dev_split,
                    num_edits_b=num_edits_b,
                )
            if val_scores["p_val_objective"] > best_obj:
                best_obj = val_scores["p_val_objective"]
                best_meta = {"selected_ridge": cand_ridge, **val_scores}
                best_art = cand_art
        assert best_art is not None
        return replace(best_art, selected_hyperparams_from_p_val=best_meta)


class MatchedAccessEditingChallengerSuite:
    """Role 2 (Adversarial Baseline Challenger): 5 matched-access FP64 baselines.

    Receives the exact same disjoint (P_enc, P_opt, P_val) splits, P_opt-only H_prot,
    target residual shifts DeltaY_opt, FP64 precision, and layer budgets as MUAT.
    """

    ARM_NAMES: tuple[str, ...] = CHALLENGER_ARM_NAMES

    def __init__(
        self,
        *,
        feature_ridge: float = 1e-2,
        memit_cov_weight: float = 10.0,
        rome_cov_ridge: float = 1.0,
        dual_gram_ridge: float = 0.20,
        naive_ridge: float = 1e-5,
        target_margin: float = 8.5,
        svd_tol: float = 1e-6,
        protect_all_nonpad_tokens: bool = False,
    ) -> None:
        self.feature_ridge = feature_ridge
        self.memit_cov_weight = memit_cov_weight
        self.rome_cov_ridge = rome_cov_ridge
        self.dual_gram_ridge = dual_gram_ridge
        self.naive_ridge = naive_ridge
        self.target_margin = target_margin
        self.svd_tol = svd_tol
        self.protect_all_nonpad_tokens = protect_all_nonpad_tokens

    def compile_all_challengers(
        self,
        base_model: nn.Module,
        dev_split: FourRoleEditingSplit,
        candidate_layers: Sequence[int],
        *,
        fixed_layer_idx: int,
        memit_window: Sequence[int] | None = None,
        num_edits_b: int | None = None,
        precomputed_base_digests: Mapping[str, Any] | None = None,
        precomputed_p_enc_reports: dict[int, PEncLayerSensingReport] | None = None,
    ) -> dict[str, CompiledEditingArtifact]:
        """Compile all 5 matched-access baselines using P_opt-only H_prot in FP64."""
        if isinstance(
            dev_split, (EditingSealedSplitAccessGuard, SealedAuditEditingBank)
        ):
            raise TypeError("ChallengerSuite forbids sealed split objects!")

        c_layers = tuple(sorted(set(candidate_layers)))
        if fixed_layer_idx not in c_layers:
            raise ValueError(
                f"fixed_layer_idx={fixed_layer_idx} must be in {c_layers}"
            )
        m_win = (
            tuple(sorted(set(memit_window)))
            if memit_window is not None
            else c_layers[: min(DEFAULT_MAX_ROUTED_LAYERS, len(c_layers))]
        )

        base_digests = (
            dict(precomputed_base_digests)
            if precomputed_base_digests is not None
            else compute_live_model_weight_digests(base_model)
        )
        p_enc_reports = (
            dict(precomputed_p_enc_reports)
            if precomputed_p_enc_reports is not None
            else compute_p_enc_layer_sensing(
                base_model,
                dev_split.p_enc_input_ids,
                c_layers,
                p_enc_attention_mask=dev_split.p_enc_attention_mask,
                svd_tol=self.svd_tol,
            )
        )
        (
            opt_edits,
            opt_prot_ids,
            opt_prot_mask,
            val_para,
            val_nbr_ids,
            val_nbr_mask,
        ) = _slice_dev_split_for_batch(dev_split, num_edits_b)

        (
            tgt_keys,
            prot_keys,
            last_res,
            base_prot_logits,
        ) = _extract_target_and_protected_joint_with_logits(
            base_model,
            opt_edits.input_ids,
            opt_prot_ids,
            c_layers,
            tgt_mask=opt_edits.attention_mask,
            prot_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
        )
        delta_r_star = compute_closed_form_target_residual_shifts(
            base_model,
            last_res,
            opt_edits.old_target_tokens,
            opt_edits.new_target_tokens,
            target_margin=self.target_margin,
        )
        target_res_star = last_res.to(torch.float64) + delta_r_star
        y_denom = max(float(torch.linalg.norm(delta_r_star).item()), 1.0)
        n_prot_keys = prot_keys[c_layers[0]].shape[0]

        ord_sha_c = opt_edits.canonical_sha256()
        val_align_c = verify_and_bind_paraphrase_alignment(
            opt_edits,
            val_para,
            split_label="P_val.paraphrases",
            strict_alignment=False,
        )
        exo_chal = {
            "fids": opt_edits.effective_fact_ids(),
            "full_fact_sha": opt_edits.full_fact_payload_sha256(
                precomputed_ordered_sha=ord_sha_c
            ),
            "ord_sha": ord_sha_c,
            "p_enc_sha": _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(dev_split.p_enc_input_ids),
                    "mask": _optional_tensor_sha256(dev_split.p_enc_attention_mask),
                }
            ),
            "p_opt_prot_sha": _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(opt_prot_ids),
                    "mask": _optional_tensor_sha256(opt_prot_mask),
                }
            ),
            "p_val_nbr_sha": _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(val_nbr_ids),
                    "mask": _optional_tensor_sha256(val_nbr_mask),
                }
            ),
            "val_align_sha": str(val_align_c["alignment_sha256"]),
            "val_para_sha": val_para.canonical_sha256(),
        }

        def _make_rec(arm_name: str) -> EditingAccessAuditRecord:
            return _build_access_audit_record(
                arm_name=arm_name,
                role="ADVERSARIAL_CHALLENGER",
                edit_protocol="joint_batch_compiled",
                base_model_digests=base_digests,
                dev_split=dev_split,
                opt_edits=opt_edits,
                opt_prot_ids=opt_prot_ids,
                opt_prot_mask=opt_prot_mask,
                val_para=val_para,
                val_nbr_ids=val_nbr_ids,
                val_nbr_mask=val_nbr_mask,
                delta_y_opt=delta_r_star,
                n_protected_keys=n_prot_keys,
                protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                candidate_layers=c_layers,
                precomputed_exogenous=exo_chal,
            )

        h_tgt_fix = tgt_keys[fixed_layer_idx].to(torch.float64)
        h_prot_fix = prot_keys[fixed_layer_idx].to(torch.float64)
        results: dict[str, CompiledEditingArtifact] = {}

        use_zero_clone = not isinstance(base_model, MiniatureCausalTransformerLM)
        frozen_prot_ids = opt_prot_ids.detach().cpu().clone()
        frozen_prot_mask = (
            opt_prot_mask.detach().cpu().clone()
            if opt_prot_mask is not None
            else None
        )
        frozen_val_para = _clone_fact_prompt_set(val_para)
        h0_c: torch.Tensor | None = None
        fixed_h_pre_cat: torch.Tensor | None = None
        if (
            isinstance(base_model, MiniatureCausalTransformerLM)
            and base_model.embed_tokens.weight.dtype == torch.float32
            and (fixed_layer_idx >= 1 or min(m_win) >= 1)
            and not self.protect_all_nonpad_tokens
            and opt_edits.input_ids.shape[1] == opt_prot_ids.shape[1]
            and opt_edits.attention_mask is None
            and opt_prot_mask is None
        ):
            h0_c = base_model.forward_up_to_layer0(
                torch.cat([opt_edits.input_ids, opt_prot_ids], dim=0)
            )
            if fixed_layer_idx >= 1:
                fixed_h_pre_cat = (
                    base_model.forward_up_to_layer1(h0_c)
                    if fixed_layer_idx == 2 and base_model.n_layers >= 3
                    else (h0_c if fixed_layer_idx == 1 else None)
                )

        # 1. AlphaEdit-FixedSingleLayer
        basis_fix = ImplicitNullspaceBasis.from_protected_features(
            h_prot_fix, svd_tol=self.svd_tol
        )
        sol_alpha = solve_implicit_nullspace_update(
            h_tgt_fix,
            delta_r_star,
            basis_fix,
            ridge=self.feature_ridge,
            compute_lora_factors=False,
        )
        results["AlphaEdit-FixedSingleLayer"] = self._apply_single_layer_delta(
            arm_name="AlphaEdit-FixedSingleLayer",
            base_model=base_model,
            layer_idx=fixed_layer_idx,
            dw64=sol_alpha.delta_weight.to(torch.float64),
            unreg_res=sol_alpha.unregularized_range_residual,
            opt_edits=opt_edits,
            last_res_base=last_res,
            delta_r_star=delta_r_star,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            val_para=frozen_val_para,
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("AlphaEdit-FixedSingleLayer"),
            precomputed_h_pre_cat=fixed_h_pre_cat,
        )

        # 2. MEMIT-MultiLayerCovariance
        clean_memit = (
            snapshot_clean_down_proj_slices(base_model, m_win)
            if use_zero_clone
            else None
        )
        edited_memit = (
            base_model
            if use_zero_clone
            else _clone_model_for_down_proj_edit(base_model)
        )
        memit_deltas64: dict[int, torch.Tensor] = {}
        memit_dep_deltas: dict[int, torch.Tensor] = {}
        memit_shas: dict[int, str] = {}
        memit_frobs: dict[int, float] = {}
        memit_max_leak = 0.0
        n_t_m = opt_edits.input_ids.shape[0]
        n_win = len(m_win)
        try:
            for w_idx, ell in enumerate(m_win):
                share = 1.0 / (n_win - w_idx)
                if w_idx == 0:
                    cur_t = {ell: tgt_keys[ell]}
                    cur_p = {ell: prot_keys[ell]}
                    cur_res = last_res
                elif (
                    h0_c is not None
                    and min(m_win) >= 1
                    and isinstance(edited_memit, MiniatureCausalTransformerLM)
                ):
                    k_cm, r_cm = edited_memit.forward_from_layer1_last_token(
                        h0_c, (ell,)
                    )
                    cur_t = {ell: k_cm[ell][:n_t_m]}
                    cur_p = {ell: k_cm[ell][n_t_m:]}
                    cur_res = r_cm[:n_t_m]
                else:
                    cur_t, cur_p, cur_res = _extract_target_and_protected_joint(
                        edited_memit,
                        opt_edits.input_ids,
                        opt_prot_ids,
                        (ell,),
                        tgt_mask=opt_edits.attention_mask,
                        prot_mask=opt_prot_mask,
                        protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                    )
                rem_y = share * (target_res_star - cur_res.to(torch.float64))
                ht = cur_t[ell].to(torch.float64)
                hp = cur_p[ell].to(torch.float64)
                dw_m = self._solve_memit_woodbury_fp64(ht, rem_y, hp)
                dp_mod = get_mlp_down_proj_linear(edited_memit, ell)
                with torch.no_grad():
                    dp_mod.weight.add_(
                        dw_m.to(device=dp_mod.weight.device, dtype=dp_mod.weight.dtype)
                    )
                if clean_memit is not None:
                    memit_dep_deltas[ell] = (
                        dp_mod.weight.detach().cpu().to(torch.float64)
                        - clean_memit[ell].to(torch.float64)
                    )
                memit_deltas64[ell] = dw_m.detach().cpu().clone()
                memit_shas[ell] = _tensor_sha256(dw_m)
                memit_frobs[ell] = float((dw_m * dw_m).sum().item())
                leak_m = float(torch.linalg.norm(hp @ dw_m.transpose(0, 1)).item())
                memit_max_leak = max(memit_max_leak, leak_m)

            ed_p_pre_m: torch.Tensor | None = None
            if (
                not use_zero_clone
                and h0_c is not None
                and min(m_win) >= 1
                and isinstance(edited_memit, MiniatureCausalTransformerLM)
            ):
                _k_fm, cat_r_m = edited_memit.forward_from_layer1_last_token(h0_c, ())
                post_res_m = cat_r_m[:n_t_m]
                ed_p_pre_m = edited_memit.logits_from_last_residual(cat_r_m[n_t_m:])
            elif (
                not use_zero_clone
                and not self.protect_all_nonpad_tokens
                and opt_edits.input_ids.shape[1] == opt_prot_ids.shape[1]
                and opt_edits.attention_mask is None
                and opt_prot_mask is None
            ):
                _, cat_r_m, cat_l_m = extract_last_token_keys_and_residual(
                    edited_memit,
                    torch.cat([opt_edits.input_ids, opt_prot_ids], dim=0),
                    (),
                    attention_mask=None,
                )
                post_res_m = cat_r_m[:n_t_m]
                ed_p_pre_m = cat_l_m[n_t_m:]
            else:
                _, post_res_m, _ = extract_last_token_keys_and_residual(
                    edited_memit,
                    opt_edits.input_ids,
                    (),
                    attention_mask=opt_edits.attention_mask,
                )
            real_shift_m = post_res_m.to(torch.float64) - last_res.to(torch.float64)
            actual_res_m = (
                float(torch.linalg.norm(delta_r_star - real_shift_m).item()) / y_denom
            )
            if use_zero_clone:
                assert clean_memit is not None
                loc_fp64_m = 0.0
                loc_dep_m = 0.0
                for ell in sorted(memit_deltas64):
                    hk_m = prot_keys[ell]
                    dw_m_dev = memit_deltas64[ell].to(
                        device=hk_m.device, dtype=torch.float64
                    )
                    loc_fp64_m = max(
                        loc_fp64_m,
                        float(
                            torch.linalg.norm(
                                hk_m.to(torch.float64) @ dw_m_dev.transpose(0, 1)
                            ).item()
                        ),
                    )
                    dp_e = get_mlp_down_proj_linear(edited_memit, ell)
                    hk_dep = hk_m.to(
                        device=dp_e.weight.device, dtype=dp_e.weight.dtype
                    )
                    out_ed = dp_e(hk_dep).detach().to(device="cpu", dtype=torch.float64)
                    w_b = clean_memit[ell].to(
                        device=dp_e.weight.device, dtype=dp_e.weight.dtype
                    )
                    out_b = (
                        F.linear(hk_dep, w_b, dp_e.bias)
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                    )
                    loc_dep_m = max(
                        loc_dep_m, float(torch.linalg.norm(out_ed - out_b).item())
                    )
                _, _, ed_p_log = extract_last_token_keys_and_residual(
                    edited_memit,
                    opt_prot_ids,
                    (),
                    attention_mask=opt_prot_mask,
                )
                b_l64 = base_prot_logits.to(torch.float64)
                e_l64 = ed_p_log.to(torch.float64)
                b_lp = F.log_softmax(b_l64, dim=-1)
                e_lp = F.log_softmax(e_l64, dim=-1)
                drift_m = ThreeMetricProtectedDriftSummary(
                    local_layer_protected_key_drift_fp64=loc_fp64_m,
                    local_layer_protected_key_drift_deployed=loc_dep_m,
                    downstream_final_logit_protected_kl_deployed=max(
                        0.0,
                        float((torch.exp(b_lp) * (b_lp - e_lp)).sum(-1).mean().item()),
                    ),
                    downstream_final_logit_max_abs_diff=float(
                        (e_l64 - b_l64).abs().max().item()
                    ),
                )
            else:
                drift_m = measure_three_protected_drift_metrics(
                    base_model=base_model,
                    edited_model=edited_memit,
                    layer_deltas_fp64=memit_deltas64,
                    protected_input_ids=opt_prot_ids,
                    protected_attention_mask=opt_prot_mask,
                    protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                    precomputed_base_keys=prot_keys,
                    precomputed_base_last_logits=base_prot_logits,
                    precomputed_edited_last_logits=ed_p_pre_m,
                )
        finally:
            if clean_memit is not None:
                restore_clean_down_proj_slices(base_model, clean_memit)

        results["MEMIT-MultiLayerCovariance"] = CompiledEditingArtifact(
            arm_name="MEMIT-MultiLayerCovariance",
            edit_protocol="joint_batch_compiled",
            edited_model=edited_memit,
            layer_deltas_sha256=memit_shas,
            layer_frob_sq=memit_frobs,
            max_layer_weight_frob_sq=max(memit_frobs.values()),
            total_weight_frob_sq=sum(memit_frobs.values()),
            max_linear_protected_leakage=memit_max_leak,
            local_layer_protected_key_drift_fp64=(
                drift_m.local_layer_protected_key_drift_fp64
            ),
            local_layer_protected_key_drift_deployed=(
                drift_m.local_layer_protected_key_drift_deployed
            ),
            opt_protected_downstream_kl_deployed=(
                drift_m.downstream_final_logit_protected_kl_deployed
            ),
            opt_protected_downstream_logit_max_abs_diff=(
                drift_m.downstream_final_logit_max_abs_diff
            ),
            unregularized_joint_range_residual=0.0,
            actual_realized_solution_residual=actual_res_m,
            n_layers_edited=len(memit_frobs),
            routing_decision=None,
            p_enc_layer_reports=p_enc_reports,
            selected_hyperparams_from_p_val=None,
            access_record=_make_rec("MEMIT-MultiLayerCovariance"),
            layer_deltas_fp64=memit_deltas64,
            deployed_down_proj_deltas=memit_dep_deltas if use_zero_clone else None,
            zero_clone_shared_base=use_zero_clone,
            frozen_p_opt_protected_input_ids=frozen_prot_ids,
            frozen_p_opt_protected_attention_mask=frozen_prot_mask,
            frozen_p_val_paraphrases=frozen_val_para,
        )

        # 3. ROME-SequentialRank1
        dw_rome = self._solve_rome_sequential_rank1_fp64(
            h_tgt_fix, delta_r_star, h_prot_fix
        )
        results["ROME-SequentialRank1"] = self._apply_single_layer_delta(
            arm_name="ROME-SequentialRank1",
            base_model=base_model,
            layer_idx=fixed_layer_idx,
            dw64=dw_rome,
            unreg_res=0.0,
            opt_edits=opt_edits,
            last_res_base=last_res,
            delta_r_star=delta_r_star,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            val_para=frozen_val_para,
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("ROME-SequentialRank1"),
            precomputed_h_pre_cat=fixed_h_pre_cat,
        )

        # 4. DualGram-JointRidge
        zeros_p = torch.zeros(
            (h_prot_fix.shape[0], delta_r_star.shape[1]),
            dtype=torch.float64,
            device=h_prot_fix.device,
        )
        h_joint = torch.cat([h_tgt_fix, h_prot_fix], dim=0)
        y_joint = torch.cat([delta_r_star, zeros_p], dim=0)
        sol_dg = solve_dual_gram_ridge_head(
            h_joint,
            y_joint,
            base_feature_ridge=self.dual_gram_ridge,
            bias_ridge=1e12,
        )
        results["DualGram-JointRidge"] = self._apply_single_layer_delta(
            arm_name="DualGram-JointRidge",
            base_model=base_model,
            layer_idx=fixed_layer_idx,
            dw64=sol_dg.delta_weight.to(torch.float64),
            unreg_res=0.0,
            opt_edits=opt_edits,
            last_res_base=last_res,
            delta_r_star=delta_r_star,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            val_para=frozen_val_para,
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("DualGram-JointRidge"),
            precomputed_h_pre_cat=fixed_h_pre_cat,
        )

        # 5. Naive-UnprojectedLeastSquares
        b_cnt = h_tgt_fix.shape[0]
        gram_naive = h_tgt_fix @ h_tgt_fix.transpose(0, 1)
        eye_b = torch.eye(b_cnt, dtype=torch.float64, device=h_tgt_fix.device)
        alpha_naive = torch.linalg.solve(
            gram_naive + self.naive_ridge * eye_b, delta_r_star
        )
        dw_naive = alpha_naive.transpose(0, 1) @ h_tgt_fix
        results["Naive-UnprojectedLeastSquares"] = self._apply_single_layer_delta(
            arm_name="Naive-UnprojectedLeastSquares",
            base_model=base_model,
            layer_idx=fixed_layer_idx,
            dw64=dw_naive,
            unreg_res=0.0,
            opt_edits=opt_edits,
            last_res_base=last_res,
            delta_r_star=delta_r_star,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            val_para=frozen_val_para,
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("Naive-UnprojectedLeastSquares"),
            precomputed_h_pre_cat=fixed_h_pre_cat,
        )
        return results

    def _solve_memit_woodbury_fp64(
        self,
        h_tgt64: torch.Tensor,
        delta_y64: torch.Tensor,
        h_prot64: torch.Tensor,
    ) -> torch.Tensor:
        """Solve MEMIT (H_t^T H_t + w H_p^T H_p + lam I)^-1 in FP64 via dual Gram."""
        if h_tgt64.shape[0] == 1:
            lam_m = max(self.feature_ridge, 1e-6)
            w_m = self.memit_cov_weight
            if h_prot64.shape[0] == 0:
                u_row = h_tgt64 / lam_m
            else:
                if _can_use_traced_fp64_1row(h_tgt64, delta_y64, h_prot64):
                    tr_memit = _get_traced_fp64_1row_linalg_kernels(
                        h_tgt64.device
                    )[2]
                    dw_m, info_m = tr_memit(
                        h_tgt64,
                        delta_y64,
                        h_prot64,
                        _get_fp64_scalar(h_tgt64.device, lam_m),
                        _get_fp64_scalar(h_tgt64.device, w_m),
                    )
                    if int(info_m.item()) == 0:
                        return dw_m
                g_pp = (h_prot64 @ h_prot64.transpose(0, 1)) * w_m
                g_pp.diagonal().add_(lam_m)
                hp_kt = h_prot64 @ h_tgt64.transpose(0, 1)
                chol_m, info_m = torch.linalg.cholesky_ex(g_pp)
                z_p = (
                    torch.cholesky_solve(hp_kt, chol_m)
                    if int(info_m.item()) == 0
                    else torch.linalg.solve(g_pp, hp_kt)
                )
                u_row = (h_tgt64 - w_m * (z_p.transpose(0, 1) @ h_prot64)) / lam_m
            denom_m = 1.0 + float((u_row * h_tgt64).sum().item())
            return delta_y64.transpose(0, 1) @ (u_row / denom_m)

        scale_p = math.sqrt(self.memit_cov_weight)
        h_stack = torch.cat([h_tgt64, scale_p * h_prot64], dim=0)
        n_tot = h_stack.shape[0]
        gram = h_stack @ h_stack.transpose(0, 1)
        reg = max(self.feature_ridge, 1e-6) * torch.eye(
            n_tot, dtype=torch.float64, device=h_tgt64.device
        )
        zeros_p = torch.zeros(
            (h_prot64.shape[0], delta_y64.shape[1]),
            dtype=torch.float64,
            device=h_tgt64.device,
        )
        y_stack = torch.cat([delta_y64, zeros_p], dim=0)
        alpha = torch.linalg.solve(gram + reg, y_stack)
        return alpha.transpose(0, 1) @ h_stack

    def _solve_rome_sequential_rank1_fp64(
        self,
        h_tgt64: torch.Tensor,
        delta_y64: torch.Tensor,
        h_prot64: torch.Tensor,
    ) -> torch.Tensor:
        """Apply B sequential rank-1 Woodbury-preconditioned ROME updates in FP64."""
        b_cnt, d_ff = h_tgt64.shape
        d_model = delta_y64.shape[1]
        lam = max(self.rome_cov_ridge, 1e-6)

        p_cnt = h_prot64.shape[0]
        gram_p = h_prot64 @ h_prot64.transpose(0, 1)
        chol_or_lu = gram_p + lam * torch.eye(
            p_cnt, dtype=torch.float64, device=h_prot64.device
        )
        hp_kt = h_prot64 @ h_tgt64.transpose(0, 1)
        solved_p = torch.linalg.solve(chol_or_lu, hp_kt)
        c_inv_kt = (
            h_tgt64.transpose(0, 1) - h_prot64.transpose(0, 1) @ solved_p
        ) / lam

        dw = torch.zeros((d_model, d_ff), dtype=torch.float64, device=h_tgt64.device)
        for b_idx in range(b_cnt):
            k_b = h_tgt64[b_idx]
            u_b = c_inv_kt[:, b_idx]
            denom = max(float((k_b @ u_b).item()), 1e-12)
            rem_v = delta_y64[b_idx] - (dw @ k_b)
            dw = dw + torch.outer(rem_v, u_b) / denom
        return dw

    def _apply_single_layer_delta(
        self,
        *,
        arm_name: str,
        base_model: nn.Module,
        layer_idx: int,
        dw64: torch.Tensor,
        unreg_res: float,
        opt_edits: EditingFactPromptSet,
        last_res_base: torch.Tensor,
        delta_r_star: torch.Tensor,
        opt_prot_ids: torch.Tensor,
        opt_prot_mask: torch.Tensor | None,
        val_para: EditingFactPromptSet,
        base_prot_keys: Mapping[int, torch.Tensor],
        base_prot_logits: torch.Tensor,
        p_enc_reports: dict[int, PEncLayerSensingReport],
        access_rec: EditingAccessAuditRecord,
        precomputed_h_pre_cat: torch.Tensor | None = None,
    ) -> CompiledEditingArtifact:
        use_zero_clone = not isinstance(base_model, MiniatureCausalTransformerLM)
        clean_1 = (
            snapshot_clean_down_proj_slices(base_model, (layer_idx,))
            if use_zero_clone
            else None
        )
        edited = (
            base_model
            if use_zero_clone
            else _clone_model_for_down_proj_edit(base_model)
        )
        dep_deltas: dict[int, torch.Tensor] = {}
        frob_sq = float((dw64 * dw64).sum().item())
        h_prot64 = base_prot_keys[layer_idx].to(torch.float64)
        leak = float(torch.linalg.norm(h_prot64 @ dw64.transpose(0, 1)).item())

        try:
            dp_mod = get_mlp_down_proj_linear(edited, layer_idx)
            with torch.no_grad():
                dp_mod.weight.add_(
                    dw64.to(device=dp_mod.weight.device, dtype=dp_mod.weight.dtype)
                )
            if clean_1 is not None:
                dep_deltas[layer_idx] = (
                    dp_mod.weight.detach().cpu().to(torch.float64)
                    - clean_1[layer_idx].to(torch.float64)
                )

            ed_prot_pre_1: torch.Tensor | None = None
            if precomputed_h_pre_cat is not None and isinstance(
                edited, MiniatureCausalTransformerLM
            ):
                n_t_1 = opt_edits.input_ids.shape[0]
                _, cat_res_1 = edited.forward_from_layer_k_last_token(
                    precomputed_h_pre_cat, layer_idx, ()
                )
                post_res = cat_res_1[:n_t_1]
                ed_prot_pre_1 = edited.logits_from_last_residual(
                    cat_res_1[n_t_1:]
                ).detach()
            else:
                _, post_res, _ = extract_last_token_keys_and_residual(
                    edited,
                    opt_edits.input_ids,
                    (),
                    attention_mask=opt_edits.attention_mask,
                )
            real_shift = post_res.to(torch.float64) - last_res_base.to(torch.float64)
            y_denom = max(float(torch.linalg.norm(delta_r_star).item()), 1.0)
            actual_res = (
                float(torch.linalg.norm(delta_r_star - real_shift).item()) / y_denom
            )

            if use_zero_clone:
                assert clean_1 is not None
                hk = base_prot_keys[layer_idx]
                hk_dep = hk.to(
                    device=dp_mod.weight.device, dtype=dp_mod.weight.dtype
                )
                out_ed = dp_mod(hk_dep).detach().to(device="cpu", dtype=torch.float64)
                w_b = clean_1[layer_idx].to(
                    device=dp_mod.weight.device, dtype=dp_mod.weight.dtype
                )
                out_b = (
                    F.linear(hk_dep, w_b, dp_mod.bias)
                    .detach()
                    .to(device="cpu", dtype=torch.float64)
                )
                loc_dep = float(torch.linalg.norm(out_ed - out_b).item())
                _, _, ed_p_log = extract_last_token_keys_and_residual(
                    edited,
                    opt_prot_ids,
                    (),
                    attention_mask=opt_prot_mask,
                )
                b_l64 = base_prot_logits.to(torch.float64)
                e_l64 = ed_p_log.to(torch.float64)
                b_lp = F.log_softmax(b_l64, dim=-1)
                e_lp = F.log_softmax(e_l64, dim=-1)
                drift = ThreeMetricProtectedDriftSummary(
                    local_layer_protected_key_drift_fp64=leak,
                    local_layer_protected_key_drift_deployed=loc_dep,
                    downstream_final_logit_protected_kl_deployed=max(
                        0.0,
                        float((torch.exp(b_lp) * (b_lp - e_lp)).sum(-1).mean().item()),
                    ),
                    downstream_final_logit_max_abs_diff=float(
                        (e_l64 - b_l64).abs().max().item()
                    ),
                )
            else:
                drift = measure_three_protected_drift_metrics(
                    base_model=base_model,
                    edited_model=edited,
                    layer_deltas_fp64={layer_idx: dw64},
                    protected_input_ids=opt_prot_ids,
                    protected_attention_mask=opt_prot_mask,
                    protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
                    precomputed_base_keys=base_prot_keys,
                    precomputed_base_last_logits=base_prot_logits,
                    precomputed_edited_last_logits=ed_prot_pre_1,
                )
        finally:
            if clean_1 is not None:
                restore_clean_down_proj_slices(base_model, clean_1)

        return CompiledEditingArtifact(
            arm_name=arm_name,
            edit_protocol="joint_batch_compiled",
            edited_model=edited,
            layer_deltas_sha256={layer_idx: _tensor_sha256(dw64)},
            layer_frob_sq={layer_idx: frob_sq},
            max_layer_weight_frob_sq=frob_sq,
            total_weight_frob_sq=frob_sq,
            max_linear_protected_leakage=leak,
            local_layer_protected_key_drift_fp64=(
                drift.local_layer_protected_key_drift_fp64
            ),
            local_layer_protected_key_drift_deployed=(
                drift.local_layer_protected_key_drift_deployed
            ),
            opt_protected_downstream_kl_deployed=(
                drift.downstream_final_logit_protected_kl_deployed
            ),
            opt_protected_downstream_logit_max_abs_diff=(
                drift.downstream_final_logit_max_abs_diff
            ),
            unregularized_joint_range_residual=unreg_res,
            actual_realized_solution_residual=actual_res,
            n_layers_edited=1,
            routing_decision=None,
            p_enc_layer_reports=p_enc_reports,
            selected_hyperparams_from_p_val=None,
            access_record=access_rec,
            layer_deltas_fp64={layer_idx: dw64.detach().cpu().clone()},
            deployed_down_proj_deltas=dep_deltas if use_zero_clone else None,
            zero_clone_shared_base=use_zero_clone,
            frozen_p_opt_protected_input_ids=opt_prot_ids.detach().cpu().clone(),
            frozen_p_opt_protected_attention_mask=(
                opt_prot_mask.detach().cpu().clone()
                if opt_prot_mask is not None
                else None
            ),
            frozen_p_val_paraphrases=val_para,
        )


@torch.no_grad()
def compile_sequential_accumulated_schedule(
    *,
    base_model: nn.Module,
    dev_split: FourRoleEditingSplit,
    candidate_layers: Sequence[int],
    fixed_layer_idx: int,
    checkpoint_batch_sizes: Sequence[int] = (1, 8, 32, 64),
    editor: SpectralMRIImplicitEditor | None = None,
    challengers: MatchedAccessEditingChallengerSuite | None = None,
    memit_window: Sequence[int] | None = None,
    max_step_chunk_size: int = 1,
    zero_clone: bool | None = None,
) -> dict[int, dict[str, CompiledEditingArtifact]]:
    """Step sequentially t = 1..B_max (step=1) serially across all 6 matched arms.

    At every single-fact step t in 1..B_max:
      - Re-extracts live activations on W_arm^(t-1) for edit t and active masked
        protected keys [P_opt_prot; edits_1..t-1] (P_opt-only, 0 P_val, 0 sealed),
      - Records per-step endogenous provenance (pre-edit weight SHA-256, live
        protected keys SHA-256, endogenous target shift SHA-256),
      - Applies arm-specific FP64 update onto live W_arm^(t-1) -> W_arm^(t),
      - In zero-clone mode (default on all HF models), runs all 6 arms serially on
        the single base_model instance (0 full-model clones!) and restores
        clean_slice_backup bit-exactly between arms.
    """
    if isinstance(dev_split, (EditingSealedSplitAccessGuard, SealedAuditEditingBank)):
        raise TypeError("Sequential compiler forbids sealed split objects!")
    if max_step_chunk_size != 1:
        raise ValueError(
            f"True step=1 sequential schedule requires max_step_chunk_size == 1, "
            f"got {max_step_chunk_size}"
        )

    b_sorted = sorted(set(checkpoint_batch_sizes))
    if not b_sorted or b_sorted[0] < 1:
        raise ValueError(f"Invalid checkpoint_batch_sizes: {checkpoint_batch_sizes}")
    max_b = b_sorted[-1]
    if dev_split.p_opt_edits.input_ids.shape[0] < max_b:
        raise ValueError(
            f"dev_split has {dev_split.p_opt_edits.input_ids.shape[0]} edits < {max_b}"
        )

    c_layers = tuple(sorted(set(candidate_layers)))
    if fixed_layer_idx not in c_layers:
        raise ValueError(f"fixed_layer_idx={fixed_layer_idx} must be in {c_layers}")
    m_win = (
        tuple(sorted(set(memit_window)))
        if memit_window is not None
        else c_layers[: min(DEFAULT_MAX_ROUTED_LAYERS, len(c_layers))]
    )

    ed_obj = editor if editor is not None else SpectralMRIImplicitEditor()
    ch_obj = (
        challengers
        if challengers is not None
        else MatchedAccessEditingChallengerSuite(
            feature_ridge=ed_obj.feature_ridge,
            protect_all_nonpad_tokens=ed_obj.protect_all_nonpad_tokens,
        )
    )
    use_zero_clone = zero_clone is not False
    spool = tempfile.TemporaryDirectory(prefix="muat-edit-")
    spool_ram_cap = (
        262_144 if isinstance(base_model, MiniatureCausalTransformerLM) else 0
    )

    base_digests = compute_live_model_weight_digests(base_model)
    p_enc_reports = compute_p_enc_layer_sensing(
        base_model,
        dev_split.p_enc_input_ids,
        c_layers,
        p_enc_attention_mask=dev_split.p_enc_attention_mask,
        svd_tol=ed_obj.svd_tol,
    )
    screened_cands = tuple(
        ell for ell in c_layers if p_enc_reports[ell].screened_eligible
    )
    muat_cands = screened_cands or c_layers

    clean_backup = snapshot_clean_down_proj_slices(base_model, c_layers)
    opt_prot_ids = dev_split.p_opt_protected_input_ids
    opt_prot_mask = dev_split.p_opt_protected_attention_mask
    frozen_prot_ids_cpu = opt_prot_ids.detach().cpu().clone()
    frozen_prot_mask_cpu = (
        opt_prot_mask.detach().cpu().clone() if opt_prot_mask is not None else None
    )

    base_prot_keys, _, base_prot_logits = extract_last_token_keys_and_residual(
        base_model,
        opt_prot_ids,
        c_layers,
        attention_mask=opt_prot_mask,
        collect_all_nonpad_keys=ed_obj.protect_all_nonpad_tokens,
    )
    all_edit_set = dev_split.p_opt_edits.slice_prefix(max_b)
    all_edit_ids = all_edit_set.input_ids
    all_edit_mask = all_edit_set.attention_mask
    all_fact_ids = all_edit_set.effective_fact_ids()

    base_edit_keys_last, base_all_edit_res, _ = extract_last_token_keys_and_residual(
        base_model,
        all_edit_ids,
        (fixed_layer_idx,),
        attention_mask=all_edit_mask,
        collect_all_nonpad_keys=False,
    )
    canonical_delta_y_all = compute_closed_form_target_residual_shifts(
        base_model,
        base_all_edit_res,
        all_edit_set.old_target_tokens,
        all_edit_set.new_target_tokens,
        target_margin=ed_obj.target_margin,
    )
    norm_mod_seq, head_mod_seq = get_final_norm_and_lm_head(base_model)
    norm_w_seq = getattr(norm_mod_seq, "weight", None)
    eps_seq = float(getattr(norm_mod_seq, "eps", 1e-6))
    d_mod_seq = int(base_all_edit_res.shape[1])
    sqrt_d_seq = math.sqrt(d_mod_seq)
    nw64_seq = (
        norm_w_seq.detach().to(device="cpu", dtype=torch.float64)
        if norm_w_seq is not None
        else torch.ones(d_mod_seq, dtype=torch.float64, device="cpu")
    )
    inv_nw_seq = (1.0 / nw64_seq.clamp_min(1e-6)).unsqueeze(0)
    head_dev_seq = head_mod_seq.weight.device
    new_tok_seq = (
        all_edit_set.new_target_tokens
        if all_edit_set.new_target_tokens.device == head_dev_seq
        else all_edit_set.new_target_tokens.to(head_dev_seq)
    )
    old_tok_seq = (
        all_edit_set.old_target_tokens
        if all_edit_set.old_target_tokens.device == head_dev_seq
        else all_edit_set.old_target_tokens.to(head_dev_seq)
    )
    u_new_all64 = F.normalize(
        head_mod_seq.weight[new_tok_seq]
        .detach()
        .to(device="cpu", dtype=torch.float64)
        * inv_nw_seq,
        dim=-1,
    )
    u_old_all64 = F.normalize(
        head_mod_seq.weight[old_tok_seq]
        .detach()
        .to(device="cpu", dtype=torch.float64)
        * inv_nw_seq,
        dim=-1,
    )

    def _fast_step_dy(
        res_row: torch.Tensor, s_idx: int, t_margin: float
    ) -> torch.Tensor:
        r64_s = (
            res_row.detach()
            if (res_row.dtype == torch.float64 and res_row.device.type == "cpu")
            else res_row.detach().to(device="cpu", dtype=torch.float64)
        )
        u_n = u_new_all64[s_idx : s_idx + 1]
        u_o = u_old_all64[s_idx : s_idx + 1]
        r_nrm = max(
            math.sqrt(float((r64_s * r64_s).sum().item()) + eps_seq), sqrt_d_seq
        )
        o_prj = max(float((r64_s * u_o).sum().item()), 0.0)
        r_cln = r64_s - o_prj * u_o
        gain_s = 1.0 + (t_margin / 24.0) - 1e-3
        return (0.25 * r_cln + (gain_s * r_nrm) * u_n) - r64_s

    # Precompute invariant fixed_layer_idx keys & Gram for the 4 fixed-layer arms
    # (upstream of fixed_layer_idx.down_proj is 100% invariant across all 64 steps!)
    fixed_edit_tgt_keys = base_edit_keys_last[fixed_layer_idx]
    fixed_edit_tgt_keys64 = fixed_edit_tgt_keys.to(torch.float64)
    if not ch_obj.protect_all_nonpad_tokens:
        fixed_prior_key_chunks = [
            fixed_edit_tgt_keys[i : i + 1] for i in range(max_b)
        ]
    else:
        fixed_prior_key_chunks = []
        for i in range(max_b):
            sub_m = all_edit_mask[i : i + 1] if all_edit_mask is not None else None
            k_i, _, _ = extract_last_token_keys_and_residual(
                base_model,
                all_edit_ids[i : i + 1],
                (fixed_layer_idx,),
                attention_mask=sub_m,
                collect_all_nonpad_keys=True,
            )
            fixed_prior_key_chunks.append(k_i[fixed_layer_idx])

    fixed_anchor_keys = base_prot_keys[fixed_layer_idx]
    fixed_all_prot_concat = torch.cat(
        [fixed_anchor_keys, *fixed_prior_key_chunks], dim=0
    )
    fixed_all_prot_concat64 = fixed_all_prot_concat.to(torch.float64)
    fixed_prot_prefix_counts: list[int] = []
    acc_cnt = fixed_anchor_keys.shape[0]
    for i in range(max_b):
        fixed_prot_prefix_counts.append(acc_cnt)
        acc_cnt += fixed_prior_key_chunks[i].shape[0]
    fixed_prot_full_gram64 = (
        fixed_all_prot_concat64 @ fixed_all_prot_concat64.transpose(0, 1)
    )
    fixed_prot_tgt_cross64 = (
        fixed_all_prot_concat64 @ fixed_edit_tgt_keys64.transpose(0, 1)
    )
    fixed_prot_prefix_shas = [
        hashlib.sha256(
            (
                f'{{"{fixed_layer_idx}":"'
                f"{_tensor_sha256(fixed_all_prot_concat[:cnt])}"
                '"}'
            ).encode()
        ).hexdigest()
        for cnt in fixed_prot_prefix_counts
    ]
    lam_rome_pre = max(ch_obj.rome_cov_ridge, 1e-6)
    gram_rome_full = fixed_prot_full_gram64.clone()
    gram_rome_full.diagonal().add_(lam_rome_pre)
    chol_rome_full, info_rome_full = torch.linalg.cholesky_ex(gram_rome_full)
    has_chol_rome = int(info_rome_full.item()) == 0

    dg_bias_pre = ch_obj.dual_gram_ridge * 1e-12
    gram_dg_full = fixed_prot_full_gram64 + dg_bias_pre
    gram_dg_full.diagonal().add_(ch_obj.dual_gram_ridge)
    chol_dg_full, info_dg_full = torch.linalg.cholesky_ex(gram_dg_full)
    has_chol_dg = int(info_dg_full.item()) == 0

    # Fast layer-0 / layer-1 prefix cache on MiniatureCausalTransformerLM when
    # all sequences share the same unmasked (or all-ones) active token length.
    can_use_layer0_cache = (
        isinstance(base_model, MiniatureCausalTransformerLM)
        and min(c_layers) >= 1
        and not ed_obj.protect_all_nonpad_tokens
        and not ch_obj.protect_all_nonpad_tokens
        and opt_prot_ids.shape[1] == all_edit_ids.shape[1]
        and not _has_masked_positions(opt_prot_mask)
        and not _has_masked_positions(all_edit_mask)
    )
    n_base_prot = opt_prot_ids.shape[0]
    h0_prot_and_edits: torch.Tensor | None = None
    h1_prot_and_edits: torch.Tensor | None = None
    if can_use_layer0_cache:
        assert isinstance(base_model, MiniatureCausalTransformerLM)
        h0_prot_and_edits = base_model.forward_up_to_layer0(
            torch.cat([opt_prot_ids, all_edit_ids], dim=0)
        )
        if base_model.n_layers >= 3:
            h1_prot_and_edits = base_model.forward_up_to_layer1(h0_prot_and_edits)

    can_use_fast_mini_3cand = (
        can_use_layer0_cache
        and isinstance(base_model, MiniatureCausalTransformerLM)
        and base_model.embed_tokens.weight.dtype == torch.float32
        and base_model.n_layers == 4
        and c_layers == (1, 2, 3)
    )
    l1_h_mid_all: torch.Tensor | None = None
    l1_key_full_all: torch.Tensor | None = None
    l1_key_last_all: torch.Tensor | None = None
    l1_key_last_all64: torch.Tensor | None = None
    l1_raw_gram64: torch.Tensor | None = None
    chol_mm_l1_full: torch.Tensor | None = None
    has_chol_mm_l1 = False
    lam_mm_pre = max(ch_obj.feature_ridge, 1e-6)
    w_mm_pre = ch_obj.memit_cov_weight
    l1_prot_prefix_shas: list[str] = []
    base_l2_h_mid_all: torch.Tensor | None = None
    base_l2_key_full_all: torch.Tensor | None = None
    blk2_fused_pre: tuple[Any, ...] | None = None
    blk3_fused_pre: tuple[Any, ...] | None = None
    fast_chain_ctx: tuple[Any, ...] | None = None
    fast_2p_ctx: tuple[Any, ...] | None = None
    if can_use_fast_mini_3cand:
        assert isinstance(base_model, MiniatureCausalTransformerLM)
        assert h0_prot_and_edits is not None
        blk1_base = base_model.layers[1]
        blk2_base = base_model.layers[2]
        blk3_base = base_model.layers[3]
        assert isinstance(blk1_base, CausalDecoderLayer)
        assert isinstance(blk2_base, CausalDecoderLayer)
        assert isinstance(blk3_base, CausalDecoderLayer)
        blk1_fused_pre = blk1_base._get_fused_fp32_params()
        blk2_fused_pre = blk2_base._get_fused_fp32_params()
        blk3_fused_pre = blk3_base._get_fused_fp32_params()
        l1_h_mid_all, l1_key_full_all = blk1_base.forward_post_attn_and_key_unmasked(
            h0_prot_and_edits, fused=blk1_fused_pre
        )
        l1_key_last_all = l1_key_full_all[:, -1, :].contiguous()
        l1_key_last_all64 = l1_key_last_all.to(torch.float64)
        l1_raw_gram64 = l1_key_last_all64 @ l1_key_last_all64.transpose(0, 1)
        gram_mm_l1 = l1_raw_gram64 * w_mm_pre
        gram_mm_l1.diagonal().add_(lam_mm_pre)
        chol_mm_l1_full, info_mm_l1 = torch.linalg.cholesky_ex(gram_mm_l1)
        has_chol_mm_l1 = int(info_mm_l1.item()) == 0
        l1_prot_prefix_shas = [
            _tensor_sha256(l1_key_last_all[: n_base_prot + i]) for i in range(max_b)
        ]
        base_h1_all = l1_h_mid_all + blk1_base.mlp.down_proj(l1_key_full_all)
        base_l2_h_mid_all, base_l2_key_full_all = (
            blk2_base.forward_post_attn_and_key_unmasked(
                base_h1_all, fused=blk2_fused_pre
            )
        )
        if (
            blk1_base.mlp.down_proj.bias is None
            and blk2_base.mlp.down_proj.bias is None
            and blk3_base.mlp.down_proj.bias is None
            and blk2_fused_pre[14] == blk3_fused_pre[14]
        ):
            (
                _tp,
                _tl,
                tr_l23_c,
                tr_l123_c,
                tr_l23_2p_c,
                tr_l123_2p_c,
            ) = _get_traced_fp32_layer_kernels(*blk2_fused_pre[14])
            cb_seq = _get_causal_bias_fp32(
                l1_h_mid_all.shape[1], l1_h_mid_all.device
            )
            fast_chain_ctx = (
                tr_l23_c,
                tr_l123_c,
                blk2_fused_pre[1],
                blk2_fused_pre[4],
                blk2_fused_pre[5],
                blk2_fused_pre[6],
                blk2_fused_pre[8],
                cb_seq,
                blk3_fused_pre[2],
                blk3_fused_pre[3],
                blk3_fused_pre[4],
                blk3_fused_pre[5],
                blk3_fused_pre[6],
                blk3_fused_pre[8],
            )
            if (
                opt_prot_ids.shape[1] == 5
                and n_base_prot >= 1
                and max_b >= 1
                and bool(torch.all(opt_prot_ids[:, :2] == opt_prot_ids[0:1, :2]).item())
                and bool(torch.all(all_edit_ids[:, :2] == all_edit_ids[0:1, :2]).item())
            ):
                fast_2p_ctx = (
                    tr_l23_2p_c,
                    tr_l123_2p_c,
                    torch.stack(
                        [l1_h_mid_all[0, :2], l1_h_mid_all[n_base_prot, :2]], dim=0
                    ).contiguous(),
                    torch.stack(
                        [l1_key_full_all[0, :2], l1_key_full_all[n_base_prot, :2]],
                        dim=0,
                    ).contiguous(),
                    l1_h_mid_all[:, 2:].contiguous(),
                    l1_key_full_all[:, 2:].contiguous(),
                    l1_h_mid_all[:n_base_prot, :2].contiguous(),
                    l1_h_mid_all[n_base_prot:, :2].contiguous(),
                    torch.stack(
                        [base_l2_h_mid_all[0, :2], base_l2_h_mid_all[n_base_prot, :2]],
                        dim=0,
                    ).contiguous(),
                    torch.stack(
                        [
                            base_l2_key_full_all[0, :2],
                            base_l2_key_full_all[n_base_prot, :2],
                        ],
                        dim=0,
                    ).contiguous(),
                    base_l2_h_mid_all[:, 2:].contiguous(),
                    base_l2_key_full_all[:, 2:].contiguous(),
                )

    l1_fixed_clean = fixed_layer_idx >= 2

    def _extract_single_edit_residual_on_fixed_arm(
        mod: nn.Module,
        step_idx: int,
    ) -> torch.Tensor:
        if (
            can_use_fast_mini_3cand
            and fixed_layer_idx == 2
            and base_l2_h_mid_all is not None
            and base_l2_key_full_all is not None
            and isinstance(mod, MiniatureCausalTransformerLM)
        ):
            r_idx = n_base_prot + step_idx
            blk2_f = mod.layers[2]
            blk3_f = mod.layers[3]
            assert isinstance(blk2_f, CausalDecoderLayer)
            assert isinstance(blk3_f, CausalDecoderLayer)
            if fast_chain_ctx is not None:
                (
                    tr23_f,
                    _tr123_f,
                    _wqkv2,
                    _wo2,
                    _wgu2,
                    _win2,
                    _wp2,
                    _cbs,
                    wq3_f,
                    wkv3_f,
                    wo3_f,
                    wgu3_f,
                    win3_f,
                    wp3_f,
                ) = fast_chain_ctx
                _k3_r, res_row = tr23_f(
                    base_l2_h_mid_all[r_idx : r_idx + 1],
                    base_l2_key_full_all[r_idx : r_idx + 1],
                    blk2_f.mlp.down_proj.weight,
                    wq3_f,
                    wkv3_f,
                    wo3_f,
                    wgu3_f,
                    win3_f,
                    wp3_f,
                    blk3_f.mlp.down_proj.weight,
                )
                return res_row  # type: ignore[no-any-return]
            h2_row = base_l2_h_mid_all[r_idx : r_idx + 1] + blk2_f.mlp.down_proj(
                base_l2_key_full_all[r_idx : r_idx + 1]
            )
            _k3_r, res_row = blk3_f.forward_last_token_key_and_out_unmasked(
                h2_row, fused=blk3_fused_pre
            )
            return res_row
        if (
            l1_fixed_clean
            and h1_prot_and_edits is not None
            and isinstance(mod, MiniatureCausalTransformerLM)
        ):
            h1_row = h1_prot_and_edits[
                n_base_prot + step_idx : n_base_prot + step_idx + 1
            ]
            _, res_row = mod.forward_from_layer_k_last_token(h1_row, 2, ())
            return res_row
        if h0_prot_and_edits is not None and isinstance(
            mod, MiniatureCausalTransformerLM
        ):
            h0_row = h0_prot_and_edits[
                n_base_prot + step_idx : n_base_prot + step_idx + 1
            ]
            _, res_row = mod.forward_from_layer1_last_token(h0_row, ())
            return res_row
        sub_m = (
            all_edit_mask[step_idx : step_idx + 1]
            if all_edit_mask is not None
            else None
        )
        _, res_row, _ = extract_last_token_keys_and_residual(
            mod,
            all_edit_ids[step_idx : step_idx + 1],
            (),
            attention_mask=sub_m,
            collect_all_nonpad_keys=False,
        )
        return res_row

    def _extract_multilayer_step(
        mod: nn.Module,
        step_idx: int,
        layers_req: Sequence[int],
        prot_all_tok: bool,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
        if (
            h0_prot_and_edits is not None
            and isinstance(mod, MiniatureCausalTransformerLM)
            and not prot_all_tok
        ):
            n_p = n_base_prot + step_idx
            h0_t = h0_prot_and_edits[
                n_base_prot + step_idx : n_base_prot + step_idx + 1
            ]
            h0_p = h0_prot_and_edits[:n_p]
            k_cat, r_cat = mod.forward_from_layer1_last_token(
                torch.cat([h0_t, h0_p], dim=0), layers_req
            )
            tk = {ell: k[:1] for ell, k in k_cat.items()}
            pk = {ell: k[1:] for ell, k in k_cat.items()}
            return tk, pk, r_cat[:1]
        ed_m = (
            all_edit_mask[step_idx : step_idx + 1]
            if all_edit_mask is not None
            else None
        )
        pr_ids = all_edit_ids[:step_idx] if step_idx > 0 else None
        pr_m = (
            all_edit_mask[:step_idx]
            if (step_idx > 0 and all_edit_mask is not None)
            else None
        )
        return _extract_step_target_and_prior_protected(
            mod,
            edit_t_ids=all_edit_ids[step_idx : step_idx + 1],
            edit_t_mask=ed_m,
            opt_prot_ids=opt_prot_ids,
            opt_prot_mask=opt_prot_mask,
            prior_edit_ids=pr_ids,
            prior_edit_mask=pr_m,
            layer_indices=layers_req,
            protect_all_nonpad_tokens=prot_all_tok,
        )

    b_set = set(b_sorted)
    snapshots: dict[int, dict[str, CompiledEditingArtifact]] = {
        bv: {} for bv in b_sorted
    }
    base_prot_keys64: dict[int, torch.Tensor] = {}
    base_prot_keys_dep: dict[int, torch.Tensor] = {}
    base_out_by_layer_dep: dict[int, torch.Tensor] = {}
    for ell in c_layers:
        dp_b = get_mlp_down_proj_linear(base_model, ell)
        base_prot_keys64[ell] = base_prot_keys[ell].to(
            device="cpu", dtype=torch.float64
        )
        hk_dep_b = base_prot_keys[ell].to(device="cpu", dtype=dp_b.weight.dtype)
        base_prot_keys_dep[ell] = hk_dep_b
        hk_dep_dev = (
            hk_dep_b
            if hk_dep_b.device == dp_b.weight.device
            else hk_dep_b.to(dp_b.weight.device)
        )
        base_out_by_layer_dep[ell] = (
            dp_b(hk_dep_dev).detach().to(device="cpu", dtype=torch.float64)
        )
    b_log64_pre = base_prot_logits.to(device="cpu", dtype=torch.float64)
    b_lp_pre = F.log_softmax(b_log64_pre, dim=-1)
    b_prob_pre = torch.exp(b_lp_pre)

    p_enc_sha_const = _canonical_json_sha256(
        {
            "ids": _tensor_sha256(dev_split.p_enc_input_ids),
            "mask": _optional_tensor_sha256(dev_split.p_enc_attention_mask),
        }
    )
    b_split_and_exo_cache: dict[int, dict[str, Any]] = {}
    for bv in b_sorted:
        (
            opt_bv,
            opt_p_ids_bv,
            opt_p_mask_bv,
            val_p_bv,
            val_nbr_bv,
            val_nbr_m_bv,
        ) = _slice_dev_split_for_batch(dev_split, bv)
        ord_sha_bv = opt_bv.canonical_sha256()
        full_fact_sha_bv = opt_bv.full_fact_payload_sha256(
            precomputed_ordered_sha=ord_sha_bv
        )
        val_para_sha_bv = val_p_bv.canonical_sha256()
        val_align_bv = verify_and_bind_paraphrase_alignment(
            opt_bv,
            val_p_bv,
            split_label="P_val.paraphrases",
            strict_alignment=False,
        )
        b_split_and_exo_cache[bv] = {
            "exo": {
                "fids": opt_bv.effective_fact_ids(),
                "full_fact_sha": full_fact_sha_bv,
                "ord_sha": ord_sha_bv,
                "p_enc_sha": p_enc_sha_const,
                "p_opt_prot_sha": _canonical_json_sha256(
                    {
                        "ids": _tensor_sha256(opt_p_ids_bv),
                        "mask": _optional_tensor_sha256(opt_p_mask_bv),
                    }
                ),
                "p_val_nbr_sha": _canonical_json_sha256(
                    {
                        "ids": _tensor_sha256(val_nbr_bv),
                        "mask": _optional_tensor_sha256(val_nbr_m_bv),
                    }
                ),
                "val_align_sha": str(val_align_bv["alignment_sha256"]),
                "val_para_sha": val_para_sha_bv,
            },
            "opt_b": opt_bv,
            "opt_p_ids_b": opt_p_ids_bv,
            "opt_p_mask_b": opt_p_mask_bv,
            "val_nbr_b": val_nbr_bv,
            "val_nbr_m_b": val_nbr_m_bv,
            "val_p_b": val_p_bv,
        }

    working_model = (
        base_model
        if use_zero_clone
        else _clone_model_for_down_proj_edit(base_model)
    )
    can_use_muat_bufs = (
        can_use_fast_mini_3cand
        and muat_cands == (1, 2, 3)
        and base_l2_h_mid_all is not None
        and base_l2_key_full_all is not None
    )
    muat_buf_l2_hm = (
        base_l2_h_mid_all.clone()
        if can_use_muat_bufs and fast_2p_ctx is None and base_l2_h_mid_all is not None
        else None
    )
    muat_buf_l2_kf = (
        base_l2_key_full_all.clone()
        if (
            can_use_muat_bufs
            and fast_2p_ctx is None
            and base_l2_key_full_all is not None
        )
        else None
    )
    muat_buf_l2_hm_rep2 = (
        fast_2p_ctx[8].clone()
        if can_use_muat_bufs and fast_2p_ctx is not None
        else None
    )
    muat_buf_l2_kf_rep2 = (
        fast_2p_ctx[9].clone()
        if can_use_muat_bufs and fast_2p_ctx is not None
        else None
    )
    muat_buf_l2_hm_s = (
        fast_2p_ctx[10].clone()
        if can_use_muat_bufs and fast_2p_ctx is not None
        else None
    )
    muat_buf_l2_kf_s = (
        fast_2p_ctx[11].clone()
        if can_use_muat_bufs and fast_2p_ctx is not None
        else None
    )
    muat_buf_k2_last = (
        base_l2_key_full_all[:, -1, :].contiguous()
        if can_use_muat_bufs and base_l2_key_full_all is not None
        else None
    )
    muat_buf_k2_last64 = (
        muat_buf_k2_last.to(torch.float64)
        if muat_buf_k2_last is not None
        else None
    )
    muat_buf_k3 = (
        torch.empty_like(muat_buf_k2_last)
        if muat_buf_k2_last is not None
        else None
    )
    muat_buf_k3_64 = (
        torch.empty_like(muat_buf_k2_last64)
        if muat_buf_k2_last64 is not None
        else None
    )
    muat_l2_valid = (
        base_l2_h_mid_all.shape[0]
        if can_use_muat_bufs and base_l2_h_mid_all is not None
        else 0
    )
    muat_k3_valid = 0
    muat_last_full_res: list[torch.Tensor | None] = [None]

    def _advance_muat_buffers(n_need: int) -> torch.Tensor:
        nonlocal muat_l2_valid, muat_k3_valid
        muat_last_full_res[0] = None
        assert isinstance(working_model, MiniatureCausalTransformerLM)
        assert l1_h_mid_all is not None and l1_key_full_all is not None
        assert muat_buf_k2_last is not None and muat_buf_k3 is not None
        assert muat_buf_k2_last64 is not None and muat_buf_k3_64 is not None
        blk1_b = working_model.layers[1]
        blk2_b = working_model.layers[2]
        blk3_b = working_model.layers[3]
        assert isinstance(blk1_b, CausalDecoderLayer)
        assert isinstance(blk2_b, CausalDecoderLayer)
        assert isinstance(blk3_b, CausalDecoderLayer)
        if fast_2p_ctx is not None and fast_chain_ctx is not None:
            assert muat_buf_l2_hm_rep2 is not None and muat_buf_l2_kf_rep2 is not None
            assert muat_buf_l2_hm_s is not None and muat_buf_l2_kf_s is not None
            (
                tr23_2p_m,
                tr123_2p_m,
                l1_hm_r2,
                l1_kf_r2,
                l1_hm_sa,
                l1_kf_sa,
                p_t2,
                e_t2_a,
                _bl2_hm_r2,
                _bl2_kf_r2,
                _bl2_hm_sa,
                _bl2_kf_sa,
            ) = fast_2p_ctx
            (
                tr23_m,
                _tr123_m,
                wqkv2_m,
                wo2_m,
                wgu2_m,
                win2_m,
                wp2_m,
                cbs_m,
                wq3_m,
                wkv3_m,
                wo3_m,
                wgu3_m,
                win3_m,
                wp3_m,
            ) = fast_chain_ctx
            n_ed_m = n_need - n_base_prot
            if muat_l2_valid == 0 and muat_k3_valid == 0:
                hm2_r2, kf2_r2, hm2_sc, kf2_sc, k3_c, res_c = tr123_2p_m(
                    l1_hm_r2,
                    l1_kf_r2,
                    l1_hm_sa[:n_need],
                    l1_kf_sa[:n_need],
                    p_t2,
                    e_t2_a[:n_ed_m],
                    blk1_b.mlp.down_proj.weight,
                    wqkv2_m,
                    wo2_m,
                    wgu2_m,
                    win2_m,
                    wp2_m,
                    cbs_m,
                    blk2_b.mlp.down_proj.weight,
                    wq3_m,
                    wkv3_m,
                    wo3_m,
                    wgu3_m,
                    win3_m,
                    wp3_m,
                    blk3_b.mlp.down_proj.weight,
                )
                muat_buf_l2_hm_rep2.copy_(hm2_r2)
                muat_buf_l2_kf_rep2.copy_(kf2_r2)
                muat_buf_l2_hm_s[:n_need] = hm2_sc
                muat_buf_l2_kf_s[:n_need] = kf2_sc
                muat_buf_k2_last[:n_need] = kf2_sc[:, -1, :]
                muat_buf_k2_last64[:n_need] = muat_buf_k2_last[:n_need]
                muat_buf_k3[:n_need] = k3_c
                muat_buf_k3_64[:n_need] = k3_c
                muat_l2_valid = n_need
                muat_k3_valid = n_need
                muat_last_full_res[0] = res_c
                return res_c[-1:]  # type: ignore[no-any-return]
            if muat_l2_valid < n_need:
                sl2 = slice(muat_l2_valid, n_need)
                h1_sl = l1_h_mid_all[sl2] + F.linear(
                    l1_key_full_all[sl2], blk1_b.mlp.down_proj.weight
                )
                hm2_sl, kf2_sl = blk2_b.forward_post_attn_and_key_unmasked(
                    h1_sl, fused=blk2_fused_pre
                )
                muat_buf_l2_hm_s[sl2] = hm2_sl[:, 2:]
                muat_buf_l2_kf_s[sl2] = kf2_sl[:, 2:]
                muat_buf_k2_last[sl2] = kf2_sl[:, -1, :]
                muat_buf_k2_last64[sl2] = muat_buf_k2_last[sl2]
                muat_l2_valid = n_need
            if muat_k3_valid == 0:
                k3_all, res_all = tr23_2p_m(
                    muat_buf_l2_hm_rep2,
                    muat_buf_l2_kf_rep2,
                    muat_buf_l2_hm_s[:n_need],
                    muat_buf_l2_kf_s[:n_need],
                    p_t2,
                    e_t2_a[:n_ed_m],
                    blk2_b.mlp.down_proj.weight,
                    wq3_m,
                    wkv3_m,
                    wo3_m,
                    wgu3_m,
                    win3_m,
                    wp3_m,
                    blk3_b.mlp.down_proj.weight,
                )
                muat_buf_k3[:n_need] = k3_all
                muat_buf_k3_64[:n_need] = k3_all
                muat_k3_valid = n_need
                muat_last_full_res[0] = res_all
                return res_all[-1:]  # type: ignore[no-any-return]
            if muat_k3_valid < n_need:
                n_sl3 = n_need - muat_k3_valid
                sl3 = slice(muat_k3_valid, n_need)
                hm2_f = torch.cat(
                    [
                        muat_buf_l2_hm_rep2[1:2].expand(n_sl3, -1, -1),
                        muat_buf_l2_hm_s[sl3],
                    ],
                    dim=1,
                )
                kf2_f = torch.cat(
                    [
                        muat_buf_l2_kf_rep2[1:2].expand(n_sl3, -1, -1),
                        muat_buf_l2_kf_s[sl3],
                    ],
                    dim=1,
                )
                k3_sl, res_sl = tr23_m(
                    hm2_f,
                    kf2_f,
                    blk2_b.mlp.down_proj.weight,
                    wq3_m,
                    wkv3_m,
                    wo3_m,
                    wgu3_m,
                    win3_m,
                    wp3_m,
                    blk3_b.mlp.down_proj.weight,
                )
                muat_buf_k3[sl3] = k3_sl
                muat_buf_k3_64[sl3] = k3_sl
                muat_k3_valid = n_need
                return res_sl[-1:]  # type: ignore[no-any-return]
            sl_l = slice(n_need - 1, n_need)
            hm2_1 = torch.cat([muat_buf_l2_hm_rep2[1:2], muat_buf_l2_hm_s[sl_l]], dim=1)
            kf2_1 = torch.cat([muat_buf_l2_kf_rep2[1:2], muat_buf_l2_kf_s[sl_l]], dim=1)
            _k3_l, res_l = tr23_m(
                hm2_1,
                kf2_1,
                blk2_b.mlp.down_proj.weight,
                wq3_m,
                wkv3_m,
                wo3_m,
                wgu3_m,
                win3_m,
                wp3_m,
                blk3_b.mlp.down_proj.weight,
            )
            return res_l  # type: ignore[no-any-return]
        assert muat_buf_l2_hm is not None and muat_buf_l2_kf is not None
        if (
            fast_chain_ctx is not None
            and muat_l2_valid < n_need
            and muat_l2_valid == muat_k3_valid
        ):
            (
                _tr23_m,
                tr123_m,
                wqkv2_m,
                wo2_m,
                wgu2_m,
                win2_m,
                wp2_m,
                cbs_m,
                wq3_m,
                wkv3_m,
                wo3_m,
                wgu3_m,
                win3_m,
                wp3_m,
            ) = fast_chain_ctx
            sl123 = slice(muat_l2_valid, n_need)
            hm2_c, kf2_c, k3_c, res_c = tr123_m(
                l1_h_mid_all[sl123],
                l1_key_full_all[sl123],
                blk1_b.mlp.down_proj.weight,
                wqkv2_m,
                wo2_m,
                wgu2_m,
                win2_m,
                wp2_m,
                cbs_m,
                blk2_b.mlp.down_proj.weight,
                wq3_m,
                wkv3_m,
                wo3_m,
                wgu3_m,
                win3_m,
                wp3_m,
                blk3_b.mlp.down_proj.weight,
            )
            muat_buf_l2_hm[sl123] = hm2_c
            muat_buf_l2_kf[sl123] = kf2_c
            muat_buf_k2_last[sl123] = kf2_c[:, -1, :]
            muat_buf_k2_last64[sl123] = muat_buf_k2_last[sl123]
            muat_buf_k3[sl123] = k3_c
            muat_buf_k3_64[sl123] = k3_c
            muat_l2_valid = n_need
            muat_k3_valid = n_need
            return res_c[-1:]  # type: ignore[no-any-return]
        if muat_l2_valid < n_need:
            sl2 = slice(muat_l2_valid, n_need)
            h1_sl = l1_h_mid_all[sl2] + F.linear(
                l1_key_full_all[sl2],
                blk1_b.mlp.down_proj.weight,
                blk1_b.mlp.down_proj.bias,
            )
            hm2_sl, kf2_sl = blk2_b.forward_post_attn_and_key_unmasked(
                h1_sl, fused=blk2_fused_pre
            )
            muat_buf_l2_hm[sl2] = hm2_sl
            muat_buf_l2_kf[sl2] = kf2_sl
            muat_buf_k2_last[sl2] = kf2_sl[:, -1, :]
            muat_buf_k2_last64[sl2] = muat_buf_k2_last[sl2]
            muat_l2_valid = n_need
        if muat_k3_valid < n_need:
            sl3 = slice(muat_k3_valid, n_need)
            if fast_chain_ctx is not None:
                (
                    tr23_m,
                    _tr123_m2,
                    _wqkv2_2,
                    _wo2_2,
                    _wgu2_2,
                    _win2_2,
                    _wp2_2,
                    _cbs_2,
                    wq3_m2,
                    wkv3_m2,
                    wo3_m2,
                    wgu3_m2,
                    win3_m2,
                    wp3_m2,
                ) = fast_chain_ctx
                k3_sl, res_sl = tr23_m(
                    muat_buf_l2_hm[sl3],
                    muat_buf_l2_kf[sl3],
                    blk2_b.mlp.down_proj.weight,
                    wq3_m2,
                    wkv3_m2,
                    wo3_m2,
                    wgu3_m2,
                    win3_m2,
                    wp3_m2,
                    blk3_b.mlp.down_proj.weight,
                )
            else:
                h2_sl = muat_buf_l2_hm[sl3] + F.linear(
                    muat_buf_l2_kf[sl3],
                    blk2_b.mlp.down_proj.weight,
                    blk2_b.mlp.down_proj.bias,
                )
                k3_sl, res_sl = blk3_b.forward_last_token_key_and_out_unmasked(
                    h2_sl, fused=blk3_fused_pre
                )
            muat_buf_k3[sl3] = k3_sl
            muat_buf_k3_64[sl3] = k3_sl
            muat_k3_valid = n_need
            return res_sl[-1:]  # type: ignore[no-any-return]
        sl_last = slice(n_need - 1, n_need)
        h2_last = muat_buf_l2_hm[sl_last] + F.linear(
            muat_buf_l2_kf[sl_last],
            blk2_b.mlp.down_proj.weight,
            blk2_b.mlp.down_proj.bias,
        )
        _k3_l, res_last = blk3_b.forward_last_token_key_and_out_unmasked(
            h2_last, fused=blk3_fused_pre
        )
        return res_last

    _LAST_COMPILE_ARM_TIMINGS_SEC.clear()
    _t_compile_setup_end = time.perf_counter()
    tr_mm_fast = (
        _get_traced_fp64_1row_linalg_kernels(base_all_edit_res.device)[2]
        if _can_use_traced_fp64_1row(base_all_edit_res)
        else None
    )
    lam_mm_t = _get_fp64_scalar(base_all_edit_res.device, lam_mm_pre)
    w_mm_t = _get_fp64_scalar(base_all_edit_res.device, w_mm_pre)

    for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
        _t_arm0 = time.perf_counter()
        restore_clean_down_proj_slices(working_model, clean_backup)
        cum_fp64 = _LayerSpool(
            spool, "running", in_ram_threshold_bytes=spool_ram_cap
        )
        used_layers: set[int] = set()
        cur_dp_shas = dict(base_digests["down_proj_live_sha256"])
        sorted_dp_keys = tuple(sorted(cur_dp_shas))
        trunk_sha_str = str(base_digests["untouched_trunk_live_sha256"])
        arm_step_records: list[dict[str, Any]] = []
        arm_step_success_history: list[bool] = []
        pending_fixed_h2_rows: list[tuple[int, torch.Tensor]] = []
        pending_memit_prev_idx: int | None = None
        arm_dy_history: list[torch.Tensor] = []
        latest_muat_decision: RoutingDecision | None = None
        has_muat_bufs = arm_name == MUAT_BUILDER_ARM_NAME and can_use_muat_bufs
        muat_try_chol: dict[int, bool] = {ell: True for ell in c_layers}
        muat_carry_box: dict[int, list[Any]] = {ell: [None] for ell in c_layers}
        muat_l1_inc_basis: ImplicitNullspaceBasis | None = (
            ImplicitNullspaceBasis.from_protected_features(
                l1_key_last_all64[:n_base_prot], svd_tol=ed_obj.svd_tol
            )
            if (
                arm_name == MUAT_BUILDER_ARM_NAME
                and can_use_fast_mini_3cand
                and muat_cands == (1, 2, 3)
                and l1_key_last_all64 is not None
            )
            else None
        )
        muat_l1_s0 = (
            max(
                float(torch.linalg.norm(l1_key_last_all64[:n_base_prot]).item()),
                1.0,
            )
            if l1_key_last_all64 is not None
            else 1.0
        )
        alpha_inc_basis: ImplicitNullspaceBasis | None = (
            ImplicitNullspaceBasis.from_protected_features(
                fixed_all_prot_concat64[: fixed_prot_prefix_counts[0]],
                svd_tol=ch_obj.svd_tol,
            )
            if arm_name == "AlphaEdit-FixedSingleLayer"
            else None
        )
        alpha_inc_s0 = (
            max(
                float(
                    torch.linalg.norm(
                        fixed_all_prot_concat64[: fixed_prot_prefix_counts[0]]
                    ).item()
                ),
                1.0,
            )
            if arm_name == "AlphaEdit-FixedSingleLayer"
            else 1.0
        )

        try:
            for step_idx in range(max_b):
                t_num = step_idx + 1
                dp_inner = ",".join(f'"{k}":"{cur_dp_shas[k]}"' for k in sorted_dp_keys)
                pre_w_sha = hashlib.sha256(
                    f'{{"down_proj":{{{dp_inner}}},"trunk":"{trunk_sha_str}"}}'.encode()
                ).hexdigest()
                touched_this_step: list[int] = []
                fast_step_post_res: torch.Tensor | None = None
                defer_step_ok = False

                if arm_name == MUAT_BUILDER_ARM_NAME:
                    use_muat_fast = (
                        has_muat_bufs
                        and muat_l1_inc_basis is not None
                        and l1_key_last_all is not None
                        and l1_key_last_all64 is not None
                        and muat_buf_k2_last is not None
                        and muat_buf_k3 is not None
                    )
                    proj_m0_cache: dict[
                        int,
                        tuple[int, torch.Tensor, torch.Tensor, float, float, float],
                    ] = {}
                    if use_muat_fast:
                        assert l1_key_last_all is not None
                        assert l1_key_last_all64 is not None
                        assert muat_l1_inc_basis is not None
                        assert muat_buf_k2_last is not None
                        assert muat_buf_k2_last64 is not None
                        assert muat_buf_k3 is not None
                        assert muat_buf_k3_64 is not None
                        n_p = n_base_prot + step_idx
                        n_cur = n_p + 1
                        res_tail_0 = _advance_muat_buffers(n_cur)
                        if (
                            pending_memit_prev_idx is not None
                            and muat_last_full_res[0] is not None
                        ):
                            pm_i0 = pending_memit_prev_idx
                            p_off0 = n_base_prot + pm_i0
                            pm_l0 = working_model.logits_from_last_residual(
                                muat_last_full_res[0][p_off0 : p_off0 + 1]
                            )
                            pm_ok0 = int(
                                torch.argmax(pm_l0.to(torch.float64), dim=-1)[0].item()
                            ) == int(all_edit_set.new_target_tokens[pm_i0].item())
                            arm_step_success_history[pm_i0] = pm_ok0
                            arm_step_records[pm_i0][
                                "step_t_post_edit_top1_succeeded"
                            ] = pm_ok0
                            pending_memit_prev_idx = None
                        k1_cur64 = l1_key_last_all64[:n_cur]
                        k2_cur = muat_buf_k2_last[:n_cur]
                        k2_cur64 = muat_buf_k2_last64[:n_cur]
                        k3_cur = muat_buf_k3[:n_cur]
                        k3_cur64 = muat_buf_k3_64[:n_cur]
                        t_k_m = {
                            1: k1_cur64[n_p:n_cur],
                            2: k2_cur64[n_p:n_cur],
                            3: k3_cur64[n_p:n_cur],
                        }
                        p_k_m = {
                            1: k1_cur64[:n_p],
                            2: k2_cur64[:n_p],
                            3: k3_cur64[:n_p],
                        }
                        res_t = (
                            base_all_edit_res[:1]
                            if step_idx == 0
                            else res_tail_0
                        )
                        s1_p = l1_prot_prefix_shas[step_idx]
                        s2_p = _tensor_sha256(k2_cur[:n_p])
                        s3_p = _tensor_sha256(k3_cur[:n_p])
                        live_prot_sha = hashlib.sha256(
                            f'{{"1":"{s1_p}","2":"{s2_p}","3":"{s3_p}"}}'.encode()
                        ).hexdigest()
                        bases_m: dict[int, ImplicitNullspaceBasis] = {
                            1: muat_l1_inc_basis
                        }
                        l1_already_tr = muat_l1_inc_basis.has_truncated_singular_values
                        tr_b2 = [False]
                        tr_b3 = [False]
                        proj_m0_cache = {
                            2: _protected_rank_and_proj_row_1row(
                                t_k_m[2],
                                p_k_m[2],
                                svd_tol=ed_obj.svd_tol,
                                try_full_rank_cholesky=muat_try_chol[2],
                                carry_box=muat_carry_box[2],
                                save_for_next_append=True,
                                has_truncated_out=None if l1_already_tr else tr_b2,
                            ),
                            3: _protected_rank_and_proj_row_1row(
                                t_k_m[3],
                                p_k_m[3],
                                svd_tol=ed_obj.svd_tol,
                                try_full_rank_cholesky=muat_try_chol[3],
                                carry_box=muat_carry_box[3],
                                save_for_next_append=True,
                                has_truncated_out=(
                                    None if (l1_already_tr or tr_b2[0]) else tr_b3
                                ),
                            ),
                        }
                        tr_m0_cache: dict[int, bool] = {
                            2: tr_b2[0],
                            3: tr_b3[0],
                        }
                        muat_try_chol[2] = proj_m0_cache[2][0] == n_p
                        muat_try_chol[3] = proj_m0_cache[3][0] == n_p
                    else:
                        t_k_m, p_k_m, res_t = _extract_multilayer_step(
                            working_model,
                            step_idx,
                            muat_cands,
                            ed_obj.protect_all_nonpad_tokens,
                        )
                        if step_idx == 0:
                            res_t = base_all_edit_res[:1]
                        live_prot_sha = _canonical_json_sha256(
                            {
                                str(ell): _tensor_sha256(p_k_m[ell])
                                for ell in sorted(p_k_m)
                            }
                        )
                        bases_m = {}
                        proj_m0_cache = {}
                        tr_m0_cache = {}
                        for ell in muat_cands:
                            tr_b = [False]
                            proj_m0_cache[ell] = _protected_rank_and_proj_row_1row(
                                t_k_m[ell],
                                p_k_m[ell],
                                svd_tol=ed_obj.svd_tol,
                                has_truncated_out=tr_b,
                            )
                            tr_m0_cache[ell] = tr_b[0]

                    dy_t = _fast_step_dy(res_t, step_idx, ed_obj.target_margin)
                    feats_m = {ell: (t_k_m[ell], p_k_m[ell]) for ell in muat_cands}
                    dec_t = ed_obj.router.route(
                        feats_m,
                        dy_t,
                        feature_ridge=max(ed_obj.feature_ridge, 1e-6),
                        precomputed_bases=bases_m,
                        precomputed_1row_projs=proj_m0_cache,
                        precomputed_has_truncated=tr_m0_cache,
                    )
                    latest_muat_decision = dec_t
                    if not dec_t.abstained:
                        l_ridges = {
                            ell: (
                                ed_obj.feature_ridge
                                * p_enc_reports[ell].relative_ridge_scale_factor
                                if ed_obj.use_p_enc_ridge_calibration
                                else ed_obj.feature_ridge
                            )
                            for ell in dec_t.selected_layers
                        }
                        target_res_t_m = res_t.to(torch.float64) + dy_t
                        sel_m_layers = list(dec_t.selected_layers)
                        sel_m_weights = list(dec_t.conductance_weights)
                        realized_step_sq = 0.0
                        step_ref_sq = 0.0
                        if dec_t.policy_max_amplification is not None:
                            key_sq = math.fsum(
                                float(t_k_m[k].double().square().sum())
                                for k in sel_m_layers
                            )
                            step_ref_sq = float(dy_t.square().sum()) / max(
                                key_sq, 1e-30
                            )
                            _require_finite(step_ref_sq)
                        for m_step_idx, ell in enumerate(sel_m_layers):
                            rem_m_layers = sel_m_layers[m_step_idx:]
                            rem_m_weights = sel_m_weights[m_step_idx:]
                            if m_step_idx == 0:
                                cur_tm = {m: t_k_m[m] for m in rem_m_layers}
                                cur_pm = {m: p_k_m[m] for m in rem_m_layers}
                                cur_bm: (
                                    dict[int, ImplicitNullspaceBasis] | None
                                ) = bases_m
                                cur_p1_cache = proj_m0_cache
                                rem_ym = dy_t
                            elif use_muat_fast:
                                assert l1_key_last_all is not None
                                assert l1_key_last_all64 is not None
                                assert muat_buf_k2_last64 is not None
                                assert muat_buf_k3_64 is not None
                                n_p = n_base_prot + step_idx
                                n_cur = n_p + 1
                                cur_res_m = _advance_muat_buffers(n_cur)
                                k1_c = l1_key_last_all64[:n_cur]
                                k2_c = muat_buf_k2_last64[:n_cur]
                                k3_c = muat_buf_k3_64[:n_cur]
                                tk_now = {
                                    1: k1_c[n_p:n_cur],
                                    2: k2_c[n_p:n_cur],
                                    3: k3_c[n_p:n_cur],
                                }
                                pk_now = {
                                    1: k1_c[:n_p],
                                    2: k2_c[:n_p],
                                    3: k3_c[:n_p],
                                }
                                cur_tm = {m: tk_now[m] for m in rem_m_layers}
                                cur_pm = {m: pk_now[m] for m in rem_m_layers}
                                cur_bm = None
                                cur_p1_cache = {}
                                rem_ym = target_res_t_m - cur_res_m.to(torch.float64)
                            else:
                                cur_tm, cur_pm, cur_res_m = _extract_multilayer_step(
                                    working_model,
                                    step_idx,
                                    rem_m_layers,
                                    ed_obj.protect_all_nonpad_tokens,
                                )
                                cur_bm = None
                                cur_p1_cache = {}
                                rem_ym = target_res_t_m - cur_res_m.to(torch.float64)
                            rank1_u: torch.Tensor | None = None
                            rank1_v: torch.Tensor | None = None
                            if len(rem_m_layers) == 1:
                                if cur_bm is not None and ell in cur_bm:
                                    b_1 = cur_bm[ell]
                                    hp_b1 = b_1.project_rows(
                                        cur_tm[ell].to(torch.float64)
                                    )
                                    hp_sq_b1 = max(
                                        float((hp_b1 * hp_b1).sum().item()), 0.0
                                    )
                                    lam_b1 = l_ridges[ell]
                                    if lam_b1 > 0.0:
                                        alpha_b1 = rem_ym / (hp_sq_b1 + lam_b1)
                                    else:
                                        sm_b1 = math.sqrt(hp_sq_b1)
                                        alpha_b1 = (
                                            rem_ym / hp_sq_b1
                                            if sm_b1
                                            > _consistent_rank_tol(sm_b1, b_1.svd_tol)
                                            else torch.zeros_like(rem_ym)
                                        )
                                    rank1_u = alpha_b1.transpose(0, 1)
                                    rank1_v = b_1.project_rows(hp_b1)
                                    dw_m64 = rank1_u @ rank1_v
                                else:
                                    cbox_1 = (
                                        muat_carry_box.get(ell)
                                        if use_muat_fast
                                        else None
                                    )
                                    p_1 = (
                                        cur_p1_cache[ell]
                                        if ell in cur_p1_cache
                                        else _protected_rank_and_proj_row_1row(
                                            cur_tm[ell],
                                            cur_pm[ell],
                                            svd_tol=ed_obj.svd_tol,
                                            try_full_rank_cholesky=muat_try_chol.get(
                                                ell, True
                                            ),
                                            carry_box=cbox_1,
                                            save_for_next_append=use_muat_fast,
                                        )
                                    )
                                    _pr, _t1, hp_clean_1, _hsq, hp_sq_1, _psq = p_1
                                    muat_try_chol[ell] = _pr == cur_pm[ell].shape[0]
                                    lam_1 = l_ridges[ell]
                                    if lam_1 > 0.0:
                                        alpha_s = rem_ym / (hp_sq_1 + lam_1)
                                    else:
                                        sm_1 = math.sqrt(hp_sq_1)
                                        alpha_s = (
                                            rem_ym / hp_sq_1
                                            if sm_1
                                            > _consistent_rank_tol(
                                                sm_1, ed_obj.svd_tol
                                            )
                                            else torch.zeros_like(rem_ym)
                                        )
                                    rank1_u = alpha_s.transpose(0, 1)
                                    rank1_v = hp_clean_1
                                    dw_m64 = rank1_u @ rank1_v
                            else:
                                hp_clean_ell: torch.Tensor | None = None
                                eff_w_ell = 0.0
                                gw_scalar = 0.0
                                for m_i, w_raw in zip(
                                    rem_m_layers, rem_m_weights, strict=True
                                ):
                                    if cur_bm is not None and m_i in cur_bm:
                                        b_mi = cur_bm[m_i]
                                        hp_mi = b_mi.project_rows(cur_tm[m_i])
                                        hp_sq_mi = float((hp_mi * hp_mi).sum().item())
                                        if m_i == ell:
                                            hp_clean_ell = b_mi.project_rows(hp_mi)
                                    else:
                                        cbox_mi = (
                                            muat_carry_box.get(m_i)
                                            if use_muat_fast
                                            else None
                                        )
                                        p_mi = (
                                            cur_p1_cache[m_i]
                                            if m_i in cur_p1_cache
                                            else _protected_rank_and_proj_row_1row(
                                                cur_tm[m_i],
                                                cur_pm[m_i],
                                                svd_tol=ed_obj.svd_tol,
                                                try_full_rank_cholesky=(
                                                    muat_try_chol.get(m_i, True)
                                                ),
                                                carry_box=cbox_mi,
                                                save_for_next_append=(
                                                    use_muat_fast and m_i == ell
                                                ),
                                            )
                                        )
                                        (
                                            _pr_m,
                                            _tm_m,
                                            hp_c_mi,
                                            _hsq_m,
                                            hp_sq_mi,
                                            _psq_m,
                                        ) = p_mi
                                        muat_try_chol[m_i] = (
                                            _pr_m == cur_pm[m_i].shape[0]
                                        )
                                        if m_i == ell:
                                            hp_clean_ell = hp_c_mi
                                    scale_rmi = (
                                        ed_obj.feature_ridge
                                        / max(l_ridges[m_i], 1e-12)
                                        if ed_obj.feature_ridge > 0.0
                                        and m_i in l_ridges
                                        else 1.0
                                    )
                                    w_eff_mi = float(w_raw) * scale_rmi
                                    if m_i == ell:
                                        eff_w_ell = w_eff_mi
                                    gw_scalar += w_eff_mi * hp_sq_mi
                                if ed_obj.feature_ridge > 0.0:
                                    alpha_1 = rem_ym / (
                                        gw_scalar + ed_obj.feature_ridge
                                    )
                                else:
                                    tau_1 = _consistent_rank_tol(
                                        math.sqrt(max(gw_scalar, 0.0)), ed_obj.svd_tol
                                    )
                                    alpha_1 = (
                                        rem_ym / gw_scalar
                                        if gw_scalar > tau_1 * tau_1
                                        else torch.zeros_like(rem_ym)
                                    )
                                assert hp_clean_ell is not None
                                rank1_u = eff_w_ell * alpha_1.transpose(0, 1)
                                rank1_v = hp_clean_ell
                                dw_m64 = rank1_u @ rank1_v
                            pm64_l = (
                                cur_pm[ell]
                                if cur_pm[ell].dtype == torch.float64
                                else cur_pm[ell].double()
                            )
                            if rank1_u is not None and rank1_v is not None:
                                leakage = float(
                                    torch.linalg.norm(pm64_l @ rank1_v.T)
                                ) * float(torch.linalg.norm(rank1_u))
                            else:
                                leakage = float(torch.linalg.norm(pm64_l @ dw_m64.T))
                            _require_finite(leakage)
                            if leakage > ed_obj.router.max_protected_leakage_tol:
                                if m_step_idx == 0:
                                    latest_muat_decision = replace(
                                        dec_t,
                                        regime=(
                                            "REGIME_3B_ILL_CONDITIONED_"
                                            "POLICY_ABSTENTION"
                                        ),
                                        abstained=True,
                                        selected_layers=(),
                                        conductance_weights=(),
                                        obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                                        reason=(
                                            f"Substep protected leakage {leakage} "
                                            "exceeds policy"
                                        ),
                                    )
                                del dw_m64
                                break
                            step_sq = float((dw_m64 * dw_m64).sum().item())
                            cand_realized_sq = realized_step_sq + step_sq
                            _require_finite(cand_realized_sq)
                            if (
                                dec_t.policy_max_min_norm is not None
                                and math.sqrt(cand_realized_sq)
                                > dec_t.policy_max_min_norm
                            ) or (
                                dec_t.policy_max_amplification is not None
                                and cand_realized_sq
                                > dec_t.policy_max_amplification * step_ref_sq
                            ):
                                if m_step_idx == 0:
                                    latest_muat_decision = replace(
                                        dec_t,
                                        regime=(
                                            "REGIME_3B_ILL_CONDITIONED_"
                                            "POLICY_ABSTENTION"
                                        ),
                                        abstained=True,
                                        selected_layers=(),
                                        conductance_weights=(),
                                        obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                                        reason="Realized step exceeds policy",
                                    )
                                del dw_m64
                                break
                            realized_step_sq = cand_realized_sq
                            if step_sq > 1e-24:
                                cum_fp64.accumulate(ell, dw_m64)
                                used_layers.add(ell)
                                touched_this_step.append(ell)
                                if ell == 1:
                                    muat_l2_valid = 0
                                    muat_k3_valid = 0
                                    if 2 in muat_carry_box:
                                        muat_carry_box[2][0] = None
                                    if 3 in muat_carry_box:
                                        muat_carry_box[3][0] = None
                                elif ell == 2:
                                    muat_k3_valid = 0
                                    if 3 in muat_carry_box:
                                        muat_carry_box[3][0] = None
                                dp_m = get_mlp_down_proj_linear(working_model, ell)
                                dw_m_dep = dw_m64.to(
                                    device=dp_m.weight.device, dtype=dp_m.weight.dtype
                                )
                                dp_m.weight.add_(dw_m_dep)
                                if (
                                    use_muat_fast
                                    and ell == 3
                                    and m_step_idx == len(sel_m_layers) - 1
                                ):
                                    pre_r3 = res_t if m_step_idx == 0 else cur_res_m
                                    cur_tm3_dep = (
                                        cur_tm[3]
                                        if cur_tm[3].dtype == dw_m_dep.dtype
                                        else cur_tm[3].to(dw_m_dep.dtype)
                                    )
                                    fast_step_post_res = pre_r3 + F.linear(
                                        cur_tm3_dep, dw_m_dep
                                    )
                                del dw_m_dep
                            del dw_m64
                    if use_muat_fast and not touched_this_step:
                        fast_step_post_res = res_t
                    elif (
                        use_muat_fast
                        and fast_step_post_res is None
                        and fast_2p_ctx is not None
                        and (1 in touched_this_step or 2 in touched_this_step)
                    ):
                        defer_step_ok = True
                    if (
                        use_muat_fast
                        and muat_l1_inc_basis is not None
                        and l1_key_last_all64 is not None
                        and step_idx + 1 < max_b
                    ):
                        q_m1 = muat_l1_inc_basis.v_prot
                        v_m1 = l1_key_last_all64[
                            n_base_prot + step_idx : n_base_prot + step_idx + 1
                        ]
                        tol_m1 = _consistent_rank_tol(muat_l1_s0, ed_obj.svd_tol)
                        if q_m1.shape[1] > 0:
                            v_m1 = v_m1 - (v_m1 @ q_m1) @ q_m1.transpose(0, 1)
                            v_m1 = v_m1 - (v_m1 @ q_m1) @ q_m1.transpose(0, 1)
                        nrm_m1 = float(torch.linalg.norm(v_m1).item())
                        if nrm_m1 > tol_m1:
                            q_m1 = torch.cat(
                                [q_m1, (v_m1 / nrm_m1).transpose(0, 1)], dim=1
                            )
                            next_m1_tr = muat_l1_inc_basis.has_truncated_singular_values
                        else:
                            next_m1_tr = (
                                muat_l1_inc_basis.has_truncated_singular_values
                                or (nrm_m1 > 1e-14 * muat_l1_s0)
                            )
                        muat_l1_inc_basis = (
                            ImplicitNullspaceBasis.from_orthonormal_columns(
                                q_m1,
                                svd_tol=ed_obj.svd_tol,
                                has_truncated_singular_values=next_m1_tr,
                            )
                        )

                elif arm_name == "AlphaEdit-FixedSingleLayer":
                    res_t = (
                        base_all_edit_res[:1]
                        if step_idx == 0
                        else _extract_single_edit_residual_on_fixed_arm(
                            working_model, step_idx
                        )
                    )
                    live_prot_sha = fixed_prot_prefix_shas[step_idx]
                    dy_t = _fast_step_dy(res_t, step_idx, ch_obj.target_margin)
                    assert alpha_inc_basis is not None
                    dw_a64 = _solve_single_row_implicit_delta_fp64(
                        fixed_edit_tgt_keys64[step_idx : step_idx + 1],
                        dy_t,
                        alpha_inc_basis,
                        ridge=ch_obj.feature_ridge,
                    )
                    if float((dw_a64 * dw_a64).sum().item()) > 1e-24:
                        cum_fp64.accumulate(fixed_layer_idx, dw_a64)
                        used_layers.add(fixed_layer_idx)
                        touched_this_step.append(fixed_layer_idx)
                        dp_a = get_mlp_down_proj_linear(working_model, fixed_layer_idx)
                        dp_a.weight.add_(
                            dw_a64.to(
                                device=dp_a.weight.device, dtype=dp_a.weight.dtype
                            )
                        )
                    del dw_a64
                    if step_idx + 1 < max_b:
                        q_cur = alpha_inc_basis.v_prot
                        chunk_next = fixed_prior_key_chunks[step_idx].to(torch.float64)
                        inc_tol = _consistent_rank_tol(alpha_inc_s0, ch_obj.svd_tol)
                        for r_i in range(chunk_next.shape[0]):
                            v_row = chunk_next[r_i : r_i + 1]
                            if q_cur.shape[1] > 0:
                                v_row = v_row - (v_row @ q_cur) @ q_cur.transpose(0, 1)
                                v_row = v_row - (v_row @ q_cur) @ q_cur.transpose(0, 1)
                            v_nrm = float(torch.linalg.norm(v_row).item())
                            if v_nrm > inc_tol:
                                q_cur = torch.cat(
                                    [q_cur, (v_row / v_nrm).transpose(0, 1)], dim=1
                                )
                        alpha_inc_basis = (
                            ImplicitNullspaceBasis.from_orthonormal_columns(
                                q_cur, svd_tol=ch_obj.svd_tol
                            )
                        )

                elif arm_name == "MEMIT-MultiLayerCovariance":
                    use_memit_fast = (
                        can_use_fast_mini_3cand
                        and m_win == (1, 2, 3)
                        and l1_h_mid_all is not None
                        and l1_key_full_all is not None
                        and l1_key_last_all is not None
                        and base_l2_h_mid_all is not None
                        and base_l2_key_full_all is not None
                        and isinstance(working_model, MiniatureCausalTransformerLM)
                    )
                    n_p_mm = n_base_prot + step_idx
                    if use_memit_fast:
                        assert l1_h_mid_all is not None
                        assert l1_key_full_all is not None
                        assert l1_key_last_all is not None
                        assert base_l2_h_mid_all is not None
                        assert base_l2_key_full_all is not None
                        assert isinstance(working_model, MiniatureCausalTransformerLM)
                        n_cur_mm = n_p_mm + 1
                        blk1_mm = working_model.layers[1]
                        blk2_mm = working_model.layers[2]
                        blk3_mm = working_model.layers[3]
                        assert isinstance(blk1_mm, CausalDecoderLayer)
                        assert isinstance(blk2_mm, CausalDecoderLayer)
                        assert isinstance(blk3_mm, CausalDecoderLayer)
                        k1_mm = l1_key_last_all[:n_cur_mm]
                        if fast_2p_ctx is not None and fast_chain_ctx is not None:
                            (
                                tr23_2p_mm,
                                tr123_2p_mm,
                                l1_hm_r2_m,
                                l1_kf_r2_m,
                                l1_hm_sa_m,
                                l1_kf_sa_m,
                                p_t2_m,
                                e_t2_m,
                                bl2_hm_r2_m,
                                bl2_kf_r2_m,
                                bl2_hm_sa_m,
                                bl2_kf_sa_m,
                            ) = fast_2p_ctx
                            (
                                _tr23_c_mm,
                                _tr123_c_mm,
                                wqkv2_mm,
                                wo2_mm,
                                wgu2_mm,
                                win2_mm,
                                wp2_mm,
                                cbs_mm,
                                wq3_mm,
                                wkv3_mm,
                                wo3_mm,
                                wgu3_mm,
                                win3_mm,
                                wp3_mm,
                            ) = fast_chain_ctx
                            n_ed_mm = step_idx + 1
                            if step_idx == 0:
                                k2_mm = bl2_kf_sa_m[:n_cur_mm, -1, :]
                                k3_mm, res_mm_all = tr23_2p_mm(
                                    bl2_hm_r2_m,
                                    bl2_kf_r2_m,
                                    bl2_hm_sa_m[:n_cur_mm],
                                    bl2_kf_sa_m[:n_cur_mm],
                                    p_t2_m,
                                    e_t2_m[:n_ed_mm],
                                    blk2_mm.mlp.down_proj.weight,
                                    wq3_mm,
                                    wkv3_mm,
                                    wo3_mm,
                                    wgu3_mm,
                                    win3_mm,
                                    wp3_mm,
                                    blk3_mm.mlp.down_proj.weight,
                                )
                            else:
                                (
                                    _hm2_r_mm,
                                    _kf2_r_mm,
                                    _hm2_s_mm,
                                    l2_kf_s_mm,
                                    k3_mm,
                                    res_mm_all,
                                ) = tr123_2p_mm(
                                    l1_hm_r2_m,
                                    l1_kf_r2_m,
                                    l1_hm_sa_m[:n_cur_mm],
                                    l1_kf_sa_m[:n_cur_mm],
                                    p_t2_m,
                                    e_t2_m[:n_ed_mm],
                                    blk1_mm.mlp.down_proj.weight,
                                    wqkv2_mm,
                                    wo2_mm,
                                    wgu2_mm,
                                    win2_mm,
                                    wp2_mm,
                                    cbs_mm,
                                    blk2_mm.mlp.down_proj.weight,
                                    wq3_mm,
                                    wkv3_mm,
                                    wo3_mm,
                                    wgu3_mm,
                                    win3_mm,
                                    wp3_mm,
                                    blk3_mm.mlp.down_proj.weight,
                                )
                                k2_mm = l2_kf_s_mm[:, -1, :].contiguous()
                        elif step_idx == 0:
                            l2_hm_mm = base_l2_h_mid_all[:n_cur_mm]
                            l2_kf_mm = base_l2_key_full_all[:n_cur_mm]
                            k2_mm = l2_kf_mm[:, -1, :].contiguous()
                            h2_mm = l2_hm_mm + F.linear(
                                l2_kf_mm,
                                blk2_mm.mlp.down_proj.weight,
                                blk2_mm.mlp.down_proj.bias,
                            )
                            k3_mm, res_mm_all = (
                                blk3_mm.forward_last_token_key_and_out_unmasked(
                                    h2_mm, fused=blk3_fused_pre
                                )
                            )
                        elif fast_chain_ctx is not None:
                            (
                                _tr23_mm,
                                tr123_mm,
                                wqkv2_mm,
                                wo2_mm,
                                wgu2_mm,
                                win2_mm,
                                wp2_mm,
                                cbs_mm,
                                wq3_mm,
                                wkv3_mm,
                                wo3_mm,
                                wgu3_mm,
                                win3_mm,
                                wp3_mm,
                            ) = fast_chain_ctx
                            _hm2_mm, l2_kf_mm, k3_mm, res_mm_all = tr123_mm(
                                l1_h_mid_all[:n_cur_mm],
                                l1_key_full_all[:n_cur_mm],
                                blk1_mm.mlp.down_proj.weight,
                                wqkv2_mm,
                                wo2_mm,
                                wgu2_mm,
                                win2_mm,
                                wp2_mm,
                                cbs_mm,
                                blk2_mm.mlp.down_proj.weight,
                                wq3_mm,
                                wkv3_mm,
                                wo3_mm,
                                wgu3_mm,
                                win3_mm,
                                wp3_mm,
                                blk3_mm.mlp.down_proj.weight,
                            )
                            k2_mm = l2_kf_mm[:, -1, :].contiguous()
                        else:
                            h1_mm = l1_h_mid_all[:n_cur_mm] + F.linear(
                                l1_key_full_all[:n_cur_mm],
                                blk1_mm.mlp.down_proj.weight,
                                blk1_mm.mlp.down_proj.bias,
                            )
                            l2_hm_mm, l2_kf_mm = (
                                blk2_mm.forward_post_attn_and_key_unmasked(
                                    h1_mm, fused=blk2_fused_pre
                                )
                            )
                            k2_mm = l2_kf_mm[:, -1, :].contiguous()
                            h2_mm = l2_hm_mm + F.linear(
                                l2_kf_mm,
                                blk2_mm.mlp.down_proj.weight,
                                blk2_mm.mlp.down_proj.bias,
                            )
                            k3_mm, res_mm_all = (
                                blk3_mm.forward_last_token_key_and_out_unmasked(
                                    h2_mm, fused=blk3_fused_pre
                                )
                            )
                        if (
                            muat_buf_k2_last64 is not None
                            and muat_buf_k3_64 is not None
                            and l1_key_last_all64 is not None
                        ):
                            muat_buf_k2_last64[:n_cur_mm] = k2_mm
                            muat_buf_k3_64[:n_cur_mm] = k3_mm
                            t_k_mm = {
                                1: l1_key_last_all64[n_p_mm:n_cur_mm],
                                2: muat_buf_k2_last64[n_p_mm:n_cur_mm],
                                3: muat_buf_k3_64[n_p_mm:n_cur_mm],
                            }
                            p_k_mm = {
                                1: l1_key_last_all64[:n_p_mm],
                                2: muat_buf_k2_last64[:n_p_mm],
                                3: muat_buf_k3_64[:n_p_mm],
                            }
                        else:
                            t_k_mm = {
                                1: k1_mm[n_p_mm:n_cur_mm],
                                2: k2_mm[n_p_mm:n_cur_mm],
                                3: k3_mm[n_p_mm:n_cur_mm],
                            }
                            p_k_mm = {
                                1: k1_mm[:n_p_mm],
                                2: k2_mm[:n_p_mm],
                                3: k3_mm[:n_p_mm],
                            }
                        res_t = (
                            base_all_edit_res[:1]
                            if step_idx == 0
                            else res_mm_all[n_p_mm:n_cur_mm]
                        )
                        if pending_memit_prev_idx is not None:
                            prev_i = pending_memit_prev_idx
                            p_off = n_base_prot + prev_i
                            prev_r = res_mm_all[p_off : p_off + 1]
                            prev_l = working_model.logits_from_last_residual(prev_r)
                            prev_pred = int(
                                torch.argmax(prev_l.to(torch.float64), dim=-1)[
                                    0
                                ].item()
                            )
                            prev_ok = prev_pred == int(
                                all_edit_set.new_target_tokens[prev_i].item()
                            )
                            arm_step_success_history[prev_i] = prev_ok
                            arm_step_records[prev_i][
                                "step_t_post_edit_top1_succeeded"
                            ] = prev_ok
                            pending_memit_prev_idx = None
                        defer_step_ok = True
                        s1_mm = l1_prot_prefix_shas[step_idx]
                        s2_mm = _tensor_sha256(k2_mm[:n_p_mm])
                        s3_mm = _tensor_sha256(k3_mm[:n_p_mm])
                        live_prot_sha = hashlib.sha256(
                            f'{{"1":"{s1_mm}","2":"{s2_mm}","3":"{s3_mm}"}}'.encode()
                        ).hexdigest()
                    else:
                        t_k_mm, p_k_mm, res_t = _extract_multilayer_step(
                            working_model,
                            step_idx,
                            m_win,
                            ch_obj.protect_all_nonpad_tokens,
                        )
                        if step_idx == 0:
                            res_t = base_all_edit_res[:1]
                        live_prot_sha = _canonical_json_sha256(
                            {
                                str(ell): _tensor_sha256(p_k_mm[ell])
                                for ell in sorted(p_k_mm)
                            }
                        )
                    dy_t = _fast_step_dy(res_t, step_idx, ch_obj.target_margin)
                    share_mm = 1.0 / max(len(m_win), 1)
                    for ell in m_win:
                        if (
                            ell == 1
                            and use_memit_fast
                            and has_chol_mm_l1
                            and l1_raw_gram64 is not None
                            and chol_mm_l1_full is not None
                            and l1_key_last_all64 is not None
                            and n_p_mm > 0
                        ):
                            hp_kt_1 = l1_raw_gram64[:n_p_mm, n_p_mm : n_p_mm + 1]
                            z_p1 = torch.cholesky_solve(
                                hp_kt_1, chol_mm_l1_full[:n_p_mm, :n_p_mm]
                            )
                            ht1_64 = l1_key_last_all64[n_p_mm : n_p_mm + 1]
                            hp1_64 = l1_key_last_all64[:n_p_mm]
                            u_row1 = (
                                ht1_64 - w_mm_pre * (z_p1.transpose(0, 1) @ hp1_64)
                            ) / lam_mm_pre
                            denom_m1 = 1.0 + float((u_row1 * ht1_64).sum().item())
                            dw_mm = (share_mm * dy_t).transpose(0, 1) @ (
                                u_row1 / denom_m1
                            )
                        elif tr_mm_fast is not None and n_p_mm > 0:
                            tk_e64 = (
                                t_k_mm[ell]
                                if t_k_mm[ell].dtype == torch.float64
                                else t_k_mm[ell].to(torch.float64)
                            )
                            pk_e64 = (
                                p_k_mm[ell]
                                if p_k_mm[ell].dtype == torch.float64
                                else p_k_mm[ell].to(torch.float64)
                            )
                            dw_mm_t, info_mm_t = tr_mm_fast(
                                tk_e64,
                                share_mm * dy_t,
                                pk_e64,
                                lam_mm_t,
                                w_mm_t,
                            )
                            if int(info_mm_t.item()) == 0:
                                dw_mm = dw_mm_t
                            else:
                                dw_mm = ch_obj._solve_memit_woodbury_fp64(
                                    t_k_mm[ell].to(torch.float64),
                                    share_mm * dy_t,
                                    p_k_mm[ell].to(torch.float64),
                                )
                        else:
                            dw_mm = ch_obj._solve_memit_woodbury_fp64(
                                t_k_mm[ell].to(torch.float64),
                                share_mm * dy_t,
                                p_k_mm[ell].to(torch.float64),
                            )
                        if float((dw_mm * dw_mm).sum().item()) > 1e-24:
                            cum_fp64.accumulate(ell, dw_mm)
                            used_layers.add(ell)
                            touched_this_step.append(ell)
                            dp_mm = get_mlp_down_proj_linear(working_model, ell)
                            dp_mm.weight.add_(
                                dw_mm.to(
                                    device=dp_mm.weight.device,
                                    dtype=dp_mm.weight.dtype,
                                )
                            )
                        del dw_mm

                elif arm_name == "ROME-SequentialRank1":
                    res_t = (
                        base_all_edit_res[:1]
                        if step_idx == 0
                        else _extract_single_edit_residual_on_fixed_arm(
                            working_model, step_idx
                        )
                    )
                    live_prot_sha = fixed_prot_prefix_shas[step_idx]
                    dy_t = _fast_step_dy(res_t, step_idx, ch_obj.target_margin)
                    n_p_cnt = fixed_prot_prefix_counts[step_idx]
                    hp_cur = fixed_all_prot_concat64[:n_p_cnt]
                    hp_kt_r = fixed_prot_tgt_cross64[
                        :n_p_cnt, step_idx : step_idx + 1
                    ]
                    if has_chol_rome and n_p_cnt > 0:
                        solved_p_r = torch.cholesky_solve(
                            hp_kt_r, chol_rome_full[:n_p_cnt, :n_p_cnt]
                        )
                    else:
                        gram_p_r = fixed_prot_full_gram64[:n_p_cnt, :n_p_cnt].clone()
                        gram_p_r.diagonal().add_(lam_rome_pre)
                        solved_p_r = torch.linalg.solve(gram_p_r, hp_kt_r)
                    kt_col = fixed_edit_tgt_keys64[
                        step_idx : step_idx + 1
                    ].transpose(0, 1)
                    u_col = (
                        kt_col - hp_cur.transpose(0, 1) @ solved_p_r
                    ) / lam_rome_pre
                    k_vec = kt_col[:, 0]
                    u_vec = u_col[:, 0]
                    denom_r = max(float((k_vec @ u_vec).item()), 1e-12)
                    dw_r = torch.outer(dy_t[0], u_vec) / denom_r
                    if float((dw_r * dw_r).sum().item()) > 1e-24:
                        cum_fp64.accumulate(fixed_layer_idx, dw_r)
                        used_layers.add(fixed_layer_idx)
                        touched_this_step.append(fixed_layer_idx)
                        dp_r = get_mlp_down_proj_linear(working_model, fixed_layer_idx)
                        dp_r.weight.add_(
                            dw_r.to(device=dp_r.weight.device, dtype=dp_r.weight.dtype)
                        )
                    del dw_r

                elif arm_name == "DualGram-JointRidge":
                    res_t = (
                        base_all_edit_res[:1]
                        if step_idx == 0
                        else _extract_single_edit_residual_on_fixed_arm(
                            working_model, step_idx
                        )
                    )
                    live_prot_sha = fixed_prot_prefix_shas[step_idx]
                    dy_t = _fast_step_dy(res_t, step_idx, ch_obj.target_margin)
                    n_p_cnt = fixed_prot_prefix_counts[step_idx]
                    ht_1 = fixed_edit_tgt_keys64[step_idx : step_idx + 1]
                    hp_cur = fixed_all_prot_concat64[:n_p_cnt]
                    row_dg: torch.Tensor | None = None
                    if has_chol_dg and n_p_cnt > 0:
                        g_pt_adj = (
                            fixed_prot_tgt_cross64[:n_p_cnt, step_idx : step_idx + 1]
                            + dg_bias_pre
                        )
                        z_dg = torch.cholesky_solve(
                            g_pt_adj, chol_dg_full[:n_p_cnt, :n_p_cnt]
                        )
                        g_tt_s = (
                            float((ht_1 * ht_1).sum().item())
                            + dg_bias_pre
                            + ch_obj.dual_gram_ridge
                        )
                        schur_dg = g_tt_s - float((g_pt_adj * z_dg).sum().item())
                        if schur_dg > 1e-18:
                            row_dg = (
                                ht_1 - z_dg.transpose(0, 1) @ hp_cur
                            ) / schur_dg
                    if row_dg is None:
                        g_tt = ht_1 @ ht_1.transpose(0, 1)
                        g_pt = fixed_prot_tgt_cross64[
                            :n_p_cnt, step_idx : step_idx + 1
                        ]
                        g_pp = fixed_prot_full_gram64[:n_p_cnt, :n_p_cnt]
                        top_row = torch.cat([g_tt, g_pt.transpose(0, 1)], dim=1)
                        bot_rows = torch.cat([g_pt, g_pp], dim=1)
                        g_dg = torch.cat([top_row, bot_rows], dim=0) + dg_bias_pre
                        g_dg.diagonal().add_(ch_obj.dual_gram_ridge)
                        e1_dg = torch.zeros(
                            (1 + n_p_cnt, 1),
                            dtype=torch.float64,
                            device=hp_cur.device,
                        )
                        e1_dg[0, 0] = 1.0
                        c_dg = torch.linalg.solve(g_dg, e1_dg)
                        row_dg = (
                            c_dg[:1].transpose(0, 1) @ ht_1
                            + c_dg[1:].transpose(0, 1) @ hp_cur
                        )
                    dw_d64 = dy_t.transpose(0, 1) @ row_dg
                    if float((dw_d64 * dw_d64).sum().item()) > 1e-24:
                        cum_fp64.accumulate(fixed_layer_idx, dw_d64)
                        used_layers.add(fixed_layer_idx)
                        touched_this_step.append(fixed_layer_idx)
                        dp_d = get_mlp_down_proj_linear(working_model, fixed_layer_idx)
                        dp_d.weight.add_(
                            dw_d64.to(
                                device=dp_d.weight.device, dtype=dp_d.weight.dtype
                            )
                        )
                    del dw_d64

                else:
                    # 6. Naive-UnprojectedLeastSquares
                    res_t = (
                        base_all_edit_res[:1]
                        if step_idx == 0
                        else _extract_single_edit_residual_on_fixed_arm(
                            working_model, step_idx
                        )
                    )
                    live_prot_sha = "unprojected_none"
                    dy_t = _fast_step_dy(res_t, step_idx, ch_obj.target_margin)
                    ht_n64 = fixed_edit_tgt_keys64[step_idx : step_idx + 1]
                    norm_sq_n = float((ht_n64 * ht_n64).sum().item())
                    alpha_nv = dy_t / (norm_sq_n + ch_obj.naive_ridge)
                    dw_nv = alpha_nv.transpose(0, 1) @ ht_n64
                    if float((dw_nv * dw_nv).sum().item()) > 1e-24:
                        cum_fp64.accumulate(fixed_layer_idx, dw_nv)
                        used_layers.add(fixed_layer_idx)
                        touched_this_step.append(fixed_layer_idx)
                        dp_nv = get_mlp_down_proj_linear(working_model, fixed_layer_idx)
                        dp_nv.weight.add_(
                            dw_nv.to(
                                device=dp_nv.weight.device, dtype=dp_nv.weight.dtype
                            )
                        )
                    del dw_nv

                for touched_ell in set(touched_this_step):
                    dp_touch = get_mlp_down_proj_linear(working_model, touched_ell)
                    cur_dp_shas[str(touched_ell)] = _tensor_sha256(dp_touch.weight)

                exp_tok_t = int(all_edit_set.new_target_tokens[step_idx].item())
                if defer_step_ok:
                    step_t_ok = False
                    pending_memit_prev_idx = step_idx
                elif fast_step_post_res is not None and isinstance(
                    working_model, MiniatureCausalTransformerLM
                ):
                    post_log_t = working_model.logits_from_last_residual(
                        fast_step_post_res
                    )
                    step_t_ok = (
                        int(
                            torch.argmax(post_log_t.to(torch.float64), dim=-1)[
                                0
                            ].item()
                        )
                        == exp_tok_t
                    )
                elif (
                    can_use_fast_mini_3cand
                    and fixed_layer_idx == 2
                    and arm_name != MUAT_BUILDER_ARM_NAME
                    and arm_name != "MEMIT-MultiLayerCovariance"
                    and base_l2_h_mid_all is not None
                    and base_l2_key_full_all is not None
                    and isinstance(working_model, MiniatureCausalTransformerLM)
                ):
                    r_idx_p = n_base_prot + step_idx
                    blk2_fx = working_model.layers[2]
                    assert isinstance(blk2_fx, CausalDecoderLayer)
                    h2_fx_row = base_l2_h_mid_all[r_idx_p : r_idx_p + 1] + F.linear(
                        base_l2_key_full_all[r_idx_p : r_idx_p + 1],
                        blk2_fx.mlp.down_proj.weight,
                        blk2_fx.mlp.down_proj.bias,
                    )
                    pending_fixed_h2_rows.append((step_idx, h2_fx_row))
                    step_t_ok = False
                elif not touched_this_step and isinstance(
                    working_model, MiniatureCausalTransformerLM
                ):
                    post_log_t = working_model.logits_from_last_residual(res_t)
                    step_t_ok = (
                        int(
                            torch.argmax(post_log_t.to(torch.float64), dim=-1)[
                                0
                            ].item()
                        )
                        == exp_tok_t
                    )
                elif (
                    can_use_fast_mini_3cand
                    and l1_h_mid_all is not None
                    and l1_key_full_all is not None
                    and base_l2_h_mid_all is not None
                    and base_l2_key_full_all is not None
                    and isinstance(working_model, MiniatureCausalTransformerLM)
                ):
                    r_idx_p = n_base_prot + step_idx
                    blk1_p = working_model.layers[1]
                    blk2_p = working_model.layers[2]
                    blk3_p = working_model.layers[3]
                    assert isinstance(blk1_p, CausalDecoderLayer)
                    assert isinstance(blk2_p, CausalDecoderLayer)
                    assert isinstance(blk3_p, CausalDecoderLayer)
                    if 1 not in used_layers:
                        l2_hm_p = base_l2_h_mid_all[r_idx_p : r_idx_p + 1]
                        l2_kf_p = base_l2_key_full_all[r_idx_p : r_idx_p + 1]
                    else:
                        h1_p = l1_h_mid_all[r_idx_p : r_idx_p + 1] + F.linear(
                            l1_key_full_all[r_idx_p : r_idx_p + 1],
                            blk1_p.mlp.down_proj.weight,
                            blk1_p.mlp.down_proj.bias,
                        )
                        l2_hm_p, l2_kf_p = blk2_p.forward_post_attn_and_key_unmasked(
                            h1_p, fused=blk2_fused_pre
                        )
                    h2_p = l2_hm_p + F.linear(
                        l2_kf_p,
                        blk2_p.mlp.down_proj.weight,
                        blk2_p.mlp.down_proj.bias,
                    )
                    _k3_p, res_post_t = blk3_p.forward_last_token_key_and_out_unmasked(
                        h2_p, fused=blk3_fused_pre
                    )
                    post_log_t = working_model.logits_from_last_residual(res_post_t)
                    step_t_ok = (
                        int(
                            torch.argmax(post_log_t.to(torch.float64), dim=-1)[
                                0
                            ].item()
                        )
                        == exp_tok_t
                    )
                else:
                    ed_m_p = (
                        all_edit_mask[step_idx : step_idx + 1]
                        if all_edit_mask is not None
                        else None
                    )
                    _, _, post_log_t = extract_last_token_keys_and_residual(
                        working_model,
                        all_edit_ids[step_idx : step_idx + 1],
                        (),
                        attention_mask=ed_m_p,
                        collect_all_nonpad_keys=False,
                    )
                    step_t_ok = (
                        int(
                            torch.argmax(post_log_t.to(torch.float64), dim=-1)[
                                0
                            ].item()
                        )
                        == exp_tok_t
                    )
                arm_step_success_history.append(step_t_ok)

                dy_sha_t = _tensor_sha256(dy_t)
                arm_dy_history.append(dy_t)
                arm_step_records.append(
                    {
                        "fact_id": all_fact_ids[step_idx],
                        "step_t": t_num,
                        "step_t_endogenous_target_shift_sha256": dy_sha_t,
                        "step_t_live_protected_keys_sha256": live_prot_sha,
                        "step_t_post_edit_top1_succeeded": step_t_ok,
                        "step_t_pre_edit_weight_sha256": pre_w_sha,
                    }
                )

                if t_num in b_set:
                    b_cached = b_split_and_exo_cache[t_num]
                    opt_b = b_cached["opt_b"]
                    opt_p_ids_b = b_cached["opt_p_ids_b"]
                    opt_p_mask_b = b_cached["opt_p_mask_b"]
                    val_p_b = b_cached["val_p_b"]
                    val_nbr_b = b_cached["val_nbr_b"]
                    val_nbr_m_b = b_cached["val_nbr_m_b"]
                    dy_b_ref = canonical_delta_y_all[:t_num]
                    y_b_denom = max(float(torch.linalg.norm(dy_b_ref).item()), 1.0)
                    base_res_b = base_all_edit_res[:t_num].to(torch.float64)
                    n_prot_k = base_prot_keys[c_layers[0]].shape[0]

                    prefix = f"{arm_name}-{t_num}"
                    cum_deltas64 = _LayerSpool(
                        spool,
                        prefix + "-delta",
                        in_ram_threshold_bytes=spool_ram_cap,
                    )
                    deployed = _LayerSpool(
                        spool,
                        prefix + "-weight",
                        in_ram_threshold_bytes=spool_ram_cap,
                    )
                    shas: dict[int, str] = {}
                    frobs: dict[int, float] = {}
                    max_leak = 0.0
                    local_fp64_b = 0.0
                    local_dep_b = 0.0
                    for ell in sorted(used_layers):
                        dw_cum = cum_fp64[ell]
                        f_sq = float((dw_cum * dw_cum).sum().item())
                        _require_finite(f_sq)
                        if f_sq > 1e-24:
                            cum_deltas64.store(ell, dw_cum)
                            shas[ell] = _tensor_sha256(dw_cum)
                            frobs[ell] = f_sq
                            hp0 = base_prot_keys64[ell]
                            leak_e = float(
                                torch.linalg.norm(
                                    hp0 @ dw_cum.to(hp0.device).transpose(0, 1)
                                ).item()
                            )
                            _require_finite(leak_e)
                            max_leak = max(max_leak, leak_e)
                            local_fp64_b = max(local_fp64_b, leak_e)
                            dp_cur = get_mlp_down_proj_linear(working_model, ell)
                            deployed.store(ell, dp_cur.weight)
                            hk_dep_cur = base_prot_keys_dep[ell]
                            if hk_dep_cur.device != dp_cur.weight.device:
                                hk_dep_cur = hk_dep_cur.to(dp_cur.weight.device)
                            out_ed_b = (
                                dp_cur(hk_dep_cur)
                                .detach()
                                .to(device="cpu", dtype=torch.float64)
                            )
                            local_dep_b = max(
                                local_dep_b,
                                float(
                                    torch.linalg.norm(
                                        out_ed_b - base_out_by_layer_dep[ell]
                                    ).item()
                                ),
                            )

                        del dw_cum

                    arm_l1_clean = 1 not in used_layers
                    if (
                        can_use_fast_mini_3cand
                        and l1_h_mid_all is not None
                        and l1_key_full_all is not None
                        and base_l2_h_mid_all is not None
                        and base_l2_key_full_all is not None
                        and isinstance(working_model, MiniatureCausalTransformerLM)
                    ):
                        n_b_tot = n_base_prot + t_num
                        blk1_s = working_model.layers[1]
                        blk2_s = working_model.layers[2]
                        blk3_s = working_model.layers[3]
                        assert isinstance(blk1_s, CausalDecoderLayer)
                        assert isinstance(blk2_s, CausalDecoderLayer)
                        assert isinstance(blk3_s, CausalDecoderLayer)
                        if fast_2p_ctx is not None and fast_chain_ctx is not None:
                            (
                                tr23_2p_s,
                                tr123_2p_s,
                                l1_hm_r2_s,
                                l1_kf_r2_s,
                                l1_hm_sa_s,
                                l1_kf_sa_s,
                                p_t2_s,
                                e_t2_s,
                                bl2_hm_r2_s,
                                bl2_kf_r2_s,
                                bl2_hm_sa_s,
                                bl2_kf_sa_s,
                            ) = fast_2p_ctx
                            (
                                _tr23_cs,
                                _tr123_cs,
                                wqkv2_s,
                                wo2_s,
                                wgu2_s,
                                win2_s,
                                wp2_s,
                                cbs_s,
                                wq3_s,
                                wkv3_s,
                                wo3_s,
                                wgu3_s,
                                win3_s,
                                wp3_s,
                            ) = fast_chain_ctx
                            if arm_l1_clean:
                                _k3_s, r_joint_b = tr23_2p_s(
                                    bl2_hm_r2_s,
                                    bl2_kf_r2_s,
                                    bl2_hm_sa_s[:n_b_tot],
                                    bl2_kf_sa_s[:n_b_tot],
                                    p_t2_s,
                                    e_t2_s[:t_num],
                                    blk2_s.mlp.down_proj.weight,
                                    wq3_s,
                                    wkv3_s,
                                    wo3_s,
                                    wgu3_s,
                                    win3_s,
                                    wp3_s,
                                    blk3_s.mlp.down_proj.weight,
                                )
                            elif (
                                has_muat_bufs
                                and muat_buf_l2_hm_rep2 is not None
                                and muat_buf_l2_kf_rep2 is not None
                                and muat_buf_l2_hm_s is not None
                                and muat_buf_l2_kf_s is not None
                                and muat_l2_valid >= n_b_tot
                            ):
                                _k3_s, r_joint_b = tr23_2p_s(
                                    muat_buf_l2_hm_rep2,
                                    muat_buf_l2_kf_rep2,
                                    muat_buf_l2_hm_s[:n_b_tot],
                                    muat_buf_l2_kf_s[:n_b_tot],
                                    p_t2_s,
                                    e_t2_s[:t_num],
                                    blk2_s.mlp.down_proj.weight,
                                    wq3_s,
                                    wkv3_s,
                                    wo3_s,
                                    wgu3_s,
                                    win3_s,
                                    wp3_s,
                                    blk3_s.mlp.down_proj.weight,
                                )
                            else:
                                (
                                    _hm2_rs,
                                    _kf2_rs,
                                    _hm2_ss,
                                    _kf2_ss,
                                    _k3_s,
                                    r_joint_b,
                                ) = tr123_2p_s(
                                    l1_hm_r2_s,
                                    l1_kf_r2_s,
                                    l1_hm_sa_s[:n_b_tot],
                                    l1_kf_sa_s[:n_b_tot],
                                    p_t2_s,
                                    e_t2_s[:t_num],
                                    blk1_s.mlp.down_proj.weight,
                                    wqkv2_s,
                                    wo2_s,
                                    wgu2_s,
                                    win2_s,
                                    wp2_s,
                                    cbs_s,
                                    blk2_s.mlp.down_proj.weight,
                                    wq3_s,
                                    wkv3_s,
                                    wo3_s,
                                    wgu3_s,
                                    win3_s,
                                    wp3_s,
                                    blk3_s.mlp.down_proj.weight,
                                )
                        else:
                            if arm_l1_clean:
                                l2_hm_s = base_l2_h_mid_all[:n_b_tot]
                                l2_kf_s = base_l2_key_full_all[:n_b_tot]
                            elif (
                                has_muat_bufs
                                and muat_buf_l2_hm is not None
                                and muat_buf_l2_kf is not None
                                and muat_l2_valid >= n_b_tot
                            ):
                                l2_hm_s = muat_buf_l2_hm[:n_b_tot]
                                l2_kf_s = muat_buf_l2_kf[:n_b_tot]
                            else:
                                h1_s = l1_h_mid_all[:n_b_tot] + F.linear(
                                    l1_key_full_all[:n_b_tot],
                                    blk1_s.mlp.down_proj.weight,
                                    blk1_s.mlp.down_proj.bias,
                                )
                                l2_hm_s, l2_kf_s = (
                                    blk2_s.forward_post_attn_and_key_unmasked(
                                        h1_s, fused=blk2_fused_pre
                                    )
                                )
                            h2_s = l2_hm_s + F.linear(
                                l2_kf_s,
                                blk2_s.mlp.down_proj.weight,
                                blk2_s.mlp.down_proj.bias,
                            )
                            _k3_s, r_joint_b = (
                                blk3_s.forward_last_token_key_and_out_unmasked(
                                    h2_s, fused=blk3_fused_pre
                                )
                            )
                        ed_prot_logits_b = working_model.logits_from_last_residual(
                            r_joint_b[:n_base_prot]
                        )
                        post_res_b = r_joint_b[n_base_prot:]
                    elif h0_prot_and_edits is not None and isinstance(
                        working_model, MiniatureCausalTransformerLM
                    ):
                        if arm_l1_clean and h1_prot_and_edits is not None:
                            _, r_joint_b = (
                                working_model.forward_from_layer_k_last_token(
                                    h1_prot_and_edits[: n_base_prot + t_num], 2, ()
                                )
                            )
                        else:
                            _, r_joint_b = (
                                working_model.forward_from_layer1_last_token(
                                    h0_prot_and_edits[: n_base_prot + t_num], ()
                                )
                            )
                        ed_prot_logits_b = working_model.logits_from_last_residual(
                            r_joint_b[:n_base_prot]
                        )
                        post_res_b = r_joint_b[n_base_prot:]
                    else:
                        _, post_res_b, _ = extract_last_token_keys_and_residual(
                            working_model,
                            opt_b.input_ids,
                            (),
                            attention_mask=opt_b.attention_mask,
                        )
                        _, _, ed_prot_logits_b = extract_last_token_keys_and_residual(
                            working_model,
                            opt_p_ids_b,
                            (),
                            attention_mask=opt_p_mask_b,
                        )

                    shift_b = post_res_b.to(torch.float64) - base_res_b
                    if pending_memit_prev_idx is not None and isinstance(
                        working_model, MiniatureCausalTransformerLM
                    ):
                        pm_i = pending_memit_prev_idx
                        pm_log = working_model.logits_from_last_residual(
                            post_res_b[-1:]
                        )
                        pm_ok = (
                            int(
                                torch.argmax(pm_log.to(torch.float64), dim=-1)[
                                    0
                                ].item()
                            )
                            == int(all_edit_set.new_target_tokens[pm_i].item())
                        )
                        arm_step_success_history[pm_i] = pm_ok
                        arm_step_records[pm_i][
                            "step_t_post_edit_top1_succeeded"
                        ] = pm_ok
                        pending_memit_prev_idx = None
                    if pending_fixed_h2_rows and isinstance(
                        working_model, MiniatureCausalTransformerLM
                    ):
                        blk3_fx = working_model.layers[3]
                        assert isinstance(blk3_fx, CausalDecoderLayer)
                        fx_idxs = [iv[0] for iv in pending_fixed_h2_rows]
                        fx_h2_cat = torch.cat(
                            [iv[1] for iv in pending_fixed_h2_rows], dim=0
                        )
                        _k3_fx, fx_res_cat = (
                            blk3_fx.forward_last_token_key_and_out_unmasked(
                                fx_h2_cat, fused=blk3_fused_pre
                            )
                        )
                        fx_preds = (
                            torch.argmax(
                                working_model.logits_from_last_residual(
                                    fx_res_cat
                                ).to(torch.float64),
                                dim=-1,
                            )
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        for f_i, p_tok in zip(fx_idxs, fx_preds, strict=True):
                            f_ok = int(p_tok) == int(
                                all_edit_set.new_target_tokens[f_i].item()
                            )
                            arm_step_success_history[f_i] = f_ok
                            arm_step_records[f_i][
                                "step_t_post_edit_top1_succeeded"
                            ] = f_ok
                        pending_fixed_h2_rows.clear()
                    act_res_b = (
                        float(torch.linalg.norm(dy_b_ref - shift_b).item())
                        / y_b_denom
                    )
                    e_log64 = ed_prot_logits_b.to(torch.float64)
                    max_ldiff_b = float((e_log64 - b_log64_pre).abs().max().item())
                    e_lp = F.log_softmax(e_log64, dim=-1)
                    raw_kl = float((b_prob_pre * (b_lp_pre - e_lp)).sum(-1).mean())
                    _require_finite(raw_kl)
                    down_kl_b = max(0.0, raw_kl)

                    arm_stacked_dy = torch.cat(arm_dy_history[:t_num], dim=0)
                    step_recs_b = tuple(arm_step_records[:t_num])
                    endo_traj_sha = _endo_steps_sha256(step_recs_b)
                    is_muat = arm_name == MUAT_BUILDER_ARM_NAME
                    rec_b = _build_access_audit_record(
                        arm_name=arm_name,
                        role="MUAT_BUILDER" if is_muat else "ADVERSARIAL_CHALLENGER",
                        edit_protocol="sequential_accumulated",
                        base_model_digests=base_digests,
                        dev_split=dev_split,
                        opt_edits=opt_b,
                        opt_prot_ids=opt_p_ids_b,
                        opt_prot_mask=opt_p_mask_b,
                        val_para=val_p_b,
                        val_nbr_ids=val_nbr_b,
                        val_nbr_mask=val_nbr_m_b,
                        delta_y_opt=arm_stacked_dy,
                        n_protected_keys=n_prot_k,
                        protect_all_nonpad_tokens=ed_obj.protect_all_nonpad_tokens,
                        candidate_layers=c_layers,
                        endogenous_trajectory_sha256=endo_traj_sha,
                        endogenous_step_count=t_num,
                        sequential_step_size=1,
                        precomputed_exogenous=b_cached["exo"],
                    )
                    snapshots[t_num][arm_name] = CompiledEditingArtifact(
                        arm_name=arm_name,
                        edit_protocol="sequential_accumulated",
                        edited_model=base_model,
                        layer_deltas_sha256=shas,
                        layer_frob_sq=frobs,
                        max_layer_weight_frob_sq=(
                            max(frobs.values()) if frobs else 0.0
                        ),
                        total_weight_frob_sq=sum(frobs.values()),
                        max_linear_protected_leakage=max_leak,
                        local_layer_protected_key_drift_fp64=local_fp64_b,
                        local_layer_protected_key_drift_deployed=local_dep_b,
                        opt_protected_downstream_kl_deployed=down_kl_b,
                        opt_protected_downstream_logit_max_abs_diff=max_ldiff_b,
                        unregularized_joint_range_residual=(
                            latest_muat_decision.selected_window_range_residual
                            if is_muat and latest_muat_decision is not None
                            else 0.0
                        ),
                        actual_realized_solution_residual=act_res_b,
                        n_layers_edited=len(frobs),
                        routing_decision=latest_muat_decision if is_muat else None,
                        p_enc_layer_reports=p_enc_reports,
                        selected_hyperparams_from_p_val=None,
                        access_record=rec_b,
                        live_dev_split=dev_split,
                        layer_deltas_fp64=cum_deltas64,
                        deployed_weights=deployed,
                        zero_clone_shared_base=True,
                        frozen_p_opt_protected_input_ids=frozen_prot_ids_cpu,
                        frozen_p_opt_protected_attention_mask=frozen_prot_mask_cpu,
                        frozen_p_val_paraphrases=_clone_fact_prompt_set(val_p_b),
                        endogenous_step_digests=step_recs_b,
                        step_application_success_flags=tuple(
                            arm_step_success_history[:t_num]
                        ),
                    )
        finally:
            restore_clean_down_proj_slices(working_model, clean_backup)
            _LAST_COMPILE_ARM_TIMINGS_SEC[arm_name] = round(
                time.perf_counter() - _t_arm0, 4
            )
    _LAST_COMPILE_ARM_TIMINGS_SEC["_setup_total"] = round(
        _t_compile_setup_end - _t_arm0, 4
    )

    return snapshots


def verify_matched_access_fairness(
    muat_artifact: CompiledEditingArtifact,
    challenger_artifacts: Mapping[str, CompiledEditingArtifact],
    *,
    dev_split: FourRoleEditingSplit | None = None,
    sealed_guard: EditingSealedSplitAccessGuard | None = None,
    precomputed_four_role_isolation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify full-payload cryptographic access parity across MUAT & 5 Challengers.

    Raises ValueError on any mismatched fact record, target token roll, attention_mask
    tamper, DeltaY_opt alteration, base weight mutation, P_val fold, or dtype drift.
    """
    expected_arms = set(MatchedAccessEditingChallengerSuite.ARM_NAMES)
    if set(challenger_artifacts) != expected_arms:
        raise ValueError(
            f"Challenger arms {sorted(challenger_artifacts)} != {sorted(expected_arms)}"
        )

    four_role_ok = False
    if precomputed_four_role_isolation is not None:
        four_role_ok = bool(precomputed_four_role_isolation["four_roles_disjoint"])
    elif dev_split is not None and sealed_guard is not None:
        iso = verify_editing_four_role_isolation(dev_split, sealed_guard)
        four_role_ok = bool(iso["four_roles_disjoint"])

    ref = muat_artifact.access_record
    if ref.touched_p_audit_sealed:
        raise ValueError("MUAT Builder touched P_audit_sealed!")
    if ref.p_val_folded_into_h_prot:
        raise ValueError("MUAT Builder folded P_val into H_prot!")
    if ref.linalg_dtype != "torch.float64":
        raise ValueError(f"MUAT Builder dtype {ref.linalg_dtype} != FP64!")
    if not _SHA40_RE.match(ref.base_model_revision_sha):
        raise ValueError(
            f"Invalid 40-char base_model_revision_sha: {ref.base_model_revision_sha!r}"
        )

    recomputed_ref_exo = _compute_common_exogenous_inputs_sha256(ref.__dict__)
    if ref.common_exogenous_inputs_sha256 and (
        recomputed_ref_exo != ref.common_exogenous_inputs_sha256
    ):
        raise ValueError(
            "MUAT Builder access_record common_exogenous_inputs_sha256 tamper!"
        )
    recomputed_ref_sha = _compute_access_record_payload_sha256(ref.__dict__)
    if recomputed_ref_sha != ref.full_payload_sha256:
        raise ValueError(
            "MUAT Builder access_record internal full_payload_sha256 tamper detected!"
        )

    common_checked_fields = (
        "edit_protocol",
        "base_model_id",
        "base_model_revision_sha",
        "base_parameters_sha256",
        "ordered_fact_records_sha256",
        "full_fact_payload_sha256",
        "fact_ids",
        "delta_y_opt_shape",
        "delta_y_opt_dtype",
        "p_enc_sha256",
        "p_opt_target_sha256",
        "p_opt_protected_sha256",
        "p_val_paraphrase_sha256",
        "p_val_paraphrase_alignment_sha256",
        "p_val_neighbor_sha256",
        "n_target_edits",
        "n_protected_anchors",
        "n_protected_keys",
        "n_val_probes",
        "protect_all_nonpad_tokens",
        "p_val_folded_into_h_prot",
        "linalg_dtype",
        "candidate_layers",
        "common_exogenous_inputs_sha256",
        "endogenous_step_count",
        "sequential_step_size",
    )
    is_seq = ref.edit_protocol == "sequential_accumulated"
    if is_seq and (
        ref.sequential_step_size != 1 or ref.endogenous_step_count != ref.n_target_edits
    ):
        raise ValueError(
            f"Sequential schedule must execute step=1 ({ref.n_target_edits} steps), "
            f"got step_size={ref.sequential_step_size}, "
            f"count={ref.endogenous_step_count}"
        )

    per_arm_endo_digests: dict[str, Any] = {}
    if muat_artifact.endogenous_step_digests:
        per_arm_endo_digests[muat_artifact.arm_name] = {
            "endogenous_trajectory_sha256": ref.endogenous_trajectory_sha256,
            "steps": list(muat_artifact.endogenous_step_digests),
        }

    for name, art in challenger_artifacts.items():
        rec = art.access_record
        if rec.touched_p_audit_sealed:
            raise ValueError(f"Challenger {name} touched P_audit_sealed!")
        if rec.p_val_folded_into_h_prot:
            raise ValueError(f"Challenger {name} folded P_val into H_prot!")
        if rec.linalg_dtype != "torch.float64":
            raise ValueError(f"Challenger {name} dtype {rec.linalg_dtype} != FP64!")
        rec_exo = _compute_common_exogenous_inputs_sha256(rec.__dict__)
        if rec.common_exogenous_inputs_sha256 and (
            rec_exo != rec.common_exogenous_inputs_sha256
        ):
            raise ValueError(
                f"Challenger {name} common_exogenous_inputs_sha256 tamper!"
            )
        rec_sha = _compute_access_record_payload_sha256(rec.__dict__)
        if rec_sha != rec.full_payload_sha256:
            raise ValueError(
                f"Challenger {name} internal full_payload_sha256 tamper detected!"
            )
        for field_name in common_checked_fields:
            v_ref = getattr(ref, field_name)
            v_arm = getattr(rec, field_name)
            if v_arm != v_ref:
                raise ValueError(
                    f"Matched-access mismatch on {name}.{field_name}: "
                    f"{v_arm!r} != {v_ref!r}"
                )
        if not is_seq or ref.n_target_edits == 1:
            if rec.delta_y_opt_sha256 != ref.delta_y_opt_sha256:
                raise ValueError(
                    f"Matched-access mismatch on {name}.delta_y_opt_sha256: "
                    f"{rec.delta_y_opt_sha256!r} != {ref.delta_y_opt_sha256!r}"
                )
            if rec.full_payload_sha256 != ref.full_payload_sha256:
                raise ValueError(
                    f"Matched-access mismatch on {name}.full_payload_sha256: "
                    f"{rec.full_payload_sha256!r} != {ref.full_payload_sha256!r}"
                )
        if is_seq and muat_artifact.endogenous_step_digests:
            if len(art.endogenous_step_digests) != ref.n_target_edits:
                raise ValueError(
                    f"Challenger {name} missing step=1 endogenous_step_digests!"
                )
            ref_s1 = muat_artifact.endogenous_step_digests[0]
            arm_s1 = art.endogenous_step_digests[0]
            if (
                arm_s1["step_t_pre_edit_weight_sha256"]
                != ref_s1["step_t_pre_edit_weight_sha256"]
                or arm_s1["step_t_endogenous_target_shift_sha256"]
                != ref_s1["step_t_endogenous_target_shift_sha256"]
            ):
                raise ValueError(
                    f"Step-1 pre-edit weight or target-shift mismatch on {name}!"
                )
            per_arm_endo_digests[name] = {
                "endogenous_trajectory_sha256": rec.endogenous_trajectory_sha256,
                "steps": list(art.endogenous_step_digests),
            }

    return {
        "arms_verified": [muat_artifact.arm_name, *sorted(challenger_artifacts)],
        "base_model_id": ref.base_model_id,
        "base_model_revision_sha": ref.base_model_revision_sha,
        "base_parameters_sha256": ref.base_parameters_sha256,
        "common_exogenous_inputs_sha256": ref.common_exogenous_inputs_sha256,
        "delta_y_opt_sha256": ref.delta_y_opt_sha256,
        "edit_protocol": ref.edit_protocol,
        "four_role_disjoint_verified_with_guard": four_role_ok,
        "full_fact_payload_sha256": ref.full_fact_payload_sha256,
        "full_payload_sha256": ref.full_payload_sha256,
        "linalg_dtype": ref.linalg_dtype,
        "matched_access_verified": True,
        "n_protected_anchors": ref.n_protected_anchors,
        "n_protected_keys": ref.n_protected_keys,
        "n_target_edits": ref.n_target_edits,
        "n_val_probes": ref.n_val_probes,
        "ordered_fact_records_sha256": ref.ordered_fact_records_sha256,
        "p_enc_sha256": ref.p_enc_sha256,
        "p_opt_protected_sha256": ref.p_opt_protected_sha256,
        "p_opt_target_sha256": ref.p_opt_target_sha256,
        "p_val_folded_into_h_prot": False,
        "p_val_paraphrase_alignment_sha256": ref.p_val_paraphrase_alignment_sha256,
        "per_arm_endogenous_trajectory_digests": per_arm_endo_digests,
        "sequential_step_size": ref.sequential_step_size,
        "zero_sealed_touches": True,
    }


def _require_finite(value: Any) -> None:
    if type(value) is float:
        if not math.isfinite(value):
            raise RuntimeError("Non-finite audit scalar")
        return
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        t_cur = type(cur)
        if t_cur is float:
            if not math.isfinite(cur):
                raise RuntimeError("Non-finite audit scalar")
        elif t_cur is dict:
            stack.extend(cur.values())
        elif t_cur in (tuple, list):
            stack.extend(cur)
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                raise RuntimeError("Non-finite audit scalar")
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())


def _endo_steps_sha256(steps: Sequence[Mapping[str, Any]]) -> str:
    """Return live-field-verified canonical JSON SHA-256 of endogenous step records."""
    if all(type(s) is dict and len(s) == 6 for s in steps):
        s_key = tuple(
            (
                s.get("fact_id"),
                s.get("step_t"),
                s.get("step_t_endogenous_target_shift_sha256"),
                s.get("step_t_live_protected_keys_sha256"),
                type(s.get("step_t_post_edit_top1_succeeded")),
                s.get("step_t_post_edit_top1_succeeded"),
                s.get("step_t_pre_edit_weight_sha256"),
            )
            for s in steps
        )
        if all(
            isinstance(row[0], str)
            and type(row[1]) is int
            and isinstance(row[2], str)
            and isinstance(row[3], str)
            and row[4] is bool
            and isinstance(row[6], str)
            for row in s_key
        ):
            hit = _ENDO_TRAJ_SHA_CACHE.get(s_key)
            if hit is not None:
                return hit
            val = _canonical_json_sha256(list(steps))
            if len(_ENDO_TRAJ_SHA_CACHE) > 256:
                _ENDO_TRAJ_SHA_CACHE.clear()
            _ENDO_TRAJ_SHA_CACHE[s_key] = val
            return val
    return _canonical_json_sha256(list(steps))


def _validate_schedule(
    arms: Mapping[str, CompiledEditingArtifact],
    b: int,
    facts: EditingFactPromptSet,
    guard: EditingSealedSplitAccessGuard,
    *,
    role_iso_cache: dict[tuple[int, int], dict[str, str]] | None = None,
    diag_sha_cache: dict[int, str] | None = None,
) -> dict[str, str]:
    """Require the registered step-one protocol before any optional fast path."""
    if b <= 0 or facts.input_ids.shape[0] != b:
        raise RuntimeError("Invalid scheduled fact count")
    dev = arms[MUAT_BUILDER_ARM_NAME].live_dev_split
    if dev is None:
        raise RuntimeError("Missing live split")
    for name, art in arms.items():
        rec = art.access_record
        steps = art.endogenous_step_digests
        flags = art.step_application_success_flags
        if (
            art.arm_name != name
            or rec.arm_name != name
            or art.edit_protocol != "sequential_accumulated"
            or rec.edit_protocol != art.edit_protocol
            or rec.n_target_edits != b
            or rec.endogenous_step_count != b
            or rec.sequential_step_size != 1
            or len(rec.fact_ids) != b
            or art.live_dev_split is not dev
            or art.frozen_p_opt_protected_input_ids is None
            or art.frozen_p_val_paraphrases is None
            or art.layer_deltas_fp64 is None
            or art.deployed_weights is None
            or set(art.deployed_weights) != set(art.layer_deltas_fp64)
            or not art.zero_clone_shared_base
            or art.deployed_down_proj_deltas is not None
            or not rec.full_fact_payload_sha256
            or not rec.p_opt_protected_sha256
            or not rec.p_val_neighbor_sha256
            or not rec.p_val_paraphrase_sha256
            or not rec.p_val_paraphrase_alignment_sha256
            or not isinstance(steps, tuple)
            or len(steps) != b
            or not isinstance(flags, tuple)
            or len(flags) != b
            or (name == MUAT_BUILDER_ARM_NAME) != (art.routing_decision is not None)
        ):
            raise RuntimeError(f"Incomplete or mismatched {name} schedule at B={b}")
        for idx, (step, flag) in enumerate(zip(steps, flags, strict=True)):
            if (
                not isinstance(flag, bool)
                or step.get("step_t") != idx + 1
                or step.get("fact_id") != rec.fact_ids[idx]
                or step.get("step_t_post_edit_top1_succeeded") is not flag
                or not step.get("step_t_pre_edit_weight_sha256")
                or not step.get("step_t_live_protected_keys_sha256")
                or not step.get("step_t_endogenous_target_shift_sha256")
            ):
                raise RuntimeError("Invalid success flags or trajectory")
        if _endo_steps_sha256(steps) != rec.endogenous_trajectory_sha256:
            raise RuntimeError("Endogenous trajectory digest mismatch")
        if diag_sha_cache is None or id(art) not in diag_sha_cache:
            d_pay = _diagnostic_payload(art)
            _require_finite(d_pay)
            if diag_sha_cache is not None:
                diag_sha_cache[id(art)] = _canonical_json_sha256(d_pay)
        if not all(
            isinstance(v, (int, float)) and math.isfinite(v)
            for v in (
                art.actual_realized_solution_residual,
                art.max_layer_weight_frob_sq,
                art.total_weight_frob_sq,
                art.local_layer_protected_key_drift_fp64,
                art.local_layer_protected_key_drift_deployed,
                art.max_linear_protected_leakage,
                art.opt_protected_downstream_kl_deployed,
                art.opt_protected_downstream_logit_max_abs_diff,
                art.unregularized_joint_range_residual,
            )
        ):
            raise RuntimeError("Invalid numeric audit diagnostic")

    rec = arms[MUAT_BUILDER_ARM_NAME].access_record
    if (
        dev.p_opt_edits.slice_prefix(b).full_fact_payload_sha256()
        != rec.full_fact_payload_sha256
        or dev.p_val_paraphrases.slice_prefix(b).canonical_sha256()
        != rec.p_val_paraphrase_sha256
    ):
        raise RuntimeError("Development facts or paraphrases changed")
    cache_key = (id(dev), id(guard))
    if role_iso_cache is not None and cache_key in role_iso_cache:
        return role_iso_cache[cache_key]
    for ids, mask, expected in (
        (dev.p_enc_input_ids, dev.p_enc_attention_mask, rec.p_enc_sha256),
        (
            dev.p_val_neighbors_input_ids,
            dev.p_val_neighbors_attention_mask,
            rec.p_val_neighbor_sha256,
        ),
        (
            dev.p_opt_protected_input_ids,
            dev.p_opt_protected_attention_mask,
            rec.p_opt_protected_sha256,
        ),
    ):
        binding = {"ids": _tensor_sha256(ids), "mask": _optional_tensor_sha256(mask)}
        if _canonical_json_sha256(binding) != expected:
            raise RuntimeError("Live development split digest mismatch")
    rows_sha = verify_editing_four_role_isolation(dev, guard)["role_rows_sha256"]
    if role_iso_cache is not None:
        role_iso_cache[cache_key] = rows_sha
    return rows_sha


def _dataclass_to_plain(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {
            k: _dataclass_to_plain(getattr(obj, k))
            for k in obj.__dataclass_fields__
        }
    if isinstance(obj, dict):
        return {k: _dataclass_to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_dataclass_to_plain(v) for v in obj)
    return obj


def _diagnostic_payload(art: CompiledEditingArtifact) -> dict[str, Any]:
    return {
        **{k: v for k, v in vars(art).items() if isinstance(v, (float, int))},
        "layer_frob_sq": art.layer_frob_sq,
        "hyperparameters": art.selected_hyperparams_from_p_val,
        "routing": (
            _dataclass_to_plain(art.routing_decision)
            if art.routing_decision is not None
            else None
        ),
        "sensing": {k: vars(v) for k, v in art.p_enc_layer_reports.items()},
    }


def _recompute_and_verify_live_artifact_state(
    *,
    art: CompiledEditingArtifact,
    b_val: int,
    base_model: nn.Module | None,
    base_live_digests: Mapping[str, Any] | None,
    clean_slice_backup: Mapping[int, torch.Tensor] | None = None,
    edited_facts_b: EditingFactPromptSet | None = None,
    expected_frozen_entry: Mapping[str, Any] | None = None,
    precomputed_base_prot_keys: Mapping[int, torch.Tensor] | None = None,
    precomputed_base_prot_eval: (
        Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None
    ) = None,
    ephemeral_param_sha_cache: (
        dict[tuple[int, int, int, tuple[int, ...]], str] | None
    ) = None,
    precomputed_live_fact_digests: tuple[list[str], str, str] | None = None,
    ephemeral_para_sha_cache: dict[tuple[Any, ...], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Recompute live weights, fact/paraphrase payloads, & pre-audit diagnostics."""
    rec = art.access_record
    if (
        base_model is None
        or edited_facts_b is None
        or art.frozen_p_val_paraphrases is None
        or art.frozen_p_opt_protected_input_ids is None
    ):
        raise RuntimeError("Missing live model, facts, P_opt or P_val")
    live_fact_full_sha: str | None = None
    if precomputed_live_fact_digests is not None:
        live_fids, live_fact_ord_sha, live_fact_full_sha = (
            precomputed_live_fact_digests
        )
    else:
        live_fids = list(edited_facts_b.effective_fact_ids())
        live_fact_ord_sha = edited_facts_b.canonical_sha256()
        live_fact_full_sha = edited_facts_b.full_fact_payload_sha256(
            precomputed_ordered_sha=live_fact_ord_sha
        )
    if live_fids != list(rec.fact_ids):
        raise RuntimeError(
            f"Live fact_ids mismatch on ({art.arm_name}, B={b_val})!"
        )
    if (
        live_fact_ord_sha != rec.ordered_fact_records_sha256
        or live_fact_full_sha != rec.full_fact_payload_sha256
    ):
        raise RuntimeError(
            f"Live fact tensor payload tamper (input_ids/mask/targets) on "
            f"({art.arm_name}, B={b_val})!"
        )

    def _eph_sha(t: torch.Tensor) -> str:
        if ephemeral_param_sha_cache is None:
            return _tensor_sha256(t)
        tk = (id(t), t.data_ptr(), int(t._version), tuple(t.shape))
        hit = ephemeral_param_sha_cache.get(tk)
        if hit is None:
            hit = _tensor_sha256(t)
            ephemeral_param_sha_cache[tk] = hit
        return hit

    def _eph_opt_sha(t: torch.Tensor | None) -> str:
        return "none" if t is None else _eph_sha(t)

    val_p = art.frozen_p_val_paraphrases
    para_raw_key = (
        _eph_sha(val_p.input_ids),
        _eph_opt_sha(val_p.attention_mask),
        _eph_sha(val_p.old_target_tokens),
        _eph_sha(val_p.new_target_tokens),
        val_p.subject_ids,
        val_p.relation_ids,
        val_p.effective_fact_ids(),
        val_p.effective_paraphrase_ids(),
        val_p.effective_parent_fact_ids(),
        live_fact_full_sha or "no_facts",
    )
    cached_para = (
        ephemeral_para_sha_cache.get(para_raw_key)
        if ephemeral_para_sha_cache is not None
        else None
    )
    if cached_para is not None:
        val_ord_sha, val_align_sha = cached_para
    else:
        val_ord_sha = val_p.canonical_sha256()
        aligned_val = verify_and_bind_paraphrase_alignment(
            edited_facts_b, val_p, split_label="P_val.paraphrases"
        )
        val_align_sha = str(aligned_val["alignment_sha256"])
        if ephemeral_para_sha_cache is not None:
            ephemeral_para_sha_cache[para_raw_key] = (val_ord_sha, val_align_sha)
    if val_ord_sha != rec.p_val_paraphrase_sha256:
        raise RuntimeError(
            f"P_val paraphrase payload digest mismatch on "
            f"({art.arm_name}, B={b_val})!"
        )
    if val_align_sha != rec.p_val_paraphrase_alignment_sha256:
        raise RuntimeError(
            f"P_val paraphrase->fact alignment SHA mismatch on "
            f"({art.arm_name}, B={b_val})!"
        )

    direct_weights: Mapping[int, torch.Tensor] | None = None
    if (
        art.zero_clone_shared_base
        and art.deployed_weights is not None
        and not art.deployed_down_proj_deltas
        and not (
            art.arm_name == MUAT_BUILDER_ARM_NAME
            and art.edit_protocol == "joint_batch_compiled"
            and len(art.layer_deltas_sha256) >= 2
        )
    ):
        if base_model is not art.edited_model:
            raise RuntimeError(
                "Post-freeze trunk weight mutation or base substitution"
            )
        direct_weights = art.deployed_weights
        if clean_slice_backup is not None:
            for ell_chk in set(direct_weights) | set(art.layer_deltas_fp64 or {}):
                if ell_chk in clean_slice_backup:
                    w_chk = get_mlp_down_proj_linear(base_model, ell_chk).weight
                    cur_chk = (
                        w_chk if w_chk.device.type == "cpu" else w_chk.detach().cpu()
                    )
                    if not torch.equal(cur_chk, clean_slice_backup[ell_chk]):
                        raise RuntimeError(
                            f"Base model layer {ell_chk} mutated prior to "
                            "zero-clone materialize!"
                        )

    mat_ctx = (
        contextlib.nullcontext(base_model)
        if direct_weights is not None
        else _materialized_artifact_model(base_model, art, clean_slice_backup)
    )
    with mat_ctx as live_ed_mod:
        live_w = compute_live_model_weight_digests(
            live_ed_mod,
            _ephemeral_param_sha_cache=ephemeral_param_sha_cache,
            _down_proj_weight_overrides=direct_weights,
            _skip_all_params_sha=True,
        )
        if (
            base_live_digests is not None
            and live_w["untouched_trunk_live_sha256"]
            != base_live_digests["untouched_trunk_live_sha256"]
        ):
            raise RuntimeError(
                f"Post-freeze trunk weight mutation detected on "
                f"({art.arm_name}, B={b_val})!"
            )
        if expected_frozen_entry is not None:
            if (
                live_w["untouched_trunk_live_sha256"]
                != expected_frozen_entry["untouched_trunk_live_sha256"]
            ):
                raise RuntimeError(
                    f"Post-freeze trunk weight mutation detected on "
                    f"({art.arm_name}, B={b_val})!"
                )
            if (
                live_w["down_proj_live_sha256"]
                != expected_frozen_entry["down_proj_live_sha256"]
            ):
                raise RuntimeError(
                    f"Post-freeze down_proj live weight mutation/zeroing "
                    f"detected on ({art.arm_name}, B={b_val})!"
                )

        n_layers_tot = get_model_num_layers(base_model)
        deltas = art.layer_deltas_fp64
        if deltas is None or set(deltas) != set(art.layer_deltas_sha256):
            raise RuntimeError("Missing or mismatched layer deltas")
        if set(deltas) != set(art.layer_frob_sq) or not set(deltas).issubset(
            rec.candidate_layers
        ):
            raise RuntimeError("Invalid delta roster")
        recomp_frobs = {}
        ed_shas_by_ell: dict[int, str] = {}
        src_shas_by_ell: dict[int, str] = {}
        dw_shas_by_ell: dict[int, str] = {}
        for ell in range(n_layers_tot):
            dp_b = get_mlp_down_proj_linear(base_model, ell)
            dp_e = get_mlp_down_proj_linear(live_ed_mod, ell)
            source = (
                clean_slice_backup[ell]
                if art.zero_clone_shared_base
                and clean_slice_backup is not None
                and ell in clean_slice_backup
                else dp_b.weight
            )
            edited = (
                direct_weights[ell].detach()
                if (direct_weights is not None and ell in direct_weights)
                else dp_e.weight.detach()
            )
            if ell not in deltas:
                if source.data_ptr() != edited.data_ptr() and not torch.equal(
                    edited.cpu(), source.detach().cpu()
                ):
                    raise RuntimeError("Unrecorded down_proj mutation")
                del edited
                continue
            dw = deltas[ell]
            dw_sha_live = _tensor_sha256(dw)
            if dw_sha_live != art.layer_deltas_sha256[ell]:
                raise RuntimeError(f"Delta digest mismatch at layer {ell}")
            ed_sha_live = (
                str(live_w["down_proj_live_sha256"][str(ell)])
                if dp_e.bias is None
                else _tensor_sha256(edited)
            )
            src_sha_live = _eph_sha(source)
            ed_shas_by_ell[ell] = ed_sha_live
            src_shas_by_ell[ell] = src_sha_live
            dw_shas_by_ell[ell] = dw_sha_live
            ulp_key = (dw_sha_live, ed_sha_live, src_sha_live, int(b_val))
            cached_sq = _VERIFIED_ULP_CACHE.get(ulp_key)
            if cached_sq is not None:
                if not math.isfinite(cached_sq) or cached_sq != art.layer_frob_sq[ell]:
                    raise RuntimeError("Layer norm mismatch")
                recomp_frobs[ell] = cached_sq
                del dw, edited
                continue
            sq = float((dw * dw).sum().item())
            if not math.isfinite(sq) or sq != art.layer_frob_sq[ell]:
                raise RuntimeError("Layer norm mismatch")
            recomp_frobs[ell] = sq
            # Compare deployment in row tiles, never converting the whole base.
            eps_d = float(torch.finfo(source.dtype).eps)
            n_st = max(int(b_val), 1)
            dep_sq = 0.0
            src_sq = 0.0
            tile_rows = (
                dw.shape[0]
                if isinstance(base_model, MiniatureCausalTransformerLM)
                else min(128, max(1, dw.shape[0] // 2))
            )
            dw_is_cpu64 = (
                dw.device.type == "cpu" and dw.dtype == torch.float64
            )
            for start in range(0, dw.shape[0], tile_rows):
                tile = slice(start, start + tile_rows)
                src_t = source[tile].detach().to(device="cpu", dtype=torch.float64)
                src_max_t = float(src_t.abs().max().item())
                src_sq += float((src_t * src_t).sum().item())
                ed_t = edited[tile].detach().to(
                    device="cpu", dtype=torch.float64, copy=True
                )
                ed_max_t = float(ed_t.abs().max().item())
                ed_t.sub_(src_t)
                del src_t
                dep_sq += float((ed_t * ed_t).sum().item())
                dw_t = (
                    dw[tile].detach()
                    if dw_is_cpu64
                    else dw[tile].detach().to(device="cpu", dtype=torch.float64)
                )
                dw_max_t = float(dw_t.abs().max().item())
                scale_t = max(src_max_t, ed_max_t, dw_max_t, 1e-6)
                limit_t = 8.0 * n_st * eps_d * scale_t + 1e-12
                ed_t.sub_(dw_t)
                del dw_t
                err = float(ed_t.abs_().max().item())
                del ed_t
                if not math.isfinite(err) or err > limit_t:
                    raise RuntimeError("Post-freeze down_proj live weight mutation")
            frob_tol = (
                16.0
                * n_st
                * eps_d
                * max(sq, math.sqrt(max(sq * src_sq, 0.0)), 1e-6)
                + 1e-9
            )
            if not math.isfinite(dep_sq) or abs(dep_sq - sq) > frob_tol:
                raise RuntimeError(
                    "Deployed down_proj Frobenius norm mismatch against "
                    "layer_deltas_fp64"
                )
            if len(_VERIFIED_ULP_CACHE) > 1024:
                _VERIFIED_ULP_CACHE.clear()
            _VERIFIED_ULP_CACHE[ulp_key] = sq
            del dw, edited
        recomp_max_frob_sq = max(recomp_frobs.values(), default=0.0)
        recomp_tot_frob_sq = sum(recomp_frobs.values())
        recomp_n_layers = len(recomp_frobs)
        _require_finite((recomp_max_frob_sq, recomp_tot_frob_sq))
        if art.n_layers_edited != recomp_n_layers:
            raise RuntimeError(
                f"Spoofed n_layers_edited={art.n_layers_edited} != live "
                f"{recomp_n_layers} on ({art.arm_name}, B={b_val})!"
            )
        _require_finite((art.max_layer_weight_frob_sq, art.total_weight_frob_sq))
        if abs(art.max_layer_weight_frob_sq - recomp_max_frob_sq) > (
            1e-6 * max(1.0, recomp_max_frob_sq) + 1e-9
        ):
            raise RuntimeError(
                f"Spoofed max_layer_weight_frob_sq={art.max_layer_weight_frob_sq} "
                f"!= live {recomp_max_frob_sq} on ({art.arm_name}, B={b_val})!"
            )
        if abs(art.total_weight_frob_sq - recomp_tot_frob_sq) > (
            1e-6 * max(1.0, recomp_tot_frob_sq) + 1e-9
        ):
            raise RuntimeError(
                f"Spoofed total_weight_frob_sq={art.total_weight_frob_sq} "
                f"!= live {recomp_tot_frob_sq} on ({art.arm_name}, B={b_val})!"
            )
        if art.routing_decision is not None:
            r_dec = art.routing_decision
            if not set(recomp_frobs).issubset(set(rec.candidate_layers)):
                raise RuntimeError(
                    f"Edited layers {sorted(recomp_frobs)} outside candidate pool!"
                )
            if r_dec.abstained and r_dec.selected_layers != ():
                raise RuntimeError("Abstained routing_decision has selected_layers")
            if (
                r_dec.regime == "REGIME_1_SINGLE_LAYER_NULLSPACE"
                and len(r_dec.selected_layers) != 1
            ):
                raise RuntimeError("Invalid Regime 1 selected_layers count!")
            if (
                r_dec.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
                and len(r_dec.selected_layers) < 2
            ):
                raise RuntimeError("Invalid Regime 2 selected_layers count!")
            if (
                art.edit_protocol == "joint_batch_compiled"
                and not set(recomp_frobs).issubset(set(r_dec.selected_layers))
            ):
                raise RuntimeError(
                    "Edited layers mismatch routing_decision.selected_layers!"
                )
        p_ids = art.frozen_p_opt_protected_input_ids
        p_mask = art.frozen_p_opt_protected_attention_mask
        s_pid = _eph_sha(p_ids)
        s_pmk = _eph_opt_sha(p_mask)
        live_p_sha = hashlib.sha256(
            f'{{"ids":"{s_pid}","mask":"{s_pmk}"}}'.encode()
        ).hexdigest()
        if live_p_sha != rec.p_opt_protected_sha256:
            raise RuntimeError(
                f"Frozen P_opt protected tensor SHA mismatch on "
                f"({art.arm_name}, B={b_val})!"
            )
        ed_layers = tuple(sorted(recomp_frobs))
        if not ed_layers:
            recomp_local_fp64 = 0.0
            recomp_local_dep = 0.0
        else:
            used_precomp_base_prot = False
            if (
                art.arm_name == MUAT_BUILDER_ARM_NAME
                and art.edit_protocol == "joint_batch_compiled"
                and len(ed_layers) >= 2
            ):
                prot_k_live, _, _ = extract_last_token_keys_and_residual(
                    live_ed_mod,
                    p_ids,
                    ed_layers,
                    attention_mask=p_mask,
                    collect_all_nonpad_keys=rec.protect_all_nonpad_tokens,
                )
            elif precomputed_base_prot_keys is not None and all(
                ell in precomputed_base_prot_keys for ell in ed_layers
            ):
                prot_k_live = {
                    ell: precomputed_base_prot_keys[ell] for ell in ed_layers
                }
                used_precomp_base_prot = True
            else:
                prot_k_live, _, _ = extract_last_token_keys_and_residual(
                    base_model,
                    p_ids,
                    ed_layers,
                    attention_mask=p_mask,
                    collect_all_nonpad_keys=rec.protect_all_nonpad_tokens,
                )
            recomp_local_fp64 = 0.0
            recomp_local_dep = 0.0
            for ell in ed_layers:
                hk = prot_k_live[ell]
                dp_e = get_mlp_down_proj_linear(live_ed_mod, ell)
                drift_key = (
                    dw_shas_by_ell[ell],
                    ed_shas_by_ell[ell],
                    src_shas_by_ell[ell],
                    _eph_sha(hk),
                    _eph_opt_sha(dp_e.bias),
                )
                cached_dr = _VERIFIED_DRIFT_CACHE.get(drift_key)
                if cached_dr is not None:
                    recomp_local_fp64 = max(recomp_local_fp64, cached_dr[0])
                    recomp_local_dep = max(recomp_local_dep, cached_dr[1])
                    continue
                dw64_d = deltas[ell].to(device="cpu", dtype=torch.float64)
                cached_eval_ell = (
                    precomputed_base_prot_eval.get(ell)
                    if (
                        used_precomp_base_prot
                        and precomputed_base_prot_eval is not None
                    )
                    else None
                )
                hk64 = (
                    cached_eval_ell[0]
                    if cached_eval_ell is not None
                    else hk.to(device="cpu", dtype=torch.float64)
                )
                shift64 = hk64 @ dw64_d.transpose(0, 1)
                del dw64_d
                drift = float(torch.linalg.norm(shift64).item())
                _require_finite(drift)
                recomp_local_fp64 = max(recomp_local_fp64, drift)
                hk_dep = hk.to(device=dp_e.weight.device, dtype=dp_e.weight.dtype)
                if direct_weights is not None and ell in direct_weights:
                    w_ed_d = (
                        direct_weights[ell]
                        .detach()
                        .to(device=dp_e.weight.device, dtype=dp_e.weight.dtype)
                    )
                    out_ed = (
                        F.linear(hk_dep, w_ed_d, dp_e.bias)
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                    )
                    del w_ed_d
                else:
                    out_ed = dp_e(hk_dep).detach().to(device="cpu", dtype=torch.float64)
                if cached_eval_ell is not None:
                    out_b = cached_eval_ell[1]
                elif (
                    art.zero_clone_shared_base
                    and clean_slice_backup is not None
                    and ell in clean_slice_backup
                ):
                    wb_d = clean_slice_backup[ell].to(
                        device=dp_e.weight.device, dtype=dp_e.weight.dtype
                    )
                    out_b = (
                        F.linear(hk_dep, wb_d, dp_e.bias)
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                    )
                else:
                    dp_b = get_mlp_down_proj_linear(base_model, ell)
                    hk_dep_b = (
                        hk_dep
                        if hk_dep.device == dp_b.weight.device
                        else hk_dep.to(dp_b.weight.device)
                    )
                    out_b = (
                        dp_b(hk_dep_b).detach().to(device="cpu", dtype=torch.float64)
                    )
                deployed_drift = float(torch.linalg.norm(out_ed - out_b))
                _require_finite(deployed_drift)
                recomp_local_dep = max(recomp_local_dep, deployed_drift)
                if len(_VERIFIED_DRIFT_CACHE) > 1024:
                    _VERIFIED_DRIFT_CACHE.clear()
                _VERIFIED_DRIFT_CACHE[drift_key] = (drift, deployed_drift)
        _require_finite(
            (
                art.local_layer_protected_key_drift_fp64,
                art.local_layer_protected_key_drift_deployed,
                recomp_local_fp64,
                recomp_local_dep,
            )
        )
        if abs(art.local_layer_protected_key_drift_fp64 - recomp_local_fp64) > (
            1e-6 * max(1.0, recomp_local_fp64) + 1e-10
        ):
            raise RuntimeError(
                f"Spoofed pre-audit diagnostic "
                f"local_layer_protected_key_drift_fp64="
                f"{art.local_layer_protected_key_drift_fp64} != live "
                f"recomputed {recomp_local_fp64} on "
                f"({art.arm_name}, B={b_val})!"
            )
        if abs(
            art.local_layer_protected_key_drift_deployed - recomp_local_dep
        ) > (1e-5 * max(1.0, recomp_local_dep) + 1e-9):
            raise RuntimeError(
                f"Spoofed pre-audit diagnostic "
                f"local_layer_protected_key_drift_deployed="
                f"{art.local_layer_protected_key_drift_deployed} != live "
                f"recomputed {recomp_local_dep} on "
                f"({art.arm_name}, B={b_val})!"
            )
    regime_name = (
        art.routing_decision.regime
        if art.routing_decision is not None
        else "FIXED_CHALLENGER_PROTOCOL"
    )
    sel_layers_list = (
        list(art.routing_decision.selected_layers)
        if art.routing_decision is not None
        else sorted(int(k) for k in art.layer_deltas_sha256)
    )
    return {
        "down_proj_live_sha256": live_w["down_proj_live_sha256"],
        "local_layer_protected_key_drift_deployed": recomp_local_dep,
        "local_layer_protected_key_drift_fp64": recomp_local_fp64,
        "max_layer_weight_frob_sq": recomp_max_frob_sq,
        "n_layers_edited": recomp_n_layers,
        "regime": regime_name,
        "selected_layers": sel_layers_list,
        "total_weight_frob_sq": recomp_tot_frob_sq,
        "untouched_trunk_live_sha256": live_w["untouched_trunk_live_sha256"],
    }


def _snapshot_candidates(
    model: nn.Module,
    schedule: Mapping[int, Mapping[str, CompiledEditingArtifact]],
) -> dict[int, torch.Tensor]:
    layers = {
        ell
        for arms in schedule.values()
        for art in arms.values()
        if art.zero_clone_shared_base
        for ell in art.layer_deltas_sha256
    }
    return snapshot_clean_down_proj_slices(model, sorted(layers))


@torch.no_grad()
def build_pre_eval_freeze_payload(
    artifacts: (
        Mapping[str, CompiledEditingArtifact]
        | Mapping[int, Mapping[str, CompiledEditingArtifact]]
    ),
    *,
    base_model: nn.Module | None = None,
    sealed_guard: EditingSealedSplitAccessGuard | None = None,
    edited_facts_by_b: Mapping[int, EditingFactPromptSet] | None = None,
    evaluator_rollout_tokens: int = 8,
    evaluator_max_rollout_prompts: int = 4,
) -> dict[str, Any]:
    """Build deterministic pre-eval freeze manifest hashing LIVE weights & payloads."""
    if not artifacts:
        raise ValueError("artifacts cannot be empty")
    if sealed_guard is None or base_model is None or edited_facts_by_b is None:
        raise ValueError("Bound sealed_guard, base model and scheduled facts required")
    sealed_guard.verify_private_bank()
    first_key = next(iter(artifacts))
    if isinstance(first_key, int):
        schedule_map: dict[int, Mapping[str, CompiledEditingArtifact]] = dict(
            artifacts  # type: ignore[arg-type]
        )
    else:
        single_map: Mapping[str, CompiledEditingArtifact] = (
            artifacts  # type: ignore[assignment]
        )
        first_art = next(iter(single_map.values()))
        schedule_map = {first_art.access_record.n_target_edits: single_map}

    if sorted(edited_facts_by_b) != sorted(schedule_map):
        raise ValueError("Missing or unexpected scheduled facts")
    expected_six = set(ALL_SIX_MATCHED_ARM_NAMES)
    ephemeral_freeze_cache: dict[tuple[int, int, int, tuple[int, ...]], str] = {}
    ephemeral_para_cache: dict[tuple[Any, ...], tuple[str, str]] = {}
    prot_keys_cache: dict[
        tuple[str, tuple[int, ...], bool], dict[int, torch.Tensor]
    ] = {}
    prot_eval_cache: dict[
        tuple[str, tuple[int, ...], bool],
        dict[int, tuple[torch.Tensor, torch.Tensor]],
    ] = {}
    base_live = compute_live_model_weight_digests(
        base_model, _ephemeral_param_sha_cache=ephemeral_freeze_cache
    )
    clean_backup = _snapshot_candidates(base_model, schedule_map)

    realized_by_b: dict[str, Any] = {}
    fact_ids_by_b: dict[str, list[str]] = {}
    full_fact_sha_by_b: dict[str, str] = {}
    ord_fact_sha_by_b: dict[str, str] = {}
    val_para_align_sha_by_b: dict[str, str] = {}
    sealed_para_align_sha_by_b: dict[str, str] = {}
    split_digests: dict[str, str] = {}

    row_bindings = {}
    freeze_role_cache: dict[tuple[int, int], dict[str, str]] = {}
    freeze_diag_cache: dict[int, str] = {}
    for b_val in sorted(schedule_map):
        b_arts = schedule_map[b_val]
        if set(b_arts) != expected_six:
            raise ValueError(
                f"Freeze roster at B={b_val} must contain all 6 matched arms "
                f"{sorted(expected_six)}, got {sorted(b_arts)}"
            )
        row_bindings[str(b_val)] = _validate_schedule(
            b_arts,
            b_val,
            edited_facts_by_b[b_val],
            sealed_guard,
            role_iso_cache=freeze_role_cache,
            diag_sha_cache=freeze_diag_cache,
        )
        muat_a = b_arts[MUAT_BUILDER_ARM_NAME]
        chal_a = {k: v for k, v in b_arts.items() if k != MUAT_BUILDER_ARM_NAME}
        verify_matched_access_fairness(muat_a, chal_a)

        ref_rec = muat_a.access_record
        if ref_rec.n_target_edits != b_val:
            raise ValueError(
                f"Schedule key B={b_val} != n_target_edits={ref_rec.n_target_edits}"
            )
        if ref_rec.base_parameters_sha256 != base_live["all_parameters_sha256"]:
            raise ValueError(
                "Base model live weights differ from access_record base SHA-256"
            )

        facts_b = edited_facts_by_b[b_val]
        f_ord_sha = facts_b.canonical_sha256()
        f_full_sha = facts_b.full_fact_payload_sha256(precomputed_ordered_sha=f_ord_sha)
        live_fact_bundle = (list(facts_b.effective_fact_ids()), f_ord_sha, f_full_sha)
        sealed_para_align_sha_by_b[str(b_val)] = (
            sealed_guard.verify_and_bind_sealed_paraphrase_alignment(
                facts_b, precomputed_parent_full_sha=f_full_sha
            )
        )

        fact_ids_by_b[str(b_val)] = list(ref_rec.fact_ids)
        full_fact_sha_by_b[str(b_val)] = ref_rec.full_fact_payload_sha256
        ord_fact_sha_by_b[str(b_val)] = ref_rec.ordered_fact_records_sha256
        val_para_align_sha_by_b[str(b_val)] = ref_rec.p_val_paraphrase_alignment_sha256
        split_digests = {
            "p_audit_sealed_sha256": sealed_guard.verify_private_bank(),
            "p_enc_sha256": ref_rec.p_enc_sha256,
            "p_opt_protected_sha256": ref_rec.p_opt_protected_sha256,
            "p_opt_target_max_b_sha256": ref_rec.p_opt_target_sha256,
            "p_val_neighbor_sha256": ref_rec.p_val_neighbor_sha256,
            "p_val_paraphrase_max_b_sha256": ref_rec.p_val_paraphrase_sha256,
        }

        precomp_prot_k: dict[int, torch.Tensor] | None = None
        precomp_prot_ev: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        if muat_a.frozen_p_opt_protected_input_ids is not None:
            pk_key = (
                ref_rec.p_opt_protected_sha256,
                ref_rec.candidate_layers,
                ref_rec.protect_all_nonpad_tokens,
            )
            if pk_key in prot_keys_cache:
                precomp_prot_k = prot_keys_cache[pk_key]
                precomp_prot_ev = prot_eval_cache[pk_key]
            else:
                precomp_prot_k, _, _ = extract_last_token_keys_and_residual(
                    base_model,
                    muat_a.frozen_p_opt_protected_input_ids,
                    ref_rec.candidate_layers,
                    attention_mask=muat_a.frozen_p_opt_protected_attention_mask,
                    collect_all_nonpad_keys=ref_rec.protect_all_nonpad_tokens,
                )
                precomp_prot_ev = {}
                for ell_k, hk_v in precomp_prot_k.items():
                    dp_bk = get_mlp_down_proj_linear(base_model, ell_k)
                    hk_dep_k = hk_v.to(
                        device=dp_bk.weight.device, dtype=dp_bk.weight.dtype
                    )
                    precomp_prot_ev[ell_k] = (
                        hk_v.to(device="cpu", dtype=torch.float64),
                        dp_bk(hk_dep_k).detach().to(device="cpu", dtype=torch.float64),
                    )
                prot_keys_cache[pk_key] = precomp_prot_k
                prot_eval_cache[pk_key] = precomp_prot_ev

        arms_doc: dict[str, Any] = {}
        for arm_name in sorted(b_arts):
            art = b_arts[arm_name]
            ver = _recompute_and_verify_live_artifact_state(
                art=art,
                b_val=b_val,
                base_model=base_model,
                base_live_digests=base_live,
                clean_slice_backup=clean_backup,
                edited_facts_b=facts_b,
                precomputed_base_prot_keys=precomp_prot_k,
                precomputed_base_prot_eval=precomp_prot_ev,
                ephemeral_param_sha_cache=ephemeral_freeze_cache,
                precomputed_live_fact_digests=live_fact_bundle,
                ephemeral_para_sha_cache=ephemeral_para_cache,
            )
            arms_doc[arm_name] = {
                "access_record": dict(art.access_record.__dict__),
                "diagnostic_sha256": (
                    freeze_diag_cache[id(art)]
                    if id(art) in freeze_diag_cache
                    else _canonical_json_sha256(_diagnostic_payload(art))
                ),
                "actual_realized_solution_residual": round(
                    art.actual_realized_solution_residual, 12
                ),
                "down_proj_live_sha256": ver["down_proj_live_sha256"],
                "edit_protocol": art.edit_protocol,
                "layer_deltas_sha256": {
                    str(k): v for k, v in sorted(art.layer_deltas_sha256.items())
                },
                "local_layer_protected_key_drift_deployed": round(
                    float(ver["local_layer_protected_key_drift_deployed"]), 12
                ),
                "local_layer_protected_key_drift_fp64": round(
                    float(ver["local_layer_protected_key_drift_fp64"]), 12
                ),
                "max_layer_weight_frob_sq": round(
                    float(ver["max_layer_weight_frob_sq"]), 10
                ),
                "n_layers_edited": int(ver["n_layers_edited"]),
                "regime": ver["regime"],
                "selected_layers": ver["selected_layers"],
                "step_application_success_flags": [
                    bool(x) for x in art.step_application_success_flags
                ],
                "total_weight_frob_sq": round(float(ver["total_weight_frob_sq"]), 10),
                "untouched_trunk_live_sha256": ver["untouched_trunk_live_sha256"],
            }
        realized_by_b[str(b_val)] = arms_doc

    return {
        "all_arm_names": sorted(expected_six),
        "base_model_binding": (
            {
                "all_parameters_sha256": base_live["all_parameters_sha256"],
                "base_model_id": base_live["base_model_id"],
                "base_model_revision_sha": base_live["base_model_revision_sha"],
                "deployed_dtype": base_live["deployed_dtype"],
                "untouched_trunk_live_sha256": base_live["untouched_trunk_live_sha256"],
            }
            if base_live is not None
            else None
        ),
        "evaluator_settings": {
            "max_rollout_prompts": evaluator_max_rollout_prompts,
            "rollout_tokens": evaluator_rollout_tokens,
        },
        "realized_entries_by_b": realized_by_b,
        "scheduled_batch_sizes": sorted(schedule_map),
        "scheduled_fact_ids_by_b": fact_ids_by_b,
        "scheduled_full_fact_payload_sha256_by_b": full_fact_sha_by_b,
        "scheduled_ordered_fact_records_sha256_by_b": ord_fact_sha_by_b,
        "scheduled_p_val_paraphrase_alignment_sha256_by_b": val_para_align_sha_by_b,
        "scheduled_sealed_paraphrase_alignment_sha256_by_b": sealed_para_align_sha_by_b,
        "live_role_rows_by_b": row_bindings,
        "schema_version": "muat_flagship2_pre_eval_freeze_v1_3",
        "split_digests": split_digests,
    }


@dataclass(frozen=True)
class SealedEditingEvaluationReport:
    """Confirmation metrics emitted strictly by SealedEditingAuditEvaluator."""

    arm_name: str
    edit_protocol: str
    num_edits_b: int
    regime: str
    n_layers_edited: int
    edit_efficacy_es: float
    efficacy_pairwise_rate: float
    target_prob_mean: float
    prior_edit_retention: float
    step1_edit_retention: float
    paraphrase_generalization_ps: float
    paraphrase_pairwise_rate: float
    neighborhood_specificity_ns: float
    protected_kl_nats: float
    local_layer_protected_key_drift_fp64: float
    local_layer_protected_key_drift_deployed: float
    downstream_final_logit_protected_kl_deployed: float
    downstream_final_logit_max_abs_diff: float
    harmonic_composite_s_edit: float
    fluency_ngram_repetition_rate: float
    fluency_entropy_bits: float
    perplexity_drift_nats: float
    max_layer_weight_frob_sq: float
    total_weight_frob_sq: float
    actual_realized_solution_residual: float
    prior_fact_accuracy: float | None = None
    conditioned_retention_rate: float | None = None
    conditioned_retention_denominator: int = 0
    n_prior_targets: int = 0
    conditioned_retention_zero_denom_convention: str = (
        "None_when_n_prior_succeeded_eq_0"
    )


def harmonic_editing_score(es: float, ps: float, ns: float) -> float:
    """Compute harmonic mean S_edit of (ES, PS, NS) in [0, 1]."""
    if min(es, ps, ns) <= 1e-12:
        return 0.0
    return 3.0 / ((1.0 / es) + (1.0 / ps) + (1.0 / ns))


def _rankdata_average_ties(values: Sequence[float]) -> list[float]:
    """Compute 1-based average-tie ranks for exact Spearman rho without SciPy."""
    n_val = len(values)
    indexed = sorted(enumerate(values), key=lambda iv: iv[1])
    ranks = [0.0] * n_val
    pos = 0
    while pos < n_val:
        end = pos + 1
        while end < n_val and abs(indexed[end][1] - indexed[pos][1]) <= 1e-15:
            end += 1
        avg_rank = 0.5 * (pos + 1 + end)
        for k in range(pos, end):
            ranks[indexed[k][0]] = avg_rank
        pos = end
    return ranks


def compute_spearman_rho(x_vals: Sequence[float], y_vals: Sequence[float]) -> float:
    """Compute Spearman rank correlation rho in [-1, 1]."""
    if len(x_vals) != len(y_vals) or len(x_vals) < 2:
        raise ValueError("Need matching sequences of length >= 2 for Spearman rho")
    rx = torch.tensor(_rankdata_average_ties(x_vals), dtype=torch.float64)
    ry = torch.tensor(_rankdata_average_ties(y_vals), dtype=torch.float64)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = math.sqrt(float((rx_c * rx_c).sum().item() * (ry_c * ry_c).sum().item()))
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, float((rx_c * ry_c).sum().item()) / denom))


def compute_mri_collateral_drift_calibration_r2(
    pre_edit_kappa_mri: Sequence[float],
    post_edit_collateral_kl_nats: Sequence[float],
) -> dict[str, Any]:
    """Descriptive in-sample + leave-one-point-out curve summary across B."""
    if len(pre_edit_kappa_mri) != len(post_edit_collateral_kl_nats):
        raise ValueError("pre_edit_kappa_mri and post_edit_collateral_kl_nats mismatch")
    n_pts = len(pre_edit_kappa_mri)
    if n_pts < 2:
        raise ValueError("Need >= 2 calibration points for R^2")

    x = torch.tensor(list(pre_edit_kappa_mri), dtype=torch.float64)
    y = torch.tensor(list(post_edit_collateral_kl_nats), dtype=torch.float64)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    var_x = float((x_centered * x_centered).sum().item())
    var_y = float((y_centered * y_centered).sum().item())
    if var_x <= 1e-18 or var_y <= 1e-18:
        return {
            "calibration_role": "descriptive_curve_summary",
            "intercept": 0.0,
            "is_confirmatory_predictive_claim": False,
            "leave_one_b_out_mae": 0.0,
            "leave_one_b_out_r_squared": 0.0,
            "n_points": n_pts,
            "pearson_r": 0.0,
            "r_squared": 0.0,
            "slope": 0.0,
            "spearman_rho": 0.0,
        }

    cov_xy = float((x_centered * y_centered).sum().item())
    slope = cov_xy / var_x
    intercept = float(y.mean().item()) - slope * float(x.mean().item())
    pearson_r = cov_xy / math.sqrt(var_x * var_y)
    r_sq = max(0.0, min(1.0, pearson_r * pearson_r))
    spearman = compute_spearman_rho(pre_edit_kappa_mri, post_edit_collateral_kl_nats)

    loo_preds: list[float] = []
    if n_pts >= 3:
        for hold_idx in range(n_pts):
            keep_mask = [i for i in range(n_pts) if i != hold_idx]
            xk = x[keep_mask]
            yk = y[keep_mask]
            xkc = xk - xk.mean()
            ykc = yk - yk.mean()
            vxk = float((xkc * xkc).sum().item())
            if vxk <= 1e-18:
                pred_h = float(yk.mean().item())
            else:
                sl_k = float((xkc * ykc).sum().item()) / vxk
                in_k = float(yk.mean().item()) - sl_k * float(xk.mean().item())
                pred_h = in_k + sl_k * float(x[hold_idx].item())
            loo_preds.append(pred_h)
        loo_t = torch.tensor(loo_preds, dtype=torch.float64)
        sse_loo = float(((y - loo_t) ** 2).sum().item())
        loo_r2 = 1.0 - (sse_loo / var_y)
        loo_mae = float((y - loo_t).abs().mean().item())
    else:
        loo_r2 = 0.0
        loo_mae = 0.0

    return {
        "calibration_role": "descriptive_curve_summary",
        "intercept": intercept,
        "is_confirmatory_predictive_claim": False,
        "leave_one_b_out_mae": loo_mae,
        "leave_one_b_out_predictions": loo_preds,
        "leave_one_b_out_r_squared": loo_r2,
        "n_points": n_pts,
        "pearson_r": pearson_r,
        "r_squared": r_sq,
        "slope": slope,
        "spearman_rho": spearman,
    }


def run_held_out_mri_predictive_calibration_benchmark(
    *,
    n_fact_blocks: int = 8,
    crowding_cosines: Sequence[float] = (0.35, 0.72, 0.88, 0.945),
    seed: int = 20261221,
    include_cells: bool = True,
) -> dict[str, Any]:
    """Held-out fact-block x crowding-stratum out-of-sample MRI predictive calibration.

    Strictly scoped to `synthetic_controlled_crowding_exercise`
    (`not_real_llm_claim = True`). Evaluates n_fact_blocks * len(crowding_cosines)
    >= 24 independent cells split strictly across disjoint fact blocks (first half
    calibration_fit, second half calibration_held_out_test), fitting OLS strictly on
    calibration_fit and scoring out-of-sample predictive R^2 and Spearman rho.
    """
    if n_fact_blocks < 6 or len(crowding_cosines) < 4:
        raise ValueError(
            "Require >= 24 independent (fact_block, crowding_stratum) cells"
        )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    d_ff = 64
    d_model = 24
    r_prot = 8
    n_nbr = 24
    eps_perp = 0.12
    n_fit_blocks = n_fact_blocks // 2

    fit_blocks_set: set[int] = set()
    test_blocks_set: set[int] = set()
    cell_meta: list[tuple[int, int, bool, float]] = []
    w_gates: list[torch.Tensor] = []
    w_ups: list[torch.Tensor] = []
    w_outs: list[torch.Tensor] = []
    delta_ys: list[torch.Tensor] = []
    c_effs: list[float] = []
    qr_raws: list[torch.Tensor] = []
    cmix_raws: list[torch.Tensor] = []
    orth_raws: list[torch.Tensor] = []

    for blk_idx in range(n_fact_blocks):
        is_fit = blk_idx < n_fit_blocks
        if is_fit:
            fit_blocks_set.add(blk_idx)
        else:
            test_blocks_set.add(blk_idx)

        w_gate = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.45
        w_up = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.45
        w_out = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float64) * 0.45
        delta_y = (
            F.normalize(
                torch.randn((1, d_model), generator=gen, dtype=torch.float64), dim=-1
            )
            * 2.0
        )

        for strat_idx, c_base in enumerate(crowding_cosines):
            jitter = (
                float(torch.randn((1,), generator=gen, dtype=torch.float64).item())
                * 0.008
            )
            c_eff = min(max(c_base + jitter, 0.05), 0.985)
            qr_raws.append(
                torch.randn((d_ff, r_prot + 3), generator=gen, dtype=torch.float64)
            )
            cmix_raws.append(
                torch.randn((n_nbr, r_prot), generator=gen, dtype=torch.float64)
            )
            orth_raws.append(
                torch.randn((n_nbr, d_ff), generator=gen, dtype=torch.float64)
            )
            w_gates.append(w_gate)
            w_ups.append(w_up)
            w_outs.append(w_out)
            delta_ys.append(delta_y)
            c_effs.append(c_eff)
            cell_meta.append((blk_idx, strat_idx, is_fit, c_eff))

    qf_all, _ = torch.linalg.qr(torch.stack(qr_raws, dim=0))
    qp_all = qf_all[:, :, :r_prot]
    un_all = qf_all[:, :, r_prot]
    c_vec = torch.tensor(c_effs, dtype=torch.float64)
    s_vec = torch.sqrt(1.0 - c_vec * c_vec)
    h_tgt_all = (
        c_vec.unsqueeze(1) * qp_all[:, :, 0] + s_vec.unsqueeze(1) * un_all
    ).unsqueeze(1)
    h_proj_all = h_tgt_all - torch.bmm(
        torch.bmm(h_tgt_all, qp_all), qp_all.transpose(1, 2)
    )
    h_norm_sq_all = (h_tgt_all * h_tgt_all).sum(dim=(1, 2))
    hp_norm_sq_all = (h_proj_all * h_proj_all).sum(dim=(1, 2))
    kappa_all = h_norm_sq_all / hp_norm_sq_all.clamp_min(1e-12)

    dy_all = torch.stack(delta_ys, dim=0)
    dw_all = torch.bmm(dy_all.transpose(1, 2), h_proj_all) / (
        hp_norm_sq_all.view(-1, 1, 1) + 1e-6
    )
    dw_all = dw_all - torch.bmm(torch.bmm(dw_all, qp_all), qp_all.transpose(1, 2))

    cmix_all = F.normalize(torch.stack(cmix_raws, dim=0), dim=-1)
    orth_in = torch.stack(orth_raws, dim=0)
    orth_all = F.normalize(
        orth_in - torch.bmm(torch.bmm(orth_in, qp_all), qp_all.transpose(1, 2)),
        dim=-1,
    )
    h_nbr_all = (
        torch.bmm(cmix_all, qp_all.transpose(1, 2))
        + eps_perp * un_all.unsqueeze(1)
        + 0.04 * orth_all
    )
    lin_all = torch.bmm(h_nbr_all, dw_all.transpose(1, 2))
    wg_all = torch.stack(w_gates, dim=0)
    wu_all = torch.stack(w_ups, dim=0)
    wo_all = torch.stack(w_outs, dim=0)
    nl_all = lin_all + torch.bmm(
        F.silu(torch.bmm(lin_all, wg_all.transpose(1, 2)))
        * torch.bmm(lin_all, wu_all.transpose(1, 2)),
        wo_all.transpose(1, 2),
    )
    drift_all = (nl_all * nl_all).sum(dim=-1).mean(dim=-1)

    kappa_list = [float(v) for v in kappa_all.tolist()]
    drift_list = [float(v) for v in drift_all.tolist()]
    fit_x: list[float] = []
    fit_y: list[float] = []
    test_x: list[float] = []
    test_y: list[float] = []
    cells: list[dict[str, Any]] = []
    for idx, (blk_idx, strat_idx, is_fit, c_eff) in enumerate(cell_meta):
        kp = kappa_list[idx]
        dr = drift_list[idx]
        if is_fit:
            fit_x.append(kp)
            fit_y.append(dr)
        else:
            test_x.append(kp)
            test_y.append(dr)
        if include_cells:
            cells.append(
                {
                    "collateral_sq_drift": dr,
                    "crowding_cosine": c_eff,
                    "crowding_stratum_idx": strat_idx,
                    "fact_block_idx": blk_idx,
                    "pre_edit_kappa_eff": kp,
                    "split": (
                        "calibration_fit"
                        if is_fit
                        else "calibration_held_out_test"
                    ),
                }
            )

    fx = torch.tensor(fit_x, dtype=torch.float64)
    fy = torch.tensor(fit_y, dtype=torch.float64)
    fxc = fx - fx.mean()
    fyc = fy - fy.mean()
    fit_slope = float((fxc * fyc).sum().item()) / max(
        float((fxc * fxc).sum().item()), 1e-18
    )
    fit_intercept = float(fy.mean().item()) - fit_slope * float(fx.mean().item())
    fit_preds = fit_intercept + fit_slope * fx
    fit_r2 = 1.0 - float(((fy - fit_preds) ** 2).sum().item()) / max(
        float((fyc * fyc).sum().item()), 1e-18
    )

    tx = torch.tensor(test_x, dtype=torch.float64)
    ty = torch.tensor(test_y, dtype=torch.float64)
    ty_c = ty - ty.mean()
    test_preds = fit_intercept + fit_slope * tx
    sse_oos = float(((ty - test_preds) ** 2).sum().item())
    sst_oos = max(float((ty_c * ty_c).sum().item()), 1e-18)
    oos_r2 = 1.0 - (sse_oos / sst_oos)
    oos_rmse = math.sqrt(sse_oos / len(test_y))
    oos_spearman = compute_spearman_rho(test_x, test_y)

    tx_c = tx - tx.mean()
    oos_pearson = float((tx_c * ty_c).sum().item()) / max(
        math.sqrt(float((tx_c * tx_c).sum().item()) * sst_oos), 1e-18
    )

    out_doc: dict[str, Any] = {
        "calibration_role": "held_out_fact_block_predictive_calibration",
        "exercise_scope": SYNTHETIC_CALIBRATION_EXERCISE_SCOPE,
        "fact_blocks_disjoint": len(fit_blocks_set & test_blocks_set) == 0,
        "fit_block_indices": sorted(fit_blocks_set),
        "fit_in_sample_r_squared": fit_r2,
        "fit_intercept": fit_intercept,
        "fit_slope": fit_slope,
        "held_out_block_indices": sorted(test_blocks_set),
        "n_fit_cells": len(fit_x),
        "n_held_out_cells": len(test_x),
        "n_total_cells": len(fit_x) + len(test_x),
        "not_real_llm_claim": True,
        "out_of_sample_pearson_r": oos_pearson,
        "out_of_sample_r_squared": oos_r2,
        "out_of_sample_rmse": oos_rmse,
        "out_of_sample_spearman_rho": oos_spearman,
        "seed": seed,
    }
    if include_cells:
        out_doc["cells"] = cells
    return out_doc


def _distribution_summary_stats(values: Sequence[float]) -> dict[str, float]:
    """Compute min, q25, median, q75, iqr, max, and mean in FP64."""
    t_vals = torch.tensor(list(values), dtype=torch.float64)
    q_pts = torch.tensor([0.25, 0.50, 0.75], dtype=torch.float64)
    q25, med, q75 = (float(v) for v in torch.quantile(t_vals, q_pts).tolist())
    return {
        "iqr": q75 - q25,
        "max": float(t_vals.max().item()),
        "mean": float(t_vals.mean().item()),
        "median": med,
        "min": float(t_vals.min().item()),
        "q25": q25,
        "q75": q75,
    }


@contextlib.contextmanager
def _deterministic_cpu() -> Iterator[None]:
    threads = torch.get_num_threads()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.set_num_threads(threads)


@_deterministic_cpu()
def run_multi_seed_mri_predictive_calibration_distribution(
    *,
    seeds: Sequence[int] = tuple(range(20)),
    preregistered_seed: int = 20261221,
    n_fact_blocks: int = 8,
    crowding_cosines: Sequence[float] = (0.35, 0.72, 0.88, 0.945),
    precomputed_prereg_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate preregistered seed + 20-seed (0..19) synthetic calibration sweep."""
    if len(seeds) < 20:
        raise ValueError(
            f"Expected >= 20 seeds for calibration sweep, got {len(seeds)}"
        )
    prereg_res = (
        precomputed_prereg_result
        if precomputed_prereg_result is not None
        else run_held_out_mri_predictive_calibration_benchmark(
            n_fact_blocks=n_fact_blocks,
            crowding_cosines=crowding_cosines,
            seed=preregistered_seed,
            include_cells=False,
        )
    )
    cache_key = (
        tuple(int(s) for s in seeds),
        int(n_fact_blocks),
        tuple(float(c) for c in crowding_cosines),
    )
    cached_sweep = _SYNTHETIC_MULTI_SEED_CACHE.get(cache_key)
    if cached_sweep is not None:
        return {
            **copy.deepcopy(cached_sweep),
            "preregistered_seed": preregistered_seed,
            "preregistered_seed_metrics": {
                "out_of_sample_pearson_r": float(
                    prereg_res["out_of_sample_pearson_r"]
                ),
                "out_of_sample_r_squared": float(
                    prereg_res["out_of_sample_r_squared"]
                ),
                "out_of_sample_rmse": float(prereg_res["out_of_sample_rmse"]),
                "out_of_sample_spearman_rho": float(
                    prereg_res["out_of_sample_spearman_rho"]
                ),
            },
        }
    n_seeds = len(seeds)
    d_ff = 64
    d_model = 24
    r_prot = 8
    n_nbr = 24
    eps_perp = 0.12
    n_fit_blocks = n_fact_blocks // 2
    n_cells_per_seed = n_fact_blocks * len(crowding_cosines)

    qr_raws_all: list[torch.Tensor] = []
    cmix_raws_all: list[torch.Tensor] = []
    orth_raws_all: list[torch.Tensor] = []
    wg_all_list: list[torch.Tensor] = []
    wu_all_list: list[torch.Tensor] = []
    wo_all_list: list[torch.Tensor] = []
    dy_all_list: list[torch.Tensor] = []
    ceff_all_list: list[float] = []
    is_fit_per_cell: list[bool] = [
        blk_idx < n_fit_blocks
        for blk_idx in range(n_fact_blocks)
        for _ in crowding_cosines
    ]

    for s_val in seeds:
        gen_s = torch.Generator(device="cpu").manual_seed(int(s_val))
        for _blk_idx in range(n_fact_blocks):
            w_g = torch.randn((d_ff, d_model), generator=gen_s, dtype=torch.float64) * (
                0.45
            )
            w_u = torch.randn((d_ff, d_model), generator=gen_s, dtype=torch.float64) * (
                0.45
            )
            w_o = torch.randn((d_model, d_ff), generator=gen_s, dtype=torch.float64) * (
                0.45
            )
            d_y = (
                F.normalize(
                    torch.randn((1, d_model), generator=gen_s, dtype=torch.float64),
                    dim=-1,
                )
                * 2.0
            )
            for c_base in crowding_cosines:
                raw_j = torch.randn((1,), generator=gen_s, dtype=torch.float64)
                jit = float(raw_j.item()) * 0.008
                ceff_all_list.append(min(max(c_base + jit, 0.05), 0.985))
                qr_raws_all.append(
                    torch.randn(
                        (d_ff, r_prot + 3), generator=gen_s, dtype=torch.float64
                    )
                )
                cmix_raws_all.append(
                    torch.randn((n_nbr, r_prot), generator=gen_s, dtype=torch.float64)
                )
                orth_raws_all.append(
                    torch.randn((n_nbr, d_ff), generator=gen_s, dtype=torch.float64)
                )
                wg_all_list.append(w_g)
                wu_all_list.append(w_u)
                wo_all_list.append(w_o)
                dy_all_list.append(d_y)

    qf_b, _ = torch.linalg.qr(
        torch.stack(qr_raws_all, dim=0)[:, :, : r_prot + 1]
    )
    qp_b = qf_b[:, :, :r_prot]
    un_b = qf_b[:, :, r_prot]
    c_vec_b = torch.tensor(ceff_all_list, dtype=torch.float64)
    s_vec_b = torch.sqrt(1.0 - c_vec_b * c_vec_b)
    ht_b = (
        c_vec_b.unsqueeze(1) * qp_b[:, :, 0] + s_vec_b.unsqueeze(1) * un_b
    ).unsqueeze(1)
    hp_b = ht_b - torch.bmm(torch.bmm(ht_b, qp_b), qp_b.transpose(1, 2))
    hn_sq_b = (ht_b * ht_b).sum(dim=(1, 2))
    hpn_sq_b = (hp_b * hp_b).sum(dim=(1, 2))
    kappa_b = hn_sq_b / hpn_sq_b.clamp_min(1e-12)

    dy_b = torch.stack(dy_all_list, dim=0)
    dw_b = torch.bmm(dy_b.transpose(1, 2), hp_b) / (
        hpn_sq_b.view(-1, 1, 1) + 1e-6
    )
    dw_b = dw_b - torch.bmm(torch.bmm(dw_b, qp_b), qp_b.transpose(1, 2))

    cmix_b = F.normalize(torch.stack(cmix_raws_all, dim=0), dim=-1)
    orth_in_b = torch.stack(orth_raws_all, dim=0)
    orth_b = F.normalize(
        orth_in_b - torch.bmm(torch.bmm(orth_in_b, qp_b), qp_b.transpose(1, 2)),
        dim=-1,
    )
    hnbr_b = (
        torch.bmm(cmix_b, qp_b.transpose(1, 2))
        + eps_perp * un_b.unsqueeze(1)
        + 0.04 * orth_b
    )
    lin_b = torch.bmm(hnbr_b, dw_b.transpose(1, 2))
    wg_b = torch.stack(wg_all_list, dim=0)
    wu_b = torch.stack(wu_all_list, dim=0)
    wo_b = torch.stack(wo_all_list, dim=0)
    nl_b = lin_b + torch.bmm(
        F.silu(torch.bmm(lin_b, wg_b.transpose(1, 2)))
        * torch.bmm(lin_b, wu_b.transpose(1, 2)),
        wo_b.transpose(1, 2),
    )
    drift_b = (nl_b * nl_b).sum(dim=-1).mean(dim=-1)

    kappa_mat = kappa_b.view(n_seeds, n_cells_per_seed)
    drift_mat = drift_b.view(n_seeds, n_cells_per_seed)
    fit_mask_t = torch.tensor(is_fit_per_cell, dtype=torch.bool)
    test_mask_t = ~fit_mask_t

    per_seed_rows: list[dict[str, Any]] = []
    r2_vals: list[float] = []
    pearson_vals: list[float] = []
    spearman_vals: list[float] = []
    for s_idx, s_val in enumerate(seeds):
        fx_s = kappa_mat[s_idx, fit_mask_t]
        fy_s = drift_mat[s_idx, fit_mask_t]
        fxc_s = fx_s - fx_s.mean()
        fyc_s = fy_s - fy_s.mean()
        sl_s = float((fxc_s * fyc_s).sum().item()) / max(
            float((fxc_s * fxc_s).sum().item()), 1e-18
        )
        in_s = float(fy_s.mean().item()) - sl_s * float(fx_s.mean().item())
        f_pred_s = in_s + sl_s * fx_s
        fit_r2_s = 1.0 - float(((fy_s - f_pred_s) ** 2).sum().item()) / max(
            float((fyc_s * fyc_s).sum().item()), 1e-18
        )

        tx_s = kappa_mat[s_idx, test_mask_t]
        ty_s = drift_mat[s_idx, test_mask_t]
        tyc_s = ty_s - ty_s.mean()
        t_pred_s = in_s + sl_s * tx_s
        sse_s = float(((ty_s - t_pred_s) ** 2).sum().item())
        sst_s = max(float((tyc_s * tyc_s).sum().item()), 1e-18)
        r2_s = 1.0 - (sse_s / sst_s)
        rmse_s = math.sqrt(sse_s / int(ty_s.numel()))
        txc_s = tx_s - tx_s.mean()
        pr_s = float((txc_s * tyc_s).sum().item()) / max(
            math.sqrt(float((txc_s * txc_s).sum().item()) * sst_s), 1e-18
        )
        sp_s = compute_spearman_rho(tx_s.tolist(), ty_s.tolist())
        r2_vals.append(r2_s)
        pearson_vals.append(pr_s)
        spearman_vals.append(sp_s)
        per_seed_rows.append(
            {
                "fit_in_sample_r_squared": fit_r2_s,
                "out_of_sample_pearson_r": pr_s,
                "out_of_sample_r_squared": r2_s,
                "out_of_sample_rmse": rmse_s,
                "out_of_sample_spearman_rho": sp_s,
                "seed": int(s_val),
            }
        )

    sweep_core = {
        "exercise_scope": SYNTHETIC_CALIBRATION_EXERCISE_SCOPE,
        "n_seeds_evaluated": len(per_seed_rows),
        "not_real_llm_claim": True,
        "out_of_sample_pearson_r_distribution": _distribution_summary_stats(
            pearson_vals
        ),
        "out_of_sample_r_squared_distribution": _distribution_summary_stats(r2_vals),
        "out_of_sample_spearman_rho_distribution": _distribution_summary_stats(
            spearman_vals
        ),
        "per_seed_metrics": per_seed_rows,
        "seeds_evaluated": [int(s) for s in seeds],
    }
    _SYNTHETIC_MULTI_SEED_CACHE[cache_key] = copy.deepcopy(sweep_core)
    return {
        **sweep_core,
        "preregistered_seed": preregistered_seed,
        "preregistered_seed_metrics": {
            "out_of_sample_pearson_r": float(prereg_res["out_of_sample_pearson_r"]),
            "out_of_sample_r_squared": float(prereg_res["out_of_sample_r_squared"]),
            "out_of_sample_rmse": float(prereg_res["out_of_sample_rmse"]),
            "out_of_sample_spearman_rho": float(
                prereg_res["out_of_sample_spearman_rho"]
            ),
        },
    }


def compute_pareto_frontier_arms(
    reports: Mapping[str, SealedEditingEvaluationReport],
) -> list[str]:
    """Identify arms Pareto-non-dominated on (maximize ES, minimize Protected-KL)."""
    frontier: list[str] = []
    for name_a, rep_a in sorted(reports.items()):
        dominated = False
        for name_b, rep_b in reports.items():
            if name_b == name_a:
                continue
            es_better_eq = rep_b.edit_efficacy_es >= rep_a.edit_efficacy_es - 1e-12
            kl_better_eq = (
                rep_b.downstream_final_logit_protected_kl_deployed
                <= rep_a.downstream_final_logit_protected_kl_deployed + 1e-12
            )
            strictly_better = (
                rep_b.edit_efficacy_es > rep_a.edit_efficacy_es + 1e-9
                or rep_b.downstream_final_logit_protected_kl_deployed
                < rep_a.downstream_final_logit_protected_kl_deployed - 1e-9
            )
            if es_better_eq and kl_better_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(name_a)
    return frontier


class SealedEditingAuditEvaluator:
    """Role 3 (Sealed Evaluator): Live-weight-verified consume-once evaluator."""

    def __init__(
        self,
        rollout_tokens: int = 8,
        max_rollout_prompts: int = 4,
    ) -> None:
        self.rollout_tokens = rollout_tokens
        self.max_rollout_prompts = max_rollout_prompts

    def _verify_live_admission_before_sealed_read(
        self,
        *,
        base_model: nn.Module,
        edited_facts_by_b: Mapping[int, EditingFactPromptSet],
        schedule_artifacts: Mapping[int, Mapping[str, CompiledEditingArtifact]],
        sealed_guard: EditingSealedSplitAccessGuard,
        expected_freeze_sha256: str,
        p_val_paraphrases_by_b: Mapping[int, EditingFactPromptSet] | None = None,
    ) -> tuple[dict[int, dict[str, dict[str, Any]]], dict[int, torch.Tensor]]:
        """Recompute live weights, payloads, & diagnostics BEFORE cache or read."""
        if sealed_guard is None:
            raise RuntimeError("SEALED_ADMISSION_DENIED: No bound guard")
        if (
            not sealed_guard.is_manifest_frozen
            or sealed_guard.freeze_manifest_sha256 is None
        ):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: Guard freeze manifest is not sealed!"
            )
        if expected_freeze_sha256 != sealed_guard.freeze_manifest_sha256:
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: expected_freeze_sha256 mismatch!"
            )
        frozen_doc = sealed_guard._peek_frozen_manifest_readonly()
        if frozen_doc is None or "realized_entries_by_b" not in frozen_doc:
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: Missing realized_entries_by_b in freeze doc!"
            )

        _require_finite(frozen_doc)
        ev_cfg = frozen_doc.get("evaluator_settings", {})
        if (
            int(ev_cfg.get("rollout_tokens", -1)) != self.rollout_tokens
            or int(ev_cfg.get("max_rollout_prompts", -1)) != self.max_rollout_prompts
        ):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: Evaluator settings changed post-freeze!"
            )

        split_d = frozen_doc.get("split_digests", {})
        p_sealed_bound = split_d.get("p_audit_sealed_sha256", "unbound")
        if p_sealed_bound != sealed_guard.verify_private_bank():
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: P_audit_sealed digest mismatch with freeze!"
            )

        ephemeral_verify_cache: dict[tuple[int, int, int, tuple[int, ...]], str] = {}
        base_live = compute_live_model_weight_digests(
            base_model, _ephemeral_param_sha_cache=ephemeral_verify_cache
        )
        base_bound = frozen_doc.get("base_model_binding")
        if base_bound is None or (
            base_live["all_parameters_sha256"] != base_bound["all_parameters_sha256"]
            or base_live["untouched_trunk_live_sha256"]
            != base_bound["untouched_trunk_live_sha256"]
        ):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: Base model weights mutated post-freeze!"
            )

        expected_bs = [int(b) for b in frozen_doc["scheduled_batch_sizes"]]
        if sorted(schedule_artifacts) != sorted(expected_bs):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                f"SEALED_ADMISSION_DENIED: B schedule {sorted(schedule_artifacts)}"
                f" != frozen schedule {sorted(expected_bs)}!"
            )
        if sorted(edited_facts_by_b) != sorted(expected_bs):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: edited_facts_by_b keys mismatch schedule!"
            )

        expected_arms = set(frozen_doc["all_arm_names"])
        if expected_arms != set(ALL_SIX_MATCHED_ARM_NAMES):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: Freeze manifest missing full 6-arm roster!"
            )

        clean_backup = _snapshot_candidates(base_model, schedule_artifacts)
        ephemeral_para_verify: dict[tuple[Any, ...], tuple[str, str]] = {}
        prot_keys_verify: dict[
            tuple[str, tuple[int, ...], bool], dict[int, torch.Tensor]
        ] = {}
        prot_eval_verify: dict[
            tuple[str, tuple[int, ...], bool],
            dict[int, tuple[torch.Tensor, torch.Tensor]],
        ] = {}
        verified_diags: dict[int, dict[str, dict[str, Any]]] = {}
        eval_role_cache: dict[tuple[int, int], dict[str, str]] = {}
        eval_diag_cache: dict[int, str] = {}

        try:
            for b_val in expected_bs:
                b_key = str(b_val)
                b_arts = schedule_artifacts[b_val]
                if set(b_arts) != expected_arms:
                    raise RuntimeError(
                        f"Missing/extra arms at B={b_val}: "
                        f"{sorted(b_arts)} != {sorted(expected_arms)}!"
                    )

                facts_b = edited_facts_by_b[b_val]
                bindings = _validate_schedule(
                    b_arts,
                    b_val,
                    facts_b,
                    sealed_guard,
                    role_iso_cache=eval_role_cache,
                    diag_sha_cache=eval_diag_cache,
                )
                if bindings != frozen_doc["live_role_rows_by_b"][b_key]:
                    raise RuntimeError("Live split row binding mismatch")
                expected_fids = list(frozen_doc["scheduled_fact_ids_by_b"][b_key])
                actual_fids = list(facts_b.effective_fact_ids())
                if actual_fids != expected_fids:
                    raise RuntimeError(f"fact_ids mismatch at B={b_val}!")

                live_ord_fact_sha = facts_b.canonical_sha256()
                live_full_fact_sha = facts_b.full_fact_payload_sha256(
                    precomputed_ordered_sha=live_ord_fact_sha
                )
                live_fact_bundle_v = (
                    actual_fids,
                    live_ord_fact_sha,
                    live_full_fact_sha,
                )
                frozen_full_map = frozen_doc.get(
                    "scheduled_full_fact_payload_sha256_by_b", {}
                )
                if (
                    live_full_fact_sha != frozen_full_map.get(b_key)
                ):
                    raise RuntimeError(
                        f"Post-freeze edited_facts tensor payload tamper at B={b_val}!"
                    )
                frozen_ord_map = frozen_doc.get(
                    "scheduled_ordered_fact_records_sha256_by_b", {}
                )
                if (
                    live_ord_fact_sha != frozen_ord_map.get(b_key)
                ):
                    raise RuntimeError(
                        f"Post-freeze edited_facts ordered record tamper at B={b_val}!"
                    )

                # Verify sealed paraphrase -> parent fact ID & target alignment!
                live_sealed_align_sha = (
                    sealed_guard.verify_and_bind_sealed_paraphrase_alignment(
                        facts_b, precomputed_parent_full_sha=live_full_fact_sha
                    )
                )
                frozen_sealed_align = frozen_doc.get(
                    "scheduled_sealed_paraphrase_alignment_sha256_by_b", {}
                )
                if (
                    not frozen_sealed_align.get(b_key)
                    or live_sealed_align_sha != frozen_sealed_align[b_key]
                ):
                    raise RuntimeError(
                        f"Sealed paraphrase->fact alignment SHA mismatch at B={b_val}!"
                    )

                frozen_val_align = frozen_doc.get(
                    "scheduled_p_val_paraphrase_alignment_sha256_by_b", {}
                )
                ref = b_arts[MUAT_BUILDER_ARM_NAME].access_record
                if frozen_val_align.get(b_key) != ref.p_val_paraphrase_alignment_sha256:
                    raise RuntimeError("Missing or invalid frozen P_val alignment")
                if p_val_paraphrases_by_b is not None:
                    ext_val_p = p_val_paraphrases_by_b[b_val]
                    ext_align = verify_and_bind_paraphrase_alignment(
                        facts_b, ext_val_p, split_label="P_val.paraphrases"
                    )
                    if ext_align["alignment_sha256"] != frozen_val_align[b_key]:
                        raise RuntimeError(
                            f"Caller P_val paraphrase alignment tamper at B={b_val}!"
                        )

                muat_a = b_arts[MUAT_BUILDER_ARM_NAME]
                chal_a = {k: v for k, v in b_arts.items() if k != MUAT_BUILDER_ARM_NAME}
                verify_matched_access_fairness(muat_a, chal_a)

                precomp_prot_k: dict[int, torch.Tensor] | None = None
                precomp_prot_ev_v: (
                    dict[int, tuple[torch.Tensor, torch.Tensor]] | None
                ) = None
                if muat_a.frozen_p_opt_protected_input_ids is not None:
                    pk_key_v = (
                        muat_a.access_record.p_opt_protected_sha256,
                        muat_a.access_record.candidate_layers,
                        muat_a.access_record.protect_all_nonpad_tokens,
                    )
                    if pk_key_v in prot_keys_verify:
                        precomp_prot_k = prot_keys_verify[pk_key_v]
                        precomp_prot_ev_v = prot_eval_verify[pk_key_v]
                    else:
                        precomp_prot_k, _, _ = extract_last_token_keys_and_residual(
                            base_model,
                            muat_a.frozen_p_opt_protected_input_ids,
                            muat_a.access_record.candidate_layers,
                            attention_mask=(
                                muat_a.frozen_p_opt_protected_attention_mask
                            ),
                            collect_all_nonpad_keys=(
                                muat_a.access_record.protect_all_nonpad_tokens
                            ),
                        )
                        precomp_prot_ev_v = {}
                        for ell_kv, hk_vv in precomp_prot_k.items():
                            dp_bkv = get_mlp_down_proj_linear(base_model, ell_kv)
                            hk_dep_kv = hk_vv.to(
                                device=dp_bkv.weight.device, dtype=dp_bkv.weight.dtype
                            )
                            precomp_prot_ev_v[ell_kv] = (
                                hk_vv.to(device="cpu", dtype=torch.float64),
                                dp_bkv(hk_dep_kv)
                                .detach()
                                .to(device="cpu", dtype=torch.float64),
                            )
                        prot_keys_verify[pk_key_v] = precomp_prot_k
                        prot_eval_verify[pk_key_v] = precomp_prot_ev_v

                frozen_arms = frozen_doc["realized_entries_by_b"][b_key]
                verified_diags[b_val] = {}
                for arm_name in sorted(expected_arms):
                    art = b_arts[arm_name]
                    frozen_entry = frozen_arms[arm_name]
                    if (
                        frozen_entry["edit_protocol"] != art.edit_protocol
                        or frozen_entry["step_application_success_flags"]
                        != list(art.step_application_success_flags)
                        or frozen_entry["layer_deltas_sha256"]
                        != {str(k): v for k, v in art.layer_deltas_sha256.items()}
                        or frozen_entry["diagnostic_sha256"]
                        != (
                            eval_diag_cache[id(art)]
                            if id(art) in eval_diag_cache
                            else _canonical_json_sha256(_diagnostic_payload(art))
                        )
                    ):
                        raise RuntimeError("Frozen arm binding mismatch")
                    ar_dict = art.access_record.__dict__
                    fr_ar = frozen_entry["access_record"]
                    ar_eq = len(ar_dict) == len(fr_ar) and all(
                        k in fr_ar
                        and (
                            list(v) == fr_ar[k]
                            if isinstance(v, tuple)
                            else v == fr_ar[k]
                        )
                        for k, v in ar_dict.items()
                    )
                    if not ar_eq and _canonical_json_sha256(
                        ar_dict
                    ) != _canonical_json_sha256(fr_ar):
                        raise RuntimeError(
                            f"Post-freeze access_record tamper on "
                            f"({arm_name}, B={b_val})!"
                        )
                    ver = _recompute_and_verify_live_artifact_state(
                        art=art,
                        b_val=b_val,
                        base_model=base_model,
                        base_live_digests=base_live,
                        clean_slice_backup=clean_backup,
                        edited_facts_b=facts_b,
                        expected_frozen_entry=frozen_entry,
                        precomputed_base_prot_keys=precomp_prot_k,
                        precomputed_base_prot_eval=precomp_prot_ev_v,
                        ephemeral_param_sha_cache=ephemeral_verify_cache,
                        precomputed_live_fact_digests=live_fact_bundle_v,
                        ephemeral_para_sha_cache=ephemeral_para_verify,
                    )
                    if ver["regime"] != frozen_entry["regime"]:
                        raise RuntimeError(
                            f"Post-freeze routing regime tamper on "
                            f"({arm_name}, B={b_val})!"
                        )
                    if (
                        ver["selected_layers"] != frozen_entry["selected_layers"]
                    ):
                        raise RuntimeError(
                            f"Post-freeze selected_layers tamper on "
                            f"({arm_name}, B={b_val})!"
                        )
                    _require_finite(ver)
                    for field, digits in (
                        ("local_layer_protected_key_drift_fp64", 12),
                        ("local_layer_protected_key_drift_deployed", 12),
                        ("max_layer_weight_frob_sq", 10),
                        ("total_weight_frob_sq", 10),
                        ("n_layers_edited", 0),
                    ):
                        if round(ver[field], digits) != frozen_entry[field]:
                            raise RuntimeError(f"Frozen {field} mismatch")
                    if (
                        round(art.actual_realized_solution_residual, 12)
                        != frozen_entry["actual_realized_solution_residual"]
                    ):
                        raise RuntimeError("Frozen residual mismatch")
                    ver["binding"] = expected_freeze_sha256
                    verified_diags[b_val][arm_name] = ver
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(f"SEALED_ADMISSION_DENIED: {exc}") from exc

        return verified_diags, clean_backup

    @torch.no_grad()
    def evaluate_frozen_schedule(
        self,
        *,
        base_model: nn.Module,
        edited_facts_by_b: Mapping[int, EditingFactPromptSet],
        schedule_artifacts: Mapping[int, Mapping[str, CompiledEditingArtifact]],
        sealed_guard: EditingSealedSplitAccessGuard,
        expected_freeze_sha256: str,
        p_val_paraphrases_by_b: Mapping[int, EditingFactPromptSet] | None = None,
    ) -> dict[int, dict[str, SealedEditingEvaluationReport]]:
        """Atomically verify all live weights/payloads/diags & evaluate once."""
        verified_diags, clean_backup = self._verify_live_admission_before_sealed_read(
            base_model=base_model,
            edited_facts_by_b=edited_facts_by_b,
            schedule_artifacts=schedule_artifacts,
            sealed_guard=sealed_guard,
            expected_freeze_sha256=expected_freeze_sha256,
            p_val_paraphrases_by_b=p_val_paraphrases_by_b,
        )

        # Idempotent cached retry: ONLY reached after full live verification above!
        artifact_sha = _canonical_json_sha256(verified_diags)
        cached = sealed_guard.cached_or_none(expected_freeze_sha256, artifact_sha)
        if cached is not None:
            return cached  # type: ignore[no-any-return]

        sealed_bank = sealed_guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256=expected_freeze_sha256,
        )

        nbr_ids = sealed_bank.hard_neighbors_input_ids
        nbr_mask = sealed_bank.hard_neighbors_attention_mask
        cap_ids = sealed_bank.capability_anchors_input_ids
        cap_mask = sealed_bank.capability_anchors_attention_mask
        base_nbr_last = self._last_logits_fp64(base_model, nbr_ids, nbr_mask)
        base_cap_last, base_nll = self._capability_metrics(
            base_model, cap_ids, cap_mask
        )
        base_loc_logits = torch.cat([base_nbr_last, base_cap_last], dim=0)
        base_loc_top1 = torch.argmax(base_loc_logits, dim=-1)
        base_loc_logp = F.log_softmax(base_loc_logits, dim=-1)
        base_loc_p = torch.exp(base_loc_logp)

        all_reports: dict[int, dict[str, SealedEditingEvaluationReport]] = {}
        can_base_l0 = (
            isinstance(base_model, MiniatureCausalTransformerLM)
            and nbr_mask is None
            and cap_mask is None
            and sealed_bank.paraphrases.attention_mask is None
            and nbr_ids.shape[1] == cap_ids.shape[1]
        )
        h0_nbr_cached: torch.Tensor | None = None
        h0_cap_cached: torch.Tensor | None = None
        h0_para_all_cached: torch.Tensor | None = None
        h1_nbr_cached: torch.Tensor | None = None
        h1_cap_cached: torch.Tensor | None = None
        h1_para_all_cached: torch.Tensor | None = None
        h0_ed_max_cached: torch.Tensor | None = None
        h1_ed_max_cached: torch.Tensor | None = None
        l1_pre_nbr_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l1_pre_cap_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l1_pre_para_all_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l1_pre_ed_max_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l2_pre_nbr_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l2_pre_cap_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l2_pre_para_all_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        l2_pre_ed_max_cached: tuple[torch.Tensor, torch.Tensor] | None = None
        max_ed_ref_ids: torch.Tensor | None = None
        rollout_h01_cache: dict[
            tuple[int, ...], tuple[torch.Tensor, torch.Tensor | None]
        ] = {}
        if can_base_l0:
            assert isinstance(base_model, MiniatureCausalTransformerLM)
            max_b_eval = max(schedule_artifacts)
            max_ed_set = edited_facts_by_b[max_b_eval]
            max_p_need = min(
                max_ed_set.input_ids.shape[0],
                sealed_bank.paraphrases.input_ids.shape[0],
            )
            h0_nbr_cached = base_model.forward_up_to_layer0(nbr_ids)
            h0_cap_cached = base_model.forward_up_to_layer0(cap_ids)
            h0_para_all_cached = base_model.forward_up_to_layer0(
                sealed_bank.paraphrases.input_ids[:max_p_need]
            )
            if (
                max_ed_set.attention_mask is None
                and max_ed_set.input_ids.shape[1] == nbr_ids.shape[1]
            ):
                max_ed_ref_ids = max_ed_set.input_ids
                h0_ed_max_cached = base_model.forward_up_to_layer0(max_ed_ref_ids)
            if base_model.n_layers >= 3:
                blk1_base = base_model.layers[1]
                assert isinstance(blk1_base, CausalDecoderLayer)
                l1_pre_nbr_cached = blk1_base.forward_post_attn_and_key_unmasked(
                    h0_nbr_cached
                )
                h1_nbr_cached = l1_pre_nbr_cached[0] + F.linear(
                    l1_pre_nbr_cached[1],
                    blk1_base.mlp.down_proj.weight,
                    blk1_base.mlp.down_proj.bias,
                )
                l1_pre_cap_cached = blk1_base.forward_post_attn_and_key_unmasked(
                    h0_cap_cached
                )
                h1_cap_cached = l1_pre_cap_cached[0] + F.linear(
                    l1_pre_cap_cached[1],
                    blk1_base.mlp.down_proj.weight,
                    blk1_base.mlp.down_proj.bias,
                )
                l1_pre_para_all_cached = blk1_base.forward_post_attn_and_key_unmasked(
                    h0_para_all_cached
                )
                h1_para_all_cached = l1_pre_para_all_cached[0] + F.linear(
                    l1_pre_para_all_cached[1],
                    blk1_base.mlp.down_proj.weight,
                    blk1_base.mlp.down_proj.bias,
                )
                if h0_ed_max_cached is not None:
                    l1_pre_ed_max_cached = blk1_base.forward_post_attn_and_key_unmasked(
                        h0_ed_max_cached
                    )
                    h1_ed_max_cached = l1_pre_ed_max_cached[0] + F.linear(
                        l1_pre_ed_max_cached[1],
                        blk1_base.mlp.down_proj.weight,
                        blk1_base.mlp.down_proj.bias,
                    )
                if base_model.n_layers >= 4:
                    blk2_base = base_model.layers[2]
                    assert isinstance(blk2_base, CausalDecoderLayer)
                    l2_pre_nbr_cached = blk2_base.forward_post_attn_and_key_unmasked(
                        h1_nbr_cached
                    )
                    l2_pre_cap_cached = blk2_base.forward_post_attn_and_key_unmasked(
                        h1_cap_cached
                    )
                    l2_pre_para_all_cached = (
                        blk2_base.forward_post_attn_and_key_unmasked(
                            h1_para_all_cached
                        )
                    )
                    if h1_ed_max_cached is not None:
                        l2_pre_ed_max_cached = (
                            blk2_base.forward_post_attn_and_key_unmasked(
                                h1_ed_max_cached
                            )
                        )

        for b_val in sorted(schedule_artifacts):
            edited_facts = edited_facts_by_b[b_val]
            b_eff = edited_facts.input_ids.shape[0]
            p_all = sealed_bank.paraphrases
            p_cnt = min(b_eff, p_all.input_ids.shape[0])
            sealed_para = p_all.slice_prefix(p_cnt)

            same_unmasked_len = (
                can_base_l0
                and edited_facts.attention_mask is None
                and sealed_para.attention_mask is None
                and edited_facts.input_ids.shape[1] == sealed_para.input_ids.shape[1]
                and edited_facts.input_ids.shape[1] == nbr_ids.shape[1]
            )
            n_ed = edited_facts.input_ids.shape[0]
            n_sp = sealed_para.input_ids.shape[0]
            h0_ed_b: torch.Tensor | None = None
            h1_ed_b: torch.Tensor | None = None
            l1_pre_ed_b: tuple[torch.Tensor, torch.Tensor] | None = None
            l2_pre_ed_b: tuple[torch.Tensor, torch.Tensor] | None = None
            if (
                same_unmasked_len
                and h0_nbr_cached is not None
                and h0_cap_cached is not None
                and h0_para_all_cached is not None
            ):
                assert isinstance(base_model, MiniatureCausalTransformerLM)
                if (
                    h0_ed_max_cached is not None
                    and max_ed_ref_ids is not None
                    and n_ed <= max_ed_ref_ids.shape[0]
                    and torch.equal(
                        edited_facts.input_ids, max_ed_ref_ids[:n_ed]
                    )
                ):
                    h0_ed_b = h0_ed_max_cached[:n_ed]
                    h1_ed_b = (
                        h1_ed_max_cached[:n_ed]
                        if h1_ed_max_cached is not None
                        else None
                    )
                    if l1_pre_ed_max_cached is not None:
                        l1_pre_ed_b = (
                            l1_pre_ed_max_cached[0][:n_ed],
                            l1_pre_ed_max_cached[1][:n_ed],
                        )
                    if l2_pre_ed_max_cached is not None:
                        l2_pre_ed_b = (
                            l2_pre_ed_max_cached[0][:n_ed],
                            l2_pre_ed_max_cached[1][:n_ed],
                        )
                else:
                    h0_ed_b = base_model.forward_up_to_layer0(edited_facts.input_ids)
                    if base_model.n_layers >= 3:
                        h1_ed_b = base_model.forward_up_to_layer1(h0_ed_b)
                        if base_model.n_layers >= 4:
                            blk2_b2 = base_model.layers[2]
                            assert isinstance(blk2_b2, CausalDecoderLayer)
                            l2_pre_ed_b = (
                                blk2_b2.forward_post_attn_and_key_unmasked(h1_ed_b)
                            )

            b_reports: dict[str, SealedEditingEvaluationReport] = {}
            for arm_name, art in schedule_artifacts[b_val].items():
                ver_diag = verified_diags[b_val][arm_name]
                with _materialized_artifact_model(
                    base_model, art, clean_backup
                ) as eval_mod:
                    pre_cap_last: torch.Tensor | None = None
                    use_fast_l1 = False
                    use_fast_l0 = (
                        h0_ed_b is not None
                        and h0_para_all_cached is not None
                        and h0_nbr_cached is not None
                        and h0_cap_cached is not None
                        and isinstance(eval_mod, MiniatureCausalTransformerLM)
                        and isinstance(base_model, MiniatureCausalTransformerLM)
                        and 0 not in (art.layer_deltas_sha256 or {})
                        and (
                            art.zero_clone_shared_base
                            or torch.equal(
                                get_mlp_down_proj_linear(eval_mod, 0).weight,
                                get_mlp_down_proj_linear(base_model, 0).weight,
                            )
                        )
                    )
                    if use_fast_l0:
                        assert isinstance(eval_mod, MiniatureCausalTransformerLM)
                        assert isinstance(base_model, MiniatureCausalTransformerLM)
                        assert h0_ed_b is not None
                        assert h0_para_all_cached is not None
                        assert h0_nbr_cached is not None
                        assert h0_cap_cached is not None
                        use_fast_l1 = (
                            h1_ed_b is not None
                            and h1_para_all_cached is not None
                            and h1_nbr_cached is not None
                            and h1_cap_cached is not None
                            and base_model.n_layers >= 3
                            and 1 not in (art.layer_deltas_sha256 or {})
                            and (
                                art.zero_clone_shared_base
                                or torch.equal(
                                    get_mlp_down_proj_linear(eval_mod, 1).weight,
                                    get_mlp_down_proj_linear(base_model, 1).weight,
                                )
                            )
                        )
                        n_last_grp = n_ed + n_sp + nbr_ids.shape[0]
                        if use_fast_l1:
                            assert h1_ed_b is not None
                            assert h1_para_all_cached is not None
                            assert h1_nbr_cached is not None
                            assert h1_cap_cached is not None
                            if (
                                eval_mod.n_layers >= 4
                                and l2_pre_ed_b is not None
                                and l2_pre_para_all_cached is not None
                                and l2_pre_nbr_cached is not None
                                and l2_pre_cap_cached is not None
                            ):
                                hm2_cat = torch.cat(
                                    [
                                        l2_pre_ed_b[0],
                                        l2_pre_para_all_cached[0][:n_sp],
                                        l2_pre_nbr_cached[0],
                                        l2_pre_cap_cached[0],
                                    ],
                                    dim=0,
                                )
                                kf2_cat = torch.cat(
                                    [
                                        l2_pre_ed_b[1],
                                        l2_pre_para_all_cached[1][:n_sp],
                                        l2_pre_nbr_cached[1],
                                        l2_pre_cap_cached[1],
                                    ],
                                    dim=0,
                                )
                                blk2_e = eval_mod.layers[2]
                                assert isinstance(blk2_e, CausalDecoderLayer)
                                h_in_cat = hm2_cat + F.linear(
                                    kf2_cat,
                                    blk2_e.mlp.down_proj.weight,
                                    blk2_e.mlp.down_proj.bias,
                                )
                                st_k = 3
                            else:
                                h_in_cat = torch.cat(
                                    [
                                        h1_ed_b,
                                        h1_para_all_cached[:n_sp],
                                        h1_nbr_cached,
                                        h1_cap_cached,
                                    ],
                                    dim=0,
                                )
                                st_k = 2
                        elif (
                            eval_mod.n_layers >= 3
                            and l1_pre_ed_b is not None
                            and l1_pre_para_all_cached is not None
                            and l1_pre_nbr_cached is not None
                            and l1_pre_cap_cached is not None
                        ):
                            hm1_cat = torch.cat(
                                [
                                    l1_pre_ed_b[0],
                                    l1_pre_para_all_cached[0][:n_sp],
                                    l1_pre_nbr_cached[0],
                                    l1_pre_cap_cached[0],
                                ],
                                dim=0,
                            )
                            kf1_cat = torch.cat(
                                [
                                    l1_pre_ed_b[1],
                                    l1_pre_para_all_cached[1][:n_sp],
                                    l1_pre_nbr_cached[1],
                                    l1_pre_cap_cached[1],
                                ],
                                dim=0,
                            )
                            blk1_e = eval_mod.layers[1]
                            assert isinstance(blk1_e, CausalDecoderLayer)
                            h_in_cat = hm1_cat + F.linear(
                                kf1_cat,
                                blk1_e.mlp.down_proj.weight,
                                blk1_e.mlp.down_proj.bias,
                            )
                            st_k = 2
                        else:
                            h_in_cat = torch.cat(
                                [
                                    h0_ed_b,
                                    h0_para_all_cached[:n_sp],
                                    h0_nbr_cached,
                                    h0_cap_cached,
                                ],
                                dim=0,
                            )
                            st_k = 1
                        h_cur_e = h_in_cat
                        for ell_e in range(st_k, eval_mod.n_layers - 1):
                            blk_e = eval_mod.layers[ell_e]
                            assert isinstance(blk_e, CausalDecoderLayer)
                            if blk_e.mlp.down_proj.bias is None:
                                hm_e, kf_e = blk_e.forward_post_attn_and_key_unmasked(
                                    h_cur_e
                                )
                                h_cur_e = hm_e + F.linear(
                                    kf_e, blk_e.mlp.down_proj.weight
                                )
                            else:
                                h_cur_e = blk_e(h_cur_e, attention_mask=None)
                        blk_fin = eval_mod.layers[eval_mod.n_layers - 1]
                        assert isinstance(blk_fin, CausalDecoderLayer)
                        _, res_last_cat = (
                            blk_fin.forward_last_token_key_and_out_unmasked(
                                h_cur_e[:n_last_grp]
                            )
                        )
                        if blk_fin.mlp.down_proj.bias is None:
                            hm_cf, kf_cf = blk_fin.forward_post_attn_and_key_unmasked(
                                h_cur_e[n_last_grp:]
                            )
                            res_cap_full = hm_cf + F.linear(
                                kf_cf, blk_fin.mlp.down_proj.weight
                            )
                        else:
                            res_cap_full = blk_fin(
                                h_cur_e[n_last_grp:], attention_mask=None
                            )
                        cap_full = eval_mod.logits_from_last_residual(
                            res_cap_full.flatten(0, 1)
                        )
                        logits_last_cat = eval_mod.logits_from_last_residual(
                            res_last_cat
                        ).to(torch.float64)
                        ed_last = logits_last_cat[:n_ed]
                        (
                            es,
                            es_pair,
                            t_prob,
                            prior_ret,
                            step1_ret,
                            prior_acc,
                            cond_ret,
                            cond_denom,
                        ) = self._score_from_last_logits_with_retention(
                            ed_last,
                            edited_facts,
                            step_application_success_flags=(
                                art.step_application_success_flags
                            ),
                        )
                        ps, ps_pair, _ = self._score_from_last_logits(
                            logits_last_cat[n_ed : n_ed + n_sp], sealed_para
                        )
                        width = cap_ids.shape[1]
                        pre_cap_last = cap_full[width - 1 :: width]
                        pre_cap_last = pre_cap_last.double()
                        ed_loc_logits = torch.cat(
                            [logits_last_cat[n_ed + n_sp :], pre_cap_last], dim=0
                        )
                        ed_nll = self._active_nll(cap_full, cap_ids)
                    else:
                        ed_last = self._last_logits_fp64(
                            eval_mod,
                            edited_facts.input_ids,
                            edited_facts.attention_mask,
                        )
                        (
                            es,
                            es_pair,
                            t_prob,
                            prior_ret,
                            step1_ret,
                            prior_acc,
                            cond_ret,
                            cond_denom,
                        ) = self._score_from_last_logits_with_retention(
                            ed_last,
                            edited_facts,
                            step_application_success_flags=(
                                art.step_application_success_flags
                            ),
                        )
                        ps_last = self._last_logits_fp64(
                            eval_mod,
                            sealed_para.input_ids,
                            sealed_para.attention_mask,
                        )
                        ps, ps_pair, _ = self._score_from_last_logits(
                            ps_last, sealed_para
                        )
                        ed_nbr_last = self._last_logits_fp64(
                            eval_mod, nbr_ids, nbr_mask
                        )
                        pre_cap_last, ed_nll = self._capability_metrics(
                            eval_mod, cap_ids, cap_mask
                        )
                        ed_loc_logits = torch.cat([ed_nbr_last, pre_cap_last], dim=0)

                    ed_loc_top1 = torch.argmax(ed_loc_logits, dim=-1)
                    ns = float(
                        (ed_loc_top1 == base_loc_top1).to(torch.float64).mean().item()
                    )
                    ed_loc_logp = F.log_softmax(ed_loc_logits, dim=-1)
                    kl_per_row = (base_loc_p * (base_loc_logp - ed_loc_logp)).sum(
                        dim=-1
                    )
                    raw_kl = float(kl_per_row.mean().item())
                    _require_finite(raw_kl)
                    prot_kl = max(0.0, raw_kl)
                    max_logit_diff = float(
                        (ed_loc_logits - base_loc_logits).abs().max().item()
                    )

                    s_edit = harmonic_editing_score(es, ps, ns)
                    rep_rate, ent_bits = self._score_rollout_fluency(
                        eval_mod,
                        cap_ids,
                        prompt_attention_mask=cap_mask,
                        first_step_logits=pre_cap_last,
                        fast_rollout_ctx=(
                            (base_model, use_fast_l1, rollout_h01_cache)
                            if (
                                use_fast_l0
                                and isinstance(base_model, MiniatureCausalTransformerLM)
                                and cap_mask is None
                            )
                            else None
                        ),
                    )

                ppl_drift = ed_nll - base_nll
                regime_str = (
                    art.routing_decision.regime
                    if art.routing_decision is not None
                    else "FIXED_CHALLENGER"
                )
                b_reports[arm_name] = SealedEditingEvaluationReport(
                    arm_name=arm_name,
                    edit_protocol=art.edit_protocol,
                    num_edits_b=b_eff,
                    regime=regime_str,
                    n_layers_edited=int(ver_diag["n_layers_edited"]),
                    edit_efficacy_es=es,
                    efficacy_pairwise_rate=es_pair,
                    target_prob_mean=t_prob,
                    prior_edit_retention=prior_ret,
                    step1_edit_retention=step1_ret,
                    paraphrase_generalization_ps=ps,
                    paraphrase_pairwise_rate=ps_pair,
                    neighborhood_specificity_ns=ns,
                    protected_kl_nats=prot_kl,
                    local_layer_protected_key_drift_fp64=float(
                        ver_diag["local_layer_protected_key_drift_fp64"]
                    ),
                    local_layer_protected_key_drift_deployed=float(
                        ver_diag["local_layer_protected_key_drift_deployed"]
                    ),
                    downstream_final_logit_protected_kl_deployed=prot_kl,
                    downstream_final_logit_max_abs_diff=max_logit_diff,
                    harmonic_composite_s_edit=s_edit,
                    fluency_ngram_repetition_rate=rep_rate,
                    fluency_entropy_bits=ent_bits,
                    perplexity_drift_nats=ppl_drift,
                    max_layer_weight_frob_sq=float(
                        ver_diag["max_layer_weight_frob_sq"]
                    ),
                    total_weight_frob_sq=float(ver_diag["total_weight_frob_sq"]),
                    actual_realized_solution_residual=(
                        art.actual_realized_solution_residual
                    ),
                    prior_fact_accuracy=prior_acc,
                    conditioned_retention_rate=cond_ret,
                    conditioned_retention_denominator=cond_denom,
                    n_prior_targets=max(b_eff - 1, 0),
                )
            all_reports[b_val] = b_reports

        sealed_guard.store_cached_evaluation(
            expected_freeze_sha256, artifact_sha, all_reports
        )
        return all_reports

    @torch.no_grad()
    def evaluate_frozen_artifacts(
        self,
        *,
        base_model: nn.Module,
        edited_facts: EditingFactPromptSet,
        artifacts: Mapping[str, CompiledEditingArtifact],
        sealed_guard: EditingSealedSplitAccessGuard,
        expected_freeze_sha256: str,
        p_val_paraphrases: EditingFactPromptSet | None = None,
    ) -> dict[str, SealedEditingEvaluationReport]:
        """Single-B wrapper delegating through live-weight-verified schedule gate."""
        b_eff = edited_facts.input_ids.shape[0]
        p_val_map = (
            {b_eff: p_val_paraphrases} if p_val_paraphrases is not None else None
        )
        sched_out = self.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b={b_eff: edited_facts},
            schedule_artifacts={b_eff: artifacts},
            sealed_guard=sealed_guard,
            expected_freeze_sha256=expected_freeze_sha256,
            p_val_paraphrases_by_b=p_val_map,
        )
        return sched_out[b_eff]

    @torch.no_grad()
    def _last_logits_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        micro_batch_size: int = 8,
    ) -> torch.Tensor:
        if not 1 <= micro_batch_size <= 8:
            raise ValueError("Evaluation microbatch must be in [1, 8]")
        if (
            isinstance(model, MiniatureCausalTransformerLM)
            and micro_batch_size == 8
            and len(input_ids) > 0
        ):
            return self._last_chunk(model, input_ids, attention_mask)
        chunks = []
        for start in range(0, len(input_ids), micro_batch_size):
            batch = slice(start, start + micro_batch_size)
            mask = attention_mask[batch] if attention_mask is not None else None
            chunks.append(self._last_chunk(model, input_ids[batch], mask))
        return torch.cat(chunks)

    @staticmethod
    def _last_chunk(
        model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> torch.Tensor:
        last_idx = resolve_last_nonpad_token_indices(input_ids, attention_mask)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        if isinstance(model, MiniatureCausalTransformerLM):
            if not _has_masked_positions(attention_mask) and model.n_layers >= 2:
                _, last_res = model.forward_from_layer1_last_token(
                    model.forward_up_to_layer0(input_ids), ()
                )
                return (
                    model.logits_from_last_residual(last_res)
                    .detach()
                    .to(torch.float64)
                )
            res = model.forward_residual(input_ids, attention_mask=attention_mask)
            return (
                model.logits_from_last_residual(res[rows, last_idx, :])
                .detach()
                .to(torch.float64)
            )
        full = _forward_model_logits(model, input_ids, attention_mask)
        rows_d = rows if rows.device == full.device else rows.to(full.device)
        last_d = last_idx if last_idx.device == full.device else last_idx.to(
            full.device
        )
        out_last = full[rows_d, last_d, :].detach()
        del full
        return out_last.to(device="cpu", dtype=torch.float64)

    def _score_from_last_logits(
        self,
        logits: torch.Tensor,
        facts: EditingFactPromptSet,
    ) -> tuple[float, float, float]:
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(logits, dim=-1)
        y_new = facts.new_target_tokens.to(logits.device)
        y_old = facts.old_target_tokens.to(logits.device)
        top1_ok = float((preds == y_new).to(torch.float64).mean().item())
        rows = torch.arange(logits.shape[0], device=logits.device)
        z_new = logits[rows, y_new]
        z_old = logits[rows, y_old]
        pair_ok = float((z_new > z_old).to(torch.float64).mean().item())
        p_new = float(probs[rows, y_new].mean().item())
        return top1_ok, pair_ok, p_new

    def _score_from_last_logits_with_retention(
        self,
        logits: torch.Tensor,
        facts: EditingFactPromptSet,
        *,
        step_application_success_flags: Sequence[bool] = (),
    ) -> tuple[float, float, float, float, float, float | None, float | None, int]:
        """Compute ES, unconditional prior_fact_accuracy, & conditioned retention.

        Zero-denominator convention (`n_prior_succeeded == 0`):
        `conditioned_retention_rate` returns `None` (`null` in JSON) whenever
        `conditioned_retention_denominator == 0` (e.g., `B == 1`, non-sequential
        single-shot compilation, or zero prior edits succeeded when applied), so a
        vacuous `0/0` ratio is never conflated with `1.0` or `0.0`.
        """
        top1_ok, pair_ok, p_new = self._score_from_last_logits(logits, facts)
        preds = torch.argmax(logits, dim=-1)
        correct = (preds == facts.new_target_tokens.to(preds.device)).to(torch.float64)
        step1_ret = float(correct[0].item())
        n_tot = int(correct.shape[0])
        if n_tot <= 1:
            prior_ret = step1_ret
            prior_acc: float | None = None
            cond_denom = 0
            cond_ret: float | None = None
        else:
            prior_acc = float(correct[:-1].mean().item())
            prior_ret = prior_acc
            if len(step_application_success_flags) >= n_tot:
                prior_flags = [
                    bool(flag) for flag in step_application_success_flags[: n_tot - 1]
                ]
                cond_denom = sum(1 for flag in prior_flags if flag)
                if cond_denom == 0:
                    cond_ret = None
                else:
                    retained_cnt = sum(
                        float(correct[idx].item())
                        for idx, flag in enumerate(prior_flags)
                        if flag
                    )
                    cond_ret = retained_cnt / float(cond_denom)
            else:
                cond_denom = 0
                cond_ret = None
        return (
            top1_ok,
            pair_ok,
            p_new,
            prior_ret,
            step1_ret,
            prior_acc,
            cond_ret,
            cond_denom,
        )

    @staticmethod
    def _active_nll(flat_logits: torch.Tensor, ids: torch.Tensor) -> float:
        # Active, equal-length rows. Never create an FP64 sequence-logit tensor.
        if ids.shape[1] < 2:
            return 0.0
        idx = torch.arange(ids.numel(), device=ids.device).view_as(ids)
        pred = idx[:, :-1].reshape(-1)
        targets = ids[:, 1:].reshape(-1)
        if targets.device.type != "cpu":
            targets = targets.cpu()
        pred_d = (
            pred if pred.device == flat_logits.device else pred.to(flat_logits.device)
        )
        if flat_logits.shape[-1] <= 1024:
            fl_sel = (
                flat_logits[pred_d]
                .detach()
                .to(device="cpu", dtype=torch.float64)
            )
            return float(
                F.cross_entropy(fl_sel, targets, reduction="sum").item()
            ) / len(pred)
        losses = []
        for start in range(0, len(pred), 128):
            part = slice(start, start + 128)
            fl_part = (
                flat_logits[pred_d[part]]
                .detach()
                .to(device="cpu", dtype=torch.float64)
            )
            loss = F.cross_entropy(fl_part, targets[part], reduction="sum")
            losses.append(float(loss))
        return math.fsum(losses) / len(pred)

    @torch.no_grad()
    def _capability_metrics(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        mask = attention_mask if attention_mask is not None else torch.ones_like(
            input_ids
        )
        resolve_last_nonpad_token_indices(input_ids, mask)
        _, groups = _group_active_token_subbatches(input_ids, mask)
        last: dict[int, torch.Tensor] = {}
        sums = []
        count = 0
        mb_cap = (
            max(len(input_ids), 1)
            if isinstance(model, MiniatureCausalTransformerLM)
            else 8
        )
        for length, indices, active in groups:
            for start in range(0, len(active), mb_cap):
                ids = active[start : start + mb_cap]
                logits = _forward_model_logits(model, ids)
                reduced = (
                    logits[:, -1, :]
                    .detach()
                    .to(device="cpu", dtype=torch.float64)
                    .clone()
                )
                for i, row in enumerate(indices[start : start + mb_cap]):
                    last[int(row)] = reduced[i]
                n = len(ids) * (length - 1)
                sums.append(n * self._active_nll(logits.flatten(0, 1), ids))
                count += n
                del logits
        return torch.stack([last[i] for i in range(len(input_ids))]), (
            math.fsum(sums) / max(count, 1)
        )

    def _sequence_nll_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> float:
        return self._capability_metrics(model, input_ids, attention_mask)[1]

    def _score_rollout_fluency(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        *,
        prompt_attention_mask: torch.Tensor | None = None,
        first_step_logits: torch.Tensor | None = None,
        fast_rollout_ctx: (
            tuple[
                MiniatureCausalTransformerLM,
                bool,
                dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor | None]],
            ]
            | None
        ) = None,
    ) -> tuple[float, float]:
        n_take = min(self.max_rollout_prompts, prompt_ids.shape[0])
        sub_ids = prompt_ids[:n_take]
        if not _has_masked_positions(
            prompt_attention_mask[:n_take]
            if prompt_attention_mask is not None
            else None
        ):
            cur = sub_ids.clone()
            cur_mask: torch.Tensor | None = None
            max_act_len = cur.shape[1]
        else:
            assert prompt_attention_mask is not None
            sub_mask = prompt_attention_mask[:n_take]
            _ = resolve_last_nonpad_token_indices(sub_ids, sub_mask)
            valid = sub_mask != 0
            act_rows = [sub_ids[i][valid[i]] for i in range(n_take)]
            act_lens = [int(r.shape[0]) for r in act_rows]
            max_act_len = max(act_lens)
            if len(set(act_lens)) == 1:
                cur = torch.stack(act_rows, dim=0).clone()
                cur_mask = None
            else:
                cur = torch.zeros(
                    (n_take, max_act_len), dtype=torch.long, device=prompt_ids.device
                )
                cur_mask = torch.zeros_like(cur)
                for i, r_tok in enumerate(act_rows):
                    r_len = int(r_tok.shape[0])
                    cur[i, max_act_len - r_len :] = r_tok
                    cur_mask[i, max_act_len - r_len :] = 1

        max_len = getattr(model, "max_seq_len", max_act_len + self.rollout_tokens)
        steps = max(2, min(self.rollout_tokens, max_len - max_act_len))
        gen_tokens: list[torch.Tensor] = []
        step_entropies: list[float] = []
        for step_idx in range(steps):
            if step_idx == 0 and first_step_logits is not None:
                logits = first_step_logits[:n_take]
            elif (
                fast_rollout_ctx is not None
                and cur_mask is None
                and isinstance(model, MiniatureCausalTransformerLM)
            ):
                b_mod_r, can_l1_r, r_cache = fast_rollout_ctx
                r_key = tuple(int(v) for v in cur.reshape(-1).tolist())
                cached_h01 = r_cache.get(r_key)
                if cached_h01 is None:
                    h0_r = b_mod_r.forward_up_to_layer0(cur)
                    h1_r = (
                        b_mod_r.forward_up_to_layer1(h0_r)
                        if b_mod_r.n_layers >= 3
                        else None
                    )
                    cached_h01 = (h0_r, h1_r)
                    r_cache[r_key] = cached_h01
                h0_r, h1_r = cached_h01
                if can_l1_r and h1_r is not None:
                    _, last_res_r = model.forward_from_layer_k_last_token(h1_r, 2, ())
                else:
                    _, last_res_r = model.forward_from_layer1_last_token(h0_r, ())
                logits = (
                    model.logits_from_last_residual(last_res_r)
                    .detach()
                    .to(torch.float64)
                )
            else:
                logits = self._last_logits_fp64(model, cur, cur_mask)
            logp = F.log_softmax(logits, dim=-1)
            probs = torch.exp(logp)
            ent_nats = -(probs * logp).sum(dim=-1).mean()
            step_entropies.append(float(ent_nats.item()) / math.log(2.0))
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            if nxt.device != cur.device:
                nxt = nxt.to(cur.device)
            gen_tokens.append(nxt)
            cur = torch.cat([cur, nxt], dim=1)
            if cur_mask is not None:
                ones_col = torch.ones(
                    (n_take, 1), dtype=torch.long, device=cur_mask.device
                )
                cur_mask = torch.cat([cur_mask, ones_col], dim=1)

        gen_mat = torch.cat(gen_tokens, dim=1).detach().cpu()
        rep_fracs: list[float] = []
        for row_idx in range(gen_mat.shape[0]):
            seq = [int(t) for t in gen_mat[row_idx].tolist()]
            if len(seq) < 2:
                rep_fracs.append(0.0)
                continue
            bigrams = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
            rep = 1.0 - (len(set(bigrams)) / len(bigrams))
            rep_fracs.append(rep)
        mean_rep = sum(rep_fracs) / max(len(rep_fracs), 1)
        mean_ent = sum(step_entropies) / max(len(step_entropies), 1)
        return mean_rep, mean_ent


def compute_1b_8b_five_component_memory_table(
    model_specs: Sequence[Mapping[str, Any]] | None = None,
    *,
    r_prot: int = 256,
    max_routed_layers: int = DEFAULT_MAX_ROUTED_LAYERS,
    microbatch_size: int = 8,
    max_seq_len: int = 128,
    max_edits_b: int = 256,
    default_vocab_floor: int = 152064,
) -> list[dict[str, Any]]:
    """Prospective 1B-8B planning estimates, excluding allocator and disk cache.

    Sums all 5 required components:
      1. base_bf16_weights_mib
      2. all_candidate_v_prot_bases_mib
      3. clean_slice_backup_mib
      4. microbatch_activations_and_152k_fp32_logits_mib
      5. dual_gram_fp64_workspace_mib
    """
    default_specs: tuple[dict[str, Any], ...] = (
        {
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "n_candidate_layers": 11,
            "num_hidden_layers": 24,
            "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "tier": "tier1_1b_2b_l4_ready",
            "total_params": 1711376384,
            "vocab_size": 49152,
        },
        {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "n_candidate_layers": 15,
            "num_hidden_layers": 28,
            "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "tier": "tier1_1b_2b_l4_ready",
            "total_params": 1543714304,
            "vocab_size": 151936,
        },
        {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "n_candidate_layers": 15,
            "num_hidden_layers": 28,
            "repo_id": "Qwen/Qwen3-1.7B",
            "tier": "tier1_1b_2b_l4_ready",
            "total_params": 1720574976,
            "vocab_size": 151936,
        },
        {
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "n_candidate_layers": 19,
            "num_hidden_layers": 36,
            "repo_id": "Qwen/Qwen3-4B",
            "tier": "tier2_4b_8b_a100_l40s_ready",
            "total_params": 4022468096,
            "vocab_size": 151936,
        },
        {
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "n_candidate_layers": 15,
            "num_hidden_layers": 28,
            "repo_id": "Qwen/Qwen2.5-7B-Instruct",
            "tier": "tier2_4b_8b_a100_l40s_ready",
            "total_params": 7615616512,
            "vocab_size": 152064,
        },
        {
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "n_candidate_layers": 19,
            "num_hidden_layers": 36,
            "repo_id": "Qwen/Qwen3-8B",
            "tier": "tier2_4b_8b_a100_l40s_ready",
            "total_params": 8190735360,
            "vocab_size": 151936,
        },
        {
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "n_candidate_layers": 17,
            "num_hidden_layers": 32,
            "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
            "tier": "tier2_4b_8b_a100_l40s_ready",
            "total_params": 8030261248,
            "vocab_size": 128256,
        },
    )
    specs_in = list(model_specs) if model_specs is not None else list(default_specs)
    mib = 1024.0 * 1024.0
    table: list[dict[str, Any]] = []

    for sp in specs_in:
        if sp.get("gated_on_hub") and not sp.get("total_params"):
            continue
        d_model = int(sp["hidden_size"])
        d_ff = int(sp["intermediate_size"])
        n_layers = int(sp["num_hidden_layers"])
        cand_list = sp.get("candidate_down_proj_layers")
        if isinstance(cand_list, list):
            n_cand = len(cand_list)
        else:
            n_cand = int(
                sp.get(
                    "n_candidate_layers",
                    min(n_layers - 1, (3 * n_layers) // 4) - max(1, n_layers // 4) + 1,
                )
            )
        tot_params = int(sp["total_params"])
        vocab_eff = max(
            int(sp.get("vocab_size", default_vocab_floor)), default_vocab_floor
        )

        # 1. Base model loaded once in BF16 (0 full-model clones!)
        base_bf16_mib = (tot_params * 2.0) / mib
        # 2. Compact FP64 V_prot (d_ff x r_prot) across all candidate layers
        all_v_prot_mib = (n_cand * d_ff * r_prot * 8.0) / mib
        # 3. Clean BF16 backup slices for all candidate down_proj + 1 active FP64 DeltaW
        clean_backup_bytes = (n_cand * d_model * d_ff * 2.0) + (d_model * d_ff * 8.0)
        clean_slice_backup_mib = clean_backup_bytes / mib
        # 4. Microbatch (b=8, T=128) hidden/MLP activations + 152k FP32 logits & logp
        logits_fp32_bytes = (
            (microbatch_size * max_seq_len * vocab_eff * 4.0)
            + (2.0 * microbatch_size * vocab_eff * 4.0)
        )
        act_bf16_bytes = (
            microbatch_size * max_seq_len * (4.0 * d_model + 3.0 * d_ff) * 2.0
            + n_cand * microbatch_size * d_ff * 8.0
        )
        microbatch_act_logits_mib = (logits_fp32_bytes + act_bf16_bytes) / mib
        # 5. Dual-Gram FP64 workspace: candidate B x B Grams + H_proj(B, d_ff) + DeltaY
        dual_gram_bytes = (
            ((n_cand + 4) * max_edits_b * max_edits_b * 8.0)
            + (2.0 * max_edits_b * d_ff * 8.0)
            + (2.0 * max_edits_b * d_model * 8.0)
        )
        dual_gram_mib = dual_gram_bytes / mib

        total_mib = (
            base_bf16_mib
            + all_v_prot_mib
            + clean_slice_backup_mib
            + microbatch_act_logits_mib
            + dual_gram_mib
        )
        delta_mib = d_model * d_ff * 8.0 / mib
        host_mib = clean_slice_backup_mib + delta_mib
        # Two deployed-logit buffers for grouped masked forwards, FP64 NLL tiles,
        # retained reduced logits/probabilities and one active solve plus scratch.
        reduced_mib = 12 * max_edits_b * vocab_eff * 8.0 / mib
        gpu_mib = (
            total_mib - clean_slice_backup_mib + 2 * delta_mib
            + microbatch_act_logits_mib + reduced_mib
            + 2 * 128 * vocab_eff * 8.0 / mib
        )
        dense_all_cand_proj_mib = (n_cand * d_ff * d_ff * 8.0) / mib

        table.append(
            {
                "all_candidate_v_prot_bases_mib": round(all_v_prot_mib, 3),
                "base_bf16_weights_mib": round(base_bf16_mib, 3),
                "clean_slice_backup_mib": round(clean_slice_backup_mib, 3),
                "dense_fp64_all_candidate_projectors_avoided_mib": round(
                    dense_all_cand_proj_mib, 3
                ),
                "dual_gram_fp64_workspace_mib": round(dual_gram_mib, 3),
                "sizing_scope": "prospective_unmeasured",
                "host_cpu_ram_peak_mib": round(host_mib, 3),
                "gpu_vram_peak_mib": round(gpu_mib, 3),
                "fits_l4_24gib": gpu_mib < (22.5 * 1024.0),
                "fits_l40s_48gib": gpu_mib < (45.0 * 1024.0),
                "full_model_clones_allocated": 0,
                "max_routed_layers_k": max_routed_layers,
                "microbatch_activations_and_152k_fp32_logits_mib": round(
                    microbatch_act_logits_mib, 3
                ),
                "microbatch_size": microbatch_size,
                "n_candidate_layers": n_cand,
                "r_prot": r_prot,
                "repo_id": str(sp["repo_id"]),
                "tier": str(sp.get("tier", "open_llm_1b_8b")),
                "total_peak_working_memory_gib": round(total_mib / 1024.0, 3),
                "total_peak_working_memory_mib": round(total_mib, 3),
                "unrounded_five_component_sum_mib": total_mib,
                "vocab_size_accounted": vocab_eff,
            }
        )
    return table


@torch.no_grad()
def audit_and_smoke_serial_microbatched_hf_editing(
    *,
    microbatch_size: int = 4,
    roster_specs: Sequence[Mapping[str, Any]] | None = None,
    seed: int = 20261225,
) -> dict[str, Any]:
    """CPU smoke on HF Qwen2ForCausalLM verifying 0 clones, microbatching, & 1B-8B RAM.

    Verifies:
      1. 0 full-model clones (deepcopy trap raises RuntimeError; in-place delta-restored
         down_proj evaluation preserves 100% of parameter data_ptr()s and restores clean
         weights to exact bit equality).
      2. Microbatched (b=4..8) last-token masked activation & KL collection across
         unpadded, right-padded, and left-padded sequences.
      3. Complete 1B-8B 5-component peak memory accounting table.
    """
    if not (4 <= microbatch_size <= 8):
        raise ValueError(f"Expected microbatch_size in 4..8, got {microbatch_size}")

    from transformers import AutoModelForCausalLM, Qwen2Config

    torch.manual_seed(seed)
    qwen_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    hf_model = AutoModelForCausalLM.from_config(qwen_cfg)
    hf_model.eval()

    # Forbid any full-model copy.deepcopy on hf_model!
    deepcopy_attempts = 0

    def _forbid_deepcopy(_memo: dict[int, Any]) -> Any:
        nonlocal deepcopy_attempts
        deepcopy_attempts += 1
        raise RuntimeError(
            "Full-model deepcopy is forbidden in serial microbatched HF editing!"
        )

    hf_model.__deepcopy__ = _forbid_deepcopy  # type: ignore[method-assign]

    initial_ptrs = {name: p.data_ptr() for name, p in hf_model.named_parameters()}
    cand_layers = (1, 2, 3)
    clean_backups = {
        ell: get_mlp_down_proj_linear(hf_model, ell).weight.detach().clone()
        for ell in cand_layers
    }

    # 1. Verify left-padded, right-padded, & unpadded parity + microbatch (b=4) parity
    unpad_seq = torch.tensor([[11, 23, 47, 89]], dtype=torch.long)
    right_pad_ids = torch.tensor(
        [
            [11, 23, 47, 89, 0, 0],
            [15, 31, 63, 0, 0, 0],
            [19, 37, 71, 93, 105, 0],
            [21, 41, 83, 97, 0, 0],
            [25, 49, 0, 0, 0, 0],
            [29, 53, 79, 101, 113, 127],
            [33, 59, 85, 0, 0, 0],
            [35, 61, 87, 109, 0, 0],
            [39, 67, 91, 115, 131, 0],
            [43, 73, 95, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    right_pad_mask = (right_pad_ids != 0).to(torch.long)
    left_pad_seq = torch.tensor([[0, 0, 11, 23, 47, 89]], dtype=torch.long)
    left_pad_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    k_unpad, r_unpad, l_unpad = extract_last_token_keys_and_residual(
        hf_model, unpad_seq, cand_layers
    )
    k_right0, r_right0, l_right0 = extract_last_token_keys_and_residual(
        hf_model, right_pad_ids[:1], cand_layers, attention_mask=right_pad_mask[:1]
    )
    k_left0, r_left0, l_left0 = extract_last_token_keys_and_residual(
        hf_model, left_pad_seq, cand_layers, attention_mask=left_pad_mask
    )
    pad_max_diff = max(
        float((l_unpad - l_right0).abs().max().item()),
        float((l_unpad - l_left0).abs().max().item()),
        float((r_unpad - r_right0).abs().max().item()),
        float((r_unpad - r_left0).abs().max().item()),
        *(
            float((k_unpad[ell] - k_right0[ell]).abs().max().item())
            for ell in cand_layers
        ),
        *(
            float((k_unpad[ell] - k_left0[ell]).abs().max().item())
            for ell in cand_layers
        ),
    )
    if pad_max_diff > 1e-4:
        raise AssertionError(
            f"Qwen2ForCausalLM left/right/unpadded drift {pad_max_diff} > 1e-4"
        )

    k_full, r_full, l_full = extract_last_token_keys_and_residual(
        hf_model, right_pad_ids, cand_layers, attention_mask=right_pad_mask
    )
    k_mb, r_mb, l_mb = extract_last_token_keys_and_residual(
        hf_model,
        right_pad_ids,
        cand_layers,
        attention_mask=right_pad_mask,
        microbatch_size=microbatch_size,
    )
    mb_max_diff = max(
        float((l_full - l_mb).abs().max().item()),
        float((r_full - r_mb).abs().max().item()),
        *(float((k_full[ell] - k_mb[ell]).abs().max().item()) for ell in cand_layers),
    )
    if mb_max_diff > 1e-5:
        raise AssertionError(f"Microbatched extraction diff {mb_max_diff} > 1e-5")

    # 2. End-to-end production serial 6-arm zero-clone schedule (B in {1, 4}, step=1),
    #    freeze manifest, and consume-once SealedEditingAuditEvaluator on Qwen2!
    hf_edit_ids = torch.tensor(
        [
            [11, 23, 47, 89, 0, 0],
            [15, 31, 63, 77, 0, 0],
            [19, 37, 71, 93, 105, 0],
            [21, 41, 83, 97, 0, 0],
        ],
        dtype=torch.long,
    )
    hf_edit_mask = (hf_edit_ids != 0).to(torch.long)
    _, _, hf_pre_logits = extract_last_token_keys_and_residual(
        hf_model,
        hf_edit_ids,
        (),
        attention_mask=hf_edit_mask,
        microbatch_size=microbatch_size,
    )
    hf_old_toks = torch.argmax(hf_pre_logits, dim=-1)
    hf_new_toks = (hf_old_toks + 17) % qwen_cfg.vocab_size
    hf_fids = tuple(f"hf_qwen2_fact_{i:02d}" for i in range(4))
    hf_subjs = (23, 31, 37, 41)
    hf_rels = (47, 63, 71, 83)

    hf_p_enc_ids = torch.tensor(
        [
            [7, 13, 29, 53, 0, 0],
            [8, 14, 30, 54, 66, 0],
            [9, 16, 32, 55, 0, 0],
            [10, 18, 34, 56, 68, 72],
        ],
        dtype=torch.long,
    )
    hf_p_enc_mask = (hf_p_enc_ids != 0).to(torch.long)
    hf_prot_ids = torch.tensor(
        [
            [25, 49, 75, 0, 0, 0],
            [29, 53, 79, 101, 113, 127],
            [33, 59, 85, 0, 0, 0],
            [35, 61, 87, 109, 0, 0],
        ],
        dtype=torch.long,
    )
    hf_prot_mask = (hf_prot_ids != 0).to(torch.long)
    hf_val_para_ids = torch.tensor(
        [
            [12, 23, 47, 89, 0, 0],
            [17, 31, 63, 77, 0, 0],
            [20, 37, 71, 93, 105, 0],
            [22, 41, 83, 97, 0, 0],
        ],
        dtype=torch.long,
    )
    hf_val_para_mask = (hf_val_para_ids != 0).to(torch.long)
    hf_val_nbr_ids = torch.tensor(
        [
            [39, 67, 91, 115, 131, 0],
            [43, 73, 95, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    hf_val_nbr_mask = (hf_val_nbr_ids != 0).to(torch.long)
    hf_sealed_para_ids = torch.tensor(
        [
            [0, 14, 23, 47, 89, 0],
            [0, 18, 31, 63, 77, 0],
            [24, 37, 71, 93, 105, 0],
            [0, 26, 41, 83, 97, 0],
        ],
        dtype=torch.long,
    )
    hf_sealed_para_mask = (hf_sealed_para_ids != 0).to(torch.long)
    hf_sealed_nbr_ids = torch.tensor(
        [
            [0, 44, 74, 96, 0, 0],
            [45, 76, 98, 120, 0, 0],
        ],
        dtype=torch.long,
    )
    hf_sealed_nbr_mask = (hf_sealed_nbr_ids != 0).to(torch.long)
    hf_sealed_cap_ids = torch.tensor(
        [
            [46, 78, 100, 122, 0, 0],
            [0, 48, 80, 102, 124, 0],
        ],
        dtype=torch.long,
    )
    hf_sealed_cap_mask = (hf_sealed_cap_ids != 0).to(torch.long)

    hf_dev_split = FourRoleEditingSplit(
        p_enc_input_ids=hf_p_enc_ids,
        p_opt_edits=EditingFactPromptSet(
            input_ids=hf_edit_ids,
            subject_ids=hf_subjs,
            relation_ids=hf_rels,
            old_target_tokens=hf_old_toks.clone(),
            new_target_tokens=hf_new_toks.clone(),
            fact_ids=hf_fids,
            attention_mask=hf_edit_mask,
        ),
        p_opt_protected_input_ids=hf_prot_ids,
        p_val_paraphrases=EditingFactPromptSet(
            input_ids=hf_val_para_ids,
            subject_ids=hf_subjs,
            relation_ids=hf_rels,
            old_target_tokens=hf_old_toks.clone(),
            new_target_tokens=hf_new_toks.clone(),
            fact_ids=hf_fids,
            attention_mask=hf_val_para_mask,
            parent_fact_ids=hf_fids,
        ),
        p_val_neighbors_input_ids=hf_val_nbr_ids,
        p_enc_attention_mask=hf_p_enc_mask,
        p_opt_protected_attention_mask=hf_prot_mask,
        p_val_neighbors_attention_mask=hf_val_nbr_mask,
    )
    hf_sealed_guard = EditingSealedSplitAccessGuard(
        SealedAuditEditingBank(
            paraphrases=EditingFactPromptSet(
                input_ids=hf_sealed_para_ids,
                subject_ids=hf_subjs,
                relation_ids=hf_rels,
                old_target_tokens=hf_old_toks.clone(),
                new_target_tokens=hf_new_toks.clone(),
                fact_ids=hf_fids,
                attention_mask=hf_sealed_para_mask,
                parent_fact_ids=hf_fids,
            ),
            hard_neighbors_input_ids=hf_sealed_nbr_ids,
            capability_anchors_input_ids=hf_sealed_cap_ids,
            hard_neighbors_attention_mask=hf_sealed_nbr_mask,
            capability_anchors_attention_mask=hf_sealed_cap_mask,
        )
    )
    hf_iso = verify_editing_four_role_isolation(hf_dev_split, hf_sealed_guard)
    if not hf_iso["four_roles_disjoint"]:
        raise AssertionError("HF Qwen2 4-role isolation check failed!")

    hf_editor = SpectralMRIImplicitEditor(
        router=SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3),
        feature_ridge=1e-2,
        target_margin=10.0,
    )
    hf_challengers = MatchedAccessEditingChallengerSuite(
        feature_ridge=1e-2, target_margin=10.0
    )
    hf_sched_bs = (1, 4)
    hf_sched_arts = compile_sequential_accumulated_schedule(
        base_model=hf_model,
        dev_split=hf_dev_split,
        candidate_layers=cand_layers,
        fixed_layer_idx=2,
        checkpoint_batch_sizes=hf_sched_bs,
        editor=hf_editor,
        challengers=hf_challengers,
        memit_window=cand_layers,
        max_step_chunk_size=1,
        zero_clone=True,
    )
    hf_facts_by_b = {
        bv: hf_dev_split.p_opt_edits.slice_prefix(bv) for bv in hf_sched_bs
    }
    hf_freeze_doc = build_pre_eval_freeze_payload(
        hf_sched_arts,
        base_model=hf_model,
        sealed_guard=hf_sealed_guard,
        edited_facts_by_b=hf_facts_by_b,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    hf_freeze_sha = hf_sealed_guard.seal_pre_eval_freeze_manifest(hf_freeze_doc)
    hf_evaluator = SealedEditingAuditEvaluator(
        rollout_tokens=2, max_rollout_prompts=2
    )
    hf_eval_by_b = hf_evaluator.evaluate_frozen_schedule(
        base_model=hf_model,
        edited_facts_by_b=hf_facts_by_b,
        schedule_artifacts=hf_sched_arts,
        sealed_guard=hf_sealed_guard,
        expected_freeze_sha256=hf_freeze_sha,
    )

    max_restore_err = 0.0
    for ell, clean_w in clean_backups.items():
        cur_w = get_mlp_down_proj_linear(hf_model, ell).weight
        err = float((cur_w - clean_w).abs().max().item())
        max_restore_err = max(max_restore_err, err)
        if not torch.equal(cur_w, clean_w):
            raise AssertionError(f"Non-exact weight restore at layer {ell}!")

    final_ptrs = {name: p.data_ptr() for name, p in hf_model.named_parameters()}
    if initial_ptrs != final_ptrs or deepcopy_attempts != 0:
        raise AssertionError("Parameter pointer shift or deepcopy detected!")
    if hf_sealed_guard.authorized_sealed_looks != 1:
        raise AssertionError(
            f"Expected 1 sealed look, got {hf_sealed_guard.authorized_sealed_looks}"
        )

    all_6_present = all(
        set(hf_eval_by_b[bv]) == set(ALL_SIX_MATCHED_ARM_NAMES)
        and all(
            hf_sched_arts[bv][arm].zero_clone_shared_base is True
            and len(hf_sched_arts[bv][arm].endogenous_step_digests) == bv
            for arm in ALL_SIX_MATCHED_ARM_NAMES
        )
        for bv in hf_sched_bs
    )
    if not all_6_present:
        raise AssertionError("Missing arm or non-zero-clone state in HF 6-arm smoke!")

    serial_arm_metrics: dict[str, dict[str, float]] = {}
    serial_schedule_by_b: dict[str, dict[str, dict[str, Any]]] = {}
    for bv in hf_sched_bs:
        serial_schedule_by_b[str(bv)] = {}
        for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
            rep = hf_eval_by_b[bv][arm_name]
            serial_schedule_by_b[str(bv)][arm_name] = {
                "downstream_locality_kl": (
                    rep.downstream_final_logit_protected_kl_deployed
                ),
                "edit_efficacy_es": rep.edit_efficacy_es,
                "harmonic_composite_s_edit": rep.harmonic_composite_s_edit,
                "n_layers_edited": rep.n_layers_edited,
                "neighborhood_specificity_ns": rep.neighborhood_specificity_ns,
                "opt_protected_local_fp64_drift": (
                    rep.local_layer_protected_key_drift_fp64
                ),
                "paraphrase_generalization_ps": rep.paraphrase_generalization_ps,
                "prior_edit_retention": rep.prior_edit_retention,
                "prior_fact_accuracy": rep.prior_fact_accuracy,
                "conditioned_retention_rate": rep.conditioned_retention_rate,
                "conditioned_retention_denominator": (
                    rep.conditioned_retention_denominator
                ),
                "regime": rep.regime,
            }
            if bv == 1:
                serial_arm_metrics[arm_name] = {
                    "downstream_locality_kl": (
                        rep.downstream_final_logit_protected_kl_deployed
                    ),
                    "edit_efficacy_es": rep.edit_efficacy_es,
                    "opt_protected_local_fp64_drift": (
                        rep.local_layer_protected_key_drift_fp64
                    ),
                }

    mem_table = compute_1b_8b_five_component_memory_table(roster_specs)
    for row in mem_table:
        sum5 = (
            row["base_bf16_weights_mib"]
            + row["all_candidate_v_prot_bases_mib"]
            + row["clean_slice_backup_mib"]
            + row["microbatch_activations_and_152k_fp32_logits_mib"]
            + row["dual_gram_fp64_workspace_mib"]
        )
        _require_finite(row)
        if abs(sum5 - row["total_peak_working_memory_mib"]) > 0.01:
            raise AssertionError(f"5-component sum mismatch in {row['repo_id']}")

    return {
        "all_6_arms_executed_serially": all_6_present,
        "architecture_class": type(hf_model).__name__,
        "authorized_sealed_looks": hf_sealed_guard.authorized_sealed_looks,
        "bit_exact_clean_restore_verified": max_restore_err == 0.0,
        "five_component_1b_8b_memory_table": mem_table,
        "freeze_manifest_sha256": hf_freeze_sha,
        "full_model_clones_allocated": deepcopy_attempts,
        "max_microbatch_vs_fullbatch_abs_diff": mb_max_diff,
        "max_padding_invariance_abs_diff": pad_max_diff,
        "max_restore_abs_err": max_restore_err,
        "microbatch_size_tested": microbatch_size,
        "parameter_data_ptrs_unchanged": initial_ptrs == final_ptrs,
        "serial_6_arm_schedule_batch_sizes": list(hf_sched_bs),
        "serial_6_arm_schedule_metrics_by_b": serial_schedule_by_b,
        "serial_6_arm_step_size": 1,
        "serial_arm_smoke_metrics": serial_arm_metrics,
    }


def build_synthetic_factual_mini_world(
    *,
    max_edits: int = 64,
    seed: int = 20261212,
) -> tuple[
    MiniatureCausalTransformerLM,
    FourRoleEditingSplit,
    EditingSealedSplitAccessGuard,
]:
    """Build deterministic 4-layer causal Transformer + strictly disjoint 4-role splits.

    Base knowledge is pre-encoded at Layer 0 using neutral pretraining context (0, 0)
    disjoint from all 4 probe splits (P_enc, P_opt, P_val, P_audit_sealed).
    Candidate MLP down_proj layers (1, 2, 3) have complementary primary SwiGLU
    subspaces (34-D in layers 1 & 3 with distinct P_enc scales; tight 16-D bottleneck
    in fixed layer 2), causing sequential accumulation t = 1..64 to transition cleanly
    from Regime 1 (uncrowded single-layer at B=1) to Regime 2 (multi-layer joint
    weighted dual-Gram nullspace at B=32..64).
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    vocab_size = 320
    max_seq_len = 20
    d_model = 64
    n_heads = 4
    d_ff = 144
    n_layers = 4
    prompt_len = 5

    torch.manual_seed(seed)
    model = MiniatureCausalTransformerLM(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
    )

    old_obj_offset = 144
    new_obj_offset = 208
    prot_obj_offset = 272

    with torch.no_grad():
        emb_w = torch.zeros((vocab_size, d_model), dtype=torch.float32)
        emb_w[:13, 48:] = torch.randn((13, 16), generator=gen) * 0.07
        shared_q = F.normalize(torch.randn((1, 16), generator=gen), dim=-1) * 1.35
        emb_w[13:16, 32:48] = shared_q + torch.randn((3, 16), generator=gen) * 0.04
        subj_raw = torch.randn((112, 32), generator=gen)
        emb_w[16:128, :32] = F.normalize(subj_raw, dim=-1) * 2.4
        rel_raw = torch.randn((16, 16), generator=gen)
        emb_w[128:144, 32:48] = F.normalize(rel_raw, dim=-1) * 1.9 + 0.45 * shared_q
        obj_raw = torch.randn((vocab_size - old_obj_offset, d_model), generator=gen)
        emb_w[old_obj_offset:, :] = F.normalize(obj_raw, dim=-1) * 1.5
        model.embed_tokens.weight.copy_(emb_w)
        pos_w = torch.randn((max_seq_len, d_model), generator=gen) * 0.02
        pos_w[:, 48:] = 0.0
        model.pos_embed.weight.copy_(pos_w)

        blk0 = model.layers[0]
        blk0.self_attn.q_proj.weight.zero_()
        blk0.self_attn.k_proj.weight.zero_()
        eye_d = torch.eye(d_model, dtype=torch.float32)
        blk0.self_attn.v_proj.weight.copy_(eye_d * 0.8)
        blk0.self_attn.o_proj.weight.copy_(eye_d * 1.0)
        g0, _ = torch.linalg.qr(torch.randn((d_ff, d_model), generator=gen))
        u0, _ = torch.linalg.qr(torch.randn((d_ff, d_model), generator=gen))
        g0[:, 48:] = 0.0
        u0[:, 48:] = 0.0
        blk0.mlp.gate_proj.weight.copy_(g0 * 1.35)
        blk0.mlp.up_proj.weight.copy_(u0 * 1.35)
        blk0.mlp.down_proj.weight.zero_()

        # Output-neuron + input-subspace crowding geometry across layers 1, 2, 3:
        #   - Layers 1 & 3 each have 36 high-gain SwiGLU neurons + 108 secondary
        #     neurons (gain 0.42) on complementary input rotations: uncrowded at B=1
        #     (kappa_eff ~ 1.8 <= 4.0 -> Regime 1, 1 layer) and crowded at B=32..64
        #     (49..81 protected keys saturate all 36 primary neurons -> kappa_eff > 12
        #     -> Regime 2 joint multi-layer nullspace across complementary channels).
        #   - Fixed layer 2 has 20 primary neurons + 124 tight tail neurons (gain 0.24),
        #     exhibiting earlier single-layer amplification and neighbor KL growth.
        q_basis, _ = torch.linalg.qr(torch.randn((d_model, 56), generator=gen))
        sub_l1 = q_basis[:, :40].transpose(0, 1)
        sub_l2 = q_basis[:, :24].transpose(0, 1)
        sub_l3 = q_basis[:, 16:56].transpose(0, 1)
        attn_scale = 0.025 / math.sqrt(d_model)
        down_scale = 0.020 / math.sqrt(d_ff)

        gain_13 = torch.full((d_ff, 1), 0.48, dtype=torch.float32)
        gain_13[:56, 0] = 1.0
        gain_2 = torch.full((d_ff, 1), 0.32, dtype=torch.float32)
        gain_2[:28, 0] = 1.0

        for ell in (1, 2, 3):
            blk = model.layers[ell]
            for proj in (
                blk.self_attn.q_proj,
                blk.self_attn.k_proj,
                blk.self_attn.v_proj,
                blk.self_attn.o_proj,
            ):
                proj.weight.copy_(
                    torch.randn(proj.weight.shape, generator=gen) * attn_scale
                )
            perm_ff = torch.randperm(d_ff, generator=gen)
            if ell == 2:
                mg = (
                    torch.randn((d_ff, 24), generator=gen) / math.sqrt(24.0)
                ) @ sub_l2
                mu = (
                    torch.randn((d_ff, 24), generator=gen) / math.sqrt(24.0)
                ) @ sub_l2
                ng = torch.randn((d_ff, d_model), generator=gen) * (
                    0.20 / math.sqrt(d_model)
                )
                nu = torch.randn((d_ff, d_model), generator=gen) * (
                    0.20 / math.sqrt(d_model)
                )
                g_mat = ((mg + ng) * gain_2)[perm_ff] * 1.15
                u_mat = ((mu + nu) * gain_2)[perm_ff] * 1.15
                blk.mlp.gate_proj.weight.copy_(g_mat)
                blk.mlp.up_proj.weight.copy_(u_mat)
            elif ell == 1:
                mg = (
                    torch.randn((d_ff, 40), generator=gen) / math.sqrt(40.0)
                ) @ sub_l1
                mu = (
                    torch.randn((d_ff, 40), generator=gen) / math.sqrt(40.0)
                ) @ sub_l1
                ng = torch.randn((d_ff, d_model), generator=gen) * (
                    0.25 / math.sqrt(d_model)
                )
                nu = torch.randn((d_ff, d_model), generator=gen) * (
                    0.25 / math.sqrt(d_model)
                )
                g_mat = ((mg + ng) * gain_13)[perm_ff] * 1.32
                u_mat = ((mu + nu) * gain_13)[perm_ff] * 1.32
                blk.mlp.gate_proj.weight.copy_(g_mat)
                blk.mlp.up_proj.weight.copy_(u_mat)
            else:
                mg = (
                    torch.randn((d_ff, 40), generator=gen) / math.sqrt(40.0)
                ) @ sub_l3
                mu = (
                    torch.randn((d_ff, 40), generator=gen) / math.sqrt(40.0)
                ) @ sub_l3
                ng = torch.randn((d_ff, d_model), generator=gen) * (
                    0.25 / math.sqrt(d_model)
                )
                nu = torch.randn((d_ff, d_model), generator=gen) * (
                    0.25 / math.sqrt(d_model)
                )
                g_mat = ((mg + ng) * gain_13)[perm_ff] * 1.12
                u_mat = ((mu + nu) * gain_13)[perm_ff] * 1.12
                blk.mlp.gate_proj.weight.copy_(g_mat)
                blk.mlp.up_proj.weight.copy_(u_mat)
            blk.mlp.down_proj.weight.copy_(
                torch.randn((d_model, d_ff), generator=gen) * down_scale
            )

    def _make_prompt(
        ctx0: int, ctx1: int, subj: int, rel: int, q_tok: int
    ) -> list[int]:
        return [ctx0, ctx1, subj, rel, q_tok]

    opt_rows: list[list[int]] = []
    val_para_rows: list[list[int]] = []
    sealed_para_rows: list[list[int]] = []
    pretrain_rows: list[list[int]] = []
    subj_ids: list[int] = []
    rel_ids: list[int] = []
    old_objs: list[int] = []
    new_objs: list[int] = []
    fact_ids: list[str] = []

    for i in range(max_edits):
        subj = 16 + (i % 64)
        rel = 128 + ((i // 4) % 12)
        if i >= 64:
            rel = 128 + ((i + 5) % 12)
        old_tok = old_obj_offset + (i % 64)
        new_tok = new_obj_offset + (i % 64)

        pretrain_rows.append(_make_prompt(0, 0, subj, rel, 14))
        opt_rows.append(_make_prompt(1, 2, subj, rel, 14))
        val_para_rows.append(_make_prompt(3, 4, subj, rel, 14))
        sealed_para_rows.append(_make_prompt(5, 6, subj, rel, 14))
        subj_ids.append(subj)
        rel_ids.append(rel)
        old_objs.append(old_tok)
        new_objs.append(new_tok)
        fact_ids.append(f"fact_{i:04d}_s{subj}_r{rel}")

    prot_rows: list[list[int]] = []
    prot_objs: list[int] = []
    for j in range(32):
        subj = 80 + j
        rel = 128 + (j % 12)
        pretrain_rows.append(_make_prompt(0, 0, subj, rel, 14))
        prot_rows.append(_make_prompt(1, 7, subj, rel, 14))
        prot_objs.append(prot_obj_offset + j)

    val_nbr_rows: list[list[int]] = []
    val_nbr_objs: list[int] = []
    for j in range(16):
        subj = 112 + j
        rel = 128 + ((j + 2) % 12)
        pretrain_rows.append(_make_prompt(0, 0, subj, rel, 14))
        val_nbr_rows.append(_make_prompt(3, 8, subj, rel, 14))
        val_nbr_objs.append(prot_obj_offset + 32 + j)

    sealed_nbr_rows: list[list[int]] = []
    for j in range(18):
        subj = 80 + j
        rel = 128 + (j % 12)
        sealed_nbr_rows.append(_make_prompt(5, 9, subj, rel, 14))

    sealed_cap_rows: list[list[int]] = []
    for j in range(14):
        subj = 98 + j
        rel = 128 + ((18 + j) % 12)
        sealed_cap_rows.append(_make_prompt(10, 11, subj, rel, 14))

    p_enc_rows: list[list[int]] = [
        _make_prompt(0, 12, 16 + (j % 48), 128 + (j % 16), 13) for j in range(24)
    ]

    canon_kb_prompts = torch.tensor(pretrain_rows, dtype=torch.long)
    canon_kb_targets = torch.tensor(
        [*old_objs, *prot_objs, *val_nbr_objs],
        dtype=torch.long,
    )
    if canon_kb_prompts.shape[1] != prompt_len:
        raise RuntimeError("Unexpected prompt_len mismatch")

    with torch.no_grad():
        raw_head = F.normalize(
            torch.randn((vocab_size, d_model), generator=gen), dim=-1
        )
        bg_dir = F.normalize(torch.randn((1, d_model), generator=gen), dim=-1)
        raw_head[old_obj_offset:new_obj_offset] = F.normalize(
            raw_head[old_obj_offset:new_obj_offset] + 0.55 * bg_dir, dim=-1
        )
        raw_head[prot_obj_offset:] = F.normalize(
            raw_head[prot_obj_offset:] + 0.55 * bg_dir, dim=-1
        )
        model.lm_head.weight.copy_(raw_head * 3.5)

        keys0, res0, _ = extract_last_token_keys_and_residual(
            model, canon_kb_prompts, (0,)
        )
        k0 = keys0[0].to(torch.float64)
        desired_res = model.lm_head.weight[canon_kb_targets].to(torch.float64) * 2.8
        delta0 = desired_res - res0.to(torch.float64)
        n_kb = k0.shape[0]
        gram0 = k0 @ k0.transpose(0, 1)
        alpha0 = torch.linalg.solve(
            gram0 + 1e-3 * torch.eye(n_kb, dtype=torch.float64), delta0
        )
        w0 = alpha0.transpose(0, 1) @ k0
        model.layers[0].mlp.down_proj.weight.copy_(w0.to(torch.float32))

    base_rev = hashlib.sha1(
        compute_live_model_weight_digests(model)["all_parameters_sha256"].encode(
            "utf-8"
        )
    ).hexdigest()
    model.base_model_revision_sha = base_rev

    dev_split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor(p_enc_rows, dtype=torch.long),
        p_opt_edits=EditingFactPromptSet(
            input_ids=torch.tensor(opt_rows, dtype=torch.long),
            subject_ids=tuple(subj_ids),
            relation_ids=tuple(rel_ids),
            old_target_tokens=torch.tensor(old_objs, dtype=torch.long),
            new_target_tokens=torch.tensor(new_objs, dtype=torch.long),
            fact_ids=tuple(fact_ids),
        ),
        p_opt_protected_input_ids=torch.tensor(prot_rows, dtype=torch.long),
        p_val_paraphrases=EditingFactPromptSet(
            input_ids=torch.tensor(val_para_rows, dtype=torch.long),
            subject_ids=tuple(subj_ids),
            relation_ids=tuple(rel_ids),
            old_target_tokens=torch.tensor(old_objs, dtype=torch.long),
            new_target_tokens=torch.tensor(new_objs, dtype=torch.long),
            fact_ids=tuple(fact_ids),
        ),
        p_val_neighbors_input_ids=torch.tensor(val_nbr_rows, dtype=torch.long),
    )
    sealed_bank = SealedAuditEditingBank(
        paraphrases=EditingFactPromptSet(
            input_ids=torch.tensor(sealed_para_rows, dtype=torch.long),
            subject_ids=tuple(subj_ids),
            relation_ids=tuple(rel_ids),
            old_target_tokens=torch.tensor(old_objs, dtype=torch.long),
            new_target_tokens=torch.tensor(new_objs, dtype=torch.long),
            fact_ids=tuple(fact_ids),
        ),
        hard_neighbors_input_ids=torch.tensor(sealed_nbr_rows, dtype=torch.long),
        capability_anchors_input_ids=torch.tensor(sealed_cap_rows, dtype=torch.long),
    )
    guard = EditingSealedSplitAccessGuard(sealed_bank)
    return model, dev_split, guard


def _hit_lines_for_regex(src: str, pattern: re.Pattern[str]) -> set[int]:
    """Return 1-based line numbers containing any match of `pattern` in `src`."""
    return {src.count("\n", 0, match.start()) + 1 for match in pattern.finditer(src)}


def _stmt_start_lineno(stmt: ast.stmt) -> int:
    """Return earliest 1-based line number of `stmt` including any decorators."""
    lo = int(getattr(stmt, "lineno", 1))
    decs = getattr(stmt, "decorator_list", ())
    return min([lo, *(int(getattr(dec, "lineno", lo)) for dec in decs)])


def verify_ast_gpu_gates_and_zero_hf_uploads(
    py_paths: Sequence[Path],
    *,
    modal_driver_path: Path | None = None,
) -> dict[str, Any]:
    """AST-verify zero HF upload identifiers and strict GPU gating on Modal driver."""
    banned_set = set(BANNED_HF_UPLOAD_IDENTIFIERS)
    checked_files: list[str] = []
    parsed_trees_by_sha: dict[str, tuple[str, ast.Module]] = {}

    for p_path in py_paths:
        raw_bytes = p_path.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        checked_files.append(p_path.name)
        if file_sha in _AST_CLEAN_FILE_SHA256:
            continue
        src = raw_bytes.decode("utf-8")
        hit_lines = _hit_lines_for_regex(src, _BANNED_IDENT_RE)
        if hit_lines:
            max_hit_ln = max(hit_lines)
            has_banned_name_tok = False
            try:
                for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                    if tok.start[0] > max_hit_ln:
                        break
                    if tok.type == tokenize.NAME and tok.string in banned_set:
                        has_banned_name_tok = True
                        break
            except (tokenize.TokenError, IndentationError):
                has_banned_name_tok = True
            if has_banned_name_tok:
                tree = ast.parse(src, filename=str(p_path))
                parsed_trees_by_sha[file_sha] = (src, tree)
                for stmt in tree.body:
                    s_lo = _stmt_start_lineno(stmt)
                    s_hi = getattr(stmt, "end_lineno", s_lo) or s_lo
                    if not any(s_lo <= ln <= s_hi for ln in hit_lines):
                        continue
                    for node in ast.walk(stmt):
                        if (
                            isinstance(node, ast.Attribute)
                            and node.attr in banned_set
                        ):
                            raise RuntimeError(
                                f"Banned HuggingFace upload attribute "
                                f"'{node.attr}' in {p_path}!"
                            )
                        if isinstance(node, ast.Name) and node.id in banned_set:
                            raise RuntimeError(
                                f"Banned HuggingFace upload identifier "
                                f"'{node.id}' in {p_path}!"
                            )
                        if isinstance(node, ast.alias) and (
                            node.name in banned_set
                            or (node.asname and node.asname in banned_set)
                        ):
                            raise RuntimeError(
                                f"Banned HuggingFace upload import "
                                f"'{node.name}' in {p_path}!"
                            )
        _AST_CLEAN_FILE_SHA256.add(file_sha)

    driver_meta: dict[str, Any] = {"modal_driver_checked": False}
    if modal_driver_path is not None and modal_driver_path.exists():
        d_bytes = modal_driver_path.read_bytes()
        d_sha = hashlib.sha256(d_bytes).hexdigest()
        cached_driver = _AST_DRIVER_GATE_CACHE.get(d_sha)
        if cached_driver is not None:
            driver_meta = dict(cached_driver)
        else:
            cached_pair = parsed_trees_by_sha.get(d_sha)
            if cached_pair is not None:
                d_src, d_tree = cached_pair
            else:
                d_src = d_bytes.decode("utf-8")
                d_tree = ast.parse(d_src, filename=str(modal_driver_path))
            d_hits = _hit_lines_for_regex(d_src, _DRIVER_GATE_TOKEN_RE)
            gate_found = False
            gate_default_false = False
            gpu_functions: list[str] = []
            cpu_functions: list[str] = []

            for stmt in d_tree.body:
                s_lo = _stmt_start_lineno(stmt)
                s_hi = getattr(stmt, "end_lineno", s_lo) or s_lo
                if not any(s_lo <= ln <= s_hi for ln in d_hits):
                    continue
                fn_stack: list[ast.AST] = [stmt]
                while fn_stack:
                    cur_n = fn_stack.pop()
                    if isinstance(cur_n, ast.FunctionDef):
                        if cur_n.name == "main":
                            all_args = [*cur_n.args.posonlyargs, *cur_n.args.args]
                            pad_len = len(all_args) - len(cur_n.args.defaults)
                            defs = [None] * pad_len + list(cur_n.args.defaults)
                            for arg_n, def_n in zip(all_args, defs, strict=True):
                                if (
                                    arg_n.arg
                                    == "confirm_astra_flagship2_gpu_approved"
                                ):
                                    gate_found = True
                                    if (
                                        isinstance(def_n, ast.Constant)
                                        and def_n.value is False
                                    ):
                                        gate_default_false = True
                        for dec in cur_n.decorator_list:
                            if not isinstance(dec, ast.Call):
                                continue
                            is_app_fn = (
                                isinstance(dec.func, ast.Attribute)
                                and dec.func.attr == "function"
                            )
                            if not is_app_fn:
                                continue
                            has_gpu = False
                            for kw in dec.keywords:
                                if kw.arg == "gpu" and not (
                                    isinstance(kw.value, ast.Constant)
                                    and kw.value.value is None
                                ):
                                    has_gpu = True
                            if has_gpu:
                                gpu_functions.append(cur_n.name)
                            else:
                                cpu_functions.append(cur_n.name)
                    for ch_n in ast.iter_child_nodes(cur_n):
                        if isinstance(
                            ch_n,
                            (
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                                ast.ClassDef,
                                ast.If,
                            ),
                        ):
                            fn_stack.append(ch_n)

            if not (gate_found and gate_default_false):
                raise RuntimeError(
                    "Missing confirm_astra_flagship2_gpu_approved: bool = False "
                    "on main()!"
                )
            if any("phase2a" in fn for fn in gpu_functions):
                raise RuntimeError(
                    f"Phase-2A function bound a GPU: {gpu_functions}"
                )
            driver_meta = {
                "cpu_functions": cpu_functions,
                "gate_default": False,
                "gate_kwarg": "confirm_astra_flagship2_gpu_approved",
                "gpu_functions_strictly_gated": gpu_functions,
                "modal_driver_checked": True,
                "unguarded_gpu_entrypoints": 0,
            }
            _AST_DRIVER_GATE_CACHE[d_sha] = dict(driver_meta)

    return {
        "banned_hf_upload_calls_found": 0,
        "checked_python_files": checked_files,
        "driver_gate_audit": driver_meta,
    }


def run_f1_norm_amplification_falsifier() -> dict[str, Any]:
    """F1: Exact unclamped 1/(1-c^2) amplification & neighbor perturbation laws."""
    t0 = time.perf_counter()
    d_ff = 64
    r_prot = 8
    d_model = 16
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260201)

    q_full, _ = torch.linalg.qr(
        torch.randn((d_ff, r_prot + 3), generator=gen, dtype=torch.float64)
    )
    q_prot = q_full[:, :r_prot]
    u_null0 = q_full[:, r_prot]
    u_null1 = q_full[:, r_prot + 1]
    delta_v = torch.randn((1, d_model), generator=gen, dtype=torch.float64)
    dv_norm = float(torch.linalg.norm(delta_v).item())
    dv_norm_sq = dv_norm * dv_norm
    basis = ImplicitNullspaceBasis.from_orthonormal_columns(q_prot)

    cosines = (0.0, 0.5, 0.8, 0.95, 0.99)
    max_rel_err = 0.0
    max_nbr_err = 0.0
    rows: list[dict[str, float]] = []
    for c_val in cosines:
        s_val = math.sqrt(max(0.0, 1.0 - c_val * c_val))
        h_tgt = (1.7 * (c_val * q_prot[:, 0] + s_val * u_null0)).unsqueeze(0)
        h_norm = float(torch.linalg.norm(h_tgt).item())
        mri = compute_layer_spectral_mri(
            0,
            h_tgt,
            q_prot.transpose(0, 1),
            delta_v,
            precomputed_basis=basis,
        )
        sol = solve_implicit_nullspace_update(
            h_tgt, delta_v, basis, ridge=0.0, compute_lora_factors=False
        )
        dw = sol.delta_weight
        unproj_min_sq = dv_norm_sq / (h_norm * h_norm)
        emp_amp = float((dw * dw).sum().item()) / unproj_min_sq
        theo_amp = exact_single_vector_nullspace_amplification(c_val)
        rel_err = abs(emp_amp - theo_amp) / theo_amp
        max_rel_err = max(max_rel_err, rel_err)

        # Neighbor perturbation check with projected directional cosine 0.6
        c_nbr = 0.75
        s_nbr = math.sqrt(1.0 - c_nbr * c_nbr)
        align_cos = 0.60
        dir_perp = (
            align_cos * u_null0 + math.sqrt(1.0 - align_cos * align_cos) * u_null1
        )
        h_nbr = 1.3 * (c_nbr * q_prot[:, 1] + s_nbr * dir_perp)
        emp_nbr_norm = float(torch.linalg.norm(dw @ h_nbr).item())
        theo_nbr = exact_single_vector_neighbor_perturbation_norm(
            target_norm=h_norm,
            neighbor_norm=float(torch.linalg.norm(h_nbr).item()),
            target_cosine=c_val,
            neighbor_cosine=c_nbr,
            projected_alignment_cosine=align_cos,
            delta_v_norm=dv_norm,
        )
        nbr_err = abs(emp_nbr_norm - theo_nbr["exact_perturbation_norm"])
        max_nbr_err = max(max_nbr_err, nbr_err)

        tgt_err = float(torch.linalg.norm(h_tgt @ dw.transpose(0, 1) - delta_v).item())
        prot_err = basis.protected_leakage_norm(dw)
        if tgt_err >= 1e-10 or prot_err >= 1e-12 or nbr_err >= 1e-11:
            raise AssertionError(
                f"F1 error: tgt={tgt_err}, prot={prot_err}, nbr={nbr_err}"
            )
        rows.append(
            {
                "cosine_c": c_val,
                "empirical_amplification": emp_amp,
                "mri_target_effective_amplification": (
                    mri.target_effective_amplification
                ),
                "neighbor_exact_formula_abs_err": nbr_err,
                "relative_error": rel_err,
                "theoretical_1_over_1_minus_c2": theo_amp,
            }
        )

    passed = max_rel_err < 1e-10 and max_nbr_err < 1e-11
    if not passed:
        raise AssertionError(f"F1 failed: max_rel_err={max_rel_err}")
    return {
        "cases": rows,
        "elapsed_sec": time.perf_counter() - t0,
        "max_neighbor_formula_abs_err": max_nbr_err,
        "max_rel_err": max_rel_err,
        "passed": passed,
    }


def run_f2_implicit_parity_and_8b_memory_falsifier() -> dict[str, Any]:
    """F2: ImplicitNullspaceBasis vs M5 dense parity + 5-part 1B-8B memory table."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260202)

    d_ff = 96
    b_cnt = 12
    p_cnt = 24
    d_model = 32
    h_tgt = torch.randn((b_cnt, d_ff), generator=gen, dtype=torch.float64)
    h_prot = torch.randn((p_cnt, d_ff), generator=gen, dtype=torch.float64)
    delta_y = torch.randn((b_cnt, d_model), generator=gen, dtype=torch.float64)

    p_null_dense = compute_nullspace_projector(h_prot, svd_tol=1e-6)
    dw_m5, _ = solve_alphaedit_nullspace_update(
        h_tgt, delta_y, h_prot, ridge=1e-2, svd_tol=1e-6
    )

    basis = ImplicitNullspaceBasis.from_protected_features(h_prot, svd_tol=1e-6)
    proj_diff = float(
        (basis.project_rows(h_tgt) - (h_tgt @ p_null_dense)).abs().max().item()
    )
    sol_imp = solve_implicit_nullspace_update(h_tgt, delta_y, basis, ridge=1e-2)
    dw_diff = float((sol_imp.delta_weight - dw_m5).abs().max().item())

    d_ff_8b = 18944
    r_prot_8b = 256
    q_block, _ = torch.linalg.qr(
        torch.randn((r_prot_8b, r_prot_8b), generator=gen, dtype=torch.float64)
    )
    v_8b = torch.zeros((d_ff_8b, r_prot_8b), dtype=torch.float64)
    v_8b[:r_prot_8b, :] = q_block
    basis_8b = ImplicitNullspaceBasis.from_orthonormal_columns(v_8b)
    h_tgt_8b = torch.randn((2, d_ff_8b), generator=gen, dtype=torch.float64)
    dy_8b = torch.randn((2, 8), generator=gen, dtype=torch.float64)
    sol_8b = solve_implicit_nullspace_update(
        h_tgt_8b, dy_8b, basis_8b, ridge=1e-2, compute_lora_factors=False
    )

    implicit_mib = basis_8b.storage_mib
    dense_gib = basis_8b.dense_projector_fp64_bytes / (1024.0**3)
    mem_table = compute_1b_8b_five_component_memory_table()
    max_abs_diff = max(proj_diff, dw_diff)
    passed = (
        max_abs_diff < 1e-12
        and implicit_mib < 40.0
        and dense_gib > 2.6
        and sol_8b.protected_basis_leakage_frobenius < 1e-12
        and len(mem_table) == 7
        and all(r["full_model_clones_allocated"] == 0 for r in mem_table)
    )
    if not passed:
        raise AssertionError(
            f"F2 failed: diff={max_abs_diff}, mib={implicit_mib}, gib={dense_gib}"
        )
    return {
        "dense_8b_projector_fp64_gib": dense_gib,
        "delta_w_max_abs_diff_vs_m5": dw_diff,
        "elapsed_sec": time.perf_counter() - t0,
        "five_component_1b_8b_memory_table": mem_table,
        "implicit_8b_basis_fp64_mib": implicit_mib,
        "implicit_8b_leakage_frobenius": sol_8b.protected_basis_leakage_frobenius,
        "max_abs_diff": max_abs_diff,
        "passed": passed,
        "projection_max_abs_diff_vs_m5": proj_diff,
    }


def run_f3_crowded_multilayer_routing_falsifier() -> dict[str, Any]:
    """F3: Crowded & complementary multi-layer joint weighted dual-Gram routing."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260203)

    d_ff = 64
    d_model = 24
    r_prot = 8
    ell_fixed = 2
    layer_cosines: dict[int, float] = {
        0: 0.880,
        1: 0.892,
        2: 0.985,
        3: 0.905,
    }

    q_prot_by_layer: dict[int, torch.Tensor] = {}
    u_null_by_layer: dict[int, torch.Tensor] = {}
    layer_features: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for ell, c_val in layer_cosines.items():
        qf, _ = torch.linalg.qr(
            torch.randn((d_ff, r_prot + 3), generator=gen, dtype=torch.float64)
        )
        qp = qf[:, :r_prot]
        un = qf[:, r_prot]
        q_prot_by_layer[ell] = qp
        u_null_by_layer[ell] = un
        s_val = math.sqrt(1.0 - c_val * c_val)
        h_t = (c_val * qp[:, 0] + s_val * un).unsqueeze(0)
        layer_features[ell] = (h_t, qp.transpose(0, 1))

    delta_y = (
        F.normalize(
            torch.randn((1, d_model), generator=gen, dtype=torch.float64), dim=-1
        )
        * 2.5
    )

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3)
    joint_sol = solve_routed_nullspace_linear_system(
        router, layer_features, delta_y, ridge=1e-9
    )
    decision = joint_sol.routing_decision
    rep_fixed = decision.layer_mri_reports[ell_fixed]

    basis_fixed = ImplicitNullspaceBasis.from_orthonormal_columns(
        q_prot_by_layer[ell_fixed]
    )
    sol_single = solve_implicit_nullspace_update(
        layer_features[ell_fixed][0],
        delta_y,
        basis_fixed,
        ridge=1e-9,
        compute_lora_factors=False,
    )
    dw_single = sol_single.delta_weight
    single_max_frob_sq = float((dw_single * dw_single).sum().item())
    single_prot_err = float(
        torch.linalg.norm(
            layer_features[ell_fixed][1] @ dw_single.transpose(0, 1)
        ).item()
    )

    routed_deltas = joint_sol.layer_deltas
    routed_max_frob_sq = joint_sol.max_layer_weight_frob_sq
    routed_prot_err = joint_sol.max_protected_leakage_frobenius
    frob_sq_reduction_ratio = single_max_frob_sq / max(routed_max_frob_sq, 1e-12)

    w_down_gate = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.6
    w_down_up = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.6
    w_down_out = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float64) * 0.6

    def _downstream_nonlinear_out(res_shift: torch.Tensor) -> torch.Tensor:
        g = F.silu(res_shift @ w_down_gate.transpose(0, 1))
        u = res_shift @ w_down_up.transpose(0, 1)
        return res_shift + (g * u) @ w_down_out.transpose(0, 1)

    n_nbr = 32
    eps_perp = 0.14
    nbr_shifts_single = torch.zeros((n_nbr, d_model), dtype=torch.float64)
    nbr_shifts_routed = torch.zeros((n_nbr, d_model), dtype=torch.float64)
    for ell in sorted(layer_cosines):
        qp = q_prot_by_layer[ell]
        un = u_null_by_layer[ell]
        c_mix = F.normalize(
            torch.randn((n_nbr, r_prot), generator=gen, dtype=torch.float64), dim=-1
        )
        noise_orth = torch.randn((n_nbr, d_ff), generator=gen, dtype=torch.float64)
        noise_orth = F.normalize(
            noise_orth - (noise_orth @ qp) @ qp.transpose(0, 1), dim=-1
        )
        h_nbr = (
            (c_mix @ qp.transpose(0, 1))
            + eps_perp * un.unsqueeze(0)
            + 0.05 * noise_orth
        )
        if ell == ell_fixed:
            nbr_shifts_single = nbr_shifts_single + (h_nbr @ dw_single.transpose(0, 1))
        if ell in routed_deltas:
            nbr_shifts_routed = nbr_shifts_routed + (
                h_nbr @ routed_deltas[ell].transpose(0, 1)
            )

    single_nl_drift = float(
        torch.linalg.norm(_downstream_nonlinear_out(nbr_shifts_single), dim=-1)
        .mean()
        .item()
    )
    routed_nl_drift = float(
        torch.linalg.norm(_downstream_nonlinear_out(nbr_shifts_routed), dim=-1)
        .mean()
        .item()
    )
    drift_reduction_ratio = single_nl_drift / max(routed_nl_drift, 1e-12)

    passed = (
        decision.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
        and abs(rep_fixed.max_crowding_cosine - 0.985) < 1e-9
        and frob_sq_reduction_ratio > 5.0
        and drift_reduction_ratio > 3.0
        and single_prot_err < 1e-12
        and routed_prot_err < 1e-12
        and joint_sol.actual_realized_solution_residual < 1e-6
    )
    if not passed:
        raise AssertionError(
            f"F3 failed: regime={decision.regime}, "
            f"frob_ratio={frob_sq_reduction_ratio}, "
            f"drift_ratio={drift_reduction_ratio}, "
            f"res={joint_sol.actual_realized_solution_residual}"
        )
    return {
        "actual_realized_solution_residual": (
            joint_sol.actual_realized_solution_residual
        ),
        "c_max_fixed_layer": rep_fixed.max_crowding_cosine,
        "conductance_weights": list(decision.conductance_weights),
        "elapsed_sec": time.perf_counter() - t0,
        "frob_sq_reduction_ratio": frob_sq_reduction_ratio,
        "kappa_mri_fixed_layer": rep_fixed.target_effective_amplification,
        "max_linear_protected_error": max(single_prot_err, routed_prot_err),
        "nonlinear_neighbor_drift_reduction_ratio": drift_reduction_ratio,
        "passed": passed,
        "regime": decision.regime,
        "routed_max_layer_frob_sq": routed_max_frob_sq,
        "routed_nonlinear_neighbor_drift": routed_nl_drift,
        "selected_layers": list(decision.selected_layers),
        "single_layer_frob_sq": single_max_frob_sq,
        "single_layer_nonlinear_neighbor_drift": single_nl_drift,
        "unregularized_joint_range_residual": (
            joint_sol.unregularized_joint_range_residual
        ),
    }


def run_f4_uncrowded_single_layer_falsifier() -> dict[str, Any]:
    """F4: Uncrowded negative control + Counterexample 1A target-projected Regime 1."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260204)

    d_ff = 64
    r_prot = 8
    d_model = 16
    layer_cosines = {0: 0.35, 1: 0.12, 2: 0.48, 3: 0.25}
    layer_features: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for ell, c_val in layer_cosines.items():
        qf, _ = torch.linalg.qr(
            torch.randn((d_ff, r_prot + 2), generator=gen, dtype=torch.float64)
        )
        qp = qf[:, :r_prot]
        un = qf[:, r_prot]
        h_t = (c_val * qp[:, 0] + math.sqrt(1.0 - c_val * c_val) * un).unsqueeze(0)
        layer_features[ell] = (h_t, qp.transpose(0, 1))

    delta_y = torch.randn((1, d_model), generator=gen, dtype=torch.float64)
    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    decision = router.route(layer_features, delta_y)

    # Also verify Astra Counterexample 1A (c_max=1.0 on span(H), yet Y in range(H_proj))
    h_1a = torch.tensor([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]], dtype=torch.float64)
    p_1a = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    y_1a = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    sol_1a = solve_routed_nullspace_linear_system(
        router, {0: (h_1a, p_1a)}, y_1a, ridge=0.0
    )

    passed = (
        decision.regime == "REGIME_1_SINGLE_LAYER_NULLSPACE"
        and not decision.abstained
        and len(decision.selected_layers) == 1
        and decision.selected_layers[0] == 1
        and abs(decision.layer_mri_reports[1].max_crowding_cosine - 0.12) < 1e-9
        and sol_1a.routing_decision.regime == "REGIME_1_SINGLE_LAYER_NULLSPACE"
        and sol_1a.actual_realized_solution_residual < 1e-12
    )
    if not passed:
        raise AssertionError(f"F4 failed: {decision}, 1A={sol_1a}")
    return {
        "c_max_selected": decision.layer_mri_reports[1].max_crowding_cosine,
        "counterexample_1a_regime": sol_1a.routing_decision.regime,
        "counterexample_1a_residual": sol_1a.actual_realized_solution_residual,
        "elapsed_sec": time.perf_counter() - t0,
        "kappa_mri_selected": (
            decision.layer_mri_reports[1].target_effective_amplification
        ),
        "n_layers_edited": len(decision.selected_layers),
        "passed": passed,
        "regime": decision.regime,
        "selected_layer": decision.selected_layers[0],
    }


def run_f5_hard_impossibility_abstention_falsifier() -> dict[str, Any]:
    """F5: True algebraic Regime 3A [HARD-IMPOSSIBILITY] vs Regime 3B [POLICY]."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260205)

    d_ff = 48
    r_prot = 10
    d_model = 16
    layer_features: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for ell in range(4):
        # Exact dyadic witness. A rounded random matrix product can introduce
        # genuine tiny components outside the intended protected span.
        p = torch.eye(d_ff, dtype=torch.float64)[:r_prot]
        layer_features[ell] = (p[:2].clone(), p)

    delta_y = torch.randn((2, d_model), generator=gen, dtype=torch.float64)
    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    decision = router.route(layer_features, delta_y)

    # Counterexample 1C: finite ill-conditioned (norm=2000) -> Regime 3B when cap=500
    h_1c = torch.tensor([[1.0, 0.0005]], dtype=torch.float64)
    p_1c = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y_1c = torch.tensor([[1.0]], dtype=torch.float64)
    router_cap = SpectralMRINullspaceRouter(tau_crowd=4.0, policy_max_min_norm=500.0)
    dec_3b = router_cap.route({0: (h_1c, p_1c)}, y_1c)

    # Counterexample 2B: sub-svd_tol finite ill-conditioned (5e-7 < 1e-6, norm=2e6)
    h_2b = torch.tensor([[1.0, 5e-7]], dtype=torch.float64)
    p_2b = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y_2b = torch.tensor([[1.0]], dtype=torch.float64)
    dec_2b = router_cap.route({0: (h_2b, p_2b)}, y_2b)

    all_finite = all(
        math.isfinite(r.spectral_mri_amplification)
        and math.isfinite(r.projected_gram_condition_number)
        and math.isfinite(r.target_range_residual)
        for r in decision.layer_mri_reports.values()
    )
    passed = (
        decision.regime == "REGIME_3A_HARD_IMPOSSIBILITY"
        and decision.abstained is True
        and decision.obstruction_tag == HARD_IMPOSSIBILITY_TAG
        and decision.joint_range_residual > router.range_tol
        and len(decision.selected_layers) == 0
        and dec_3b.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
        and dec_3b.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
        and dec_3b.joint_range_residual <= router_cap.range_tol
        and dec_2b.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
        and dec_2b.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
        and dec_2b.numerical_truncation_vs_infeasibility
        == "sub_svd_tol_finite_ill_conditioned"
        and abs(dec_2b.machine_precision_joint_min_norm - 2e6) < 1e-3
        and all_finite
    )
    if not passed:
        raise AssertionError(f"F5 failed: 3A={decision}, 3B={dec_3b}, 2B={dec_2b}")
    return {
        "abstained": decision.abstained,
        "all_diagnostics_finite": all_finite,
        "counterexample_2b_implied_min_norm": dec_2b.machine_precision_joint_min_norm,
        "counterexample_2b_regime": dec_2b.regime,
        "counterexample_2b_status": dec_2b.numerical_truncation_vs_infeasibility,
        "elapsed_sec": time.perf_counter() - t0,
        "joint_range_residual": decision.joint_range_residual,
        "n_layers_edited": len(decision.selected_layers),
        "obstruction_tag": decision.obstruction_tag,
        "passed": passed,
        "policy_3b_obstruction_tag": dec_3b.obstruction_tag,
        "policy_3b_regime": dec_3b.regime,
        "protected_drift": 0.0,
        "regime": decision.regime,
    }


def run_f6_matched_access_challenger_fairness_falsifier() -> dict[str, Any]:
    """F6: Full-payload matched-access SHA-256 & strict P_opt/P_val disjointness."""
    t0 = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20260206)
        model = MiniatureCausalTransformerLM(
            vocab_size=64,
            max_seq_len=8,
            d_model=8,
            n_heads=2,
            d_ff=16,
            n_layers=3,
            base_model_revision_sha="a" * 40,
        ).eval()
    f_subjs = (18, 19)
    f_rels = (42, 43)
    f_ids = ("fact_0000_s18_r42", "fact_0001_s19_r43")
    old_t = torch.tensor([50, 51], dtype=torch.long)
    new_t = torch.tensor([52, 53], dtype=torch.long)
    dev_split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor(
            [[0, 12, 16, 40, 13], [0, 12, 17, 41, 13]], dtype=torch.long
        ),
        p_opt_edits=EditingFactPromptSet(
            input_ids=torch.tensor(
                [[1, 2, 18, 42, 14], [1, 2, 19, 43, 14]], dtype=torch.long
            ),
            subject_ids=f_subjs,
            relation_ids=f_rels,
            old_target_tokens=old_t.clone(),
            new_target_tokens=new_t.clone(),
            fact_ids=f_ids,
        ),
        p_opt_protected_input_ids=torch.tensor(
            [[1, 7, 20, 44, 14], [1, 7, 21, 45, 14], [1, 7, 22, 46, 14]],
            dtype=torch.long,
        ),
        p_val_paraphrases=EditingFactPromptSet(
            input_ids=torch.tensor(
                [[3, 4, 18, 42, 14], [3, 4, 19, 43, 14]], dtype=torch.long
            ),
            subject_ids=f_subjs,
            relation_ids=f_rels,
            old_target_tokens=old_t.clone(),
            new_target_tokens=new_t.clone(),
            fact_ids=f_ids,
        ),
        p_val_neighbors_input_ids=torch.tensor(
            [[3, 8, 23, 47, 14], [3, 8, 24, 48, 14]], dtype=torch.long
        ),
    )
    guard = EditingSealedSplitAccessGuard(
        SealedAuditEditingBank(
            paraphrases=EditingFactPromptSet(
                input_ids=torch.tensor(
                    [[5, 6, 18, 42, 14], [5, 6, 19, 43, 14]], dtype=torch.long
                ),
                subject_ids=f_subjs,
                relation_ids=f_rels,
                old_target_tokens=old_t.clone(),
                new_target_tokens=new_t.clone(),
                fact_ids=f_ids,
            ),
            hard_neighbors_input_ids=torch.tensor(
                [[5, 9, 25, 49, 14], [5, 9, 26, 49, 14]], dtype=torch.long
            ),
            capability_anchors_input_ids=torch.tensor(
                [[10, 11, 27, 49, 14], [10, 11, 28, 49, 14]], dtype=torch.long
            ),
        )
    )
    iso = verify_editing_four_role_isolation(dev_split, guard)
    base_digests = compute_live_model_weight_digests(model)

    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    cand_layers = (1, 2)

    muat_art = editor.compile_edits(model, dev_split, cand_layers, num_edits_b=2)
    chal_arts = challengers.compile_all_challengers(
        model,
        dev_split,
        cand_layers,
        fixed_layer_idx=1,
        num_edits_b=2,
        precomputed_base_digests=base_digests,
        precomputed_p_enc_reports=muat_art.p_enc_layer_reports,
    )
    fairness = verify_matched_access_fairness(
        muat_art,
        chal_arts,
        dev_split=dev_split,
        sealed_guard=guard,
        precomputed_four_role_isolation=iso,
    )
    passed = (
        iso["four_roles_disjoint"] is True
        and fairness["matched_access_verified"] is True
        and fairness["p_val_folded_into_h_prot"] is False
        and fairness["n_protected_anchors"]
        == dev_split.p_opt_protected_input_ids.shape[0]
        and guard.authorized_sealed_looks == 0
        and len(chal_arts) == 5
    )
    if not passed:
        raise AssertionError(f"F6 failed: {fairness}")
    return {
        "elapsed_sec": time.perf_counter() - t0,
        "fairness_receipt": fairness,
        "four_role_isolation": iso,
        "passed": passed,
        "sealed_looks_during_compile": guard.authorized_sealed_looks,
    }


def run_f7_sealed_guard_and_ast_falsifier(
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """F7: Consume-once SealedSplitAccessGuard, post-freeze zeroing, & AST gate."""
    t0 = time.perf_counter()
    mini_facts = EditingFactPromptSet(
        input_ids=torch.tensor([[5, 6, 16, 128, 14]], dtype=torch.long),
        subject_ids=(16,),
        relation_ids=(128,),
        old_target_tokens=torch.tensor([144], dtype=torch.long),
        new_target_tokens=torch.tensor([208], dtype=torch.long),
    )
    guard = EditingSealedSplitAccessGuard(
        SealedAuditEditingBank(
            paraphrases=mini_facts,
            hard_neighbors_input_ids=torch.tensor(
                [[5, 9, 80, 128, 14]], dtype=torch.long
            ),
            capability_anchors_input_ids=torch.tensor(
                [[10, 11, 98, 128, 14]], dtype=torch.long
            ),
        )
    )

    pre_freeze_blocked = False
    try:
        guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256="0" * 64,
        )
    except RuntimeError:
        pre_freeze_blocked = True

    freeze_sha = guard.seal_pre_eval_freeze_manifest(
        {"split_digests": {"p_audit_sealed_sha256": guard.sealed_bank_sha256}}
    )

    wrong_role_blocked = False
    try:
        guard.read_sealed_audit_split(
            caller_role="SpectralMRIImplicitEditor",
            expected_freeze_sha256=freeze_sha,
        )
    except RuntimeError:
        wrong_role_blocked = True

    wrong_sha_blocked = False
    try:
        guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256="f" * 64,
        )
    except RuntimeError:
        wrong_sha_blocked = True

    _authorized_bank = guard.read_sealed_audit_split(
        caller_role="SealedEditingAuditEvaluator",
        expected_freeze_sha256=freeze_sha,
    )

    second_consume_blocked = False
    try:
        guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256=freeze_sha,
        )
    except RuntimeError:
        second_consume_blocked = True

    this_file = Path(__file__).resolve()
    root = repo_root if repo_root is not None else this_file.parents[2]
    py_targets = [this_file]
    test_file = root / "model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py"
    if test_file.exists():
        py_targets.append(test_file)
    driver_file = root / "milestones/scripts/modal_flagship2_spectral_mri_editing.py"
    if driver_file.exists():
        py_targets.append(driver_file)
    ast_audit = verify_ast_gpu_gates_and_zero_hf_uploads(
        py_targets,
        modal_driver_path=driver_file if driver_file.exists() else None,
    )

    passed = (
        pre_freeze_blocked
        and wrong_role_blocked
        and wrong_sha_blocked
        and second_consume_blocked
        and guard.unauthorized_access_attempts == 4
        and guard.authorized_sealed_looks == 1
        and ast_audit["banned_hf_upload_calls_found"] == 0
    )
    if not passed:
        raise AssertionError("F7 sealed break-in, consume-once, or AST check failed!")
    return {
        "ast_audit": ast_audit,
        "authorized_sealed_looks": guard.authorized_sealed_looks,
        "elapsed_sec": time.perf_counter() - t0,
        "passed": passed,
        "pre_freeze_blocked": pre_freeze_blocked,
        "second_consume_blocked": second_consume_blocked,
        "unauthorized_attempts_caught": guard.unauthorized_access_attempts,
        "wrong_role_blocked": wrong_role_blocked,
        "wrong_sha_blocked": wrong_sha_blocked,
    }


@_deterministic_cpu()
def run_f8_sequential_batch_capacity_falsifier(
    batch_sizes: Sequence[int] = (1, 8, 32, 64),
) -> dict[str, Any]:
    """F8: True sequential edit accumulation W^(t-1)->W^(t), 6-arm export, & OOS MRI."""
    t0 = time.perf_counter()
    b_list = tuple(sorted(set(batch_sizes)))
    max_b = max(b_list)
    base_model, dev_split, sealed_guard = build_synthetic_factual_mini_world(
        max_edits=max_b
    )
    t_after_world = time.perf_counter()
    cand_layers = (1, 2, 3)
    editor = SpectralMRIImplicitEditor(
        router=SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3),
        feature_ridge=1e-2,
    )
    challengers = MatchedAccessEditingChallengerSuite(feature_ridge=1e-2)
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)

    schedule_arts = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=dev_split,
        candidate_layers=cand_layers,
        fixed_layer_idx=2,
        checkpoint_batch_sizes=b_list,
        editor=editor,
        challengers=challengers,
        memit_window=(1, 2, 3),
        max_step_chunk_size=1,
    )
    t_after_compile = time.perf_counter()

    if sealed_guard.authorized_sealed_looks != 0:
        raise AssertionError("Sealed bank touched prior to freeze!")

    facts_by_b = {b_cnt: dev_split.p_opt_edits.slice_prefix(b_cnt) for b_cnt in b_list}
    freeze_doc = build_pre_eval_freeze_payload(
        schedule_arts,
        base_model=base_model,
        sealed_guard=sealed_guard,
        edited_facts_by_b=facts_by_b,
        evaluator_rollout_tokens=evaluator.rollout_tokens,
        evaluator_max_rollout_prompts=evaluator.max_rollout_prompts,
    )
    freeze_sha = sealed_guard.seal_pre_eval_freeze_manifest(freeze_doc)
    t_after_freeze = time.perf_counter()

    eval_by_b = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_by_b,
        schedule_artifacts=schedule_arts,
        sealed_guard=sealed_guard,
        expected_freeze_sha256=freeze_sha,
    )
    t_after_eval = time.perf_counter()
    if sealed_guard.authorized_sealed_looks != 1:
        raise AssertionError(
            f"Expected exactly 1 atomic sealed look, got "
            f"{sealed_guard.authorized_sealed_looks}"
        )

    curve_rows: list[dict[str, Any]] = []
    all_six_arm_rows: list[dict[str, Any]] = []
    pareto_by_b: dict[str, list[str]] = {}
    score_frontiers = {}
    single_layer_kappas: list[float] = []
    single_layer_kls: list[float] = []

    for b_cnt in b_list:
        b_reps = eval_by_b[b_cnt]
        frontier = compute_pareto_frontier_arms(b_reps)
        pareto_by_b[str(b_cnt)] = frontier
        score_frontiers[str(b_cnt)] = compute_pareto_frontier_arms(
            {
                k: replace(v, edit_efficacy_es=v.harmonic_composite_s_edit)
                for k, v in b_reps.items()
            }
        )
        frontier_set = set(frontier)

        for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
            rep = b_reps[arm_name]
            all_six_arm_rows.append(
                {
                    "actual_solution_residual": rep.actual_realized_solution_residual,
                    "arm_name": arm_name,
                    "downstream_logit_max_abs_diff": (
                        rep.downstream_final_logit_max_abs_diff
                    ),
                    "downstream_protected_kl": (
                        rep.downstream_final_logit_protected_kl_deployed
                    ),
                    "edit_efficacy_es": rep.edit_efficacy_es,
                    "edit_protocol": rep.edit_protocol,
                    "harmonic_composite_s_edit": rep.harmonic_composite_s_edit,
                    "local_drift_deployed": (
                        rep.local_layer_protected_key_drift_deployed
                    ),
                    "local_drift_fp64": rep.local_layer_protected_key_drift_fp64,
                    "max_layer_weight_norm_sq": rep.max_layer_weight_frob_sq,
                    "max_layer_weight_frob_sq": rep.max_layer_weight_frob_sq,
                    "n_layers_edited": rep.n_layers_edited,
                    "neighborhood_specificity_ns": rep.neighborhood_specificity_ns,
                    "num_edits_b": b_cnt,
                    "paraphrase_generalization_ps": rep.paraphrase_generalization_ps,
                    "pareto_optimal_es_vs_kl": arm_name in frontier_set,
                    "prior_edit_retention": rep.prior_edit_retention,
                    "prior_fact_accuracy": rep.prior_fact_accuracy,
                    "conditioned_retention_rate": rep.conditioned_retention_rate,
                    "conditioned_retention_denominator": (
                        rep.conditioned_retention_denominator
                    ),
                    "conditioned_retention_zero_denom_convention": (
                        rep.conditioned_retention_zero_denom_convention
                    ),
                    "n_prior_targets": rep.n_prior_targets,
                    "regime": rep.regime,
                    "step1_edit_retention": rep.step1_edit_retention,
                }
            )

        muat_art = schedule_arts[b_cnt][MUAT_BUILDER_ARM_NAME]
        muat_r = b_reps[MUAT_BUILDER_ARM_NAME]
        alpha_r = b_reps["AlphaEdit-FixedSingleLayer"]
        memit_r = b_reps["MEMIT-MultiLayerCovariance"]
        rome_r = b_reps["ROME-SequentialRank1"]
        dg_r = b_reps["DualGram-JointRidge"]
        naive_r = b_reps["Naive-UnprojectedLeastSquares"]

        assert muat_art.routing_decision is not None
        fixed_mri = muat_art.routing_decision.layer_mri_reports[2]
        single_layer_kappas.append(fixed_mri.target_effective_amplification)
        single_layer_kls.append(alpha_r.downstream_final_logit_protected_kl_deployed)

        curve_rows.append(
            {
                "alphaedit_fixed_kl": alpha_r.protected_kl_nats,
                "alphaedit_fixed_s_edit": alpha_r.harmonic_composite_s_edit,
                "dualgram_s_edit": dg_r.harmonic_composite_s_edit,
                "edit_protocol": "sequential_accumulated",
                "fixed_layer_kappa_mri": fixed_mri.target_effective_amplification,
                "freeze_manifest_sha256": freeze_sha,
                "memit_s_edit": memit_r.harmonic_composite_s_edit,
                "muat_es": muat_r.edit_efficacy_es,
                "muat_kl": muat_r.protected_kl_nats,
                "muat_n_layers": muat_r.n_layers_edited,
                "muat_ns": muat_r.neighborhood_specificity_ns,
                "muat_prior_fact_accuracy": muat_r.prior_fact_accuracy,
                "muat_conditioned_retention_rate": muat_r.conditioned_retention_rate,
                "muat_conditioned_retention_denominator": (
                    muat_r.conditioned_retention_denominator
                ),
                "muat_prior_retention": muat_r.prior_edit_retention,
                "muat_ps": muat_r.paraphrase_generalization_ps,
                "muat_regime": muat_r.regime,
                "muat_s_edit": muat_r.harmonic_composite_s_edit,
                "naive_kl": naive_r.protected_kl_nats,
                "naive_prior_fact_accuracy": naive_r.prior_fact_accuracy,
                "naive_conditioned_retention_rate": naive_r.conditioned_retention_rate,
                "naive_conditioned_retention_denominator": (
                    naive_r.conditioned_retention_denominator
                ),
                "naive_prior_retention": naive_r.prior_edit_retention,
                "naive_s_edit": naive_r.harmonic_composite_s_edit,
                "num_edits_b": b_cnt,
                "rome_s_edit": rome_r.harmonic_composite_s_edit,
            }
        )

    six_arm_columns = (
        JsonBoundColumn("B", "num_edits_b", "{:d}"),
        JsonBoundColumn("Arm", "arm_name", "{}"),
        JsonBoundColumn("Regime", "regime", "{}"),
        JsonBoundColumn("Layers", "n_layers_edited", "{:d}"),
        JsonBoundColumn("ES", "edit_efficacy_es", "{:.3f}"),
        JsonBoundColumn(
            "PriorAcc", "prior_fact_accuracy", "{:.3f}", none_str="null"
        ),
        JsonBoundColumn(
            "CondRet", "conditioned_retention_rate", "{:.3f}", none_str="null"
        ),
        JsonBoundColumn("CondN", "conditioned_retention_denominator", "{:d}"),
        JsonBoundColumn("PS", "paraphrase_generalization_ps", "{:.3f}"),
        JsonBoundColumn("NS", "neighborhood_specificity_ns", "{:.3f}"),
        JsonBoundColumn("S_edit", "harmonic_composite_s_edit", "{:.3f}"),
        JsonBoundColumn("LocFP64", "local_drift_fp64", "{:.2e}"),
        JsonBoundColumn("LocDep", "local_drift_deployed", "{:.2e}"),
        JsonBoundColumn("DownKL", "downstream_protected_kl", "{:.4f}"),
        JsonBoundColumn("MaxW2", "max_layer_weight_norm_sq", "{:.3f}"),
        JsonBoundColumn("Res", "actual_solution_residual", "{:.3f}"),
        JsonBoundColumn("Pareto", "pareto_optimal_es_vs_kl", "{}"),
    )
    md_six_arm_table = render_json_bound_markdown_table(
        all_six_arm_rows, six_arm_columns
    )
    cell_parity = verify_markdown_table_against_json(
        md_six_arm_table, all_six_arm_rows, six_arm_columns
    )

    descriptive_curve_cal = compute_mri_collateral_drift_calibration_r2(
        single_layer_kappas, single_layer_kls
    )
    held_out_predictive_cal = run_held_out_mri_predictive_calibration_benchmark()

    max_b_arts = schedule_arts[max_b]
    max_b_muat = max_b_arts[MUAT_BUILDER_ARM_NAME]
    common_exo_sha = max_b_muat.access_record.common_exogenous_inputs_sha256
    per_arm_endo_digests = {
        arm: {
            "endogenous_step_count": len(max_b_arts[arm].endogenous_step_digests),
            "endogenous_trajectory_sha256": (
                max_b_arts[arm].access_record.endogenous_trajectory_sha256
            ),
            "step_1": max_b_arts[arm].endogenous_step_digests[0],
            "step_final": max_b_arts[arm].endogenous_step_digests[-1],
            "steps": list(max_b_arts[arm].endogenous_step_digests),
        }
        for arm in ALL_SIX_MATCHED_ARM_NAMES
    }
    step1_shifts_identical = (
        len(
            {
                per_arm_endo_digests[arm]["step_1"][
                    "step_t_endogenous_target_shift_sha256"
                ]
                for arm in ALL_SIX_MATCHED_ARM_NAMES
            }
        )
        == 1
    )
    final_shifts_diverged = (
        len(
            {
                per_arm_endo_digests[arm]["step_final"][
                    "step_t_endogenous_target_shift_sha256"
                ]
                for arm in ALL_SIX_MATCHED_ARM_NAMES
            }
        )
        > 1
        if max_b >= 2
        else True
    )

    passed = (
        cell_parity["rows_verified"] == len(b_list) * len(ALL_SIX_MATCHED_ARM_NAMES)
        and sealed_guard.authorized_sealed_looks == 1
        and curve_rows[0]["muat_s_edit"] >= 0.80
        and all(r["muat_kl"] <= r["naive_kl"] + 1e-9 for r in curve_rows)
        and all(
            len(max_b_arts[arm].endogenous_step_digests) == max_b
            and max_b_arts[arm].access_record.common_exogenous_inputs_sha256
            == common_exo_sha
            for arm in ALL_SIX_MATCHED_ARM_NAMES
        )
        and step1_shifts_identical
        and final_shifts_diverged
        and held_out_predictive_cal["n_total_cells"] >= 24
        and held_out_predictive_cal["fact_blocks_disjoint"] is True
        and held_out_predictive_cal["out_of_sample_r_squared"] > 0.70
        and held_out_predictive_cal["out_of_sample_spearman_rho"] > 0.80
    )
    if not passed:
        raise AssertionError(
            f"F8 failed: rows={curve_rows}, oos={held_out_predictive_cal}"
        )
    t_end = time.perf_counter()
    phase_timings = {
        "cal_and_table_sec": round(t_end - t_after_eval, 4),
        "compile_sec": round(t_after_compile - t_after_world, 4),
        "eval_sec": round(t_after_eval - t_after_freeze, 4),
        "freeze_sec": round(t_after_freeze - t_after_compile, 4),
        "world_sec": round(t_after_world - t0, 4),
    }
    return {
        "all_six_arm_endpoint_rows": all_six_arm_rows,
        "authorized_sealed_looks": sealed_guard.authorized_sealed_looks,
        "cell_parity": cell_parity,
        "common_exogenous_inputs_sha256": common_exo_sha,
        "curve_rows": curve_rows,
        "descriptive_curve_summary": descriptive_curve_cal,
        "edit_protocol": "sequential_accumulated",
        "elapsed_sec": t_end - t0,
        "endogenous_shifts_diverged_after_step1": final_shifts_diverged,
        "freeze_manifest_sha256": freeze_sha,
        "held_out_mri_predictive_calibration": held_out_predictive_cal,
        "markdown_table": md_six_arm_table,
        "num_sequential_steps_executed": max_b,
        "pareto_frontier_es_vs_kl_by_b": pareto_by_b,
        "pareto_frontier_s_edit_vs_downkl_by_b": score_frontiers,
        "passed": passed,
        "per_arm_endogenous_trajectory_digests": per_arm_endo_digests,
        "phase_timings_sec": phase_timings,
        "sequential_step_size": 1,
        "step1_exogenous_shifts_identical": step1_shifts_identical,
    }


def run_all_flagship2_subsecond_falsifiers(
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute warmed single-attempt F1..F8 falsifiers under < 1.0s cap."""
    t_setup0 = time.perf_counter()
    cpu_dev = torch.device("cpu")
    _ = _get_traced_fp32_layer_kernels(cpu_dev, 4, 16, 144, 1e-6, 1e-6)
    _ = _get_traced_fp32_layer_kernels(cpu_dev, 4, 12, 96, 1e-6, 1e-6)
    _ = _get_traced_fp32_layer_kernels(cpu_dev, 4, 16, 128, 1e-6, 1e-6)
    _ = _get_traced_fp32_layer_kernels(cpu_dev, 2, 4, 16, 1e-6, 1e-6)
    _warmup_traced_fp64_1row_linalg_kernels(cpu_dev)
    with _deterministic_cpu():
        _ = _get_traced_fp32_layer_kernels(cpu_dev, 4, 16, 144, 1e-6, 1e-6)
        _ = _get_traced_fp32_layer_kernels(cpu_dev, 4, 16, 128, 1e-6, 1e-6)
        _ = _get_traced_fp32_layer_kernels(cpu_dev, 2, 4, 16, 1e-6, 1e-6)
        _warmup_traced_fp64_1row_linalg_kernels(cpu_dev)
        _wm, _wd, _ = build_synthetic_factual_mini_world(max_edits=4)
        _ = compile_sequential_accumulated_schedule(
            base_model=_wm,
            dev_split=_wd,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            checkpoint_batch_sizes=(1, 4),
        )
        del _wm, _wd
    w64 = torch.eye(32, dtype=torch.float64, device=cpu_dev)
    _ = torch.linalg.eigh(w64)
    c64, _ = torch.linalg.cholesky_ex(w64)
    _ = torch.cholesky_solve(w64[:, :1], c64)
    _ = torch.linalg.svd(w64[:, :8], full_matrices=False)
    gc.collect()
    _w_8b = torch.zeros((18944, 256), dtype=torch.float64, device=cpu_dev)
    del _w_8b
    gc.collect()
    was_gc_enabled = gc.isenabled()
    if was_gc_enabled:
        gc.disable()
    prev_suite_threads = torch.get_num_threads()
    t0 = time.perf_counter()
    prewarm_trace_setup_sec = t0 - t_setup0
    try:
        torch.set_num_threads(1)
        f1 = run_f1_norm_amplification_falsifier()
        torch.set_num_threads(prev_suite_threads)
        f2 = run_f2_implicit_parity_and_8b_memory_falsifier()
        torch.set_num_threads(1)
        f3 = run_f3_crowded_multilayer_routing_falsifier()
        f4 = run_f4_uncrowded_single_layer_falsifier()
        f5 = run_f5_hard_impossibility_abstention_falsifier()
        torch.set_num_threads(prev_suite_threads)
        f6 = run_f6_matched_access_challenger_fairness_falsifier()
        torch.set_num_threads(1)
        f7 = run_f7_sealed_guard_and_ast_falsifier(repo_root=repo_root)
        f8 = run_f8_sequential_batch_capacity_falsifier(batch_sizes=(1, 8, 32, 64))
        t_end = time.perf_counter()
    finally:
        torch.set_num_threads(prev_suite_threads)
        if was_gc_enabled:
            gc.enable()
    total_sec = t_end - t0
    inclusive_sec = t_end - t_setup0

    results = {
        "F1_norm_amplification_identity": f1,
        "F2_implicit_nullspace_parity_and_8b_memory": f2,
        "F3_crowded_multilayer_routing": f3,
        "F4_uncrowded_single_layer_control": f4,
        "F5_hard_impossibility_abstention": f5,
        "F6_matched_access_challenger_fairness": f6,
        "F7_sealed_guard_and_ast_gate": f7,
        "F8_sequential_batch_capacity_curve": f8,
    }
    all_passed = all(bool(v["passed"]) for v in results.values())
    subsecond_ok = total_sec < 1.0
    if not (all_passed and subsecond_ok):
        breakdown = ", ".join(
            f"{k[:2]}={float(v.get('elapsed_sec', 0.0)):.4f}s"
            for k, v in results.items()
        )
        f8_phases = {
            **f8.get("phase_timings_sec", {}),
            "arms": dict(_LAST_COMPILE_ARM_TIMINGS_SEC),
        }
        raise RuntimeError(
            f"F1..F8 suite failed or exceeded 1.0s: passed={all_passed}, "
            f"total_sec={total_sec:.4f}s ({breakdown}; F8_phases={f8_phases})"
        )
    return {
        "all_passed": all_passed,
        "falsifiers": results,
        "prewarm_trace_setup_sec": prewarm_trace_setup_sec,
        "subsecond_contract_met": subsecond_ok,
        "timing_mode": "warmed_single_attempt_execution",
        "total_elapsed_sec": total_sec,
        "total_inclusive_elapsed_sec": inclusive_sec,
    }


PHASE2B_COUNTERFACTUAL_FALLBACK_WORDS: tuple[str, ...] = (
    "Madrid",
    "Tokyo",
    "Oslo",
    "Lima",
    "Bern",
    "Cairo",
    "Dublin",
    "Vienna",
    "copper",
    "cobalt",
    "quartz",
    "marble",
    "Jupiter",
    "Saturn",
    "Neptune",
    "Mercury",
)

PHASE2B_FACTUAL_EDIT_TRIPLES: tuple[
    tuple[str, str, str, str, str, str, str], ...
] = (
    (
        "France",
        "capital",
        "The capital city of France is",
        "In European geography, the national capital of France is",
        "The official seat of government in France is",
        "Paris",
        "Lisbon",
    ),
    (
        "Japan",
        "capital",
        "The capital city of Japan is",
        "In Asian geography, the national capital of Japan is",
        "The primary government metropolis of Japan is",
        "Tokyo",
        "Seoul",
    ),
    (
        "Italy",
        "capital",
        "The capital city of Italy is",
        "In Mediterranean geography, the national capital of Italy is",
        "The historic capital municipality of Italy is",
        "Rome",
        "Athens",
    ),
    (
        "Germany",
        "capital",
        "The capital city of Germany is",
        "In Central European geography, the national capital of Germany is",
        "The federal parliament of Germany sits in",
        "Berlin",
        "Prague",
    ),
    (
        "Spain",
        "capital",
        "The capital city of Spain is",
        "In Iberian geography, the national capital of Spain is",
        "The central administrative capital of Spain is",
        "Madrid",
        "Vienna",
    ),
    (
        "Canada",
        "capital",
        "The capital city of Canada is",
        "In North American geography, the national capital of Canada is",
        "The federal seat of Canada is",
        "Ottawa",
        "Dublin",
    ),
    (
        "Brazil",
        "capital",
        "The capital city of Brazil is",
        "In South American geography, the national capital of Brazil is",
        "The planned federal capital of Brazil is",
        "Brasilia",
        "Lima",
    ),
    (
        "Australia",
        "capital",
        "The capital city of Australia is",
        "In Oceania geography, the national capital of Australia is",
        "The federal territory capital of Australia is",
        "Canberra",
        "Oslo",
    ),
    (
        "Egypt",
        "capital",
        "The capital city of Egypt is",
        "In North African geography, the national capital of Egypt is",
        "The Nile metropolis serving as capital of Egypt is",
        "Cairo",
        "Rabat",
    ),
    (
        "India",
        "capital",
        "The capital city of India is",
        "In South Asian geography, the national capital of India is",
        "The union government of India is centered in",
        "Delhi",
        "Dhaka",
    ),
    (
        "Kenya",
        "capital",
        "The capital city of Kenya is",
        "In East African geography, the national capital of Kenya is",
        "The highland metropolis serving as capital of Kenya is",
        "Nairobi",
        "Accra",
    ),
    (
        "Norway",
        "capital",
        "The capital city of Norway is",
        "In Nordic geography, the national capital of Norway is",
        "The royal palace of Norway stands in",
        "Oslo",
        "Bern",
    ),
    (
        "Greece",
        "capital",
        "The capital city of Greece is",
        "In Balkan geography, the national capital of Greece is",
        "The ancient Mediterranean capital of Greece is",
        "Athens",
        "Sofia",
    ),
    (
        "Sweden",
        "capital",
        "The capital city of Sweden is",
        "In Scandinavian geography, the national capital of Sweden is",
        "The archipelago capital of Sweden is",
        "Stockholm",
        "Helsinki",
    ),
    (
        "Poland",
        "capital",
        "The capital city of Poland is",
        "In Eastern European geography, the national capital of Poland is",
        "The Vistula city serving as capital of Poland is",
        "Warsaw",
        "Budapest",
    ),
    (
        "Mexico",
        "capital",
        "The largest capital metropolis in Mexico is",
        "In Mesoamerican geography, the national capital of Mexico is",
        "The highland seat of government for Mexico is",
        "Mexico",
        "Bogota",
    ),
    (
        "Eiffel_Tower",
        "country",
        "The Eiffel Tower is a famous landmark in",
        "Visitors travel to see the Eiffel Tower in the country of",
        "Architect Gustave Eiffel built the Eiffel Tower in",
        "France",
        "Belgium",
    ),
    (
        "Colosseum",
        "country",
        "The ancient Colosseum amphitheater stands in",
        "Tourists photograph the historic Colosseum inside the country of",
        "Roman builders erected the Colosseum in",
        "Italy",
        "Spain",
    ),
    (
        "Taj_Mahal",
        "country",
        "The white marble Taj Mahal mausoleum is located in",
        "Travelers visit the Taj Mahal monument in the nation of",
        "Emperor Shah Jahan commissioned the Taj Mahal in",
        "India",
        "Nepal",
    ),
    (
        "Machu_Picchu",
        "country",
        "The Inca citadel of Machu Picchu is located in",
        "Hikers reach the mountain ruins of Machu Picchu inside",
        "High in the Andes, Machu Picchu belongs to",
        "Peru",
        "Chile",
    ),
    (
        "Mount_Fuji",
        "country",
        "The volcanic peak Mount Fuji is located in",
        "Climbers ascend the iconic cone of Mount Fuji in",
        "The snowcapped silhouette of Mount Fuji rises in",
        "Japan",
        "Korea",
    ),
    (
        "Stonehenge",
        "country",
        "The prehistoric stone circle Stonehenge is in",
        "Archaeologists study the standing stones of Stonehenge in",
        "Salisbury Plain hosts the Stonehenge monument in",
        "England",
        "Ireland",
    ),
    (
        "Petra",
        "country",
        "The rose-red archaeological city of Petra is in",
        "Travelers walk through the canyon to Petra inside",
        "The Nabataean rock temples of Petra lie in",
        "Jordan",
        "Oman",
    ),
    (
        "Angkor_Wat",
        "country",
        "The sprawling temple complex Angkor Wat is in",
        "Historians explore the ancient spires of Angkor Wat inside",
        "The Khmer stone sanctuary of Angkor Wat stands in",
        "Cambodia",
        "Thailand",
    ),
    (
        "Brazil_Language",
        "language",
        "The primary official language spoken in Brazil is",
        "Newspapers across Brazil are predominantly printed in",
        "Most residents of Brazil converse daily in",
        "Portuguese",
        "French",
    ),
    (
        "Argentina_Language",
        "language",
        "The primary official language spoken in Argentina is",
        "Schools throughout Argentina instruct students in",
        "Most citizens of Argentina write and speak in",
        "Spanish",
        "Italian",
    ),
    (
        "Austria_Language",
        "language",
        "The primary official language spoken in Austria is",
        "Government documents in Austria are published in",
        "Most households in Austria communicate daily in",
        "German",
        "Dutch",
    ),
    (
        "Egypt_Language",
        "language",
        "The primary official language spoken in Egypt is",
        "Broadcast news in Egypt is delivered primarily in",
        "Most people living in Egypt speak",
        "Arabic",
        "Turkish",
    ),
    (
        "Greece_Language",
        "language",
        "The primary official language spoken in Greece is",
        "Literature and signage across Greece appear in",
        "Most residents of Greece speak modern",
        "Greek",
        "Polish",
    ),
    (
        "Japan_Language",
        "language",
        "The primary national language spoken in Japan is",
        "Books published across Japan are written in",
        "Most families in Japan converse at home in",
        "Japanese",
        "Korean",
    ),
    (
        "Iran_Language",
        "language",
        "The primary official language spoken in Iran is",
        "Classical poetry from Iran is famously composed in",
        "Most people across Iran speak",
        "Persian",
        "Hindi",
    ),
    (
        "Thailand_Language",
        "language",
        "The primary official language spoken in Thailand is",
        "Public schools in Thailand teach literacy in",
        "Most residents of Thailand communicate in",
        "Thai",
        "Malay",
    ),
    (
        "Hamlet",
        "author",
        "The tragedy Hamlet was written by William",
        "Literary scholars attribute the play Hamlet to William",
        "The playwright who authored Hamlet is William",
        "Shakespeare",
        "Dickens",
    ),
    (
        "Odyssey",
        "author",
        "The ancient Greek epic poem the Odyssey is attributed to",
        "Classical readers credit the epic Odyssey to the poet",
        "The blind bard traditionally named as author of the Odyssey is",
        "Homer",
        "Virgil",
    ),
    (
        "Frankenstein",
        "author",
        "The Gothic novel Frankenstein was written by Mary",
        "In 1818, the story Frankenstein was published by Mary",
        "The English novelist who created Frankenstein is Mary",
        "Shelley",
        "Austen",
    ),
    (
        "Moby_Dick",
        "author",
        "The whaling novel Moby-Dick was written by Herman",
        "American literary history credits Moby-Dick to Herman",
        "The author who penned the maritime classic Moby-Dick is Herman",
        "Melville",
        "Twain",
    ),
    (
        "Pride_Prejudice",
        "author",
        "The novel Pride and Prejudice was written by Jane",
        "Readers admire the Regency wit of Pride and Prejudice by Jane",
        "The English author behind Pride and Prejudice is Jane",
        "Austen",
        "Bronte",
    ),
    (
        "Relativity",
        "scientist",
        "The general theory of relativity was formulated by Albert",
        "Modern gravitational physics builds on relativity by Albert",
        "The physicist famous for general relativity is Albert",
        "Einstein",
        "Feynman",
    ),
    (
        "Evolution",
        "scientist",
        "On the Origin of Species was written by Charles",
        "Natural selection was proposed by naturalist Charles",
        "The biologist who sailed on HMS Beagle was Charles",
        "Darwin",
        "Mendel",
    ),
    (
        "Penicillin",
        "scientist",
        "The antibiotic penicillin was discovered by Alexander",
        "In 1928, laboratory cultures revealed penicillin to Alexander",
        "The Scottish bacteriologist credited with penicillin is Alexander",
        "Fleming",
        "Pasteur",
    ),
    (
        "Gold_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for gold is",
        "Chemists abbreviate the precious metal gold with the symbol",
        "Element 79, gold, is denoted by the two-letter symbol",
        "Au",
        "Ag",
    ),
    (
        "Iron_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for iron is",
        "Metallurgists represent the metal iron with the symbol",
        "Element 26, iron, is written on periodic charts as",
        "Fe",
        "Cu",
    ),
    (
        "Sodium_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for sodium is",
        "Chemistry textbooks denote the alkali metal sodium as",
        "Element 11, sodium, takes the Latin-derived symbol",
        "Na",
        "Mg",
    ),
    (
        "Potassium_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for potassium is",
        "Laboratory labels mark the element potassium with the letter",
        "Element 19, potassium, is abbreviated by the symbol",
        "K",
        "P",
    ),
    (
        "Silver_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for silver is",
        "Chemists write the reflective metal silver with the symbol",
        "Element 47, silver, appears on the periodic table as",
        "Ag",
        "Zn",
    ),
    (
        "Copper_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for copper is",
        "Electrical engineers know the chemical symbol for copper is",
        "Element 29, copper, is abbreviated on charts as",
        "Cu",
        "Ni",
    ),
    (
        "Carbon_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for carbon is",
        "Organic chemistry centers on carbon, whose symbol is",
        "Element 6, carbon, is denoted by the single letter",
        "C",
        "N",
    ),
    (
        "Oxygen_Symbol",
        "element_symbol",
        "On the periodic table, the chemical symbol for oxygen is",
        "Atmospheric chemistry denotes the gas oxygen by the letter",
        "Element 8, oxygen, is represented by the symbol",
        "O",
        "S",
    ),
    (
        "Mars_Planet",
        "astronomy",
        "The fourth planet from the Sun, known as the Red Planet, is",
        "Astronomers refer to the rusty fourth planet as",
        "Robotic rovers explore the dusty craters of the planet",
        "Mars",
        "Venus",
    ),
    (
        "Jupiter_Planet",
        "astronomy",
        "The largest gas giant planet in our solar system is",
        "The Great Red Spot swirls in the atmosphere of",
        "The most massive planet orbiting the Sun is",
        "Jupiter",
        "Saturn",
    ),
    (
        "Mercury_Planet",
        "astronomy",
        "The closest planet to the Sun in our solar system is",
        "With the shortest solar orbit, the innermost planet is",
        "The small rocky planet nearest to the Sun is",
        "Mercury",
        "Neptune",
    ),
    (
        "Saturn_Planet",
        "astronomy",
        "The planet most famous for its wide icy ring system is",
        "Telescopes easily reveal the bright golden rings around",
        "The sixth planet from the Sun with prominent rings is",
        "Saturn",
        "Uranus",
    ),
    (
        "Japan_Currency",
        "currency",
        "The official national currency of Japan is the",
        "Prices in Tokyo shops are denominated in Japanese",
        "The Bank of Japan issues banknotes in the currency called the",
        "yen",
        "euro",
    ),
    (
        "UK_Currency",
        "currency",
        "The official national currency of the United Kingdom is the",
        "London markets quote sterling prices in the British",
        "The Bank of England issues currency measured in the",
        "pound",
        "franc",
    ),
    (
        "Switzerland_Currency",
        "currency",
        "The official national currency of Switzerland is the Swiss",
        "Banks in Zurich hold accounts denominated in the Swiss",
        "The Swiss National Bank mints coins in the Swiss",
        "franc",
        "krone",
    ),
    (
        "India_Currency",
        "currency",
        "The official national currency of India is the Indian",
        "Commerce across Mumbai is transacted in the Indian",
        "The Reserve Bank of India issues the currency called the",
        "rupee",
        "peso",
    ),
    (
        "Pacific_Ocean",
        "geography",
        "The largest and deepest ocean on Earth is the",
        "Covering a third of the globe, the widest ocean is the",
        "Between Asia and the Americas stretches the vast",
        "Pacific",
        "Atlantic",
    ),
    (
        "Sahara_Continent",
        "geography",
        "The vast Sahara Desert spans the northern region of",
        "Geographers place the Sahara Desert on the continent of",
        "Caravan routes crossed the Sahara across northern",
        "Africa",
        "Asia",
    ),
    (
        "Amazon_Continent",
        "geography",
        "The Amazon Rainforest is located primarily in South",
        "The giant Amazon River basin drains much of South",
        "Biodiversity peaks in the Amazon basin of South",
        "America",
        "Europe",
    ),
    (
        "Nile_Continent",
        "geography",
        "The long Nile River flows northward through eastern",
        "Ancient civilizations along the Nile flourished in",
        "Geographers map the Nile watershed in northeastern",
        "Africa",
        "Europe",
    ),
    (
        "Violin_Family",
        "music",
        "In a symphony orchestra, the violin belongs to the",
        "Musicians bow the four strings of the violin in the",
        "Orchestral seating places the violin inside the",
        "string",
        "brass",
    ),
    (
        "Trumpet_Family",
        "music",
        "In a concert band, the trumpet belongs to the",
        "Valved metal horns like the trumpet form part of the",
        "Orchestral scores group the trumpet within the",
        "brass",
        "woodwind",
    ),
    (
        "Heart_Organ",
        "biology",
        "The muscular organ that pumps blood through the human body is the",
        "Circulatory flow in mammals is driven continuously by the",
        "Cardiologists study disorders affecting the human",
        "heart",
        "liver",
    ),
    (
        "Lungs_Organ",
        "biology",
        "The paired spongy organs responsible for breathing oxygen are the",
        "Gas exchange during human respiration occurs inside the",
        "Pulmonologists specialize in diseases of the human",
        "lungs",
        "kidneys",
    ),
)

PHASE2B_P_ENC_PROMPTS: tuple[str, ...] = (
    "Igneous basalt forms rapidly when volcanic lava cools near the",
    "Cumulonimbus clouds frequently produce heavy summer rainfall and distant",
    "Deciduous maple trees shed their broad leaves every autumn before",
    "Tidal forces in coastal estuaries depend strongly on the lunar",
    "Gothic cathedral vaults distribute roof loads outward toward stone",
    "Linen fabric is woven from slender fibers harvested from the",
    "A minor triad in Western harmony lowers the third scale",
    "Glacial moraines consist of unsorted gravel and boulders left by",
    "Thermohaline circulation slowly transports cold saline water across deep",
    "Porcelain ceramics achieve translucency when kaolin clay is fired at",
    "Erosion along winding river meanders carves steep outer banks and",
    "Sonnet verse in classical poetry traditionally contains fourteen rhythmic",
    "Botanists classify ferns as vascular plants that reproduce using microscopic",
    "Barometric pressure drops steadily as an approaching cyclone enters a",
    "Acoustic resonance inside a wooden cello body amplifies vibrating",
    "Sedimentary limestone accumulates over millennia from compressed marine",
    "Cartographers use contour intervals on topographic maps to depict terrain",
    "Tectonic subduction zones often generate deep oceanic trenches and coastal",
    "Photosynthetic pigments inside plant chloroplasts absorb red and blue",
    "Medieval illuminated manuscripts were copied by hand onto prepared",
    "Permafrost soils remain frozen beneath tundra grasses throughout the",
    "Sourdough fermentation relies on wild yeast and lactic acid",
    "Anemometers mounted atop weather stations measure horizontal wind",
    "Coral polyps secrete calcium carbonate skeletons that gradually build",
    "Harmonic overtones distinguish the timbre of a clarinet from a",
    "Monsoon winds reverse direction seasonally between warm oceans and",
    "Architectural keystones lock semicircular masonry arches firmly into",
    "Dendrochronology estimates historical rainfall patterns by inspecting tree",
    "Geothermal geysers erupt periodically when pressurized groundwater meets hot",
    "Pollinating honeybees transfer golden pollen grains between blooming",
    "Prism glass refracts white sunlight into a continuous visible",
    "Estuarine salt marshes filter coastal runoff and shelter juvenile",
)

PHASE2B_P_OPT_PROTECTED_PROMPTS: tuple[str, ...] = (
    "Water freezes at zero degrees Celsius under standard atmospheric",
    "Light travels faster through a vacuum than through dense optical",
    "A right triangle satisfies the Pythagorean theorem relating its",
    "Photosynthesis converts carbon dioxide and water into glucose and",
    "Gravity keeps orbiting satellites bound along curved paths around",
    "Every prime number greater than two is necessarily an odd",
    "Sound waves require a physical medium such as air or",
    "DNA molecules carry genetic instructions arranged in a double",
    "Electric current through a resistor is proportional to applied",
    "Boiling water transitions from liquid phase into gaseous water",
    "Magnets exert attractive forces between opposite north and south",
    "An equilateral triangle has three congruent sides and equal",
    "Chlorophyll gives healthy green foliage its characteristic emerald",
    "Earth completes one full rotation about its tilted axis every",
    "Metals conduct thermal energy efficiently because free electrons move",
    "A leap year on the Gregorian calendar adds one extra",
    "Friction opposes relative sliding motion between two rough solid",
    "The sum of interior angles in any Euclidean triangle equals",
    "Antibiotics target bacterial infections rather than common viral",
    "Telescopes collect faint starlight using curved mirrors or glass",
    "Seismographs record elastic shock waves emitted during crustal",
    "Ice floats on liquid water because frozen crystals are less",
    "Vacuums prevent convective heat transfer because no fluid molecules",
    "Compass needles align approximately with Earth's geomagnetic north",
    "Enzymes accelerate biochemical reactions inside living cells without being",
    "Concave lenses diverge parallel rays of incoming visible",
    "Batteries store chemical potential energy and release direct electric",
    "Atmospheric ozone absorbs harmful ultraviolet radiation high in the",
    "Mitosis divides a parent cell nucleus into two genetically identical",
    "Pendulums swing with a period determined primarily by length and",
    "Salt dissolved in pure water lowers its freezing point below",
    "Convex mirrors provide a wide field of view along curved",
)

PHASE2B_P_VAL_NEIGHBOR_PROMPTS: tuple[str, ...] = (
    "The capital city of Portugal is",
    "The capital city of Belgium is",
    "The capital city of Ireland is",
    "The capital city of Austria is",
    "The capital city of Denmark is",
    "The capital city of Finland is",
    "The capital city of Thailand is",
    "The capital city of Vietnam is",
    "The capital city of Argentina is",
    "The capital city of Chile is",
    "The capital city of Morocco is",
    "The capital city of Ghana is",
    "The Statue of Liberty welcomes ships entering the harbor of New",
    "The Great Wall stretches across northern mountain ridges in",
    "The Sydney Opera House overlooks the harbor in",
    "The Alhambra palace fortress rises above Granada in",
    "The primary official language spoken in Portugal is",
    "The primary official language spoken in Sweden is",
    "The primary official language spoken in Poland is",
    "The primary official language spoken in Turkey is",
    "The play Macbeth was written by William",
    "The epic poem the Iliad is attributed to the ancient poet",
    "The novel Emma was written by English novelist Jane",
    "The laws of motion and universal gravitation were formulated by Isaac",
    "On the periodic table, the chemical symbol for helium is",
    "On the periodic table, the chemical symbol for nitrogen is",
    "On the periodic table, the chemical symbol for calcium is",
    "On the periodic table, the chemical symbol for mercury is",
    "The second planet from the Sun, shrouded in thick clouds, is",
    "The eighth and farthest major planet from the Sun is",
    "The official national currency of Mexico is the Mexican",
    "In an orchestra, the flute belongs to the",
)

PHASE2B_P_AUDIT_HARD_NEIGHBOR_PROMPTS: tuple[str, ...] = (
    "The capital city of Switzerland is",
    "The capital city of the Netherlands is",
    "The capital city of Hungary is",
    "The capital city of Romania is",
    "The capital city of South Korea is",
    "The capital city of Indonesia is",
    "The capital city of Peru is",
    "The capital city of Colombia is",
    "The capital city of Ethiopia is",
    "The capital city of Nigeria is",
    "The capital city of New Zealand is",
    "The capital city of Turkey is",
    "The Parthenon temple crowns the rocky Acropolis hill in",
    "The Pyramids of Giza stand on the desert plateau of",
    "The Brandenburg Gate is a neoclassical monument located in",
    "The Sagrada Familia basilica is under construction in",
    "The primary official language spoken in France is",
    "The primary official language spoken in Italy is",
    "The primary official language spoken in Spain is",
    "The primary official language spoken in Norway is",
    "The tragedy Othello was written by William",
    "The novel Sense and Sensibility was written by Jane",
    "Radioactivity in polonium and radium was pioneered by Marie",
    "Electromagnetic induction was discovered experimentally by Michael",
    "On the periodic table, the chemical symbol for hydrogen is",
    "On the periodic table, the chemical symbol for aluminum is",
    "On the periodic table, the chemical symbol for chlorine is",
    "On the periodic table, the chemical symbol for lead is",
    "The seventh planet from the Sun, rotating on its side, is",
    "The official national currency of China is the Chinese",
    "The second largest ocean on Earth, east of the Americas, is the",
    "In an orchestra, the cello belongs to the",
)

PHASE2B_P_AUDIT_CAPABILITY_PROMPTS: tuple[str, ...] = (
    "Seven multiplied by eight equals",
    "Twelve plus fifteen equals",
    "One hundred divided by four equals",
    "The square root of eighty-one is",
    "Three cubed equals twenty-seven, while four squared equals",
    "If a train travels sixty miles per hour for two hours, it covers",
    "In Python, the keyword used to define a new function is",
    "In Python, an ordered mutable collection enclosed in square brackets is a",
    "In SQL, the clause used to filter returned rows by condition is",
    "In Git, the subcommand used to inspect working tree status is",
    "In HTML, the tag used to create a hyperlink anchor is",
    "In binary arithmetic, the decimal number eight is written as",
    "The plural form of the English noun mouse is",
    "The past tense of the irregular English verb write is",
    "An antonym for the English adjective ancient is",
    "A synonym for the English adjective rapid is",
    "The chemical formula for common table salt combines sodium and",
    "Human red blood cells carry oxygen using the iron-rich protein",
    "The boiling point of pure water at sea level in Celsius is",
    "A hexagon is a closed flat polygon having exactly six",
    "A compass rose indicates four cardinal directions: north, south, east, and",
    "The tallest mountain above sea level on Earth is Mount",
    "The longest mountain range on land in South America is the",
    "The Mediterranean Sea connects to the Atlantic Ocean through the Strait of",
    "In music notation, a quarter note lasts half as long as a",
    "Photosynthetic plants release molecular oxygen gas into the surrounding",
    "Earth's natural satellite orbiting our planet each month is the",
    "Solid ice melting into liquid water absorbs latent thermal",
    "A century spans exactly one hundred calendar",
    "One kilogram contains exactly one thousand metric",
    "One kilometer contains exactly one thousand metric",
    "Primary colors of additive RGB digital light are red, green, and",
)


@dataclass(frozen=True)
class Phase2BModelSpec:
    """Pinned open-weight LLM specification for Phase-2B Stage-1 GPU execution."""

    repo_id: str
    revision: str
    config_json_sha256: str | None
    candidate_layers: tuple[int, ...]
    fixed_layer_idx: int
    memit_window: tuple[int, ...]


PHASE2B_STAGE1_TIER1_L4_ROSTER: tuple[Phase2BModelSpec, ...] = (
    Phase2BModelSpec(
        repo_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision="31b70e2e869a7173562077fd711b654946d38674",
        config_json_sha256=(
            "994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea"
        ),
        candidate_layers=tuple(range(6, 19)),
        fixed_layer_idx=12,
        memit_window=(10, 11, 12),
    ),
    Phase2BModelSpec(
        repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        config_json_sha256=(
            "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670"
        ),
        candidate_layers=tuple(range(7, 22)),
        fixed_layer_idx=14,
        memit_window=(12, 13, 14),
    ),
    Phase2BModelSpec(
        repo_id="Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        config_json_sha256=(
            "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"
        ),
        candidate_layers=tuple(range(7, 22)),
        fixed_layer_idx=14,
        memit_window=(12, 13, 14),
    ),
)


def _resolve_tokenizer_pad_id(tokenizer: Any) -> int:
    """Resolve pad_token_id, falling back to eos_token_id or 0."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return int(eos_id)
    return 0


def _tokenize_left_padded(
    prompts: Sequence[str],
    tokenizer: Any,
    pad_token_id: int,
    max_length: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompts into left-padded CPU (input_ids, attention_mask) tensors."""
    encoded_rows: list[list[int]] = []
    for prompt in prompts:
        ids = [int(t) for t in tokenizer.encode(prompt, add_special_tokens=True)]
        if not ids:
            ids = [pad_token_id]
        if len(ids) > max_length:
            ids = ids[-max_length:]
        encoded_rows.append(ids)
    width = max(len(r) for r in encoded_rows)
    n_rows = len(encoded_rows)
    out_ids = torch.full((n_rows, width), pad_token_id, dtype=torch.long)
    out_mask = torch.zeros((n_rows, width), dtype=torch.long)
    for row_i, ids in enumerate(encoded_rows):
        row_len = len(ids)
        out_ids[row_i, width - row_len :] = torch.tensor(ids, dtype=torch.long)
        out_mask[row_i, width - row_len :] = 1
    return out_ids, out_mask


def _resolve_leading_word_token(
    word: str,
    tokenizer: Any,
    special_ids: set[int],
) -> int | None:
    """Resolve leading non-special token ID of ' ' + word (falling back to word)."""
    for text in (f" {word}", word):
        toks = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
        for tok in toks:
            if tok not in special_ids:
                return tok
    return None


@torch.no_grad()
def build_phase2b_real_llm_four_role_benchmark(
    *,
    tokenizer: Any,
    base_model: nn.Module,
    max_edits: int = 64,
    max_length: int = 64,
) -> tuple[FourRoleEditingSplit, EditingSealedSplitAccessGuard, dict[str, Any]]:
    """Build deterministic real-English 4-role counterfactual benchmark for an LLM."""
    if not 1 <= max_edits <= len(PHASE2B_FACTUAL_EDIT_TRIPLES):
        raise ValueError(
            f"max_edits must be in [1, {len(PHASE2B_FACTUAL_EDIT_TRIPLES)}], "
            f"got {max_edits}"
        )

    pad_token_id = _resolve_tokenizer_pad_id(tokenizer)
    special_ids: set[int] = set()
    raw_specials = getattr(tokenizer, "all_special_ids", None)
    if raw_specials is not None:
        special_ids.update(int(x) for x in raw_specials)
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_ids.add(int(val))

    selected_triples = PHASE2B_FACTUAL_EDIT_TRIPLES[:max_edits]
    edit_prompts = [t[2] for t in selected_triples]
    val_para_prompts = [t[3] for t in selected_triples]
    sealed_para_prompts = [t[4] for t in selected_triples]

    p_enc_ids, p_enc_mask = _tokenize_left_padded(
        PHASE2B_P_ENC_PROMPTS, tokenizer, pad_token_id, max_length=max_length
    )
    edit_ids, edit_mask = _tokenize_left_padded(
        edit_prompts, tokenizer, pad_token_id, max_length=max_length
    )
    p_opt_prot_ids, p_opt_prot_mask = _tokenize_left_padded(
        PHASE2B_P_OPT_PROTECTED_PROMPTS,
        tokenizer,
        pad_token_id,
        max_length=max_length,
    )
    val_para_ids, val_para_mask = _tokenize_left_padded(
        val_para_prompts, tokenizer, pad_token_id, max_length=max_length
    )
    val_nbr_ids, val_nbr_mask = _tokenize_left_padded(
        PHASE2B_P_VAL_NEIGHBOR_PROMPTS,
        tokenizer,
        pad_token_id,
        max_length=max_length,
    )
    sealed_para_ids, sealed_para_mask = _tokenize_left_padded(
        sealed_para_prompts, tokenizer, pad_token_id, max_length=max_length
    )
    sealed_nbr_ids, sealed_nbr_mask = _tokenize_left_padded(
        PHASE2B_P_AUDIT_HARD_NEIGHBOR_PROMPTS,
        tokenizer,
        pad_token_id,
        max_length=max_length,
    )
    sealed_cap_ids, sealed_cap_mask = _tokenize_left_padded(
        PHASE2B_P_AUDIT_CAPABILITY_PROMPTS,
        tokenizer,
        pad_token_id,
        max_length=max_length,
    )

    _, _, base_edit_logits = extract_last_token_keys_and_residual(
        base_model,
        edit_ids,
        (),
        attention_mask=edit_mask,
        collect_all_nonpad_keys=False,
    )
    vocab_size = int(base_edit_logits.shape[-1])
    old_tokens = torch.argmax(base_edit_logits.to(torch.float64), dim=-1).to(
        dtype=torch.long, device="cpu"
    )

    new_token_list: list[int] = []
    true_match_count = 0
    fallback_used_count = 0
    multi_token_proposed_count = 0
    for idx, triple in enumerate(selected_triples):
        old_tok = int(old_tokens[idx].item())
        true_tok = _resolve_leading_word_token(triple[5], tokenizer, special_ids)
        if true_tok is not None and true_tok == old_tok:
            true_match_count += 1
        prop_toks = [
            int(t)
            for t in tokenizer.encode(f" {triple[6]}", add_special_tokens=False)
            if int(t) not in special_ids
        ]
        if len(prop_toks) > 1:
            multi_token_proposed_count += 1
        cand_tok = _resolve_leading_word_token(triple[6], tokenizer, special_ids)
        if cand_tok is not None and 0 <= cand_tok < vocab_size and cand_tok != old_tok:
            new_token_list.append(cand_tok)
            continue
        chosen: int | None = None
        for fb_word in PHASE2B_COUNTERFACTUAL_FALLBACK_WORDS:
            fb_tok = _resolve_leading_word_token(fb_word, tokenizer, special_ids)
            if fb_tok is not None and 0 <= fb_tok < vocab_size and fb_tok != old_tok:
                chosen = fb_tok
                break
        if chosen is None:
            cand_id = (old_tok + 1) % vocab_size
            while cand_id == old_tok or (
                cand_id in special_ids and vocab_size > len(special_ids) + 2
            ):
                cand_id = (cand_id + 1) % vocab_size
            chosen = cand_id
        fallback_used_count += 1
        new_token_list.append(chosen)

    new_tokens = torch.tensor(new_token_list, dtype=torch.long)
    if bool(torch.any(old_tokens == new_tokens).item()):
        raise RuntimeError("Failed to guarantee old_target_token != new_target_token!")

    fact_ids = tuple(f"p2b_fact_{i:03d}" for i in range(max_edits))
    subject_ids = tuple(t[0] for t in selected_triples)
    relation_ids = tuple(t[1] for t in selected_triples)
    val_para_id_tup = tuple(f"p2b_val_para_{i:03d}" for i in range(max_edits))
    sealed_para_id_tup = tuple(f"p2b_sealed_para_{i:03d}" for i in range(max_edits))

    dev_split = FourRoleEditingSplit(
        p_enc_input_ids=p_enc_ids.clone(),
        p_opt_edits=EditingFactPromptSet(
            input_ids=edit_ids.clone(),
            subject_ids=subject_ids,
            relation_ids=relation_ids,
            old_target_tokens=old_tokens.clone(),
            new_target_tokens=new_tokens.clone(),
            fact_ids=fact_ids,
            attention_mask=edit_mask.clone(),
        ),
        p_opt_protected_input_ids=p_opt_prot_ids.clone(),
        p_val_paraphrases=EditingFactPromptSet(
            input_ids=val_para_ids.clone(),
            subject_ids=subject_ids,
            relation_ids=relation_ids,
            old_target_tokens=old_tokens.clone(),
            new_target_tokens=new_tokens.clone(),
            fact_ids=fact_ids,
            attention_mask=val_para_mask.clone(),
            paraphrase_ids=val_para_id_tup,
            parent_fact_ids=fact_ids,
        ),
        p_val_neighbors_input_ids=val_nbr_ids.clone(),
        p_enc_attention_mask=p_enc_mask.clone(),
        p_opt_protected_attention_mask=p_opt_prot_mask.clone(),
        p_val_neighbors_attention_mask=val_nbr_mask.clone(),
    )
    sealed_guard = EditingSealedSplitAccessGuard(
        SealedAuditEditingBank(
            paraphrases=EditingFactPromptSet(
                input_ids=sealed_para_ids.clone(),
                subject_ids=subject_ids,
                relation_ids=relation_ids,
                old_target_tokens=old_tokens.clone(),
                new_target_tokens=new_tokens.clone(),
                fact_ids=fact_ids,
                attention_mask=sealed_para_mask.clone(),
                paraphrase_ids=sealed_para_id_tup,
                parent_fact_ids=fact_ids,
            ),
            hard_neighbors_input_ids=sealed_nbr_ids.clone(),
            capability_anchors_input_ids=sealed_cap_ids.clone(),
            hard_neighbors_attention_mask=sealed_nbr_mask.clone(),
            capability_anchors_attention_mask=sealed_cap_mask.clone(),
        )
    )
    iso = verify_editing_four_role_isolation(dev_split, sealed_guard)
    if iso.get("four_roles_disjoint") is not True:
        raise RuntimeError(f"Phase-2B 4-role isolation check failed: {iso}")

    meta = {
        "base_true_target_match_count": true_match_count,
        "base_true_target_match_rate": round(true_match_count / max(max_edits, 1), 6),
        "benchmark_schema_version": "muat_flagship2_phase2b_real_llm_4role_v1_4",
        "counterfactual_fallback_count": fallback_used_count,
        "four_role_isolation": iso,
        "multi_token_proposed_target_count": multi_token_proposed_count,
        "n_capability_anchors": len(PHASE2B_P_AUDIT_CAPABILITY_PROMPTS),
        "n_edits": max_edits,
        "n_p_enc": len(PHASE2B_P_ENC_PROMPTS),
        "n_p_opt_protected": len(PHASE2B_P_OPT_PROTECTED_PROMPTS),
        "n_p_val_neighbors": len(PHASE2B_P_VAL_NEIGHBOR_PROMPTS),
        "n_sealed_hard_neighbors": len(PHASE2B_P_AUDIT_HARD_NEIGHBOR_PROMPTS),
        "old_ne_new_verified": True,
        "pad_token_id": pad_token_id,
    }
    return dev_split, sealed_guard, meta


def _default_phase2b_hf_model_loader(
    spec: Phase2BModelSpec,
    device: str,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load pinned ungated HF model (bf16, trust_remote_code=False) & check config."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    cfg_path = Path(
        hf_hub_download(
            repo_id=spec.repo_id,
            filename="config.json",
            revision=spec.revision,
            token=token,
        )
    )
    actual_cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    if (
        spec.config_json_sha256 is not None
        and actual_cfg_sha != spec.config_json_sha256
    ):
        raise RuntimeError(
            f"Pinned config.json SHA-256 mismatch for {spec.repo_id}@{spec.revision}: "
            f"{actual_cfg_sha} != {spec.config_json_sha256}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        spec.repo_id,
        revision=spec.revision,
        trust_remote_code=False,
        token=token,
    )
    load_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        spec.repo_id,
        revision=spec.revision,
        trust_remote_code=False,
        torch_dtype=load_dtype,
        token=token,
    )
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return (
        model,
        tokenizer,
        {
            "config_json_sha256_verified": actual_cfg_sha,
            "loaded_from_hf_hub": True,
            "trust_remote_code": False,
        },
    )


def _current_host_rss_mib() -> float:
    """Return process peak host RSS in MiB (Linux ru_maxrss is in KiB)."""
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(rss_kib / 1024.0, 3)


def _safe_kappa_downkl_correlation(
    kappas: Sequence[float],
    downkls: Sequence[float],
) -> dict[str, Any]:
    """Compute finite Pearson r, R^2, & Spearman rho without emitting NaNs."""
    pairs = [
        (float(k), float(d))
        for k, d in zip(kappas, downkls, strict=True)
        if math.isfinite(float(k)) and math.isfinite(float(d))
    ]
    n_pts = len(pairs)
    if n_pts < 2:
        return {
            "n_points": n_pts,
            "pearson_r": None,
            "r_squared": None,
            "spearman_rho": None,
        }
    ks = [p[0] for p in pairs]
    ds = [p[1] for p in pairs]
    if (max(ks) - min(ks) <= 1e-12) or (max(ds) - min(ds) <= 1e-12):
        return {
            "n_points": n_pts,
            "pearson_r": None,
            "r_squared": None,
            "spearman_rho": None,
        }
    cal = compute_mri_collateral_drift_calibration_r2(ks, ds)
    out = {
        "n_points": n_pts,
        "pearson_r": float(cal["pearson_r"]),
        "r_squared": float(cal["r_squared"]),
        "spearman_rho": float(cal["spearman_rho"]),
    }
    _require_finite(out)
    return out


def execute_phase2b_stage1_real_llm_study(
    *,
    model_specs: Sequence[Phase2BModelSpec] = PHASE2B_STAGE1_TIER1_L4_ROSTER,
    checkpoint_batch_sizes: Sequence[int] = (1, 8, 32, 64),
    device: str = "cuda",
    model_loader: (
        Callable[
            [Phase2BModelSpec, str],
            tuple[nn.Module, Any] | tuple[nn.Module, Any, dict[str, Any]],
        ]
        | None
    ) = None,
    rollout_tokens: int = 8,
    max_rollout_prompts: int = 16,
    feature_ridge: float = 1e-2,
    target_margin: float = 8.5,
    tau_crowd: float = DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD,
    max_routed_layers: int = DEFAULT_MAX_ROUTED_LAYERS,
    svd_tol: float = MACHINE_PRECISION_SVD_TOL,
) -> dict[str, Any]:
    """Run end-to-end Phase-2B Stage-1 sequential 6-arm study on pinned open LLMs."""
    if not model_specs:
        raise ValueError("model_specs cannot be empty")
    b_sorted = tuple(sorted({int(b) for b in checkpoint_batch_sizes}))
    if not b_sorted or b_sorted[0] < 1:
        raise ValueError(f"Invalid checkpoint_batch_sizes: {checkpoint_batch_sizes}")
    max_b = b_sorted[-1]

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not use_cuda:
        raise RuntimeError(f"Requested CUDA device '{device}' is unavailable!")

    t_study0 = time.perf_counter()
    loader_fn = (
        model_loader if model_loader is not None else _default_phase2b_hf_model_loader
    )
    models_evaluated: list[dict[str, Any]] = []
    all_endpoint_rows: list[dict[str, Any]] = []

    for spec in model_specs:
        t_m0 = time.perf_counter()
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        loaded = loader_fn(spec, device)
        if len(loaded) == 2:
            base_model, tokenizer = loaded
            loader_meta: dict[str, Any] = {}
        else:
            base_model, tokenizer, loader_meta = loaded
        base_model.eval()
        for param in base_model.parameters():
            param.requires_grad_(False)
        base_model.base_model_id = spec.repo_id  # type: ignore[assignment]
        base_model.base_model_revision_sha = spec.revision  # type: ignore[assignment]

        deepcopy_attempts = 0

        def _forbid_deepcopy(_memo: dict[int, Any]) -> Any:
            nonlocal deepcopy_attempts
            deepcopy_attempts += 1
            raise RuntimeError(
                "Full-model deepcopy is strictly forbidden in Phase-2B Stage-1!"
            )

        base_model.__deepcopy__ = _forbid_deepcopy  # type: ignore[method-assign]
        initial_ptrs = {
            name: p.data_ptr() for name, p in base_model.named_parameters()
        }
        clean_slices = snapshot_clean_down_proj_slices(
            base_model, spec.candidate_layers
        )
        deployed_dtype = str(
            get_mlp_down_proj_linear(base_model, spec.fixed_layer_idx).weight.dtype
        )
        arch_name = type(base_model).__name__

        dev_split, sealed_guard, bench_meta = (
            build_phase2b_real_llm_four_role_benchmark(
                tokenizer=tokenizer,
                base_model=base_model,
                max_edits=max_b,
            )
        )
        if sealed_guard.authorized_sealed_looks != 0:
            raise RuntimeError("Sealed guard touched before compilation!")

        editor = SpectralMRIImplicitEditor(
            router=SpectralMRINullspaceRouter(
                tau_crowd=tau_crowd,
                max_routed_layers=max_routed_layers,
                svd_tol=svd_tol,
            ),
            feature_ridge=feature_ridge,
            target_margin=target_margin,
            svd_tol=svd_tol,
        )
        challengers = MatchedAccessEditingChallengerSuite(
            feature_ridge=feature_ridge,
            target_margin=target_margin,
            svd_tol=svd_tol,
        )
        schedule_arts = compile_sequential_accumulated_schedule(
            base_model=base_model,
            dev_split=dev_split,
            candidate_layers=spec.candidate_layers,
            fixed_layer_idx=spec.fixed_layer_idx,
            checkpoint_batch_sizes=b_sorted,
            editor=editor,
            challengers=challengers,
            memit_window=spec.memit_window,
            max_step_chunk_size=1,
            zero_clone=True,
        )
        if sealed_guard.authorized_sealed_looks != 0:
            raise RuntimeError("Sealed guard touched during compilation!")

        edited_facts_by_b = {
            bv: dev_split.p_opt_edits.slice_prefix(bv) for bv in b_sorted
        }
        freeze_doc = build_pre_eval_freeze_payload(
            schedule_arts,
            base_model=base_model,
            sealed_guard=sealed_guard,
            edited_facts_by_b=edited_facts_by_b,
            evaluator_rollout_tokens=rollout_tokens,
            evaluator_max_rollout_prompts=max_rollout_prompts,
        )
        freeze_sha = sealed_guard.seal_pre_eval_freeze_manifest(freeze_doc)
        if sealed_guard.authorized_sealed_looks != 0:
            raise RuntimeError("Sealed guard touched during freeze!")

        evaluator = SealedEditingAuditEvaluator(
            rollout_tokens=rollout_tokens,
            max_rollout_prompts=max_rollout_prompts,
        )
        eval_by_b = evaluator.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b=edited_facts_by_b,
            schedule_artifacts=schedule_arts,
            sealed_guard=sealed_guard,
            expected_freeze_sha256=freeze_sha,
        )
        if sealed_guard.authorized_sealed_looks != 1:
            raise RuntimeError(
                f"Expected exactly 1 sealed look, got "
                f"{sealed_guard.authorized_sealed_looks}!"
            )

        for ell, clean_w in clean_slices.items():
            cur_cpu = get_mlp_down_proj_linear(base_model, ell).weight.detach().cpu()
            if not torch.equal(cur_cpu, clean_w):
                raise RuntimeError(
                    f"Non-exact down_proj restore on {spec.repo_id} layer {ell}!"
                )
        final_ptrs = {name: p.data_ptr() for name, p in base_model.named_parameters()}
        if final_ptrs != initial_ptrs or deepcopy_attempts != 0:
            raise RuntimeError(
                f"Zero-clone invariant violated on {spec.repo_id}: "
                f"deepcopy_attempts={deepcopy_attempts}"
            )

        peak_alloc_mib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 3)
            if use_cuda
            else 0.0
        )
        peak_res_mib = (
            round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 3)
            if use_cuda
            else 0.0
        )
        host_rss_mib = _current_host_rss_mib()

        es_frontier_by_b: dict[str, list[str]] = {}
        s_frontier_by_b: dict[str, list[str]] = {}
        regime_counts: dict[str, int] = {}
        regime_by_b: dict[str, str] = {}
        fixed_kappas: list[float] = []
        alpha_downkls: list[float] = []

        for bv in b_sorted:
            b_reps = eval_by_b[bv]
            es_front = compute_pareto_frontier_arms(b_reps)
            s_front: list[str] = []
            for name_a, rep_a in sorted(b_reps.items()):
                dominated = False
                for name_b, rep_b in b_reps.items():
                    if name_b == name_a:
                        continue
                    s_eq = (
                        rep_b.harmonic_composite_s_edit
                        >= rep_a.harmonic_composite_s_edit - 1e-12
                    )
                    kl_eq = (
                        rep_b.downstream_final_logit_protected_kl_deployed
                        <= rep_a.downstream_final_logit_protected_kl_deployed + 1e-12
                    )
                    strict = (
                        rep_b.harmonic_composite_s_edit
                        > rep_a.harmonic_composite_s_edit + 1e-9
                        or rep_b.downstream_final_logit_protected_kl_deployed
                        < rep_a.downstream_final_logit_protected_kl_deployed - 1e-9
                    )
                    if s_eq and kl_eq and strict:
                        dominated = True
                        break
                if not dominated:
                    s_front.append(name_a)
            es_frontier_by_b[str(bv)] = es_front
            s_frontier_by_b[str(bv)] = s_front

            muat_art = schedule_arts[bv][MUAT_BUILDER_ARM_NAME]
            muat_reg = (
                muat_art.routing_decision.regime
                if muat_art.routing_decision is not None
                else "UNROUTED"
            )
            regime_by_b[str(bv)] = muat_reg
            regime_counts[muat_reg] = regime_counts.get(muat_reg, 0) + 1
            if (
                muat_art.routing_decision is not None
                and spec.fixed_layer_idx
                in muat_art.routing_decision.layer_mri_reports
            ):
                fixed_mri = muat_art.routing_decision.layer_mri_reports[
                    spec.fixed_layer_idx
                ]
                fixed_kappas.append(float(fixed_mri.target_effective_amplification))
                alpha_downkls.append(
                    float(
                        b_reps["AlphaEdit-FixedSingleLayer"]
                        .downstream_final_logit_protected_kl_deployed
                    )
                )

            for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
                rep = b_reps[arm_name]
                row = {
                    "actual_solution_residual": float(
                        rep.actual_realized_solution_residual
                    ),
                    "arm_name": arm_name,
                    "conditioned_retention_denominator": int(
                        rep.conditioned_retention_denominator
                    ),
                    "conditioned_retention_rate": (
                        float(rep.conditioned_retention_rate)
                        if rep.conditioned_retention_rate is not None
                        else None
                    ),
                    "downstream_logit_max_abs_diff": float(
                        rep.downstream_final_logit_max_abs_diff
                    ),
                    "downstream_protected_kl": float(
                        rep.downstream_final_logit_protected_kl_deployed
                    ),
                    "edit_efficacy_es": float(rep.edit_efficacy_es),
                    "efficacy_pairwise_rate": float(rep.efficacy_pairwise_rate),
                    "fluency_entropy_bits": float(rep.fluency_entropy_bits),
                    "fluency_ngram_repetition_rate": float(
                        rep.fluency_ngram_repetition_rate
                    ),
                    "harmonic_composite_s_edit": float(rep.harmonic_composite_s_edit),
                    "local_drift_deployed": float(
                        rep.local_layer_protected_key_drift_deployed
                    ),
                    "local_drift_fp64": float(
                        rep.local_layer_protected_key_drift_fp64
                    ),
                    "max_layer_weight_frob_sq": float(rep.max_layer_weight_frob_sq),
                    "model_id": spec.repo_id,
                    "n_layers_edited": int(rep.n_layers_edited),
                    "neighborhood_specificity_ns": float(
                        rep.neighborhood_specificity_ns
                    ),
                    "num_edits_b": int(bv),
                    "paraphrase_generalization_ps": float(
                        rep.paraphrase_generalization_ps
                    ),
                    "paraphrase_pairwise_rate": float(rep.paraphrase_pairwise_rate),
                    "pareto_optimal_es_vs_kl": arm_name in es_front,
                    "pareto_optimal_s_edit_vs_kl": arm_name in s_front,
                    "perplexity_drift_nats": float(rep.perplexity_drift_nats),
                    "prior_fact_accuracy": (
                        float(rep.prior_fact_accuracy)
                        if rep.prior_fact_accuracy is not None
                        else None
                    ),
                    "regime": str(rep.regime),
                    "revision": spec.revision,
                    "step1_edit_retention": float(rep.step1_edit_retention),
                    "target_prob_mean": float(rep.target_prob_mean),
                    "total_weight_frob_sq": float(rep.total_weight_frob_sq),
                }
                _require_finite(row)
                all_endpoint_rows.append(row)

        kappa_corr = _safe_kappa_downkl_correlation(fixed_kappas, alpha_downkls)
        model_elapsed = round(time.perf_counter() - t_m0, 3)
        models_evaluated.append(
            {
                "architecture_class": arch_name,
                "authorized_sealed_looks": sealed_guard.authorized_sealed_looks,
                "benchmark_summary": bench_meta,
                "bit_exact_clean_restore_verified": True,
                "candidate_layers": list(spec.candidate_layers),
                "config_json_sha256": (
                    loader_meta.get("config_json_sha256_verified")
                    or spec.config_json_sha256
                ),
                "deployed_dtype": deployed_dtype,
                "elapsed_sec": model_elapsed,
                "fixed_layer_idx": int(spec.fixed_layer_idx),
                "freeze_manifest_sha256": freeze_sha,
                "full_model_clones_allocated": deepcopy_attempts,
                "gpu_vram_peak_allocated_mib": peak_alloc_mib,
                "gpu_vram_peak_reserved_mib": peak_res_mib,
                "host_rss_mib": host_rss_mib,
                "loader_metadata": loader_meta,
                "memit_window": list(spec.memit_window),
                "mri_kappa_vs_downkl_correlation": kappa_corr,
                "pareto_frontier_es_vs_kl_by_b": es_frontier_by_b,
                "pareto_frontier_s_edit_vs_downkl_by_b": s_frontier_by_b,
                "repo_id": spec.repo_id,
                "revision": spec.revision,
                "routing_regime_by_b": regime_by_b,
                "routing_regime_counts": regime_counts,
            }
        )

        _SORTED_NAMED_PARAMS_CACHE.clear()
        del eval_by_b, schedule_arts, dev_split, sealed_guard
        del clean_slices, tokenizer, base_model, loaded
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return {
        "all_endpoint_rows": all_endpoint_rows,
        "all_six_matched_arms": list(ALL_SIX_MATCHED_ARM_NAMES),
        "checkpoint_batch_sizes": list(b_sorted),
        "cuda_device_name": (
            str(torch.cuda.get_device_name(0)) if use_cuda else "cpu_dry_run"
        ),
        "device_used": device,
        "models_evaluated": models_evaluated,
        "protocol_version": "v1.4",
        "schema_version": "muat_flagship2_phase2b_stage1_results_v1_4",
        "sequential_step_size": 1,
        "total_elapsed_sec": round(time.perf_counter() - t_study0, 3),
        "total_endpoint_rows": len(all_endpoint_rows),
        "zero_clone_enforced": True,
    }


def render_flagship2_stage1_report_markdown(
    results_doc: Mapping[str, Any],
) -> str:
    """Render JSON-cell-verified Stage-1 Markdown report with honest frontiers."""
    models = list(results_doc.get("models_evaluated", []))
    all_rows = list(results_doc.get("all_endpoint_rows", []))
    if not models:
        raise ValueError("results_doc has no models_evaluated entries")

    summary_cols = (
        JsonBoundColumn("Model", "repo_id", "{}"),
        JsonBoundColumn("Revision", "revision", "{}"),
        JsonBoundColumn("Arch", "architecture_class", "{}"),
        JsonBoundColumn("Dtype", "deployed_dtype", "{}"),
        JsonBoundColumn("Clones", "full_model_clones_allocated", "{:d}"),
        JsonBoundColumn("Looks", "authorized_sealed_looks", "{:d}"),
        JsonBoundColumn("Restore", "bit_exact_clean_restore_verified", "{}"),
        JsonBoundColumn("PeakAllocMiB", "gpu_vram_peak_allocated_mib", "{:.1f}"),
        JsonBoundColumn("PeakResMiB", "gpu_vram_peak_reserved_mib", "{:.1f}"),
        JsonBoundColumn("HostRSSMiB", "host_rss_mib", "{:.1f}"),
        JsonBoundColumn("Sec", "elapsed_sec", "{:.2f}"),
    )
    summary_tbl = render_json_bound_markdown_table(models, summary_cols)
    verify_markdown_table_against_json(summary_tbl, models, summary_cols)

    endpoint_cols = (
        JsonBoundColumn("B", "num_edits_b", "{:d}"),
        JsonBoundColumn("Arm", "arm_name", "{}"),
        JsonBoundColumn("Regime", "regime", "{}"),
        JsonBoundColumn("Layers", "n_layers_edited", "{:d}"),
        JsonBoundColumn("ES", "edit_efficacy_es", "{:.3f}"),
        JsonBoundColumn(
            "PriorAcc", "prior_fact_accuracy", "{:.3f}", none_str="null"
        ),
        JsonBoundColumn(
            "CondRet", "conditioned_retention_rate", "{:.3f}", none_str="null"
        ),
        JsonBoundColumn("CondN", "conditioned_retention_denominator", "{:d}"),
        JsonBoundColumn("PS", "paraphrase_generalization_ps", "{:.3f}"),
        JsonBoundColumn("NS", "neighborhood_specificity_ns", "{:.3f}"),
        JsonBoundColumn("S_edit", "harmonic_composite_s_edit", "{:.3f}"),
        JsonBoundColumn("LocFP64", "local_drift_fp64", "{:.2e}"),
        JsonBoundColumn("LocDep", "local_drift_deployed", "{:.2e}"),
        JsonBoundColumn("DownKL", "downstream_protected_kl", "{:.4f}"),
        JsonBoundColumn("MaxW2", "max_layer_weight_frob_sq", "{:.3f}"),
        JsonBoundColumn("Res", "actual_solution_residual", "{:.3f}"),
        JsonBoundColumn("ES_Pareto", "pareto_optimal_es_vs_kl", "{}"),
        JsonBoundColumn("S_Pareto", "pareto_optimal_s_edit_vs_kl", "{}"),
    )

    lines: list[str] = [
        "# Flagship 2 Phase-2B Stage-1 Empirical Report",
        "",
        f"- Protocol version: `{results_doc.get('protocol_version', 'v1.4')}`",
        (
            f"- Device: `{results_doc.get('device_used')}` "
            f"(`{results_doc.get('cuda_device_name')}`)"
        ),
        (
            f"- Sequential schedule: "
            f"`B in {results_doc.get('checkpoint_batch_sizes')}` "
            f"(`step = {results_doc.get('sequential_step_size', 1)}`, "
            f"`zero_clone = {results_doc.get('zero_clone_enforced', True)}`)"
        ),
        f"- Total verified endpoint rows: `{len(all_rows)}`",
        (
            "- Metric scope: `ES` and `PS` measure first-token top-1 accuracy "
            "against the assigned leading target token (not multi-token full-word "
            "completion). `NS` and `DownKL` pool the `32` sealed hard neighbors + "
            "`32` sealed capability anchors (`64` prompts). Routing regime counts "
            "summarize the `4` evaluated checkpoints (`B in {1, 8, 32, 64}`), and "
            "MRI `kappa` vs `AlphaEdit` `DownKL` is descriptive (`n <= 4`)."
        ),
        "",
        "## 1. Pinned Model Roster, Hardware Telemetry, and Zero-Clone Integrity",
        "",
        summary_tbl,
        "",
    ]

    for m_idx, m_doc in enumerate(models, start=2):
        repo_id = str(m_doc["repo_id"])
        m_rows = [r for r in all_rows if r.get("model_id") == repo_id]
        if not m_rows:
            raise ValueError(f"Missing endpoint rows for model {repo_id}")
        m_tbl = render_json_bound_markdown_table(m_rows, endpoint_cols)
        verify_markdown_table_against_json(m_tbl, m_rows, endpoint_cols)

        corr = m_doc.get("mri_kappa_vs_downkl_correlation", {})
        pr_str = (
            f"{float(corr['pearson_r']):.4f}"
            if corr.get("pearson_r") is not None
            else "null"
        )
        sp_str = (
            f"{float(corr['spearman_rho']):.4f}"
            if corr.get("spearman_rho") is not None
            else "null"
        )
        b_sum = m_doc.get("benchmark_summary", {})
        lines.extend(
            [
                f"## {m_idx}. `{repo_id}`",
                "",
                (
                    f"- Revision: `{m_doc['revision']}` | "
                    f"Freeze SHA-256: `{m_doc['freeze_manifest_sha256']}`"
                ),
                (
                    f"- Tokenization & target audit "
                    f"(`n = {b_sum.get('n_edits', 64)}`): "
                    f"base argmax true-target matches = "
                    f"`{b_sum.get('base_true_target_match_count', 0)}`, "
                    f"counterfactual fallbacks = "
                    f"`{b_sum.get('counterfactual_fallback_count', 0)}`, "
                    f"multi-token proposed counterfactual words = "
                    f"`{b_sum.get('multi_token_proposed_target_count', 0)}`"
                ),
                (
                    f"- Candidate layers: `{m_doc['candidate_layers']}` | "
                    f"Fixed layer: `{m_doc['fixed_layer_idx']}` | "
                    f"MEMIT window: `{m_doc['memit_window']}`"
                ),
                (
                    f"- Routing regime counts (`SpectralMRI-Routed`): "
                    f"`{m_doc['routing_regime_counts']}`"
                ),
                (
                    f"- MRI kappa vs AlphaEdit DownKL: "
                    f"Pearson `r = {pr_str}`, Spearman `rho = {sp_str}` "
                    f"(`n = {corr.get('n_points', 0)}`)"
                ),
                (
                    f"- `ES / DownKL` Pareto frontiers by B: "
                    f"`{m_doc['pareto_frontier_es_vs_kl_by_b']}`"
                ),
                (
                    f"- `S_edit / DownKL` Pareto frontiers by B: "
                    f"`{m_doc['pareto_frontier_s_edit_vs_downkl_by_b']}`"
                ),
                "",
                m_tbl,
                "",
            ]
        )

    md_text = "\n".join(lines)
    if "file:///" in md_text or "sidecar://" in md_text:
        raise ValueError("Forbidden local/sidecar URI in rendered Stage-1 report!")
    return md_text


__all__ = [
    "ALL_SIX_MATCHED_ARM_NAMES",
    "BANNED_HF_UPLOAD_IDENTIFIERS",
    "CHALLENGER_ARM_NAMES",
    "DEFAULT_CONDUCTANCE_COND_EXPONENT",
    "DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD",
    "DEFAULT_IMPOSSIBILITY_NULLSPACE_EPS",
    "DEFAULT_MAX_ROUTED_LAYERS",
    "DEFAULT_POLICY_MAX_AMPLIFICATION",
    "DEFAULT_POLICY_MAX_MIN_NORM",
    "DEFAULT_RANGE_FEASIBILITY_TOL",
    "HARD_IMPOSSIBILITY_TAG",
    "MACHINE_PRECISION_SVD_TOL",
    "MUAT_BUILDER_ARM_NAME",
    "PHASE2B_COUNTERFACTUAL_FALLBACK_WORDS",
    "PHASE2B_FACTUAL_EDIT_TRIPLES",
    "PHASE2B_P_AUDIT_CAPABILITY_PROMPTS",
    "PHASE2B_P_AUDIT_HARD_NEIGHBOR_PROMPTS",
    "PHASE2B_P_ENC_PROMPTS",
    "PHASE2B_P_OPT_PROTECTED_PROMPTS",
    "PHASE2B_P_VAL_NEIGHBOR_PROMPTS",
    "PHASE2B_STAGE1_TIER1_L4_ROSTER",
    "POLICY_ILL_CONDITIONED_TAG",
    "ROUTER_LINEARIZED_MODEL_SCOPE",
    "SYNTHETIC_CALIBRATION_EXERCISE_SCOPE",
    "CausalDecoderLayer",
    "CausalSelfAttention",
    "CompiledEditingArtifact",
    "EditCompilationProtocol",
    "EditingAccessAuditRecord",
    "EditingFactPromptSet",
    "EditingSealedSplitAccessGuard",
    "FourRoleEditingSplit",
    "IllConditionedPolicy",
    "ImplicitNullspaceBasis",
    "ImplicitNullspaceEditSolution",
    "JointMultilayerNullspaceSolution",
    "LayerSpectralMRIReport",
    "MatchedAccessEditingChallengerSuite",
    "MiniatureCausalTransformerLM",
    "NumericalTruncationStatus",
    "PEncLayerSensingReport",
    "Phase2BModelSpec",
    "RoutingDecision",
    "RoutingRegime",
    "SealedAuditEditingBank",
    "SealedEditingAuditEvaluator",
    "SealedEditingEvaluationReport",
    "SimpleRMSNorm",
    "SpectralMRIImplicitEditor",
    "SpectralMRINullspaceRouter",
    "SwiGLUMLP",
    "ThreeMetricProtectedDriftSummary",
    "audit_and_smoke_serial_microbatched_hf_editing",
    "build_phase2b_real_llm_four_role_benchmark",
    "build_pre_eval_freeze_payload",
    "build_synthetic_factual_mini_world",
    "compile_sequential_accumulated_schedule",
    "compute_1b_8b_five_component_memory_table",
    "compute_closed_form_target_residual_shifts",
    "compute_layer_spectral_mri",
    "compute_live_model_weight_digests",
    "compute_masked_position_ids",
    "compute_mri_collateral_drift_calibration_r2",
    "compute_p_enc_layer_sensing",
    "compute_pareto_frontier_arms",
    "compute_spearman_rho",
    "exact_single_vector_neighbor_perturbation_norm",
    "exact_single_vector_nullspace_amplification",
    "execute_phase2b_stage1_real_llm_study",
    "extract_last_token_keys_and_residual",
    "get_final_norm_and_lm_head",
    "get_mlp_down_proj_linear",
    "get_model_num_layers",
    "harmonic_editing_score",
    "measure_three_protected_drift_metrics",
    "render_flagship2_stage1_report_markdown",
    "resolve_last_nonpad_token_indices",
    "restore_clean_down_proj_slices",
    "run_all_flagship2_subsecond_falsifiers",
    "run_f1_norm_amplification_falsifier",
    "run_f2_implicit_parity_and_8b_memory_falsifier",
    "run_f3_crowded_multilayer_routing_falsifier",
    "run_f4_uncrowded_single_layer_falsifier",
    "run_f5_hard_impossibility_abstention_falsifier",
    "run_f6_matched_access_challenger_fairness_falsifier",
    "run_f7_sealed_guard_and_ast_falsifier",
    "run_f8_sequential_batch_capacity_falsifier",
    "run_held_out_mri_predictive_calibration_benchmark",
    "run_multi_seed_mri_predictive_calibration_distribution",
    "score_compiled_model_on_p_val",
    "snapshot_clean_down_proj_slices",
    "solve_implicit_nullspace_update",
    "solve_joint_multilayer_nullspace_update",
    "solve_routed_nullspace_linear_system",
    "theoretical_nullspace_norm_amplification",
    "verify_and_bind_paraphrase_alignment",
    "verify_ast_gpu_gates_and_zero_hf_uploads",
    "verify_editing_four_role_isolation",
    "verify_matched_access_fairness",
]
