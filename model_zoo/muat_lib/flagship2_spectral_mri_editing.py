"""Flagship 2 (v1.1): Spectral MRI Pre-Edit Crowding & Implicit Nullspace Editing.

Implements:
1. Exact unclamped single-vector 1 / (1 - c^2) squared Frobenius norm-amplification
   law, exact neighbor perturbation formula with projected alignment cosine, and
   target-specific projected range & joint additive dual-Gram feasibility in FP64.
2. Matrix-free ImplicitNullspaceBasis storing only V_prot in R^(d_ff x r_prot)
   (O(B * d_ff * r_prot), < 40 MiB at 8B scale vs > 2.6 GiB dense FP64 projector).
3. Clean 4-regime SpectralMRINullspaceRouter under fixed_additive_linearized_nullspace:
   - REGIME_1_SINGLE_LAYER_NULLSPACE: Single-layer target-feasible & uncrowded.
   - REGIME_2_MULTI_LAYER_NULLSPACE: Joint weighted additive dual-Gram multi-layer.
   - REGIME_3A_HARD_IMPOSSIBILITY: Typed [HARD-IMPOSSIBILITY] algebraic range outside K.
   - REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION: Typed [POLICY-ILL-CONDITIONED].
4. Ryan Xu 3-role separation & strictly disjoint 4-role probe isolation (P_enc,
   P_opt, P_val, P_audit_sealed) with active P_enc layer sensing, full-payload
   matched_access_verified SHA-256 binding, live realized-weight freeze verification,
   and consume-once + idempotent cached-retry SealedEditingAuditEvaluator.
5. True sequential live-weight edit accumulation (W^(t-1) -> W^(t)), all 6 matched
   arms exported across all endpoints, descriptive vs held-out predictive MRI
   calibration, serial/microbatched real-HF Qwen2ForCausalLM 0-clone smoke & 5-part
   1B-8B memory table, and subsecond (< 1.0s) deterministic red-team falsifiers F1..F8.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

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

HARD_IMPOSSIBILITY_TAG: str = "[HARD-IMPOSSIBILITY]"
POLICY_ILL_CONDITIONED_TAG: str = "[POLICY-ILL-CONDITIONED]"
ROUTER_LINEARIZED_MODEL_SCOPE: str = "fixed_additive_linearized_nullspace_model"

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
_AST_CLEAN_FILE_SHA256: set[str] = set()
_AST_DRIVER_GATE_CACHE: dict[str, dict[str, Any]] = {}


def _canonical_json_sha256(payload: Any) -> str:
    """Return canonical sorted-key JSON SHA-256 hex digest."""
    txt = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute deterministic SHA-256 digest of a tensor's dtype, shape, and bytes."""
    cpu_contig = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    header = f"{cpu_contig.dtype}:{tuple(cpu_contig.shape)}:".encode()
    h.update(header)
    h.update(cpu_contig.view(torch.uint8).numpy())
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


@dataclass(frozen=True)
class ImplicitNullspaceBasis:
    """Matrix-free orthonormal basis V_prot for ker(H_prot) projection.

    Stores only V_prot in R^(d_ff x r_prot) instead of dense P_null in R^(d_ff x d_ff),
    applying P_null(X) = X - (X @ V_prot) @ V_prot^T in O(B * d_ff * r_prot).
    """

    d_ff: int
    v_prot: torch.Tensor
    svd_tol: float = 1e-6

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
        v_prot = vh[:keep, :].transpose(0, 1).contiguous().to(storage_dtype)
        return cls(d_ff=d_ff, v_prot=v_prot, svd_tol=svd_tol)

    @classmethod
    def from_orthonormal_columns(
        cls,
        v_prot: torch.Tensor,
        svd_tol: float = 1e-6,
    ) -> ImplicitNullspaceBasis:
        """Wrap pre-verified orthonormal basis V_prot of shape (d_ff, r_prot)."""
        if v_prot.ndim != 2:
            raise ValueError(f"Expected 2D v_prot, got shape {tuple(v_prot.shape)}")
        return cls(
            d_ff=v_prot.shape[0],
            v_prot=v_prot.contiguous(),
            svd_tol=svd_tol,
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
    h_t64 = h_target.to(torch.float64)
    y64 = delta_y_target.to(torch.float64)

    basis = (
        precomputed_basis
        if precomputed_basis is not None
        else ImplicitNullspaceBasis.from_protected_features(
            h_protected, svd_tol=svd_tol
        )
    )
    q_prot = basis.v_prot.to(torch.float64)

    _ut, s_tgt, vht = torch.linalg.svd(h_t64, full_matrices=False)
    s_tgt0 = float(s_tgt[0].item()) if s_tgt.numel() > 0 else 0.0
    t_thresh = _consistent_rank_tol(s_tgt0, svd_tol)
    t_keep = int((s_tgt > t_thresh).sum().item())
    q_tgt = vht[:t_keep, :].transpose(0, 1)

    if q_tgt.shape[1] == 0 or q_prot.shape[1] == 0:
        cos_list: tuple[float, ...] = (0.0,)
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
    ev_reg = torch.linalg.eigvalsh(0.5 * (gram_reg + gram_reg.transpose(0, 1)))
    ev_pos = ev_reg.clamp_min(0.0)
    df_eff = float((ev_pos / (ev_pos + 1.0)).sum().item())
    max_ev = float(ev_pos[-1].item()) if ev_pos.numel() > 0 else 0.0

    ones_col = torch.ones((num_edits, 1), dtype=torch.float64, device=h_t64.device)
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
    ) -> None:
        if tau_crowd < 1.0:
            raise ValueError("tau_crowd must be >= 1.0")
        if max_routed_layers < 1:
            raise ValueError("max_routed_layers must be >= 1")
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

    def _layer_conductance(self, rep: LayerSpectralMRIReport) -> float:
        """Target-specific conductance (covered_energy / amp) / cond_proj^gamma."""
        if rep.projected_target_rank == 0 or rep.covered_energy_fraction <= 0.0:
            return 0.0
        amp = (
            rep.target_effective_amplification
            if rep.target_feasible_single_layer
            else rep.covered_subspace_amplification
        )
        inv_amp = rep.covered_energy_fraction / max(amp, 1.0)
        denom = max(rep.projected_gram_condition_number, 1.0) ** self.cond_exponent
        return inv_amp / denom

    def _select_multilayer_window(
        self,
        active_layers: list[int],
        grams_by_layer: dict[int, torch.Tensor],
        reports: dict[int, LayerSpectralMRIReport],
        y64: torch.Tensor,
    ) -> tuple[list[int], float]:
        """Select up to max_routed_layers, expanding if needed to cover range(Y)."""
        ranked = sorted(
            active_layers,
            key=lambda idx: (-self._layer_conductance(reports[idx]), idx),
        )
        k_init = min(self.max_routed_layers, len(ranked))
        chosen = ranked[:k_init]
        g_win = sum(grams_by_layer[idx] for idx in chosen)
        assert isinstance(g_win, torch.Tensor)
        win_info = _gram_range_and_pinv_metrics(g_win, y64, svd_tol=self.svd_tol)
        r_win = float(win_info["range_residual"])
        if r_win <= self.range_tol or len(chosen) == len(ranked):
            return sorted(chosen), r_win

        # Greedy target-range covering when complementary layers lie outside top-K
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
                key_c = (res_c, -self._layer_conductance(reports[cand]), cand)
                if key_c < best_key:
                    best_key = key_c
                    best_cand = cand
                    best_res = res_c
            chosen_set.append(best_cand)
            remaining.remove(best_cand)
            g_acc = g_acc + grams_by_layer[best_cand]
            cur_res = best_res
            if cur_res <= self.range_tol:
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
    ) -> RoutingDecision:
        """Evaluate joint & single-layer target-projected feasibility."""
        if not layer_features:
            raise ValueError("layer_features must be non-empty")

        y64 = delta_y_target.to(torch.float64)
        b_cnt = y64.shape[0]
        reports: dict[int, LayerSpectralMRIReport] = {}
        grams_proj: dict[int, torch.Tensor] = {}
        grams_unproj: dict[int, torch.Tensor] = {}

        for ell in sorted(layer_features):
            h_tgt, h_prot = layer_features[ell]
            basis_ell = (
                precomputed_bases[ell]
                if precomputed_bases is not None and ell in precomputed_bases
                else ImplicitNullspaceBasis.from_protected_features(
                    h_prot, svd_tol=self.svd_tol
                )
            )
            reports[ell] = compute_layer_spectral_mri(
                ell,
                h_tgt,
                h_prot,
                y64,
                feature_ridge=feature_ridge,
                svd_tol=self.svd_tol,
                range_tol=self.range_tol,
                precomputed_basis=basis_ell,
            )
            ht64 = h_tgt.to(torch.float64)
            hp64 = basis_ell.project_rows(ht64)
            grams_proj[ell] = hp64 @ hp64.transpose(0, 1)
            grams_unproj[ell] = ht64 @ ht64.transpose(0, 1)

        g_joint = torch.zeros((b_cnt, b_cnt), dtype=torch.float64, device=y64.device)
        g_joint_unproj = torch.zeros_like(g_joint)
        for ell in sorted(grams_proj):
            g_joint = g_joint + grams_proj[ell]
            g_joint_unproj = g_joint_unproj + grams_unproj[ell]

        joint_info = _gram_range_and_pinv_metrics(g_joint, y64, svd_tol=self.svd_tol)
        joint_unproj_info = _gram_range_and_pinv_metrics(
            g_joint_unproj, y64, svd_tol=self.svd_tol
        )
        r_joint = float(joint_info["range_residual"])
        j_min_sq = float(joint_info["covered_min_norm_sq"])
        j_min_norm = math.sqrt(j_min_sq)
        y_frob = float(torch.linalg.norm(y64).item())
        j_unproj_sq = float(joint_unproj_info["covered_min_norm_sq"])
        j_eff_amp = (
            1.0
            if y_frob <= 1e-30
            else min(max(j_min_sq / max(j_unproj_sq, 1e-30), 1.0), 1e24)
        )

        # Regime 3A: Strictly algebraic infeasibility r_joint(Y) > range_tol
        if r_joint > self.range_tol:
            return RoutingDecision(
                regime="REGIME_3A_HARD_IMPOSSIBILITY",
                scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                abstained=True,
                obstruction_tag=HARD_IMPOSSIBILITY_TAG,
                selected_layers=(),
                conductance_weights=(),
                layer_mri_reports=reports,
                joint_range_residual=r_joint,
                selected_window_range_residual=r_joint,
                joint_min_norm_sq=j_min_sq,
                joint_min_norm=j_min_norm,
                joint_effective_amplification=j_eff_amp,
                tau_crowd=self.tau_crowd,
                range_tol=self.range_tol,
                policy_max_min_norm=self.policy_max_min_norm,
                policy_max_amplification=self.policy_max_amplification,
                policy_ridge_fallback_active=False,
                reason=(
                    f"{HARD_IMPOSSIBILITY_TAG} Target shift Y lies outside joint "
                    f"projected range across candidate window "
                    f"(r_joint={r_joint:.3e} > range_tol={self.range_tol:.3e})."
                ),
            )

        # Regime 3B: Algebraically feasible (r_joint <= range_tol) but over policy cap
        norm_exceeded = (
            self.policy_max_min_norm is not None
            and j_min_norm > self.policy_max_min_norm
        )
        amp_exceeded = (
            self.policy_max_amplification is not None
            and j_eff_amp > self.policy_max_amplification
        )
        policy_fallback_active = False
        if norm_exceeded or amp_exceeded:
            if self.ill_conditioned_policy == "abstain":
                return RoutingDecision(
                    regime="REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
                    scope=ROUTER_LINEARIZED_MODEL_SCOPE,
                    abstained=True,
                    obstruction_tag=POLICY_ILL_CONDITIONED_TAG,
                    selected_layers=(),
                    conductance_weights=(),
                    layer_mri_reports=reports,
                    joint_range_residual=r_joint,
                    selected_window_range_residual=r_joint,
                    joint_min_norm_sq=j_min_sq,
                    joint_min_norm=j_min_norm,
                    joint_effective_amplification=j_eff_amp,
                    tau_crowd=self.tau_crowd,
                    range_tol=self.range_tol,
                    policy_max_min_norm=self.policy_max_min_norm,
                    policy_max_amplification=self.policy_max_amplification,
                    policy_ridge_fallback_active=False,
                    reason=(
                        f"{POLICY_ILL_CONDITIONED_TAG} Algebraically feasible "
                        f"(r_joint={r_joint:.3e} <= {self.range_tol:.3e}) but finite "
                        f"minimum-norm solution ||DeltaW_min||_F={j_min_norm:.3f} "
                        f"(kappa_eff={j_eff_amp:.3e}) exceeds policy ceiling."
                    ),
                )
            policy_fallback_active = True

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
                joint_range_residual=r_joint,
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
            )

        # Regime 2: Jointly feasible across layers; solve joint weighted dual-Gram
        active_layers = [
            ell
            for ell, rep in reports.items()
            if rep.projected_target_rank > 0 and rep.covered_energy_fraction > 0.0
        ]
        if not active_layers:
            active_layers = sorted(reports)
        top_layers, r_win = self._select_multilayer_window(
            active_layers, grams_proj, reports, y64
        )
        raw_g = [
            max(self._layer_conductance(reports[idx]), 1e-12) for idx in top_layers
        ]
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
            joint_range_residual=r_joint,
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
                f"Jointly feasible (r_joint={r_joint:.3e} <= {self.range_tol:.3e}) "
                f"with single-layer min kappa_eff={min_single_amp:.3e} or "
                f"complementary layer spans required; routing across {top_layers}."
            ),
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
        raw_dw = eff_weights[ell] * (alpha_w.transpose(0, 1) @ h_projs[ell])
        dw_ell = bases[ell].project_rows(raw_dw)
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
    """Route across Regimes 1/2/3A/3B and solve joint weighted additive dual-Gram."""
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
    return solve_joint_multilayer_nullspace_update(
        layer_features,
        delta_y_target,
        decision.selected_layers,
        decision.conductance_weights,
        ridge=ridge,
        svd_tol=router.svd_tol,
        precomputed_bases=bases,
        decision=decision,
    )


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


class SimpleRMSNorm(nn.Module):
    """Llama/Qwen-compatible RMSNorm module."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rms).to(x.dtype) * self.weight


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
        scores = scores.masked_fill(full_mask, torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(x.dtype)
        ctx = (probs @ v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        return self.o_proj(ctx)


class CausalDecoderLayer(nn.Module):
    """Pre-norm causal Transformer block matching Llama/Qwen topology."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = SimpleRMSNorm(d_model)
        self.self_attn = CausalSelfAttention(d_model, n_heads)
        self.post_attention_layernorm = SimpleRMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        return h + self.mlp(self.post_attention_layernorm(h))

    def clone_with_fresh_down_proj(self) -> CausalDecoderLayer:
        """Clone decoder layer sharing frozen norms/attn and isolating down_proj."""
        blk_c = nn.Module.__new__(CausalDecoderLayer)
        nn.Module.__init__(blk_c)
        blk_c.input_layernorm = self.input_layernorm
        blk_c.self_attn = self.self_attn
        blk_c.post_attention_layernorm = self.post_attention_layernorm
        blk_c.mlp = self.mlp.clone_with_fresh_down_proj()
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
        pos_ids = compute_masked_position_ids(input_ids, attention_mask)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)
        for block in self.layers:
            h = block(h, attention_mask=attention_mask)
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
        want = set(layer_indices)
        last_idx = resolve_last_nonpad_token_indices(input_ids, attention_mask)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        pos_ids = compute_masked_position_ids(input_ids, attention_mask)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)
        valid_mask = (
            (attention_mask != 0)
            if attention_mask is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )

        captured_keys: dict[int, torch.Tensor] = {}
        for ell, block in enumerate(self.layers):
            assert isinstance(block, CausalDecoderLayer)
            h = h + block.self_attn(
                block.input_layernorm(h), attention_mask=attention_mask
            )
            mlp_in = block.post_attention_layernorm(h)
            key_full = block.mlp.forward_key(mlp_in)
            if ell in want:
                if collect_all_nonpad_keys:
                    captured_keys[ell] = key_full[valid_mask].detach().clone()
                else:
                    captured_keys[ell] = key_full[rows, last_idx, :].detach().clone()
            h = h + block.mlp.down_proj(key_full)

        last_res = h[rows, last_idx, :].detach().clone()
        last_logits = self.lm_head(self.norm(last_res)).detach().clone()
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
            h = h + block.self_attn(block.input_layernorm(h), attention_mask=None)
            mlp_in = block.post_attention_layernorm(h)
            if ell == self.n_layers - 1:
                key_last = block.mlp.forward_key(mlp_in[:, -1, :])
                if ell in want:
                    captured_keys[ell] = key_last.detach()
                h_last = h[:, -1, :] + block.mlp.down_proj(key_last)
                return captured_keys, h_last.detach()
            key_full = block.mlp.forward_key(mlp_in)
            if ell in want:
                captured_keys[ell] = key_full[:, -1, :].detach()
            h = h + block.mlp.down_proj(key_full)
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
    def forward_full_logits_from_layer_k(
        self,
        h_after_prev: torch.Tensor,
        start_layer: int,
    ) -> torch.Tensor:
        """Run layers start_layer..L-1, norm, and lm_head from cached stream."""
        h = h_after_prev
        for ell in range(start_layer, self.n_layers):
            block = self.layers[ell]
            assert isinstance(block, CausalDecoderLayer)
            h = h + block.self_attn(block.input_layernorm(h), attention_mask=None)
            h = h + block.mlp(block.post_attention_layernorm(h))
        return self.lm_head(self.norm(h))

    @torch.no_grad()
    def forward_full_logits_from_layer1(
        self,
        h_after_layer0: torch.Tensor,
    ) -> torch.Tensor:
        """Run layers 1..L-1, norm, and lm_head from cached layer-0 output."""
        return self.forward_full_logits_from_layer_k(h_after_layer0, 1)

    def logits_from_last_residual(self, last_residual: torch.Tensor) -> torch.Tensor:
        """Map last-token residual (B, d_model) through final norm and lm_head."""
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
        w_sha = _hash_param_live(dp.weight)
        if dp.bias is not None:
            down_proj_ids.add(id(dp.bias))
            dp_sha = _canonical_json_sha256(
                {"bias": _hash_param_live(dp.bias), "weight": w_sha}
            )
        else:
            dp_sha = w_sha
        down_proj_shas[str(ell)] = dp_sha

    all_h = hashlib.sha256()
    trunk_h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        pid = id(param)
        p_sha = _hash_param_live(param)
        entry = f"{name}:{p_sha}\n".encode()
        all_h.update(entry)
        if pid not in down_proj_ids:
            trunk_h.update(entry)

    all_sha = all_h.hexdigest()
    trunk_sha = trunk_h.hexdigest()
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


def _forward_model_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke MiniatureCausalTransformerLM or HF PreTrainedModel with causal mask."""
    if isinstance(model, MiniatureCausalTransformerLM):
        return model(input_ids, attention_mask=attention_mask)
    if attention_mask is None:
        out = model(input_ids=input_ids, use_cache=False)
    else:
        pos_ids = compute_masked_position_ids(input_ids, attention_mask)
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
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
        return model.forward_with_captured_keys(
            input_ids,
            layer_indices,
            attention_mask=attention_mask,
            collect_all_nonpad_keys=collect_all_nonpad_keys,
        )

    last_idx = resolve_last_nonpad_token_indices(input_ids, attention_mask)
    rows = torch.arange(input_ids.shape[0], device=input_ids.device)
    valid_mask = (
        (attention_mask != 0)
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.bool)
    )
    captured_keys: dict[int, torch.Tensor] = {}
    captured_pre_norm: list[torch.Tensor] = []
    handles: list[Any] = []
    norm_mod, _ = get_final_norm_and_lm_head(model)

    def _make_key_hook(ell_idx: int) -> Any:
        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            x_in = args[0]
            if collect_all_nonpad_keys:
                captured_keys[ell_idx] = x_in[valid_mask].detach().clone()
            else:
                captured_keys[ell_idx] = x_in[rows, last_idx, :].detach().clone()

        return _hook

    def _norm_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        x_res = args[0]
        captured_pre_norm.append(x_res[rows, last_idx, :].detach().clone())

    try:
        for ell in layer_indices:
            dp = get_mlp_down_proj_linear(model, ell)
            handles.append(dp.register_forward_pre_hook(_make_key_hook(ell)))
        handles.append(norm_mod.register_forward_pre_hook(_norm_pre_hook))
        logits_full = _forward_model_logits(model, input_ids, attention_mask)
        last_logits = logits_full[rows, last_idx, :].detach().clone()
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
    r64 = last_residual.detach().to(torch.float64)
    w_head64 = head_mod.weight.detach().to(torch.float64)
    norm_w = getattr(norm_mod, "weight", None)
    eps = float(getattr(norm_mod, "eps", 1e-6))
    nw64 = (
        norm_w.detach().to(torch.float64)
        if norm_w is not None
        else torch.ones(r64.shape[1], dtype=torch.float64, device=r64.device)
    )
    inv_nw = 1.0 / nw64.clamp_min(1e-6)
    gain_scale = 1.0 + (target_margin / 24.0) - step_reg

    d_model = r64.shape[1]
    r_norms = torch.sqrt(r64.pow(2).sum(dim=-1, keepdim=True) + eps).clamp_min(
        math.sqrt(d_model)
    )
    u_new = F.normalize(w_head64[new_target_tokens] * inv_nw.unsqueeze(0), dim=-1)
    u_old = F.normalize(w_head64[old_target_tokens] * inv_nw.unsqueeze(0), dim=-1)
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
        h64 = enc_keys[ell].to(torch.float64)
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
        return EditingFactPromptSet(
            input_ids=self.input_ids[:eff].clone(),
            subject_ids=self.subject_ids[:eff],
            relation_ids=self.relation_ids[:eff],
            old_target_tokens=self.old_target_tokens[:eff].clone(),
            new_target_tokens=self.new_target_tokens[:eff].clone(),
            fact_ids=fids,
            attention_mask=mask,
        )

    def slice_range(self, start: int, end: int) -> EditingFactPromptSet:
        """Return a cloned [start:end] slice of fact records."""
        fids = self.effective_fact_ids()[start:end]
        mask = (
            self.attention_mask[start:end].clone()
            if self.attention_mask is not None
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
        )

    def slice_single(self, index: int) -> EditingFactPromptSet:
        """Return a 1-row EditingFactPromptSet for sequential step `index`."""
        return self.slice_range(index, index + 1)

    def ordered_records_payload(self) -> list[dict[str, Any]]:
        """Serialize complete ordered fact records for cryptographic access binding."""
        fids = self.effective_fact_ids()
        mask = self.effective_attention_mask()
        last_idx = resolve_last_nonpad_token_indices(self.input_ids, mask)
        ids_list = self.input_ids.detach().cpu().tolist()
        mask_list = mask.detach().cpu().tolist()
        last_list = last_idx.detach().cpu().tolist()
        old_list = self.old_target_tokens.detach().cpu().tolist()
        new_list = self.new_target_tokens.detach().cpu().tolist()
        return [
            {
                "attention_mask": [int(m) for m in mask_list[idx]],
                "desired_target_token_id": int(new_list[idx]),
                "fact_id": fids[idx],
                "last_token_idx": int(last_list[idx]),
                "old_token_id": int(old_list[idx]),
                "prompt_token_ids": [int(t) for t in ids_list[idx]],
                "relation_id": self.relation_ids[idx],
                "subject_id": self.subject_ids[idx],
            }
            for idx in range(len(fids))
        ]

    def canonical_sha256(self) -> str:
        """Canonical SHA-256 over ordered fact records, masks, and target tokens."""
        return _canonical_json_sha256(self.ordered_records_payload())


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
                "paraphrases_sha256": self.paraphrases.canonical_sha256(),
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
        canonical = json.dumps(dict(compiled_artifacts_manifest), sort_keys=True)
        frozen_copy: dict[str, Any] = json.loads(canonical)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self._frozen_manifest_payload = frozen_copy
        self._freeze_manifest_sha256 = digest
        self._manifest_frozen = True
        return digest

    def has_cached_evaluation(self, expected_freeze_sha256: str) -> bool:
        """True iff a consume-once evaluation result is cached for this freeze SHA."""
        return (
            self._consumed_once
            and self._cached_eval_result is not None
            and self._cached_eval_sha256 == expected_freeze_sha256
        )

    @staticmethod
    def _clone_eval_result_fast(result: Any) -> Any:
        if isinstance(result, dict) and all(
            isinstance(v, dict)
            and all(
                isinstance(rep, SealedEditingEvaluationReport)
                for rep in v.values()
            )
            for v in result.values()
        ):
            return {k: dict(v) for k, v in result.items()}
        return copy.deepcopy(result)

    def get_cached_evaluation(self, expected_freeze_sha256: str) -> Any:
        """Return deep-copied cached evaluation without re-opening P_audit_sealed."""
        if not self.has_cached_evaluation(expected_freeze_sha256):
            raise RuntimeError("No cached sealed evaluation for requested freeze SHA!")
        return self._clone_eval_result_fast(self._cached_eval_result)

    def store_cached_evaluation(
        self,
        freeze_sha256: str,
        result: Any,
    ) -> None:
        """Store immutable consume-once evaluation result under freeze_sha256."""
        if not self._consumed_once or freeze_sha256 != self._freeze_manifest_sha256:
            raise RuntimeError("Cannot cache evaluation before authorized consume!")
        if self._cached_eval_result is not None:
            raise RuntimeError("Cached sealed evaluation is write-once and immutable!")
        self._cached_eval_sha256 = freeze_sha256
        self._cached_eval_result = self._clone_eval_result_fast(result)

    def record_unauthorized_attempt(self) -> None:
        """Increment unauthorized_access_attempts counter on pre-open violation."""
        self.unauthorized_access_attempts += 1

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
    role_digests: dict[str, set[str]] = {
        "P_enc": _row_digests(
            dev_split.p_enc_input_ids, dev_split.p_enc_attention_mask
        ),
        "P_opt": opt_ed_digests | opt_pr_digests,
        "P_val": val_pa_digests | val_nb_digests,
        "P_audit_sealed": set(sealed_guard.sealed_row_digests),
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


def _compute_access_record_payload_sha256(
    rec_fields: Mapping[str, Any],
) -> str:
    """Compute canonical full-payload matched-access SHA-256 excluding arm/role."""
    bound_keys = (
        "edit_protocol",
        "base_model_id",
        "base_model_revision_sha",
        "base_parameters_sha256",
        "ordered_fact_records_sha256",
        "fact_ids",
        "delta_y_opt_sha256",
        "delta_y_opt_shape",
        "delta_y_opt_dtype",
        "p_enc_sha256",
        "p_opt_target_sha256",
        "p_opt_protected_sha256",
        "p_val_paraphrase_sha256",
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
    sub = {k: rec_fields[k] for k in bound_keys}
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
) -> EditingAccessAuditRecord:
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
    fids = opt_edits.effective_fact_ids()
    dy_sha = _tensor_sha256(delta_y_opt)
    dy_shape = (delta_y_opt.shape[0], delta_y_opt.shape[1])
    dy_dtype = str(delta_y_opt.dtype)
    c_layers = tuple(candidate_layers)

    payload_dict: dict[str, Any] = {
        "arm_name": arm_name,
        "role": role,
        "edit_protocol": edit_protocol,
        "base_model_id": str(base_model_digests["base_model_id"]),
        "base_model_revision_sha": str(base_model_digests["base_model_revision_sha"]),
        "base_parameters_sha256": str(base_model_digests["all_parameters_sha256"]),
        "ordered_fact_records_sha256": ord_sha,
        "fact_ids": fids,
        "delta_y_opt_sha256": dy_sha,
        "delta_y_opt_shape": dy_shape,
        "delta_y_opt_dtype": dy_dtype,
        "p_enc_sha256": p_enc_sha,
        "p_opt_target_sha256": ord_sha,
        "p_opt_protected_sha256": p_opt_prot_sha,
        "p_val_paraphrase_sha256": val_para.canonical_sha256(),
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
    }
    full_sha = _compute_access_record_payload_sha256(payload_dict)
    return EditingAccessAuditRecord(**payload_dict, full_payload_sha256=full_sha)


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
        dw64 = layer_deltas_fp64[ell].to(torch.float64)
        hk = base_keys[ell]
        hk64 = hk.to(torch.float64)
        shift64 = hk64 @ dw64.transpose(0, 1)
        local_fp64 = max(local_fp64, float(torch.linalg.norm(shift64).item()))

        dp_base = get_mlp_down_proj_linear(base_model, ell)
        dp_ed = get_mlp_down_proj_linear(edited_model, ell)
        dep_dtype = dp_base.weight.dtype
        hk_dep = hk.to(dep_dtype)
        out_base = dp_base(hk_dep).to(torch.float64)
        out_ed = dp_ed(hk_dep).to(torch.float64)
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
    b_log64 = base_logits.to(torch.float64)
    e_log64 = ed_logits.to(torch.float64)
    max_logit_diff = float((e_log64 - b_log64).abs().max().item())
    b_logp = F.log_softmax(b_log64, dim=-1)
    e_logp = F.log_softmax(e_log64, dim=-1)
    b_p = torch.exp(b_logp)
    kl_rows = (b_p * (b_logp - e_logp)).sum(dim=-1)
    down_kl = max(0.0, float(kl_rows.mean().item()))
    return ThreeMetricProtectedDriftSummary(
        local_layer_protected_key_drift_fp64=local_fp64,
        local_layer_protected_key_drift_deployed=local_deployed,
        downstream_final_logit_protected_kl_deployed=down_kl,
        downstream_final_logit_max_abs_diff=max_logit_diff,
    )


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


def _clone_model_for_down_proj_edit(base_model: nn.Module) -> nn.Module:
    """Fast structural clone isolating editable MLP down_proj weights."""
    if isinstance(base_model, MiniatureCausalTransformerLM):
        return base_model.clone_for_down_proj_edit()
    return copy.deepcopy(base_model)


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
    if (
        not protect_all_nonpad_tokens
        and tgt_ids.shape[1] == prot_ids.shape[1]
        and tgt_mask is None
        and prot_mask is None
    ):
        n_t = tgt_ids.shape[0]
        cat_ids = torch.cat([tgt_ids, prot_ids], dim=0)
        all_keys, all_res, _ = extract_last_token_keys_and_residual(
            model, cat_ids, layer_indices
        )
        t_keys = {ell: k[:n_t] for ell, k in all_keys.items()}
        p_keys = {ell: k[n_t:] for ell, k in all_keys.items()}
        return t_keys, p_keys, all_res[:n_t]

    t_keys, t_res, _ = extract_last_token_keys_and_residual(
        model,
        tgt_ids,
        layer_indices,
        attention_mask=tgt_mask,
        collect_all_nonpad_keys=False,
    )
    p_keys, _, _ = extract_last_token_keys_and_residual(
        model,
        prot_ids,
        layer_indices,
        attention_mask=prot_mask,
        collect_all_nonpad_keys=protect_all_nonpad_tokens,
    )
    return t_keys, p_keys, t_res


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
    p_log64 = para_logits.to(torch.float64)
    preds = torch.argmax(p_log64, dim=-1)
    val_ps = float(
        (preds == val_para.new_target_tokens).to(torch.float64).mean().item()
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

        tgt_keys, prot_keys, last_res = _extract_target_and_protected_joint(
            base_model,
            opt_edits.input_ids,
            opt_prot_ids,
            active_cands,
            tgt_mask=opt_edits.attention_mask,
            prot_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
        )
        _, _, base_prot_logits = extract_last_token_keys_and_residual(
            base_model,
            opt_prot_ids,
            (),
            attention_mask=opt_prot_mask,
            collect_all_nonpad_keys=False,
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
        edited = _clone_model_for_down_proj_edit(base_model)

        if decision.abstained:
            return CompiledEditingArtifact(
                arm_name=MUAT_BUILDER_ARM_NAME,
                edit_protocol="joint_batch_compiled",
                edited_model=edited,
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
            )

        layer_ridges = {
            ell: (
                base_ridge * p_enc_reports[ell].relative_ridge_scale_factor
                if self.use_p_enc_ridge_calibration
                else base_ridge
            )
            for ell in decision.selected_layers
        }

        # Receding-horizon joint weighted dual-Gram compilation:
        # Identical to 1-shot joint additive solve on linear layers while tracking
        # inter-layer nonlinear shifts and guaranteeing live H_prot^(k) DeltaW^T = 0.
        sel_layers = list(decision.selected_layers)
        sel_weights = list(decision.conductance_weights)
        realized_deltas64: dict[int, torch.Tensor] = {}
        solved_prot_keys: dict[int, torch.Tensor] = {}
        layer_deltas_sha: dict[int, str] = {}
        layer_frob_sq: dict[int, float] = {}
        max_leak = 0.0

        for step_idx, ell in enumerate(sel_layers):
            rem_layers = sel_layers[step_idx:]
            rem_weights = sel_weights[step_idx:]
            if step_idx == 0:
                cur_t = {m: tgt_keys[m] for m in rem_layers}
                cur_p = {m: prot_keys[m] for m in rem_layers}
                cur_bases: dict[int, ImplicitNullspaceBasis] | None = bases
                rem_y = delta_r_star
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
            )
            dw64 = step_sol.layer_deltas[ell].to(torch.float64)
            dp_mod = get_mlp_down_proj_linear(edited, ell)
            with torch.no_grad():
                dp_mod.weight.add_(dw64.to(dp_mod.weight.dtype))
            realized_deltas64[ell] = dw64
            solved_prot_keys[ell] = cur_p[ell]
            layer_deltas_sha[ell] = _tensor_sha256(dw64)
            frob_sq = float((dw64 * dw64).sum().item())
            layer_frob_sq[ell] = frob_sq
            leak_mat = cur_p[ell].to(torch.float64) @ dw64.transpose(0, 1)
            max_leak = max(max_leak, float(torch.linalg.norm(leak_mat).item()))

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
        drift = measure_three_protected_drift_metrics(
            base_model=base_model,
            edited_model=edited,
            layer_deltas_fp64=realized_deltas64,
            protected_input_ids=opt_prot_ids,
            protected_attention_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
            precomputed_base_keys=solved_prot_keys,
            precomputed_base_last_logits=base_prot_logits,
        )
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
            val_scores = score_compiled_model_on_p_val(
                base_model, cand_art.edited_model, dev_split, num_edits_b=num_edits_b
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

        base_digests = compute_live_model_weight_digests(base_model)
        p_enc_reports = compute_p_enc_layer_sensing(
            base_model,
            dev_split.p_enc_input_ids,
            c_layers,
            p_enc_attention_mask=dev_split.p_enc_attention_mask,
            svd_tol=self.svd_tol,
        )
        (
            opt_edits,
            opt_prot_ids,
            opt_prot_mask,
            val_para,
            val_nbr_ids,
            val_nbr_mask,
        ) = _slice_dev_split_for_batch(dev_split, num_edits_b)

        tgt_keys, prot_keys, last_res = _extract_target_and_protected_joint(
            base_model,
            opt_edits.input_ids,
            opt_prot_ids,
            c_layers,
            tgt_mask=opt_edits.attention_mask,
            prot_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
        )
        _, _, base_prot_logits = extract_last_token_keys_and_residual(
            base_model,
            opt_prot_ids,
            (),
            attention_mask=opt_prot_mask,
            collect_all_nonpad_keys=False,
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
            )

        h_tgt_fix = tgt_keys[fixed_layer_idx].to(torch.float64)
        h_prot_fix = prot_keys[fixed_layer_idx].to(torch.float64)
        results: dict[str, CompiledEditingArtifact] = {}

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
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("AlphaEdit-FixedSingleLayer"),
        )

        # 2. MEMIT-MultiLayerCovariance
        edited_memit = _clone_model_for_down_proj_edit(base_model)
        memit_deltas64: dict[int, torch.Tensor] = {}
        memit_shas: dict[int, str] = {}
        memit_frobs: dict[int, float] = {}
        memit_max_leak = 0.0
        n_win = len(m_win)
        for w_idx, ell in enumerate(m_win):
            share = 1.0 / (n_win - w_idx)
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
                dp_mod.weight.add_(dw_m.to(dp_mod.weight.dtype))
            memit_deltas64[ell] = dw_m
            memit_shas[ell] = _tensor_sha256(dw_m)
            memit_frobs[ell] = float((dw_m * dw_m).sum().item())
            leak_m = float(torch.linalg.norm(hp @ dw_m.transpose(0, 1)).item())
            memit_max_leak = max(memit_max_leak, leak_m)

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
        drift_m = measure_three_protected_drift_metrics(
            base_model=base_model,
            edited_model=edited_memit,
            layer_deltas_fp64=memit_deltas64,
            protected_input_ids=opt_prot_ids,
            protected_attention_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
            precomputed_base_keys=prot_keys,
            precomputed_base_last_logits=base_prot_logits,
        )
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
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("ROME-SequentialRank1"),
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
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("DualGram-JointRidge"),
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
            base_prot_keys=prot_keys,
            base_prot_logits=base_prot_logits,
            p_enc_reports=p_enc_reports,
            access_rec=_make_rec("Naive-UnprojectedLeastSquares"),
        )
        return results

    def _solve_memit_woodbury_fp64(
        self,
        h_tgt64: torch.Tensor,
        delta_y64: torch.Tensor,
        h_prot64: torch.Tensor,
    ) -> torch.Tensor:
        """Solve MEMIT (H_t^T H_t + w H_p^T H_p + lam I)^-1 in FP64 via dual Gram."""
        scale_p = math.sqrt(self.memit_cov_weight)
        h_stack = torch.cat([h_tgt64, scale_p * h_prot64], dim=0)
        zeros_p = torch.zeros(
            (h_prot64.shape[0], delta_y64.shape[1]),
            dtype=torch.float64,
            device=h_tgt64.device,
        )
        y_stack = torch.cat([delta_y64, zeros_p], dim=0)
        n_tot = h_stack.shape[0]
        gram = h_stack @ h_stack.transpose(0, 1)
        reg = max(self.feature_ridge, 1e-6) * torch.eye(
            n_tot, dtype=torch.float64, device=h_tgt64.device
        )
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
        base_prot_keys: Mapping[int, torch.Tensor],
        base_prot_logits: torch.Tensor,
        p_enc_reports: dict[int, PEncLayerSensingReport],
        access_rec: EditingAccessAuditRecord,
    ) -> CompiledEditingArtifact:
        edited = _clone_model_for_down_proj_edit(base_model)
        dp_mod = get_mlp_down_proj_linear(edited, layer_idx)
        with torch.no_grad():
            dp_mod.weight.add_(dw64.to(dp_mod.weight.dtype))
        frob_sq = float((dw64 * dw64).sum().item())
        h_prot64 = base_prot_keys[layer_idx].to(torch.float64)
        leak = float(torch.linalg.norm(h_prot64 @ dw64.transpose(0, 1)).item())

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

        drift = measure_three_protected_drift_metrics(
            base_model=base_model,
            edited_model=edited,
            layer_deltas_fp64={layer_idx: dw64},
            protected_input_ids=opt_prot_ids,
            protected_attention_mask=opt_prot_mask,
            protect_all_nonpad_tokens=self.protect_all_nonpad_tokens,
            precomputed_base_keys=base_prot_keys,
            precomputed_base_last_logits=base_prot_logits,
        )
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
        )


def _build_sequential_step_ranges(
    b_sorted: Sequence[int],
    max_step_chunk_size: int,
) -> list[tuple[int, int]]:
    """Partition 0..B_max into sequential steps hitting every B in b_sorted."""
    if max_step_chunk_size < 1:
        raise ValueError("max_step_chunk_size must be >= 1")
    ranges: list[tuple[int, int]] = []
    cur = 0
    for b_target in b_sorted:
        if cur == 0 and b_target >= 1:
            ranges.append((0, 1))
            cur = 1
        while cur < b_target:
            nxt = min(cur + max_step_chunk_size, b_target)
            ranges.append((cur, nxt))
            cur = nxt
    return ranges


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
    max_step_chunk_size: int = 32,
) -> dict[int, dict[str, CompiledEditingArtifact]]:
    """Step sequentially t = 1..B_max onto live evolving weights W^(t-1) -> W^(t).

    At every step t:
      - Re-extracts live activations on W_arm^(t-1) for edit t and active protected
        keys [P_opt_prot; edits_1..t-1] (P_opt-only, 0 P_val, 0 P_audit_sealed),
      - Computes and applies arm-specific FP64 update onto live W_arm^(t-1) -> W^(t),
      - At each requested B in checkpoint_batch_sizes, freezes an independent realized
        model snapshot for all 6 matched arms.
    """
    if isinstance(dev_split, (EditingSealedSplitAccessGuard, SealedAuditEditingBank)):
        raise TypeError("Sequential compiler forbids sealed split objects!")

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
        else MatchedAccessEditingChallengerSuite(feature_ridge=ed_obj.feature_ridge)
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

    base_clean_dp64 = {
        ell: get_mlp_down_proj_linear(base_model, ell)
        .weight.detach()
        .to(torch.float64)
        .clone()
        for ell in c_layers
    }

    opt_prot_ids = dev_split.p_opt_protected_input_ids
    opt_prot_mask = dev_split.p_opt_protected_attention_mask
    base_prot_keys, _, base_prot_logits = extract_last_token_keys_and_residual(
        base_model,
        opt_prot_ids,
        c_layers,
        attention_mask=opt_prot_mask,
        collect_all_nonpad_keys=ed_obj.protect_all_nonpad_tokens,
    )
    _, base_all_edit_res, _ = extract_last_token_keys_and_residual(
        base_model,
        dev_split.p_opt_edits.input_ids[:max_b],
        (),
        attention_mask=(
            dev_split.p_opt_edits.attention_mask[:max_b]
            if dev_split.p_opt_edits.attention_mask is not None
            else None
        ),
    )
    canonical_delta_y_all = compute_closed_form_target_residual_shifts(
        base_model,
        base_all_edit_res,
        dev_split.p_opt_edits.old_target_tokens[:max_b],
        dev_split.p_opt_edits.new_target_tokens[:max_b],
        target_margin=ed_obj.target_margin,
    )

    live_models: dict[str, nn.Module] = {
        arm: _clone_model_for_down_proj_edit(base_model)
        for arm in ALL_SIX_MATCHED_ARM_NAMES
    }
    cum_fp64_by_arm: dict[str, dict[int, torch.Tensor]] = {
        arm: {
            ell: torch.zeros_like(base_clean_dp64[ell], dtype=torch.float64)
            for ell in c_layers
        }
        for arm in ALL_SIX_MATCHED_ARM_NAMES
    }
    used_layers_by_arm: dict[str, set[int]] = {
        arm: set() for arm in ALL_SIX_MATCHED_ARM_NAMES
    }
    latest_muat_decision: RoutingDecision | None = None
    snapshots: dict[int, dict[str, CompiledEditingArtifact]] = {}
    b_set = set(b_sorted)

    all_edit_ids = dev_split.p_opt_edits.input_ids[:max_b]
    all_edit_mask = dev_split.p_opt_edits.attention_mask
    same_seq_unmasked = (
        opt_prot_ids.shape[1] == all_edit_ids.shape[1]
        and opt_prot_mask is None
        and all_edit_mask is None
        and not ed_obj.protect_all_nonpad_tokens
    )
    can_use_layer0_cache = (
        same_seq_unmasked
        and isinstance(base_model, MiniatureCausalTransformerLM)
        and min(c_layers) >= 1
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

    def _fast_extract_step(
        mod: nn.Module,
        s_start: int,
        s_end: int,
        layers_req: Sequence[int],
        edit_chunk: EditingFactPromptSet,
        act_p_ids: torch.Tensor,
        act_p_mask: torch.Tensor | None,
        prot_all_tok: bool,
        *,
        layer1_untouched: bool = False,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
        if h0_prot_and_edits is not None and isinstance(
            mod, MiniatureCausalTransformerLM
        ):
            n_t = s_end - s_start
            n_p = n_base_prot + s_start
            if (
                layer1_untouched
                and h1_prot_and_edits is not None
                and (not layers_req or min(layers_req) >= 2)
            ):
                h1_t = h1_prot_and_edits[n_base_prot + s_start : n_base_prot + s_end]
                h1_p = h1_prot_and_edits[:n_p]
                k_cat, r_cat = mod.forward_from_layer_k_last_token(
                    torch.cat([h1_t, h1_p], dim=0), 2, layers_req
                )
            else:
                h0_t = h0_prot_and_edits[n_base_prot + s_start : n_base_prot + s_end]
                h0_p = h0_prot_and_edits[:n_p]
                k_cat, r_cat = mod.forward_from_layer1_last_token(
                    torch.cat([h0_t, h0_p], dim=0), layers_req
                )
            tk = {ell: k[:n_t] for ell, k in k_cat.items()}
            pk = {ell: k[n_t:] for ell, k in k_cat.items()}
            return tk, pk, r_cat[:n_t]
        return _extract_target_and_protected_joint(
            mod,
            edit_chunk.input_ids,
            act_p_ids,
            layers_req,
            tgt_mask=edit_chunk.attention_mask,
            prot_mask=act_p_mask,
            protect_all_nonpad_tokens=prot_all_tok,
        )

    step_ranges = _build_sequential_step_ranges(b_sorted, max_step_chunk_size)

    for s_start, s_end in step_ranges:
        t_num = s_end
        edit_t = dev_split.p_opt_edits.slice_range(s_start, s_end)
        if same_seq_unmasked:
            if s_start == 0:
                active_prot_ids = opt_prot_ids
            else:
                active_prot_ids = torch.cat(
                    [opt_prot_ids, all_edit_ids[:s_start]], dim=0
                )
            active_prot_mask = None
        else:
            active_prot_ids = opt_prot_ids
            active_prot_mask = opt_prot_mask

        # 1. MUAT Builder: SpectralMRI-Routed sequential live step
        m_muat = live_models[MUAT_BUILDER_ARM_NAME]
        t_k_m, p_k_m, res_t_m = _fast_extract_step(
            m_muat,
            s_start,
            s_end,
            muat_cands,
            edit_t,
            active_prot_ids,
            active_prot_mask,
            ed_obj.protect_all_nonpad_tokens,
        )
        dy_t_m = compute_closed_form_target_residual_shifts(
            m_muat,
            res_t_m,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ed_obj.target_margin,
        )
        feats_m = {ell: (t_k_m[ell], p_k_m[ell]) for ell in muat_cands}
        bases_m = {
            ell: ImplicitNullspaceBasis.from_protected_features(
                p_k_m[ell], svd_tol=ed_obj.svd_tol
            )
            for ell in muat_cands
        }
        dec_t = ed_obj.router.route(
            feats_m,
            dy_t_m,
            feature_ridge=max(ed_obj.feature_ridge, 1e-6),
            precomputed_bases=bases_m,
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
            target_res_t_m = res_t_m.to(torch.float64) + dy_t_m
            sel_m_layers = list(dec_t.selected_layers)
            sel_m_weights = list(dec_t.conductance_weights)
            for m_step_idx, ell in enumerate(sel_m_layers):
                rem_m_layers = sel_m_layers[m_step_idx:]
                rem_m_weights = sel_m_weights[m_step_idx:]
                if m_step_idx == 0:
                    cur_tm = {m: t_k_m[m] for m in rem_m_layers}
                    cur_pm = {m: p_k_m[m] for m in rem_m_layers}
                    cur_bm: dict[int, ImplicitNullspaceBasis] | None = bases_m
                    rem_ym = dy_t_m
                else:
                    cur_tm, cur_pm, cur_res_m = _fast_extract_step(
                        m_muat,
                        s_start,
                        s_end,
                        rem_m_layers,
                        edit_t,
                        active_prot_ids,
                        active_prot_mask,
                        ed_obj.protect_all_nonpad_tokens,
                    )
                    cur_bm = None
                    rem_ym = target_res_t_m - cur_res_m.to(torch.float64)
                sol_m_step = solve_joint_multilayer_nullspace_update(
                    {m: (cur_tm[m], cur_pm[m]) for m in rem_m_layers},
                    rem_ym,
                    rem_m_layers,
                    rem_m_weights,
                    ridge=ed_obj.feature_ridge,
                    svd_tol=ed_obj.svd_tol,
                    layer_ridges=l_ridges,
                    precomputed_bases=cur_bm,
                )
                dw_m64 = sol_m_step.layer_deltas[ell].to(torch.float64)
                cum_fp64_by_arm[MUAT_BUILDER_ARM_NAME][ell].add_(dw_m64)
                used_layers_by_arm[MUAT_BUILDER_ARM_NAME].add(ell)
                dp_m = get_mlp_down_proj_linear(m_muat, ell)
                with torch.no_grad():
                    dp_m.weight.add_(dw_m64.to(dp_m.weight.dtype))

        # 2. AlphaEdit-FixedSingleLayer sequential live step
        l1_fixed_clean = fixed_layer_idx >= 2
        m_alpha = live_models["AlphaEdit-FixedSingleLayer"]
        t_k_a, p_k_a, res_t_a = _fast_extract_step(
            m_alpha,
            s_start,
            s_end,
            (fixed_layer_idx,),
            edit_t,
            active_prot_ids,
            active_prot_mask,
            ch_obj.protect_all_nonpad_tokens,
            layer1_untouched=l1_fixed_clean,
        )
        dy_t_a = compute_closed_form_target_residual_shifts(
            m_alpha,
            res_t_a,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ch_obj.target_margin,
        )
        basis_a = ImplicitNullspaceBasis.from_protected_features(
            p_k_a[fixed_layer_idx], svd_tol=ch_obj.svd_tol
        )
        sol_a = solve_implicit_nullspace_update(
            t_k_a[fixed_layer_idx].to(torch.float64),
            dy_t_a,
            basis_a,
            ridge=ch_obj.feature_ridge,
            compute_lora_factors=False,
        )
        dw_a64 = sol_a.delta_weight.to(torch.float64)
        cum_fp64_by_arm["AlphaEdit-FixedSingleLayer"][fixed_layer_idx].add_(dw_a64)
        used_layers_by_arm["AlphaEdit-FixedSingleLayer"].add(fixed_layer_idx)
        dp_a = get_mlp_down_proj_linear(m_alpha, fixed_layer_idx)
        with torch.no_grad():
            dp_a.weight.add_(dw_a64.to(dp_a.weight.dtype))

        # 3. MEMIT-MultiLayerCovariance sequential live step
        m_mem = live_models["MEMIT-MultiLayerCovariance"]
        t_k_mm, p_k_mm, res_t_mm = _fast_extract_step(
            m_mem,
            s_start,
            s_end,
            m_win,
            edit_t,
            active_prot_ids,
            active_prot_mask,
            ch_obj.protect_all_nonpad_tokens,
        )
        dy_t_mm = compute_closed_form_target_residual_shifts(
            m_mem,
            res_t_mm,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ch_obj.target_margin,
        )
        share_mm = 1.0 / max(len(m_win), 1)
        for ell in m_win:
            dw_mm = ch_obj._solve_memit_woodbury_fp64(
                t_k_mm[ell].to(torch.float64),
                share_mm * dy_t_mm,
                p_k_mm[ell].to(torch.float64),
            )
            cum_fp64_by_arm["MEMIT-MultiLayerCovariance"][ell].add_(dw_mm)
            used_layers_by_arm["MEMIT-MultiLayerCovariance"].add(ell)
            dp_mm = get_mlp_down_proj_linear(m_mem, ell)
            with torch.no_grad():
                dp_mm.weight.add_(dw_mm.to(dp_mm.weight.dtype))

        # 4. ROME-SequentialRank1 sequential live step
        m_rome = live_models["ROME-SequentialRank1"]
        t_k_r, p_k_r, res_t_r = _fast_extract_step(
            m_rome,
            s_start,
            s_end,
            (fixed_layer_idx,),
            edit_t,
            active_prot_ids,
            active_prot_mask,
            ch_obj.protect_all_nonpad_tokens,
            layer1_untouched=l1_fixed_clean,
        )
        dy_t_r = compute_closed_form_target_residual_shifts(
            m_rome,
            res_t_r,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ch_obj.target_margin,
        )
        dw_r = ch_obj._solve_rome_sequential_rank1_fp64(
            t_k_r[fixed_layer_idx].to(torch.float64),
            dy_t_r,
            p_k_r[fixed_layer_idx].to(torch.float64),
        )
        cum_fp64_by_arm["ROME-SequentialRank1"][fixed_layer_idx].add_(dw_r)
        used_layers_by_arm["ROME-SequentialRank1"].add(fixed_layer_idx)
        dp_r = get_mlp_down_proj_linear(m_rome, fixed_layer_idx)
        with torch.no_grad():
            dp_r.weight.add_(dw_r.to(dp_r.weight.dtype))

        # 5. DualGram-JointRidge sequential live step
        m_dg = live_models["DualGram-JointRidge"]
        t_k_d, p_k_d, res_t_d = _fast_extract_step(
            m_dg,
            s_start,
            s_end,
            (fixed_layer_idx,),
            edit_t,
            active_prot_ids,
            active_prot_mask,
            ch_obj.protect_all_nonpad_tokens,
            layer1_untouched=l1_fixed_clean,
        )
        dy_t_d = compute_closed_form_target_residual_shifts(
            m_dg,
            res_t_d,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ch_obj.target_margin,
        )
        hp_d64 = p_k_d[fixed_layer_idx].to(torch.float64)
        zeros_d = torch.zeros(
            (hp_d64.shape[0], dy_t_d.shape[1]),
            dtype=torch.float64,
            device=hp_d64.device,
        )
        sol_d = solve_dual_gram_ridge_head(
            torch.cat([t_k_d[fixed_layer_idx].to(torch.float64), hp_d64], dim=0),
            torch.cat([dy_t_d, zeros_d], dim=0),
            base_feature_ridge=ch_obj.dual_gram_ridge,
            bias_ridge=1e12,
        )
        dw_d64 = sol_d.delta_weight.to(torch.float64)
        cum_fp64_by_arm["DualGram-JointRidge"][fixed_layer_idx].add_(dw_d64)
        used_layers_by_arm["DualGram-JointRidge"].add(fixed_layer_idx)
        dp_d = get_mlp_down_proj_linear(m_dg, fixed_layer_idx)
        with torch.no_grad():
            dp_d.weight.add_(dw_d64.to(dp_d.weight.dtype))

        # 6. Naive-UnprojectedLeastSquares sequential live step (unprojected!)
        m_nv = live_models["Naive-UnprojectedLeastSquares"]
        if (
            l1_fixed_clean
            and h1_prot_and_edits is not None
            and isinstance(m_nv, MiniatureCausalTransformerLM)
        ):
            h1_nv = h1_prot_and_edits[n_base_prot + s_start : n_base_prot + s_end]
            t_k_n, res_t_n = m_nv.forward_from_layer_k_last_token(
                h1_nv, 2, (fixed_layer_idx,)
            )
        elif h0_prot_and_edits is not None and isinstance(
            m_nv, MiniatureCausalTransformerLM
        ):
            h0_nv = h0_prot_and_edits[n_base_prot + s_start : n_base_prot + s_end]
            t_k_n, res_t_n = m_nv.forward_from_layer1_last_token(
                h0_nv, (fixed_layer_idx,)
            )
        else:
            t_k_n, res_t_n, _ = extract_last_token_keys_and_residual(
                m_nv,
                edit_t.input_ids,
                (fixed_layer_idx,),
                attention_mask=edit_t.attention_mask,
            )
        dy_t_n = compute_closed_form_target_residual_shifts(
            m_nv,
            res_t_n,
            edit_t.old_target_tokens,
            edit_t.new_target_tokens,
            target_margin=ch_obj.target_margin,
        )
        ht_n64 = t_k_n[fixed_layer_idx].to(torch.float64)
        g_nv = ht_n64 @ ht_n64.transpose(0, 1)
        eye_nv = torch.eye(ht_n64.shape[0], dtype=torch.float64, device=ht_n64.device)
        alpha_nv = torch.linalg.solve(g_nv + ch_obj.naive_ridge * eye_nv, dy_t_n)
        dw_nv = alpha_nv.transpose(0, 1) @ ht_n64
        cum_fp64_by_arm["Naive-UnprojectedLeastSquares"][fixed_layer_idx].add_(dw_nv)
        used_layers_by_arm["Naive-UnprojectedLeastSquares"].add(fixed_layer_idx)
        dp_nv = get_mlp_down_proj_linear(m_nv, fixed_layer_idx)
        with torch.no_grad():
            dp_nv.weight.add_(dw_nv.to(dp_nv.weight.dtype))

        if t_num in b_set:
            (
                opt_b,
                opt_p_ids_b,
                opt_p_mask_b,
                val_p_b,
                val_nbr_b,
                val_nbr_m_b,
            ) = _slice_dev_split_for_batch(dev_split, t_num)
            dy_b = canonical_delta_y_all[:t_num]
            y_b_denom = max(float(torch.linalg.norm(dy_b).item()), 1.0)
            base_res_b = base_all_edit_res[:t_num].to(torch.float64)
            n_prot_k = base_prot_keys[c_layers[0]].shape[0]
            shared_p_enc_sha = _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(dev_split.p_enc_input_ids),
                    "mask": _optional_tensor_sha256(dev_split.p_enc_attention_mask),
                }
            )
            shared_opt_prot_sha = _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(opt_p_ids_b),
                    "mask": _optional_tensor_sha256(opt_p_mask_b),
                }
            )
            shared_val_nbr_sha = _canonical_json_sha256(
                {
                    "ids": _tensor_sha256(val_nbr_b),
                    "mask": _optional_tensor_sha256(val_nbr_m_b),
                }
            )
            shared_ord_sha = opt_b.canonical_sha256()
            shared_fids = opt_b.effective_fact_ids()
            shared_val_para_sha = val_p_b.canonical_sha256()
            shared_dy_sha = _tensor_sha256(dy_b)
            shared_dy_shape = (dy_b.shape[0], dy_b.shape[1])
            shared_dy_dtype = str(dy_b.dtype)
            shared_payload_dict: dict[str, Any] = {
                "edit_protocol": "sequential_accumulated",
                "base_model_id": str(base_digests["base_model_id"]),
                "base_model_revision_sha": str(base_digests["base_model_revision_sha"]),
                "base_parameters_sha256": str(base_digests["all_parameters_sha256"]),
                "ordered_fact_records_sha256": shared_ord_sha,
                "fact_ids": shared_fids,
                "delta_y_opt_sha256": shared_dy_sha,
                "delta_y_opt_shape": shared_dy_shape,
                "delta_y_opt_dtype": shared_dy_dtype,
                "p_enc_sha256": shared_p_enc_sha,
                "p_opt_target_sha256": shared_ord_sha,
                "p_opt_protected_sha256": shared_opt_prot_sha,
                "p_val_paraphrase_sha256": shared_val_para_sha,
                "p_val_neighbor_sha256": shared_val_nbr_sha,
                "n_target_edits": opt_b.input_ids.shape[0],
                "n_protected_anchors": opt_p_ids_b.shape[0],
                "n_protected_keys": n_prot_k,
                "n_val_probes": val_p_b.input_ids.shape[0] + val_nbr_b.shape[0],
                "protect_all_nonpad_tokens": ed_obj.protect_all_nonpad_tokens,
                "p_val_folded_into_h_prot": False,
                "linalg_dtype": "torch.float64",
                "candidate_layers": c_layers,
                "touched_p_audit_sealed": False,
            }
            shared_full_sha = _compute_access_record_payload_sha256(shared_payload_dict)

            b_arts: dict[str, CompiledEditingArtifact] = {}
            for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
                snap_model = _clone_model_for_down_proj_edit(live_models[arm_name])
                cum_deltas64: dict[int, torch.Tensor] = {}
                shas: dict[int, str] = {}
                frobs: dict[int, float] = {}
                max_leak = 0.0
                for ell in sorted(used_layers_by_arm[arm_name]):
                    dw_cum = cum_fp64_by_arm[arm_name][ell].clone()
                    f_sq = float((dw_cum * dw_cum).sum().item())
                    if f_sq > 1e-24:
                        cum_deltas64[ell] = dw_cum
                        shas[ell] = _tensor_sha256(dw_cum)
                        frobs[ell] = f_sq
                        hp0 = base_prot_keys[ell].to(torch.float64)
                        leak_e = float(
                            torch.linalg.norm(hp0 @ dw_cum.transpose(0, 1)).item()
                        )
                        max_leak = max(max_leak, leak_e)

                pre_ed_prot_logits: torch.Tensor | None = None
                arm_l1_clean = 1 not in used_layers_by_arm[arm_name]
                if h0_prot_and_edits is not None and isinstance(
                    snap_model, MiniatureCausalTransformerLM
                ):
                    if arm_l1_clean and h1_prot_and_edits is not None:
                        _, r_joint_b = snap_model.forward_from_layer_k_last_token(
                            h1_prot_and_edits[: n_base_prot + t_num], 2, ()
                        )
                    else:
                        _, r_joint_b = snap_model.forward_from_layer1_last_token(
                            h0_prot_and_edits[: n_base_prot + t_num], ()
                        )
                    pre_ed_prot_logits = snap_model.logits_from_last_residual(
                        r_joint_b[:n_base_prot]
                    )
                    post_res_b = r_joint_b[n_base_prot:]
                else:
                    _, post_res_b, _ = extract_last_token_keys_and_residual(
                        snap_model,
                        opt_b.input_ids,
                        (),
                        attention_mask=opt_b.attention_mask,
                    )
                shift_b = post_res_b.to(torch.float64) - base_res_b
                act_res_b = float(torch.linalg.norm(dy_b - shift_b).item()) / y_b_denom

                drift_b = measure_three_protected_drift_metrics(
                    base_model=base_model,
                    edited_model=snap_model,
                    layer_deltas_fp64=cum_deltas64,
                    protected_input_ids=opt_p_ids_b,
                    protected_attention_mask=opt_p_mask_b,
                    protect_all_nonpad_tokens=ed_obj.protect_all_nonpad_tokens,
                    precomputed_base_keys=base_prot_keys,
                    precomputed_base_last_logits=base_prot_logits,
                    precomputed_edited_last_logits=pre_ed_prot_logits,
                )
                is_muat = arm_name == MUAT_BUILDER_ARM_NAME
                rec_b = EditingAccessAuditRecord(
                    arm_name=arm_name,
                    role="MUAT_BUILDER" if is_muat else "ADVERSARIAL_CHALLENGER",
                    full_payload_sha256=shared_full_sha,
                    **shared_payload_dict,
                )
                b_arts[arm_name] = CompiledEditingArtifact(
                    arm_name=arm_name,
                    edit_protocol="sequential_accumulated",
                    edited_model=snap_model,
                    layer_deltas_sha256=shas,
                    layer_frob_sq=frobs,
                    max_layer_weight_frob_sq=max(frobs.values()) if frobs else 0.0,
                    total_weight_frob_sq=sum(frobs.values()),
                    max_linear_protected_leakage=max_leak,
                    local_layer_protected_key_drift_fp64=(
                        drift_b.local_layer_protected_key_drift_fp64
                    ),
                    local_layer_protected_key_drift_deployed=(
                        drift_b.local_layer_protected_key_drift_deployed
                    ),
                    opt_protected_downstream_kl_deployed=(
                        drift_b.downstream_final_logit_protected_kl_deployed
                    ),
                    opt_protected_downstream_logit_max_abs_diff=(
                        drift_b.downstream_final_logit_max_abs_diff
                    ),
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
                )
            snapshots[t_num] = b_arts

    return snapshots


def verify_matched_access_fairness(
    muat_artifact: CompiledEditingArtifact,
    challenger_artifacts: Mapping[str, CompiledEditingArtifact],
    *,
    dev_split: FourRoleEditingSplit | None = None,
    sealed_guard: EditingSealedSplitAccessGuard | None = None,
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
    if dev_split is not None and sealed_guard is not None:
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

    recomputed_ref_sha = _compute_access_record_payload_sha256(asdict(ref))
    if recomputed_ref_sha != ref.full_payload_sha256:
        raise ValueError(
            "MUAT Builder access_record internal full_payload_sha256 tamper detected!"
        )

    checked_fields = (
        "edit_protocol",
        "base_model_id",
        "base_model_revision_sha",
        "base_parameters_sha256",
        "ordered_fact_records_sha256",
        "fact_ids",
        "delta_y_opt_sha256",
        "delta_y_opt_shape",
        "delta_y_opt_dtype",
        "p_enc_sha256",
        "p_opt_target_sha256",
        "p_opt_protected_sha256",
        "p_val_paraphrase_sha256",
        "p_val_neighbor_sha256",
        "n_target_edits",
        "n_protected_anchors",
        "n_protected_keys",
        "n_val_probes",
        "protect_all_nonpad_tokens",
        "p_val_folded_into_h_prot",
        "linalg_dtype",
        "candidate_layers",
        "full_payload_sha256",
    )

    for name, art in challenger_artifacts.items():
        rec = art.access_record
        if rec.touched_p_audit_sealed:
            raise ValueError(f"Challenger {name} touched P_audit_sealed!")
        if rec.p_val_folded_into_h_prot:
            raise ValueError(f"Challenger {name} folded P_val into H_prot!")
        if rec.linalg_dtype != "torch.float64":
            raise ValueError(f"Challenger {name} dtype {rec.linalg_dtype} != FP64!")
        rec_sha = _compute_access_record_payload_sha256(asdict(rec))
        if rec_sha != rec.full_payload_sha256:
            raise ValueError(
                f"Challenger {name} internal full_payload_sha256 tamper detected!"
            )
        for field_name in checked_fields:
            v_ref = getattr(ref, field_name)
            v_arm = getattr(rec, field_name)
            if v_arm != v_ref:
                raise ValueError(
                    f"Matched-access mismatch on {name}.{field_name}: "
                    f"{v_arm!r} != {v_ref!r}"
                )

    return {
        "arms_verified": [muat_artifact.arm_name, *sorted(challenger_artifacts)],
        "base_model_id": ref.base_model_id,
        "base_model_revision_sha": ref.base_model_revision_sha,
        "base_parameters_sha256": ref.base_parameters_sha256,
        "delta_y_opt_sha256": ref.delta_y_opt_sha256,
        "edit_protocol": ref.edit_protocol,
        "four_role_disjoint_verified_with_guard": four_role_ok,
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
        "zero_sealed_touches": True,
    }


def build_pre_eval_freeze_payload(
    artifacts: (
        Mapping[str, CompiledEditingArtifact]
        | Mapping[int, Mapping[str, CompiledEditingArtifact]]
    ),
    *,
    base_model: nn.Module | None = None,
    sealed_guard: EditingSealedSplitAccessGuard | None = None,
    evaluator_rollout_tokens: int = 8,
    evaluator_max_rollout_prompts: int = 4,
) -> dict[str, Any]:
    """Build deterministic pre-eval freeze manifest hashing LIVE realized weights.

    Supports either single-B `Mapping[arm_name, CompiledEditingArtifact]` or full
    scheduled `Mapping[B, Mapping[arm_name, CompiledEditingArtifact]]`.
    """
    if not artifacts:
        raise ValueError("artifacts cannot be empty")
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

    expected_six = set(ALL_SIX_MATCHED_ARM_NAMES)
    ephemeral_freeze_cache: dict[tuple[int, int, int, tuple[int, ...]], str] = {}
    base_live = (
        compute_live_model_weight_digests(
            base_model, _ephemeral_param_sha_cache=ephemeral_freeze_cache
        )
        if base_model is not None
        else None
    )

    realized_by_b: dict[str, Any] = {}
    fact_ids_by_b: dict[str, list[str]] = {}
    split_digests: dict[str, str] = {}

    for b_val in sorted(schedule_map):
        b_arts = schedule_map[b_val]
        if set(b_arts) != expected_six:
            raise ValueError(
                f"Freeze roster at B={b_val} must contain all 6 matched arms "
                f"{sorted(expected_six)}, got {sorted(b_arts)}"
            )
        muat_a = b_arts[MUAT_BUILDER_ARM_NAME]
        chal_a = {k: v for k, v in b_arts.items() if k != MUAT_BUILDER_ARM_NAME}
        verify_matched_access_fairness(muat_a, chal_a)

        ref_rec = muat_a.access_record
        if ref_rec.n_target_edits != b_val:
            raise ValueError(
                f"Schedule key B={b_val} != n_target_edits={ref_rec.n_target_edits}"
            )
        if base_live is not None and (
            ref_rec.base_parameters_sha256 != base_live["all_parameters_sha256"]
        ):
            raise ValueError(
                "Base model live weights differ from access_record base SHA-256"
            )

        fact_ids_by_b[str(b_val)] = list(ref_rec.fact_ids)
        split_digests = {
            "p_audit_sealed_sha256": (
                sealed_guard.sealed_bank_sha256
                if sealed_guard is not None
                else "unbound"
            ),
            "p_enc_sha256": ref_rec.p_enc_sha256,
            "p_opt_protected_sha256": ref_rec.p_opt_protected_sha256,
            "p_opt_target_max_b_sha256": ref_rec.p_opt_target_sha256,
            "p_val_neighbor_sha256": ref_rec.p_val_neighbor_sha256,
            "p_val_paraphrase_max_b_sha256": ref_rec.p_val_paraphrase_sha256,
        }

        arms_doc: dict[str, Any] = {}
        for arm_name in sorted(b_arts):
            art = b_arts[arm_name]
            live_w = compute_live_model_weight_digests(
                art.edited_model, _ephemeral_param_sha_cache=ephemeral_freeze_cache
            )
            if (
                base_live is not None
                and live_w["untouched_trunk_live_sha256"]
                != base_live["untouched_trunk_live_sha256"]
            ):
                raise RuntimeError(
                    f"Non-down_proj trunk mutation detected on ({arm_name}, B={b_val})!"
                )
            arms_doc[arm_name] = {
                "access_record": asdict(art.access_record),
                "actual_realized_solution_residual": round(
                    art.actual_realized_solution_residual, 12
                ),
                "down_proj_live_sha256": live_w["down_proj_live_sha256"],
                "edit_protocol": art.edit_protocol,
                "layer_deltas_sha256": {
                    str(k): v for k, v in sorted(art.layer_deltas_sha256.items())
                },
                "max_layer_weight_frob_sq": round(art.max_layer_weight_frob_sq, 10),
                "n_layers_edited": art.n_layers_edited,
                "regime": (
                    art.routing_decision.regime
                    if art.routing_decision is not None
                    else "FIXED_CHALLENGER_PROTOCOL"
                ),
                "total_weight_frob_sq": round(art.total_weight_frob_sq, 10),
                "untouched_trunk_live_sha256": live_w["untouched_trunk_live_sha256"],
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
        "schema_version": "muat_flagship2_pre_eval_freeze_v1_1",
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
) -> dict[str, Any]:
    """Held-out fact-block x crowding-stratum out-of-sample MRI predictive calibration.

    Evaluates n_fact_blocks * len(crowding_cosines) >= 24 independent cells split
    strictly across disjoint fact blocks (first half calibration_fit, second half
    calibration_held_out_test), fitting OLS strictly on calibration_fit and scoring
    true out-of-sample predictive R^2 and Spearman rho on calibration_held_out_test.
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

    fit_x: list[float] = []
    fit_y: list[float] = []
    test_x: list[float] = []
    test_y: list[float] = []
    fit_blocks_set: set[int] = set()
    test_blocks_set: set[int] = set()
    cells: list[dict[str, Any]] = []

    for blk_idx in range(n_fact_blocks):
        is_fit = blk_idx < n_fit_blocks
        if is_fit:
            fit_blocks_set.add(blk_idx)
        else:
            test_blocks_set.add(blk_idx)

        # Independent downstream nonlinear SwiGLU block + fact target per block
        w_gate = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.45
        w_up = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float64) * 0.45
        w_out = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float64) * 0.45
        delta_y = F.normalize(
            torch.randn((1, d_model), generator=gen, dtype=torch.float64), dim=-1
        ) * 2.0

        for strat_idx, c_base in enumerate(crowding_cosines):
            jitter = (
                float(torch.randn((1,), generator=gen, dtype=torch.float64).item())
                * 0.008
            )
            c_eff = min(max(c_base + jitter, 0.05), 0.985)
            qf, _ = torch.linalg.qr(
                torch.randn((d_ff, r_prot + 3), generator=gen, dtype=torch.float64)
            )
            qp = qf[:, :r_prot]
            un = qf[:, r_prot]
            s_val = math.sqrt(1.0 - c_eff * c_eff)
            h_tgt = (c_eff * qp[:, 0] + s_val * un).unsqueeze(0)

            basis = ImplicitNullspaceBasis.from_orthonormal_columns(qp)
            h_proj = basis.project_rows(h_tgt)
            h_norm_sq = float((h_tgt * h_tgt).sum().item())
            hp_norm_sq = float((h_proj * h_proj).sum().item())
            kappa_pred = h_norm_sq / max(hp_norm_sq, 1e-12)
            dw = (delta_y.transpose(0, 1) @ h_proj) / (hp_norm_sq + 1e-6)
            dw = basis.project_rows(dw)

            c_mix = F.normalize(
                torch.randn((n_nbr, r_prot), generator=gen, dtype=torch.float64),
                dim=-1,
            )
            orth_n = torch.randn((n_nbr, d_ff), generator=gen, dtype=torch.float64)
            orth_n = F.normalize(
                orth_n - (orth_n @ qp) @ qp.transpose(0, 1), dim=-1
            )
            h_nbr = (
                (c_mix @ qp.transpose(0, 1))
                + eps_perp * un.unsqueeze(0)
                + 0.04 * orth_n
            )
            lin_shift = h_nbr @ dw.transpose(0, 1)
            nl_out = lin_shift + (
                F.silu(lin_shift @ w_gate.transpose(0, 1))
                * (lin_shift @ w_up.transpose(0, 1))
            ) @ w_out.transpose(0, 1)
            # Squared nonlinear collateral ripple scales linearly with kappa_eff!
            collateral_sq_drift = float((nl_out * nl_out).sum(dim=-1).mean().item())

            if is_fit:
                fit_x.append(kappa_pred)
                fit_y.append(collateral_sq_drift)
            else:
                test_x.append(kappa_pred)
                test_y.append(collateral_sq_drift)

            cells.append(
                {
                    "collateral_sq_drift": collateral_sq_drift,
                    "crowding_cosine": c_eff,
                    "crowding_stratum_idx": strat_idx,
                    "fact_block_idx": blk_idx,
                    "pre_edit_kappa_eff": kappa_pred,
                    "split": (
                        "calibration_fit" if is_fit else "calibration_held_out_test"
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

    return {
        "calibration_role": "held_out_fact_block_predictive_calibration",
        "cells": cells,
        "fact_blocks_disjoint": len(fit_blocks_set & test_blocks_set) == 0,
        "fit_block_indices": sorted(fit_blocks_set),
        "fit_in_sample_r_squared": fit_r2,
        "fit_intercept": fit_intercept,
        "fit_slope": fit_slope,
        "held_out_block_indices": sorted(test_blocks_set),
        "n_fit_cells": len(fit_x),
        "n_held_out_cells": len(test_x),
        "n_total_cells": len(cells),
        "out_of_sample_pearson_r": oos_pearson,
        "out_of_sample_r_squared": oos_r2,
        "out_of_sample_rmse": oos_rmse,
        "out_of_sample_spearman_rho": oos_spearman,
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
    ) -> None:
        """Recompute live weights of EVERY (arm, B) model before sealed read."""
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
        if (
            p_sealed_bound != "unbound"
            and p_sealed_bound != sealed_guard.sealed_bank_sha256
        ):
            sealed_guard.record_unauthorized_attempt()
            raise RuntimeError(
                "SEALED_ADMISSION_DENIED: P_audit_sealed digest mismatch with freeze!"
            )

        ephemeral_verify_cache: dict[tuple[int, int, int, tuple[int, ...]], str] = {}
        base_live = compute_live_model_weight_digests(
            base_model, _ephemeral_param_sha_cache=ephemeral_verify_cache
        )
        base_bound = frozen_doc.get("base_model_binding")
        if base_bound is not None and (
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

        for b_val in expected_bs:
            b_key = str(b_val)
            b_arts = schedule_artifacts[b_val]
            if set(b_arts) != expected_arms:
                sealed_guard.record_unauthorized_attempt()
                raise RuntimeError(
                    f"SEALED_ADMISSION_DENIED: Missing/extra arms at B={b_val}: "
                    f"{sorted(b_arts)} != {sorted(expected_arms)}!"
                )
            expected_fids = list(frozen_doc["scheduled_fact_ids_by_b"][b_key])
            actual_fids = list(edited_facts_by_b[b_val].effective_fact_ids())
            if actual_fids != expected_fids:
                sealed_guard.record_unauthorized_attempt()
                raise RuntimeError(
                    f"SEALED_ADMISSION_DENIED: fact_ids mismatch at B={b_val}!"
                )

            frozen_arms = frozen_doc["realized_entries_by_b"][b_key]
            for arm_name in sorted(expected_arms):
                art = b_arts[arm_name]
                frozen_entry = frozen_arms[arm_name]
                live_dig = compute_live_model_weight_digests(
                    art.edited_model, _ephemeral_param_sha_cache=ephemeral_verify_cache
                )
                if (
                    live_dig["untouched_trunk_live_sha256"]
                    != frozen_entry["untouched_trunk_live_sha256"]
                ):
                    sealed_guard.record_unauthorized_attempt()
                    raise RuntimeError(
                        f"SEALED_ADMISSION_DENIED: Post-freeze trunk weight mutation "
                        f"detected on ({arm_name}, B={b_val})!"
                    )
                if (
                    live_dig["down_proj_live_sha256"]
                    != frozen_entry["down_proj_live_sha256"]
                ):
                    sealed_guard.record_unauthorized_attempt()
                    raise RuntimeError(
                        f"SEALED_ADMISSION_DENIED: Post-freeze down_proj live weight "
                        f"mutation/zeroing detected on ({arm_name}, B={b_val})!"
                    )

    @torch.no_grad()
    def evaluate_frozen_schedule(
        self,
        *,
        base_model: nn.Module,
        edited_facts_by_b: Mapping[int, EditingFactPromptSet],
        schedule_artifacts: Mapping[int, Mapping[str, CompiledEditingArtifact]],
        sealed_guard: EditingSealedSplitAccessGuard,
        expected_freeze_sha256: str,
    ) -> dict[int, dict[str, SealedEditingEvaluationReport]]:
        """Atomically verify all live weights & evaluate all (B, arm) states once."""
        self._verify_live_admission_before_sealed_read(
            base_model=base_model,
            edited_facts_by_b=edited_facts_by_b,
            schedule_artifacts=schedule_artifacts,
            sealed_guard=sealed_guard,
            expected_freeze_sha256=expected_freeze_sha256,
        )

        # Idempotent cached retry: if already consumed once and ALL live weights still
        # match 100%, return deep-copied cached result without re-opening sealed_bank!
        if sealed_guard.has_cached_evaluation(expected_freeze_sha256):
            cached = sealed_guard.get_cached_evaluation(expected_freeze_sha256)
            return cached  # type: ignore[no-any-return]

        sealed_bank = sealed_guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256=expected_freeze_sha256,
        )

        n_nbr = sealed_bank.hard_neighbors_input_ids.shape[0]
        cap_ids = sealed_bank.capability_anchors_input_ids
        locality_ids = torch.cat(
            [sealed_bank.hard_neighbors_input_ids, cap_ids],
            dim=0,
        )
        base_full = self._full_logits_deployed_to_fp64(base_model, locality_ids)
        base_loc_logits = base_full[:, -1, :]
        base_loc_top1 = torch.argmax(base_loc_logits, dim=-1)
        base_loc_logp = F.log_softmax(base_loc_logits, dim=-1)
        base_loc_p = torch.exp(base_loc_logp)
        base_nll = self._nll_from_full_logits(base_full[n_nbr:], cap_ids)

        all_reports: dict[int, dict[str, SealedEditingEvaluationReport]] = {}
        can_base_l0 = isinstance(base_model, MiniatureCausalTransformerLM)
        h0_nbr_cached: torch.Tensor | None = None
        h0_cap_cached: torch.Tensor | None = None
        h0_para_all_cached: torch.Tensor | None = None
        h1_nbr_cached: torch.Tensor | None = None
        h1_cap_cached: torch.Tensor | None = None
        h1_para_all_cached: torch.Tensor | None = None
        if (
            can_base_l0
            and sealed_bank.hard_neighbors_attention_mask is None
            and sealed_bank.capability_anchors_attention_mask is None
            and sealed_bank.paraphrases.attention_mask is None
        ):
            assert isinstance(base_model, MiniatureCausalTransformerLM)
            max_p_need = min(
                max(
                    edited_facts_by_b[bv].input_ids.shape[0]
                    for bv in schedule_artifacts
                ),
                sealed_bank.paraphrases.input_ids.shape[0],
            )
            h0_nbr_cached = base_model.forward_up_to_layer0(
                sealed_bank.hard_neighbors_input_ids
            )
            h0_cap_cached = base_model.forward_up_to_layer0(cap_ids)
            h0_para_all_cached = base_model.forward_up_to_layer0(
                sealed_bank.paraphrases.input_ids[:max_p_need]
            )
            if base_model.n_layers >= 3:
                h1_nbr_cached = base_model.forward_up_to_layer1(h0_nbr_cached)
                h1_cap_cached = base_model.forward_up_to_layer1(h0_cap_cached)
                h1_para_all_cached = base_model.forward_up_to_layer1(
                    h0_para_all_cached
                )

        for b_val in sorted(schedule_artifacts):
            edited_facts = edited_facts_by_b[b_val]
            b_eff = edited_facts.input_ids.shape[0]
            p_all = sealed_bank.paraphrases
            p_cnt = min(b_eff, p_all.input_ids.shape[0])
            sealed_para = p_all.slice_prefix(p_cnt)

            same_len = (
                edited_facts.input_ids.shape[1] == sealed_para.input_ids.shape[1]
                and edited_facts.input_ids.shape[1] == locality_ids.shape[1]
                and edited_facts.attention_mask is None
                and sealed_para.attention_mask is None
            )
            n_ed = edited_facts.input_ids.shape[0]
            n_sp = sealed_para.input_ids.shape[0]
            h0_ed_b: torch.Tensor | None = None
            h1_ed_b: torch.Tensor | None = None
            if (
                same_len
                and can_base_l0
                and h0_nbr_cached is not None
                and h0_cap_cached is not None
                and h0_para_all_cached is not None
            ):
                assert isinstance(base_model, MiniatureCausalTransformerLM)
                h0_ed_b = base_model.forward_up_to_layer0(edited_facts.input_ids)
                if base_model.n_layers >= 3:
                    h1_ed_b = base_model.forward_up_to_layer1(h0_ed_b)

            b_reports: dict[str, SealedEditingEvaluationReport] = {}
            for arm_name, art in schedule_artifacts[b_val].items():
                pre_cap_last: torch.Tensor | None = None
                use_fast_l0 = (
                    h0_ed_b is not None
                    and h0_para_all_cached is not None
                    and h0_nbr_cached is not None
                    and h0_cap_cached is not None
                    and isinstance(art.edited_model, MiniatureCausalTransformerLM)
                    and isinstance(base_model, MiniatureCausalTransformerLM)
                    and torch.equal(
                        get_mlp_down_proj_linear(art.edited_model, 0).weight,
                        get_mlp_down_proj_linear(base_model, 0).weight,
                    )
                )
                if use_fast_l0:
                    assert isinstance(art.edited_model, MiniatureCausalTransformerLM)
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
                        and torch.equal(
                            get_mlp_down_proj_linear(art.edited_model, 1).weight,
                            get_mlp_down_proj_linear(base_model, 1).weight,
                        )
                    )
                    if use_fast_l1:
                        assert h1_ed_b is not None
                        assert h1_para_all_cached is not None
                        assert h1_nbr_cached is not None
                        assert h1_cap_cached is not None
                        h1_last_cat = torch.cat(
                            [h1_ed_b, h1_para_all_cached[:n_sp], h1_nbr_cached],
                            dim=0,
                        )
                        _, res_last_cat = (
                            art.edited_model.forward_from_layer_k_last_token(
                                h1_last_cat, 2, ()
                            )
                        )
                        cap_full = art.edited_model.forward_full_logits_from_layer_k(
                            h1_cap_cached, 2
                        ).to(torch.float64)
                    else:
                        h0_last_cat = torch.cat(
                            [h0_ed_b, h0_para_all_cached[:n_sp], h0_nbr_cached],
                            dim=0,
                        )
                        _, res_last_cat = (
                            art.edited_model.forward_from_layer1_last_token(
                                h0_last_cat, ()
                            )
                        )
                        cap_full = art.edited_model.forward_full_logits_from_layer1(
                            h0_cap_cached
                        ).to(torch.float64)
                    logits_last_cat = art.edited_model.logits_from_last_residual(
                        res_last_cat
                    ).to(torch.float64)
                    ed_last = logits_last_cat[:n_ed]
                    es, es_pair, t_prob, prior_ret, step1_ret = (
                        self._score_from_last_logits_with_retention(
                            ed_last, edited_facts
                        )
                    )
                    ps, ps_pair, _ = self._score_from_last_logits(
                        logits_last_cat[n_ed : n_ed + n_sp], sealed_para
                    )
                    pre_cap_last = cap_full[:, -1, :]
                    ed_loc_logits = torch.cat(
                        [logits_last_cat[n_ed + n_sp :], pre_cap_last], dim=0
                    )
                    ed_nll = self._nll_from_full_logits(cap_full, cap_ids)
                elif same_len:
                    cat_eval = torch.cat(
                        [edited_facts.input_ids, sealed_para.input_ids, locality_ids],
                        dim=0,
                    )
                    full_cat = self._full_logits_deployed_to_fp64(
                        art.edited_model, cat_eval
                    )
                    ed_last = full_cat[:n_ed, -1, :]
                    es, es_pair, t_prob, prior_ret, step1_ret = (
                        self._score_from_last_logits_with_retention(
                            ed_last, edited_facts
                        )
                    )
                    ps, ps_pair, _ = self._score_from_last_logits(
                        full_cat[n_ed : n_ed + n_sp, -1, :], sealed_para
                    )
                    loc_full = full_cat[n_ed + n_sp :]
                    ed_loc_logits = loc_full[:, -1, :]
                    ed_nll = self._nll_from_full_logits(loc_full[n_nbr:], cap_ids)
                    pre_cap_last = ed_loc_logits[n_nbr:]
                else:
                    ed_last = self._last_logits_fp64(
                        art.edited_model,
                        edited_facts.input_ids,
                        edited_facts.attention_mask,
                    )
                    es, es_pair, t_prob, prior_ret, step1_ret = (
                        self._score_from_last_logits_with_retention(
                            ed_last, edited_facts
                        )
                    )
                    ps_last = self._last_logits_fp64(
                        art.edited_model,
                        sealed_para.input_ids,
                        sealed_para.attention_mask,
                    )
                    ps, ps_pair, _ = self._score_from_last_logits(ps_last, sealed_para)
                    ed_loc_logits = self._last_logits_fp64(
                        art.edited_model, locality_ids, None
                    )
                    ed_nll = self._sequence_nll_fp64(art.edited_model, cap_ids)

                ed_loc_top1 = torch.argmax(ed_loc_logits, dim=-1)
                ns = float(
                    (ed_loc_top1 == base_loc_top1).to(torch.float64).mean().item()
                )
                ed_loc_logp = F.log_softmax(ed_loc_logits, dim=-1)
                kl_per_row = (base_loc_p * (base_loc_logp - ed_loc_logp)).sum(dim=-1)
                prot_kl = max(0.0, float(kl_per_row.mean().item()))
                max_logit_diff = float(
                    (ed_loc_logits - base_loc_logits).abs().max().item()
                )

                s_edit = harmonic_editing_score(es, ps, ns)
                rep_rate, ent_bits = self._score_rollout_fluency(
                    art.edited_model, cap_ids, first_step_logits=pre_cap_last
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
                    n_layers_edited=art.n_layers_edited,
                    edit_efficacy_es=es,
                    efficacy_pairwise_rate=es_pair,
                    target_prob_mean=t_prob,
                    prior_edit_retention=prior_ret,
                    step1_edit_retention=step1_ret,
                    paraphrase_generalization_ps=ps,
                    paraphrase_pairwise_rate=ps_pair,
                    neighborhood_specificity_ns=ns,
                    protected_kl_nats=prot_kl,
                    local_layer_protected_key_drift_fp64=(
                        art.local_layer_protected_key_drift_fp64
                    ),
                    local_layer_protected_key_drift_deployed=(
                        art.local_layer_protected_key_drift_deployed
                    ),
                    downstream_final_logit_protected_kl_deployed=prot_kl,
                    downstream_final_logit_max_abs_diff=max_logit_diff,
                    harmonic_composite_s_edit=s_edit,
                    fluency_ngram_repetition_rate=rep_rate,
                    fluency_entropy_bits=ent_bits,
                    perplexity_drift_nats=ppl_drift,
                    max_layer_weight_frob_sq=art.max_layer_weight_frob_sq,
                    total_weight_frob_sq=art.total_weight_frob_sq,
                    actual_realized_solution_residual=(
                        art.actual_realized_solution_residual
                    ),
                )
            all_reports[b_val] = b_reports

        sealed_guard.store_cached_evaluation(expected_freeze_sha256, all_reports)
        return EditingSealedSplitAccessGuard._clone_eval_result_fast(all_reports)

    @torch.no_grad()
    def evaluate_frozen_artifacts(
        self,
        *,
        base_model: nn.Module,
        edited_facts: EditingFactPromptSet,
        artifacts: Mapping[str, CompiledEditingArtifact],
        sealed_guard: EditingSealedSplitAccessGuard,
        expected_freeze_sha256: str,
    ) -> dict[str, SealedEditingEvaluationReport]:
        """Single-B wrapper delegating through live-weight-verified schedule gate."""
        b_eff = edited_facts.input_ids.shape[0]
        sched_out = self.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b={b_eff: edited_facts},
            schedule_artifacts={b_eff: artifacts},
            sealed_guard=sealed_guard,
            expected_freeze_sha256=expected_freeze_sha256,
        )
        return sched_out[b_eff]

    def _full_logits_deployed_to_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = _forward_model_logits(model, input_ids, attention_mask)
        return logits.detach().to(torch.float64)

    def _last_logits_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        last_idx = resolve_last_nonpad_token_indices(input_ids, attention_mask)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        if isinstance(model, MiniatureCausalTransformerLM):
            res = model.forward_residual(input_ids, attention_mask=attention_mask)
            return (
                model.logits_from_last_residual(res[rows, last_idx, :])
                .detach()
                .to(torch.float64)
            )
        full = self._full_logits_deployed_to_fp64(model, input_ids, attention_mask)
        return full[rows, last_idx, :]

    def _score_from_last_logits(
        self,
        logits: torch.Tensor,
        facts: EditingFactPromptSet,
    ) -> tuple[float, float, float]:
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(logits, dim=-1)
        y_new = facts.new_target_tokens
        y_old = facts.old_target_tokens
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
    ) -> tuple[float, float, float, float, float]:
        top1_ok, pair_ok, p_new = self._score_from_last_logits(logits, facts)
        preds = torch.argmax(logits, dim=-1)
        correct = (preds == facts.new_target_tokens).to(torch.float64)
        step1_ret = float(correct[0].item())
        if correct.shape[0] <= 1:
            prior_ret = step1_ret
        else:
            prior_ret = float(correct[:-1].mean().item())
        return top1_ok, pair_ok, p_new, prior_ret, step1_ret

    def _nll_from_full_logits(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> float:
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_targets = input_ids[:, 1:].reshape(-1)
        return float(F.cross_entropy(shift_logits, shift_targets).item())

    def _sequence_nll_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
    ) -> float:
        logits = self._full_logits_deployed_to_fp64(model, input_ids)
        return self._nll_from_full_logits(logits, input_ids)

    def _score_rollout_fluency(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        *,
        first_step_logits: torch.Tensor | None = None,
    ) -> tuple[float, float]:
        n_take = min(self.max_rollout_prompts, prompt_ids.shape[0])
        cur = prompt_ids[:n_take].clone()
        max_len = getattr(model, "max_seq_len", cur.shape[1] + self.rollout_tokens)
        steps = max(2, min(self.rollout_tokens, max_len - cur.shape[1]))
        gen_tokens: list[torch.Tensor] = []
        step_entropies: list[float] = []
        for step_idx in range(steps):
            if step_idx == 0 and first_step_logits is not None:
                logits = first_step_logits[:n_take]
            else:
                logits = self._last_logits_fp64(model, cur)
            logp = F.log_softmax(logits, dim=-1)
            probs = torch.exp(logp)
            ent_nats = -(probs * logp).sum(dim=-1).mean()
            step_entropies.append(float(ent_nats.item()) / math.log(2.0))
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            gen_tokens.append(nxt)
            cur = torch.cat([cur, nxt], dim=1)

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
    """Compute exact 5-component 1B-8B peak working memory table (0 model clones).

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
                "fits_l4_24gib": total_mib < (22.5 * 1024.0),
                "fits_l40s_48gib": total_mib < (45.0 * 1024.0),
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
    gen = torch.Generator(device="cpu").manual_seed(seed)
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

    # 2. Serial 0-clone in-place compilation, evaluation, & clean delta restoration
    tgt_ids = right_pad_ids[:3]
    tgt_mask = right_pad_mask[:3]
    prot_ids = right_pad_ids[3:7]
    prot_mask = right_pad_mask[3:7]
    loc_ids = right_pad_ids[7:]
    loc_mask = right_pad_mask[7:]

    t_keys, t_res, t_logits_pre = extract_last_token_keys_and_residual(
        hf_model,
        tgt_ids,
        cand_layers,
        attention_mask=tgt_mask,
        microbatch_size=microbatch_size,
    )
    p_keys, _, _ = extract_last_token_keys_and_residual(
        hf_model,
        prot_ids,
        cand_layers,
        attention_mask=prot_mask,
        microbatch_size=microbatch_size,
    )
    _, _, base_loc_logits = extract_last_token_keys_and_residual(
        hf_model,
        loc_ids,
        (),
        attention_mask=loc_mask,
        microbatch_size=microbatch_size,
    )

    old_toks = torch.argmax(t_logits_pre, dim=-1)
    new_toks = (old_toks + 17) % qwen_cfg.vocab_size
    delta_r = compute_closed_form_target_residual_shifts(
        hf_model, t_res, old_toks, new_toks, target_margin=10.0
    )

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3)
    sol_routed = solve_routed_nullspace_linear_system(
        router,
        {ell: (t_keys[ell], p_keys[ell]) for ell in cand_layers},
        delta_r,
        ridge=1e-2,
    )
    basis_fix = ImplicitNullspaceBasis.from_protected_features(p_keys[2])
    sol_alpha = solve_implicit_nullspace_update(
        t_keys[2].to(torch.float64),
        delta_r,
        basis_fix,
        ridge=1e-2,
        compute_lora_factors=False,
    )
    ht_nv = t_keys[2].to(torch.float64)
    dw_nv = (
        torch.linalg.solve(
            ht_nv @ ht_nv.transpose(0, 1)
            + 1e-4
            * torch.eye(ht_nv.shape[0], dtype=torch.float64, device=ht_nv.device),
            delta_r
            + 0.01 * torch.randn(delta_r.shape, generator=gen, dtype=torch.float64),
        ).transpose(0, 1)
        @ ht_nv
    )

    arm_deltas: dict[str, dict[int, torch.Tensor]] = {
        MUAT_BUILDER_ARM_NAME: sol_routed.layer_deltas,
        "AlphaEdit-FixedSingleLayer": {2: sol_alpha.delta_weight},
        "Naive-UnprojectedLeastSquares": {2: dw_nv},
    }

    serial_arm_metrics: dict[str, dict[str, float]] = {}
    max_restore_err = 0.0
    for arm_name, deltas_map in arm_deltas.items():
        try:
            for ell, dw in deltas_map.items():
                dp = get_mlp_down_proj_linear(hf_model, ell)
                dp.weight.add_(dw.to(dp.weight.dtype))
            drift_s = measure_three_protected_drift_metrics(
                base_model=hf_model,  # precomputed base keys/logits passed below!
                edited_model=hf_model,
                layer_deltas_fp64={
                    ell: dw.to(torch.float64) for ell, dw in deltas_map.items()
                },
                protected_input_ids=loc_ids,
                protected_attention_mask=loc_mask,
                microbatch_size=microbatch_size,
                precomputed_base_keys={
                    ell: p_keys[ell] for ell in deltas_map
                },
                precomputed_base_last_logits=base_loc_logits,
            )
            # Recompute true local FP64 drift on p_keys against clean dw64
            loc_fp64 = max(
                float(
                    torch.linalg.norm(
                        p_keys[ell].to(torch.float64)
                        @ dw.to(torch.float64).transpose(0, 1)
                    ).item()
                )
                for ell, dw in deltas_map.items()
            )
            _, _, post_t_logits = extract_last_token_keys_and_residual(
                hf_model,
                tgt_ids,
                (),
                attention_mask=tgt_mask,
                microbatch_size=microbatch_size,
            )
            es_val = float(
                (torch.argmax(post_t_logits, dim=-1) == new_toks)
                .to(torch.float64)
                .mean()
                .item()
            )
            serial_arm_metrics[arm_name] = {
                "downstream_locality_kl": (
                    drift_s.downstream_final_logit_protected_kl_deployed
                ),
                "edit_efficacy_es": es_val,
                "opt_protected_local_fp64_drift": loc_fp64,
            }
        finally:
            for ell, clean_w in clean_backups.items():
                dp = get_mlp_down_proj_linear(hf_model, ell)
                dp.weight.copy_(clean_w)

        for ell, clean_w in clean_backups.items():
            cur_w = get_mlp_down_proj_linear(hf_model, ell).weight
            err = float((cur_w - clean_w).abs().max().item())
            max_restore_err = max(max_restore_err, err)
            if not torch.equal(cur_w, clean_w):
                raise AssertionError(f"Non-exact weight restore at layer {ell}!")

    final_ptrs = {name: p.data_ptr() for name, p in hf_model.named_parameters()}
    if initial_ptrs != final_ptrs or deepcopy_attempts != 0:
        raise AssertionError("Parameter pointer shift or deepcopy detected!")

    mem_table = compute_1b_8b_five_component_memory_table(roster_specs)
    for row in mem_table:
        sum5 = (
            row["base_bf16_weights_mib"]
            + row["all_candidate_v_prot_bases_mib"]
            + row["clean_slice_backup_mib"]
            + row["microbatch_activations_and_152k_fp32_logits_mib"]
            + row["dual_gram_fp64_workspace_mib"]
        )
        if abs(sum5 - row["total_peak_working_memory_mib"]) > 0.01:
            raise AssertionError(f"5-component sum mismatch in {row['repo_id']}")

    return {
        "architecture_class": type(hf_model).__name__,
        "bit_exact_clean_restore_verified": max_restore_err == 0.0,
        "five_component_1b_8b_memory_table": mem_table,
        "full_model_clones_allocated": deepcopy_attempts,
        "max_microbatch_vs_fullbatch_abs_diff": mb_max_diff,
        "max_padding_invariance_abs_diff": pad_max_diff,
        "max_restore_abs_err": max_restore_err,
        "microbatch_size_tested": microbatch_size,
        "parameter_data_ptrs_unchanged": initial_ptrs == final_ptrs,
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
        tree = ast.parse(src, filename=str(p_path))
        parsed_trees_by_sha[file_sha] = (src, tree)
        hit_lines = _hit_lines_for_regex(src, _BANNED_IDENT_RE)
        if hit_lines:
            for stmt in tree.body:
                s_lo = _stmt_start_lineno(stmt)
                s_hi = getattr(stmt, "end_lineno", s_lo) or s_lo
                if not any(s_lo <= ln <= s_hi for ln in hit_lines):
                    continue
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Attribute) and node.attr in banned_set:
                        raise RuntimeError(
                            f"Banned HuggingFace upload attribute '{node.attr}' "
                            f"in {p_path}!"
                        )
                    if isinstance(node, ast.Name) and node.id in banned_set:
                        raise RuntimeError(
                            f"Banned HuggingFace upload identifier '{node.id}' "
                            f"in {p_path}!"
                        )
                    if isinstance(node, ast.alias) and (
                        node.name in banned_set
                        or (node.asname and node.asname in banned_set)
                    ):
                        raise RuntimeError(
                            f"Banned HuggingFace upload import '{node.name}' "
                            f"in {p_path}!"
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
        qf, _ = torch.linalg.qr(
            torch.randn((d_ff, r_prot), generator=gen, dtype=torch.float64)
        )
        weights = F.normalize(
            torch.randn((2, r_prot), generator=gen, dtype=torch.float64), dim=-1
        )
        h_t = weights @ qf.transpose(0, 1)
        layer_features[ell] = (h_t, qf.transpose(0, 1))

    delta_y = torch.randn((2, d_model), generator=gen, dtype=torch.float64)
    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    decision = router.route(layer_features, delta_y)

    # Counterexample 1C: finite ill-conditioned (norm=2000) -> Regime 3B when cap=500
    h_1c = torch.tensor([[1.0, 0.0005]], dtype=torch.float64)
    p_1c = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y_1c = torch.tensor([[1.0]], dtype=torch.float64)
    router_cap = SpectralMRINullspaceRouter(tau_crowd=4.0, policy_max_min_norm=500.0)
    dec_3b = router_cap.route({0: (h_1c, p_1c)}, y_1c)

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
        and all_finite
    )
    if not passed:
        raise AssertionError(f"F5 failed: 3A={decision}, 3B={dec_3b}")
    return {
        "abstained": decision.abstained,
        "all_diagnostics_finite": all_finite,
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
    model, dev_split, guard = build_synthetic_factual_mini_world(max_edits=8)
    iso = verify_editing_four_role_isolation(dev_split, guard)

    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    cand_layers = (1, 2, 3)

    muat_art = editor.compile_edits(model, dev_split, cand_layers, num_edits_b=8)
    chal_arts = challengers.compile_all_challengers(
        model, dev_split, cand_layers, fixed_layer_idx=2, num_edits_b=8
    )
    fairness = verify_matched_access_fairness(
        muat_art, chal_arts, dev_split=dev_split, sealed_guard=guard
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

    freeze_sha = guard.seal_pre_eval_freeze_manifest({"arms": {"dummy": 1}})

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
    )

    if sealed_guard.authorized_sealed_looks != 0:
        raise AssertionError("Sealed bank touched prior to freeze!")

    freeze_doc = build_pre_eval_freeze_payload(
        schedule_arts,
        base_model=base_model,
        sealed_guard=sealed_guard,
        evaluator_rollout_tokens=evaluator.rollout_tokens,
        evaluator_max_rollout_prompts=evaluator.max_rollout_prompts,
    )
    freeze_sha = sealed_guard.seal_pre_eval_freeze_manifest(freeze_doc)

    facts_by_b = {b_cnt: dev_split.p_opt_edits.slice_prefix(b_cnt) for b_cnt in b_list}
    eval_by_b = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_by_b,
        schedule_artifacts=schedule_arts,
        sealed_guard=sealed_guard,
        expected_freeze_sha256=freeze_sha,
    )
    if sealed_guard.authorized_sealed_looks != 1:
        raise AssertionError(
            f"Expected exactly 1 atomic sealed look, got "
            f"{sealed_guard.authorized_sealed_looks}"
        )

    curve_rows: list[dict[str, Any]] = []
    all_six_arm_rows: list[dict[str, Any]] = []
    pareto_by_b: dict[str, list[str]] = {}
    single_layer_kappas: list[float] = []
    single_layer_kls: list[float] = []

    for b_cnt in b_list:
        b_reps = eval_by_b[b_cnt]
        frontier = compute_pareto_frontier_arms(b_reps)
        pareto_by_b[str(b_cnt)] = frontier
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
                    "n_layers_edited": rep.n_layers_edited,
                    "neighborhood_specificity_ns": rep.neighborhood_specificity_ns,
                    "num_edits_b": b_cnt,
                    "paraphrase_generalization_ps": rep.paraphrase_generalization_ps,
                    "pareto_optimal_es_vs_kl": arm_name in frontier_set,
                    "prior_edit_retention": rep.prior_edit_retention,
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
                "muat_prior_retention": muat_r.prior_edit_retention,
                "muat_ps": muat_r.paraphrase_generalization_ps,
                "muat_regime": muat_r.regime,
                "muat_s_edit": muat_r.harmonic_composite_s_edit,
                "naive_kl": naive_r.protected_kl_nats,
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
        JsonBoundColumn("PriorRet", "prior_edit_retention", "{:.3f}"),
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

    passed = (
        cell_parity["rows_verified"] == len(b_list) * len(ALL_SIX_MATCHED_ARM_NAMES)
        and sealed_guard.authorized_sealed_looks == 1
        and curve_rows[0]["muat_s_edit"] >= 0.80
        and all(r["muat_kl"] <= r["naive_kl"] + 1e-9 for r in curve_rows)
        and held_out_predictive_cal["n_total_cells"] >= 24
        and held_out_predictive_cal["fact_blocks_disjoint"] is True
        and held_out_predictive_cal["out_of_sample_r_squared"] > 0.70
        and held_out_predictive_cal["out_of_sample_spearman_rho"] > 0.80
    )
    if not passed:
        raise AssertionError(
            f"F8 failed: rows={curve_rows}, oos={held_out_predictive_cal}"
        )
    return {
        "all_six_arm_endpoint_rows": all_six_arm_rows,
        "authorized_sealed_looks": sealed_guard.authorized_sealed_looks,
        "cell_parity": cell_parity,
        "curve_rows": curve_rows,
        "descriptive_curve_summary": descriptive_curve_cal,
        "edit_protocol": "sequential_accumulated",
        "elapsed_sec": time.perf_counter() - t0,
        "freeze_manifest_sha256": freeze_sha,
        "held_out_mri_predictive_calibration": held_out_predictive_cal,
        "markdown_table": md_six_arm_table,
        "pareto_frontier_es_vs_kl_by_b": pareto_by_b,
        "passed": passed,
    }


def run_all_flagship2_subsecond_falsifiers(
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute F1..F8 red-team falsifiers and enforce < 1.0s total wall-clock cap."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        t0 = time.perf_counter()
        f1 = run_f1_norm_amplification_falsifier()
        f2 = run_f2_implicit_parity_and_8b_memory_falsifier()
        f3 = run_f3_crowded_multilayer_routing_falsifier()
        f4 = run_f4_uncrowded_single_layer_falsifier()
        f5 = run_f5_hard_impossibility_abstention_falsifier()
        f6 = run_f6_matched_access_challenger_fairness_falsifier()
        f7 = run_f7_sealed_guard_and_ast_falsifier(repo_root=repo_root)
        f8 = run_f8_sequential_batch_capacity_falsifier(batch_sizes=(1, 8, 32, 64))
        total_sec = time.perf_counter() - t0
    finally:
        torch.set_num_threads(prev_threads)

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
        raise RuntimeError(
            f"F1..F8 suite failed or exceeded 1.0s: passed={all_passed}, "
            f"total_sec={total_sec:.4f}s"
        )
    return {
        "all_passed": all_passed,
        "falsifiers": results,
        "subsecond_contract_met": subsecond_ok,
        "total_elapsed_sec": total_sec,
    }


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
    "MUAT_BUILDER_ARM_NAME",
    "POLICY_ILL_CONDITIONED_TAG",
    "ROUTER_LINEARIZED_MODEL_SCOPE",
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
    "PEncLayerSensingReport",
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
    "extract_last_token_keys_and_residual",
    "get_final_norm_and_lm_head",
    "get_mlp_down_proj_linear",
    "get_model_num_layers",
    "harmonic_editing_score",
    "measure_three_protected_drift_metrics",
    "resolve_last_nonpad_token_indices",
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
    "score_compiled_model_on_p_val",
    "solve_implicit_nullspace_update",
    "solve_joint_multilayer_nullspace_update",
    "solve_routed_nullspace_linear_system",
    "theoretical_nullspace_norm_amplification",
    "verify_ast_gpu_gates_and_zero_hf_uploads",
    "verify_editing_four_role_isolation",
    "verify_matched_access_fairness",
]
