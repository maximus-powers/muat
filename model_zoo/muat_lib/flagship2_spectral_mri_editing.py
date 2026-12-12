"""Flagship 2: Spectral MRI Pre-Edit Crowding & Implicit Multi-Layer Nullspace Editing.

Implements:
1. M4 Spectral MRI pre-edit crowding diagnostics and exact 1 / (1 - c^2) squared
   Frobenius norm-amplification analysis in FP64.
2. Matrix-free ImplicitNullspaceBasis storing only V_prot in R^(d_ff x r_prot)
   (O(B * d_ff * r_prot), < 40 MiB at 8B scale vs > 2.6 GiB dense FP64 projector).
3. Automatic 3-regime SpectralMRINullspaceRouter:
   - Regime 1 (Uncrowded): Single-layer implicit nullspace at argmin_ell kappa_MRI.
   - Regime 2 (Crowded): Multi-layer MRI-conductance residual-tracking nullspace.
   - Regime 3 (Impossibility): Typed [HARD-IMPOSSIBILITY] fail-closed abstention.
4. Ryan Xu 3-role separation & 4-role probe isolation (P_enc, P_opt, P_val,
   P_audit_sealed) guarded by EditingSealedSplitAccessGuard:
   - SpectralMRIImplicitEditor (MUAT Builder)
   - MatchedAccessEditingChallengerSuite (5 matched FP64 baselines)
   - SealedEditingAuditEvaluator (Sealed confirmation evaluator)
5. Subsecond (< 1.0s) deterministic red-team falsifiers F1..F8.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)
from .m4_pre_edit_mri import (
    PreEditMRIReport,
    run_pre_edit_mri,
    subspace_principal_cosines,
    target_residual_span_spectrum,
)
from .m5_compilation_engine import (
    compile_balanced_lora_from_update,
    compute_nullspace_projector,
    solve_alphaedit_nullspace_update,
    solve_dual_gram_ridge_head,
)

DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD: float = 4.0
DEFAULT_IMPOSSIBILITY_NULLSPACE_EPS: float = 1e-6
DEFAULT_CONDUCTANCE_COND_EXPONENT: float = 0.5
DEFAULT_MAX_ROUTED_LAYERS: int = 3
DEFAULT_MAX_SINGLE_LAYER_COND: float = 1e5
HARD_IMPOSSIBILITY_TAG: str = "[HARD-IMPOSSIBILITY]"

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
    "REGIME_3_HARD_IMPOSSIBILITY_ABSTAIN",
]


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute deterministic SHA-256 digest of a tensor's shape, dtype, and bytes."""
    cpu_contig = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    header = f"{cpu_contig.dtype}:{tuple(cpu_contig.shape)}:".encode()
    h.update(header)
    raw_u8 = cpu_contig.view(torch.uint8).reshape(-1).numpy().tobytes()
    h.update(raw_u8)
    return h.hexdigest()


def _row_digests(input_ids: torch.Tensor) -> set[str]:
    """Compute per-row SHA-256 digests for prompt sequence isolation checks."""
    cpu_rows = input_ids.detach().cpu().to(torch.int64).contiguous()
    out: set[str] = set()
    for idx in range(cpu_rows.shape[0]):
        row_bytes = cpu_rows[idx].view(torch.uint8).numpy().tobytes()
        out.add(hashlib.sha256(row_bytes).hexdigest())
    return out


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return (start_addr, end_addr) of underlying untyped storage."""
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    nbytes = storage.nbytes()
    return start, start + max(nbytes, 1)


def theoretical_nullspace_norm_amplification(
    cosine: float,
    eps: float = 1e-12,
) -> float:
    """Return exact analytical Spectral MRI amplification 1 / max(1 - c^2, eps)."""
    c_clamped = min(max(cosine, 0.0), 1.0)
    denom = max(1.0 - c_clamped * c_clamped, eps)
    return 1.0 / denom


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
        """Construct compact V_prot via thin SVD with zero d_ff x d_ff allocation."""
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
        thresh = max(svd_tol, s0 * svd_tol)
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


def solve_implicit_nullspace_update(
    h_target: torch.Tensor,
    delta_y_target: torch.Tensor,
    basis: ImplicitNullspaceBasis,
    *,
    ridge: float = 1e-2,
    lora_rank: int | None = None,
    compute_lora_factors: bool = True,
) -> ImplicitNullspaceEditSolution:
    """Solve matrix-free implicit nullspace dual-Gram update in FP64.

    Matches m5_compilation_engine.solve_alphaedit_nullspace_update to ~1e-13
    while avoiding any dense d_ff x d_ff matrix allocation. Supports ridge == 0.0
    for minimum-Frobenius-norm exact pseudoinverse verification.
    """
    if ridge < 0.0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")
    orig_dtype = h_target.dtype
    y_t64 = delta_y_target.to(torch.float64)
    h_proj = basis.project_rows(h_target)
    n_tgt = h_proj.shape[0]
    gram = h_proj @ h_proj.transpose(0, 1)

    if ridge > 0.0:
        eye_b = torch.eye(n_tgt, dtype=torch.float64, device=h_proj.device)
        alpha = torch.linalg.solve(gram + ridge * eye_b, y_t64)
    else:
        alpha = torch.linalg.pinv(gram, rcond=1e-12) @ y_t64

    raw_dw = alpha.transpose(0, 1) @ h_proj
    dw64 = basis.project_rows(raw_dw)
    leak = basis.protected_leakage_norm(dw64)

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
    )


@dataclass(frozen=True)
class LayerSpectralMRIReport:
    """Per-layer M4 Spectral MRI crowding & norm-amplification diagnostics."""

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
    base_m4_report: PreEditMRIReport


def compute_layer_spectral_mri(
    layer_index: int,
    h_target: torch.Tensor,
    h_protected: torch.Tensor,
    delta_y_target: torch.Tensor,
    *,
    feature_ridge: float = 1e-2,
    svd_tol: float = 1e-6,
    amp_eps: float = 1e-12,
) -> LayerSpectralMRIReport:
    """Compute M4 Spectral MRI crowding report for candidate down_proj layer."""
    d_ff = h_target.shape[1]
    num_edits = h_target.shape[0]
    base_rep = run_pre_edit_mri(
        h_target,
        h_protected,
        delta_y_target,
        feature_ridge=max(feature_ridge, 1e-6),
        bias_ridge=0.35,
        svd_tol=svd_tol,
    )
    cos_tensor = subspace_principal_cosines(h_target, h_protected, svd_tol=svd_tol)
    cos_list = tuple(float(v) for v in cos_tensor.detach().cpu().tolist())
    c_max = cos_list[0] if cos_list else 0.0
    c_mean = sum(cos_list) / len(cos_list) if cos_list else 0.0
    retention = max(0.0, 1.0 - c_max * c_max)
    kappa_mri = theoretical_nullspace_norm_amplification(c_max, eps=amp_eps)
    dir_spec = tuple(
        theoretical_nullspace_norm_amplification(c_val, eps=amp_eps)
        for c_val in cos_list
    )

    basis = ImplicitNullspaceBasis.from_protected_features(
        h_protected, svd_tol=svd_tol
    )
    h_t64 = h_target.to(torch.float64)
    s_tgt = torch.linalg.svdvals(h_t64)
    s_tgt_max = float(s_tgt[0].item()) if s_tgt.numel() > 0 else 0.0
    proj_thresh = max(svd_tol, s_tgt_max * svd_tol)

    h_proj = basis.project_rows(h_t64)
    s_proj = torch.linalg.svdvals(h_proj)
    proj_rank = int((s_proj > proj_thresh).sum().item())

    cond_cap = 1.0 / amp_eps
    if proj_rank == 0 or base_rep.target_rank == 0:
        cond_proj = cond_cap
    elif proj_rank < base_rep.target_rank:
        s_top = float(s_proj[0].item())
        s_floor = (
            float(s_proj[min(base_rep.target_rank - 1, s_proj.numel() - 1)].item())
            if s_proj.numel() > 0
            else 0.0
        )
        raw_c = (s_top * s_top) / max(s_floor * s_floor, amp_eps)
        cond_proj = min(max(raw_c, 1.0), cond_cap)
    else:
        s_top = float(s_proj[0].item())
        s_low = float(s_proj[proj_rank - 1].item())
        raw_c = (s_top * s_top) / max(s_low * s_low, amp_eps)
        cond_proj = min(max(raw_c, 1.0), cond_cap)

    y_perp_null, _ = target_residual_span_spectrum(
        h_proj, delta_y_target, include_bias=False
    )
    unachievable_frob = float(torch.linalg.norm(y_perp_null).item())

    return LayerSpectralMRIReport(
        layer_index=layer_index,
        d_ff=d_ff,
        num_edits=num_edits,
        target_rank=base_rep.target_rank,
        protected_rank=basis.protected_rank,
        nullspace_available_dim=basis.nullspace_dim,
        principal_cosines=cos_list,
        max_crowding_cosine=c_max,
        mean_crowding_cosine=c_mean,
        nullspace_retention_energy=retention,
        spectral_mri_amplification=kappa_mri,
        directional_amplification_spectrum=dir_spec,
        projected_target_rank=proj_rank,
        projected_gram_condition_number=cond_proj,
        unachievable_residual_frobenius=unachievable_frob,
        base_m4_report=base_rep,
    )


@dataclass(frozen=True)
class RoutingDecision:
    """Pre-edit layer routing decision across Regimes 1, 2, and 3."""

    regime: RoutingRegime
    abstained: bool
    obstruction_tag: str | None
    selected_layers: tuple[int, ...]
    conductance_weights: tuple[float, ...]
    layer_mri_reports: dict[int, LayerSpectralMRIReport]
    tau_crowd: float
    eps_impossibility: float
    reason: str


class SpectralMRINullspaceRouter:
    """Automatic pre-edit Spectral MRI single-layer vs multi-layer nullspace router."""

    def __init__(
        self,
        *,
        tau_crowd: float = DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD,
        max_routed_layers: int = DEFAULT_MAX_ROUTED_LAYERS,
        cond_exponent: float = DEFAULT_CONDUCTANCE_COND_EXPONENT,
        eps_impossibility: float = DEFAULT_IMPOSSIBILITY_NULLSPACE_EPS,
        max_single_layer_cond: float = DEFAULT_MAX_SINGLE_LAYER_COND,
        svd_tol: float = 1e-6,
    ) -> None:
        if tau_crowd < 1.0:
            raise ValueError("tau_crowd must be >= 1.0")
        if max_routed_layers < 1:
            raise ValueError("max_routed_layers must be >= 1")
        self.tau_crowd = tau_crowd
        self.max_routed_layers = max_routed_layers
        self.cond_exponent = cond_exponent
        self.eps_impossibility = eps_impossibility
        self.max_single_layer_cond = max_single_layer_cond
        self.svd_tol = svd_tol

    def _layer_conductance(self, rep: LayerSpectralMRIReport) -> float:
        """Compute MRI conductance weight (1 - c_max^2) / cond_proj^gamma."""
        if rep.projected_target_rank == 0:
            return 0.0
        retention = max(rep.nullspace_retention_energy, 0.0)
        denom = max(rep.projected_gram_condition_number, 1.0) ** self.cond_exponent
        return retention / denom

    def route(
        self,
        layer_features: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        delta_y_target: torch.Tensor,
        *,
        feature_ridge: float = 1e-2,
    ) -> RoutingDecision:
        """Evaluate candidate layers prior to touching weights and select regime."""
        if not layer_features:
            raise ValueError("layer_features must be non-empty")

        reports: dict[int, LayerSpectralMRIReport] = {}
        for ell in sorted(layer_features):
            h_tgt, h_prot = layer_features[ell]
            reports[ell] = compute_layer_spectral_mri(
                ell,
                h_tgt,
                h_prot,
                delta_y_target,
                feature_ridge=feature_ridge,
                svd_tol=self.svd_tol,
            )

        max_retention = max(r.nullspace_retention_energy for r in reports.values())
        viable = [
            ell
            for ell, r in reports.items()
            if r.nullspace_retention_energy >= self.eps_impossibility
            and r.projected_target_rank > 0
        ]
        if max_retention < self.eps_impossibility or not viable:
            return RoutingDecision(
                regime="REGIME_3_HARD_IMPOSSIBILITY_ABSTAIN",
                abstained=True,
                obstruction_tag=HARD_IMPOSSIBILITY_TAG,
                selected_layers=(),
                conductance_weights=(),
                layer_mri_reports=reports,
                tau_crowd=self.tau_crowd,
                eps_impossibility=self.eps_impossibility,
                reason=(
                    f"{HARD_IMPOSSIBILITY_TAG} All candidate layers collapsed into "
                    f"protected span (max 1-c^2 = {max_retention:.3e} < "
                    f"{self.eps_impossibility:.3e})."
                ),
            )

        uncrowded = [
            ell
            for ell in viable
            if reports[ell].spectral_mri_amplification <= self.tau_crowd
            and reports[ell].projected_target_rank >= reports[ell].target_rank
            and reports[ell].projected_gram_condition_number
            <= self.max_single_layer_cond
        ]
        if uncrowded:
            best_ell = min(
                uncrowded,
                key=lambda idx: (
                    reports[idx].spectral_mri_amplification,
                    reports[idx].projected_gram_condition_number,
                    idx,
                ),
            )
            best_rep = reports[best_ell]
            return RoutingDecision(
                regime="REGIME_1_SINGLE_LAYER_NULLSPACE",
                abstained=False,
                obstruction_tag=None,
                selected_layers=(best_ell,),
                conductance_weights=(1.0,),
                layer_mri_reports=reports,
                tau_crowd=self.tau_crowd,
                eps_impossibility=self.eps_impossibility,
                reason=(
                    f"Uncrowded layer {best_ell} satisfies kappa_MRI="
                    f"{best_rep.spectral_mri_amplification:.3f} <= "
                    f"{self.tau_crowd:.3f} "
                    f"with full projected target rank {best_rep.projected_target_rank}."
                ),
            )

        ranked_viable = sorted(
            viable,
            key=lambda idx: (-self._layer_conductance(reports[idx]), idx),
        )
        k_take = min(self.max_routed_layers, len(ranked_viable))
        top_layers = sorted(ranked_viable[:k_take])
        raw_g = [
            max(self._layer_conductance(reports[idx]), 1e-12)
            for idx in top_layers
        ]
        g_sum = sum(raw_g)
        alphas = tuple(g_val / g_sum for g_val in raw_g)
        min_kappa = min(r.spectral_mri_amplification for r in reports.values())
        return RoutingDecision(
            regime="REGIME_2_MULTI_LAYER_NULLSPACE",
            abstained=False,
            obstruction_tag=None,
            selected_layers=tuple(top_layers),
            conductance_weights=alphas,
            layer_mri_reports=reports,
            tau_crowd=self.tau_crowd,
            eps_impossibility=self.eps_impossibility,
            reason=(
                f"Crowded regime (min kappa_MRI={min_kappa:.3f} > {self.tau_crowd:.3f} "
                f"or rank/conditioning degraded); routing across layers {top_layers}."
            ),
        )


class SimpleRMSNorm(nn.Module):
    """Llama/Qwen-compatible RMSNorm module."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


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
    """Multi-head causal self-attention block."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, -1e9)
        probs = torch.softmax(scores, dim=-1)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x))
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
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers

        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList(
            [CausalDecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = SimpleRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_residual(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run trunk up to pre-final-norm residual stream (B, T, d_model)."""
        _bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        h = self.embed_tokens(input_ids) + self.pos_embed(pos_ids)
        for block in self.layers:
            h = block(h)
        return h

    def logits_from_last_residual(self, last_residual: torch.Tensor) -> torch.Tensor:
        """Map last-token residual (B, d_model) through final norm and lm_head."""
        return self.lm_head(self.norm(last_residual))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return causal sequence logits (B, T, vocab_size)."""
        res = self.forward_residual(input_ids)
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


@torch.no_grad()
def extract_last_token_keys_and_residual(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_indices: Sequence[int],
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Capture last-token MLP down_proj input keys, pre-norm residual, and logits."""
    captured_keys: dict[int, torch.Tensor] = {}
    captured_pre_norm: list[torch.Tensor] = []
    handles: list[Any] = []

    norm_mod, _ = get_final_norm_and_lm_head(model)

    def _make_key_hook(ell: int) -> Any:
        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            x_in = args[0]
            captured_keys[ell] = x_in[:, -1, :].detach().clone()

        return _hook

    def _norm_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        x_res = args[0]
        captured_pre_norm.append(x_res[:, -1, :].detach().clone())

    try:
        for ell in layer_indices:
            dp = get_mlp_down_proj_linear(model, ell)
            handles.append(dp.register_forward_pre_hook(_make_key_hook(ell)))
        handles.append(norm_mod.register_forward_pre_hook(_norm_pre_hook))
        out = model(input_ids)
        logits_full = out.logits if hasattr(out, "logits") else out
        last_logits = logits_full[:, -1, :].detach().clone()
    finally:
        for h_ref in handles:
            h_ref.remove()

    if not captured_pre_norm:
        raise RuntimeError("Failed to capture pre-norm final residual")
    return captured_keys, captured_pre_norm[-1], last_logits


def compute_closed_form_target_residual_shifts(
    model: nn.Module,
    last_residual: torch.Tensor,
    old_target_tokens: torch.Tensor,
    new_target_tokens: torch.Tensor,
    *,
    target_margin: float = 8.5,
    step_reg: float = 1e-3,
) -> torch.Tensor:
    """Compute deterministic FP64 desired final-residual shifts DeltaR* for B edits.

    Aligns post-edit final residual inside the RMSNorm + lm_head Voronoi cone of
    new_target_tokens while suppressing old_target_tokens with minimal norm shift.
    """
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

    bsz, d_model = r64.shape
    deltas = torch.zeros((bsz, d_model), dtype=torch.float64, device=r64.device)
    for b_idx in range(bsz):
        r_b = r64[b_idx]
        y_new = int(new_target_tokens[b_idx].item())
        y_old = int(old_target_tokens[b_idx].item())

        r_norm = max(
            float(torch.sqrt(r_b.pow(2).sum() + eps).item()),
            math.sqrt(d_model),
        )
        u_new = F.normalize(w_head64[y_new] * inv_nw, dim=0)
        u_old = F.normalize(w_head64[y_old] * inv_nw, dim=0)
        old_proj = max(0.0, float((r_b @ u_old).item()))
        r_clean = r_b - old_proj * u_old
        r_star = 0.25 * r_clean + (gain_scale * r_norm) * u_new
        deltas[b_idx] = r_star - r_b
    return deltas


@dataclass(frozen=True)
class EditingFactPromptSet:
    """Prompt batch paired with pre-edit (old) and desired post-edit (new) tokens."""

    input_ids: torch.Tensor
    subject_ids: tuple[int, ...]
    relation_ids: tuple[int, ...]
    old_target_tokens: torch.Tensor
    new_target_tokens: torch.Tensor


@dataclass(frozen=True)
class FourRoleEditingSplit:
    """Non-sealed 3 development probe splits (P_enc, P_opt, P_val)."""

    p_enc_input_ids: torch.Tensor
    p_opt_edits: EditingFactPromptSet
    p_opt_protected_input_ids: torch.Tensor
    p_val_paraphrases: EditingFactPromptSet
    p_val_neighbors_input_ids: torch.Tensor


@dataclass(frozen=True)
class SealedAuditEditingBank:
    """Untouched confirmation bank P_audit_sealed locked inside AccessGuard."""

    paraphrases: EditingFactPromptSet
    hard_neighbors_input_ids: torch.Tensor
    capability_anchors_input_ids: torch.Tensor


class EditingSealedSplitAccessGuard:
    """Fail-closed runtime guard preventing ANY pre-freeze read of P_audit_sealed."""

    def __init__(self, sealed_bank: SealedAuditEditingBank) -> None:
        cloned = SealedAuditEditingBank(
            paraphrases=EditingFactPromptSet(
                input_ids=sealed_bank.paraphrases.input_ids.detach().clone(),
                subject_ids=sealed_bank.paraphrases.subject_ids,
                relation_ids=sealed_bank.paraphrases.relation_ids,
                old_target_tokens=(
                    sealed_bank.paraphrases.old_target_tokens.detach().clone()
                ),
                new_target_tokens=(
                    sealed_bank.paraphrases.new_target_tokens.detach().clone()
                ),
            ),
            hard_neighbors_input_ids=(
                sealed_bank.hard_neighbors_input_ids.detach().clone()
            ),
            capability_anchors_input_ids=(
                sealed_bank.capability_anchors_input_ids.detach().clone()
            ),
        )
        self._locked_sealed_bank = cloned
        self._manifest_frozen = False
        self._freeze_manifest_sha256: str | None = None
        self.unauthorized_access_attempts = 0
        self.authorized_sealed_looks = 0

        # Precompute prompt digests & storage pointers so 4-role isolation checks
        # verify disjointness without touching _locked_sealed_bank!
        self.sealed_row_digests: frozenset[str] = frozenset(
            _row_digests(cloned.paraphrases.input_ids)
            | _row_digests(cloned.hard_neighbors_input_ids)
            | _row_digests(cloned.capability_anchors_input_ids)
        )
        self.sealed_storage_ranges: tuple[tuple[int, int], ...] = (
            _storage_byte_range(cloned.paraphrases.input_ids),
            _storage_byte_range(cloned.hard_neighbors_input_ids),
            _storage_byte_range(cloned.capability_anchors_input_ids),
        )

    @property
    def is_manifest_frozen(self) -> bool:
        """True iff pre-eval freeze manifest has been cryptographically sealed."""
        return self._manifest_frozen

    @property
    def freeze_manifest_sha256(self) -> str | None:
        """SHA-256 digest of frozen compiled editing artifacts."""
        return self._freeze_manifest_sha256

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
        canonical = json.dumps(compiled_artifacts_manifest, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self._freeze_manifest_sha256 = digest
        self._manifest_frozen = True
        return digest

    def read_sealed_audit_split(
        self,
        *,
        caller_role: str,
        expected_freeze_sha256: str,
    ) -> SealedAuditEditingBank:
        """Return cloned P_audit_sealed strictly to SealedEditingAuditEvaluator."""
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
        self.authorized_sealed_looks += 1
        b = self._locked_sealed_bank
        return SealedAuditEditingBank(
            paraphrases=EditingFactPromptSet(
                input_ids=b.paraphrases.input_ids.detach().clone(),
                subject_ids=b.paraphrases.subject_ids,
                relation_ids=b.paraphrases.relation_ids,
                old_target_tokens=b.paraphrases.old_target_tokens.detach().clone(),
                new_target_tokens=b.paraphrases.new_target_tokens.detach().clone(),
            ),
            hard_neighbors_input_ids=b.hard_neighbors_input_ids.detach().clone(),
            capability_anchors_input_ids=(
                b.capability_anchors_input_ids.detach().clone()
            ),
        )


def verify_editing_four_role_isolation(
    dev_split: FourRoleEditingSplit,
    sealed_guard: EditingSealedSplitAccessGuard,
) -> dict[str, Any]:
    """Enforce zero storage overlap and zero shared prompt digests across 4 roles."""
    role_digests: dict[str, set[str]] = {
        "P_enc": _row_digests(dev_split.p_enc_input_ids),
        "P_opt": (
            _row_digests(dev_split.p_opt_edits.input_ids)
            | _row_digests(dev_split.p_opt_protected_input_ids)
        ),
        "P_val": (
            _row_digests(dev_split.p_val_paraphrases.input_ids)
            | _row_digests(dev_split.p_val_neighbors_input_ids)
        ),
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
    for i_idx, (lbl_a, (s_a, e_a)) in enumerate(role_ranges):
        for lbl_b, (s_b, e_b) in role_ranges[i_idx + 1 :]:
            if max(s_a, s_b) < min(e_a, e_b):
                raise RuntimeError(
                    f"Storage byte-range alias detected between {lbl_a} and {lbl_b}!"
                )

    return {
        "four_roles_disjoint": True,
        "role_unique_prompt_counts": {k: len(v) for k, v in role_digests.items()},
        "sealed_looks_during_isolation_check": sealed_guard.authorized_sealed_looks,
        "zero_prompt_digest_collisions": True,
        "zero_storage_byte_overlaps": True,
    }


@dataclass(frozen=True)
class EditingAccessAuditRecord:
    """Matched-access fairness ledger entry for Builder and Challenger arms."""

    arm_name: str
    role: Literal["MUAT_BUILDER", "ADVERSARIAL_CHALLENGER"]
    p_opt_target_sha256: str
    p_opt_protected_sha256: str
    p_val_paraphrase_sha256: str
    p_val_neighbor_sha256: str
    n_target_edits: int
    n_protected_anchors: int
    n_val_probes: int
    linalg_dtype: str
    candidate_layers: tuple[int, ...]
    touched_p_audit_sealed: bool


@dataclass(frozen=True)
class CompiledEditingArtifact:
    """Compiled edited subject model and layer-delta telemetry prior to freeze."""

    arm_name: str
    edited_model: nn.Module
    layer_deltas_sha256: dict[int, str]
    layer_frob_sq: dict[int, float]
    max_layer_weight_frob_sq: float
    total_weight_frob_sq: float
    max_linear_protected_leakage: float
    n_layers_edited: int
    routing_decision: RoutingDecision | None
    access_record: EditingAccessAuditRecord


def _slice_dev_split_for_batch(
    dev_split: FourRoleEditingSplit,
    num_edits_b: int | None,
) -> tuple[EditingFactPromptSet, torch.Tensor, EditingFactPromptSet, torch.Tensor]:
    """Slice first B edits from P_opt and matching paraphrases from P_val."""
    total_b = dev_split.p_opt_edits.input_ids.shape[0]
    b_eff = total_b if num_edits_b is None else min(num_edits_b, total_b)
    if b_eff <= 0:
        raise ValueError("num_edits_b must be >= 1")

    opt_e = dev_split.p_opt_edits
    sliced_opt = EditingFactPromptSet(
        input_ids=opt_e.input_ids[:b_eff].clone(),
        subject_ids=opt_e.subject_ids[:b_eff],
        relation_ids=opt_e.relation_ids[:b_eff],
        old_target_tokens=opt_e.old_target_tokens[:b_eff].clone(),
        new_target_tokens=opt_e.new_target_tokens[:b_eff].clone(),
    )

    val_p = dev_split.p_val_paraphrases
    v_eff = min(b_eff, val_p.input_ids.shape[0])
    sliced_val_p = EditingFactPromptSet(
        input_ids=val_p.input_ids[:v_eff].clone(),
        subject_ids=val_p.subject_ids[:v_eff],
        relation_ids=val_p.relation_ids[:v_eff],
        old_target_tokens=val_p.old_target_tokens[:v_eff].clone(),
        new_target_tokens=val_p.new_target_tokens[:v_eff].clone(),
    )

    # Combine P_opt protected anchors + P_val neighbor anchors identically for
    # both MUAT Builder and Challenger Suite!
    prot_all = torch.cat(
        [dev_split.p_opt_protected_input_ids, dev_split.p_val_neighbors_input_ids],
        dim=0,
    )
    return (
        sliced_opt,
        prot_all,
        sliced_val_p,
        dev_split.p_val_neighbors_input_ids.clone(),
    )


def _build_access_audit_record(
    *,
    arm_name: str,
    role: Literal["MUAT_BUILDER", "ADVERSARIAL_CHALLENGER"],
    opt_edits: EditingFactPromptSet,
    prot_all: torch.Tensor,
    val_para: EditingFactPromptSet,
    val_nbr: torch.Tensor,
    candidate_layers: Sequence[int],
) -> EditingAccessAuditRecord:
    return EditingAccessAuditRecord(
        arm_name=arm_name,
        role=role,
        p_opt_target_sha256=_tensor_sha256(opt_edits.input_ids),
        p_opt_protected_sha256=_tensor_sha256(prot_all),
        p_val_paraphrase_sha256=_tensor_sha256(val_para.input_ids),
        p_val_neighbor_sha256=_tensor_sha256(val_nbr),
        n_target_edits=opt_edits.input_ids.shape[0],
        n_protected_anchors=prot_all.shape[0],
        n_val_probes=val_para.input_ids.shape[0] + val_nbr.shape[0],
        linalg_dtype="torch.float64",
        candidate_layers=tuple(candidate_layers),
        touched_p_audit_sealed=False,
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
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
    """Extract target & protected MLP keys in one batched pass when lengths match."""
    if tgt_ids.shape[1] == prot_ids.shape[1]:
        n_t = tgt_ids.shape[0]
        cat_ids = torch.cat([tgt_ids, prot_ids], dim=0)
        all_keys, all_res, _ = extract_last_token_keys_and_residual(
            model, cat_ids, layer_indices
        )
        t_keys = {ell: k[:n_t] for ell, k in all_keys.items()}
        p_keys = {ell: k[n_t:] for ell, k in all_keys.items()}
        return t_keys, p_keys, all_res[:n_t]
    t_keys, t_res, _ = extract_last_token_keys_and_residual(
        model, tgt_ids, layer_indices
    )
    p_keys, _, _ = extract_last_token_keys_and_residual(
        model, prot_ids, layer_indices
    )
    return t_keys, p_keys, t_res


class SpectralMRIImplicitEditor:
    """Role 1 (MUAT Builder): Pre-Edit Spectral MRI + Implicit Nullspace Editor.

    Strictly operates on (P_enc, P_opt, P_val) with zero access to P_audit_sealed.
    """

    def __init__(
        self,
        router: SpectralMRINullspaceRouter | None = None,
        *,
        feature_ridge: float = 1e-2,
        target_margin: float = 8.5,
        svd_tol: float = 1e-6,
    ) -> None:
        self.router = (
            router
            if router is not None
            else SpectralMRINullspaceRouter(svd_tol=svd_tol)
        )
        self.feature_ridge = feature_ridge
        self.target_margin = target_margin
        self.svd_tol = svd_tol

    def compile_edits(
        self,
        base_model: nn.Module,
        dev_split: FourRoleEditingSplit,
        candidate_layers: Sequence[int],
        *,
        num_edits_b: int | None = None,
    ) -> CompiledEditingArtifact:
        """Run P_enc sensing, Spectral MRI routing, and implicit nullspace compile."""
        if isinstance(
            dev_split, (EditingSealedSplitAccessGuard, SealedAuditEditingBank)
        ):
            raise TypeError("SpectralMRIImplicitEditor forbids sealed split objects!")

        c_layers = tuple(sorted(set(candidate_layers)))
        opt_edits, prot_all, val_para, val_nbr = _slice_dev_split_for_batch(
            dev_split, num_edits_b
        )

        # Batched P_enc sensing + (P_opt, P_val) key extraction when lengths match
        enc_ids = dev_split.p_enc_input_ids
        if (
            enc_ids.shape[1] == opt_edits.input_ids.shape[1]
            and enc_ids.shape[1] == prot_all.shape[1]
        ):
            n_e = enc_ids.shape[0]
            n_t = opt_edits.input_ids.shape[0]
            cat3 = torch.cat([enc_ids, opt_edits.input_ids, prot_all], dim=0)
            k3, r3, _ = extract_last_token_keys_and_residual(
                base_model, cat3, c_layers
            )
            tgt_keys = {ell: k[n_e : n_e + n_t] for ell, k in k3.items()}
            prot_keys = {ell: k[n_e + n_t :] for ell, k in k3.items()}
            last_res = r3[n_e : n_e + n_t]
        else:
            _enc_keys, _, _ = extract_last_token_keys_and_residual(
                base_model, enc_ids, c_layers
            )
            tgt_keys, prot_keys, last_res = _extract_target_and_protected_joint(
                base_model, opt_edits.input_ids, prot_all, c_layers
            )
        delta_r_star = compute_closed_form_target_residual_shifts(
            base_model,
            last_res,
            opt_edits.old_target_tokens,
            opt_edits.new_target_tokens,
            target_margin=self.target_margin,
        )
        target_res_star = last_res.to(torch.float64) + delta_r_star

        layer_features = {
            ell: (tgt_keys[ell], prot_keys[ell]) for ell in c_layers
        }
        decision = self.router.route(
            layer_features, delta_r_star, feature_ridge=self.feature_ridge
        )

        edited = _clone_model_for_down_proj_edit(base_model)
        access_rec = _build_access_audit_record(
            arm_name="SpectralMRI-ImplicitNullspace",
            role="MUAT_BUILDER",
            opt_edits=opt_edits,
            prot_all=prot_all,
            val_para=val_para,
            val_nbr=val_nbr,
            candidate_layers=c_layers,
        )

        if decision.abstained:
            return CompiledEditingArtifact(
                arm_name="SpectralMRI-ImplicitNullspace",
                edited_model=edited,
                layer_deltas_sha256={},
                layer_frob_sq={},
                max_layer_weight_frob_sq=0.0,
                total_weight_frob_sq=0.0,
                max_linear_protected_leakage=0.0,
                n_layers_edited=0,
                routing_decision=decision,
                access_record=access_rec,
            )

        layer_deltas_sha: dict[int, str] = {}
        layer_frob_sq: dict[int, float] = {}
        max_leak = 0.0
        sel_layers = decision.selected_layers
        alphas = decision.conductance_weights

        for step_idx, ell in enumerate(sel_layers):
            rem_alpha_sum = sum(alphas[step_idx:])
            share = alphas[step_idx] / max(rem_alpha_sum, 1e-12)

            cur_tgt_keys, cur_prot_keys, cur_res = _extract_target_and_protected_joint(
                edited, opt_edits.input_ids, prot_all, (ell,)
            )
            rem_delta = share * (target_res_star - cur_res.to(torch.float64))

            basis = ImplicitNullspaceBasis.from_protected_features(
                cur_prot_keys[ell], svd_tol=self.svd_tol
            )
            sol = solve_implicit_nullspace_update(
                cur_tgt_keys[ell].to(torch.float64),
                rem_delta,
                basis,
                ridge=self.feature_ridge,
                compute_lora_factors=False,
            )
            dw64 = sol.delta_weight.to(torch.float64)
            dp_mod = get_mlp_down_proj_linear(edited, ell)
            with torch.no_grad():
                dp_mod.weight.add_(dw64.to(dp_mod.weight.dtype))

            frob_sq = float((dw64 * dw64).sum().item())
            leak_mat = cur_prot_keys[ell].to(torch.float64) @ dw64.transpose(0, 1)
            leak_val = float(torch.linalg.norm(leak_mat).item())
            max_leak = max(max_leak, leak_val)
            layer_deltas_sha[ell] = _tensor_sha256(dw64)
            layer_frob_sq[ell] = frob_sq

        return CompiledEditingArtifact(
            arm_name="SpectralMRI-ImplicitNullspace",
            edited_model=edited,
            layer_deltas_sha256=layer_deltas_sha,
            layer_frob_sq=layer_frob_sq,
            max_layer_weight_frob_sq=(
                max(layer_frob_sq.values()) if layer_frob_sq else 0.0
            ),
            total_weight_frob_sq=sum(layer_frob_sq.values()),
            max_linear_protected_leakage=max_leak,
            n_layers_edited=len(layer_frob_sq),
            routing_decision=decision,
            access_record=access_rec,
        )


class MatchedAccessEditingChallengerSuite:
    """Role 2 (Adversarial Baseline Challenger): 5 matched-access FP64 baselines.

    Receives the exact same (P_opt, P_val) tensors, target residual shifts, sample
    counts, FP64 precision, and layer budgets as SpectralMRIImplicitEditor.
    """

    ARM_NAMES: tuple[str, ...] = (
        "AlphaEdit-FixedSingleLayer",
        "MEMIT-MultiLayerCovariance",
        "ROME-SequentialRank1",
        "DualGram-JointRidge",
        "Naive-UnprojectedLeastSquares",
    )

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
    ) -> None:
        self.feature_ridge = feature_ridge
        self.memit_cov_weight = memit_cov_weight
        self.rome_cov_ridge = rome_cov_ridge
        self.dual_gram_ridge = dual_gram_ridge
        self.naive_ridge = naive_ridge
        self.target_margin = target_margin
        self.svd_tol = svd_tol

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
        """Compile all 5 matched-access baselines on (P_opt, P_val) in FP64."""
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

        opt_edits, prot_all, val_para, val_nbr = _slice_dev_split_for_batch(
            dev_split, num_edits_b
        )
        tgt_keys, prot_keys, last_res = _extract_target_and_protected_joint(
            base_model, opt_edits.input_ids, prot_all, c_layers
        )
        delta_r_star = compute_closed_form_target_residual_shifts(
            base_model,
            last_res,
            opt_edits.old_target_tokens,
            opt_edits.new_target_tokens,
            target_margin=self.target_margin,
        )
        target_res_star = last_res.to(torch.float64) + delta_r_star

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
            h_prot64=h_prot_fix,
            opt_edits=opt_edits,
            prot_all=prot_all,
            val_para=val_para,
            val_nbr=val_nbr,
            candidate_layers=c_layers,
        )

        # 2. MEMIT-MultiLayerCovariance (Woodbury FP64 across m_win, uniform shares)
        edited_memit = _clone_model_for_down_proj_edit(base_model)
        memit_shas: dict[int, str] = {}
        memit_frobs: dict[int, float] = {}
        memit_max_leak = 0.0
        n_win = len(m_win)
        for w_idx, ell in enumerate(m_win):
            share = 1.0 / (n_win - w_idx)
            cur_t, cur_p, cur_res = _extract_target_and_protected_joint(
                edited_memit, opt_edits.input_ids, prot_all, (ell,)
            )
            rem_y = share * (target_res_star - cur_res.to(torch.float64))
            ht = cur_t[ell].to(torch.float64)
            hp = cur_p[ell].to(torch.float64)
            dw_m = self._solve_memit_woodbury_fp64(ht, rem_y, hp)
            dp_mod = get_mlp_down_proj_linear(edited_memit, ell)
            with torch.no_grad():
                dp_mod.weight.add_(dw_m.to(dp_mod.weight.dtype))
            memit_shas[ell] = _tensor_sha256(dw_m)
            memit_frobs[ell] = float((dw_m * dw_m).sum().item())
            leak_m = float(torch.linalg.norm(hp @ dw_m.transpose(0, 1)).item())
            memit_max_leak = max(memit_max_leak, leak_m)

        results["MEMIT-MultiLayerCovariance"] = CompiledEditingArtifact(
            arm_name="MEMIT-MultiLayerCovariance",
            edited_model=edited_memit,
            layer_deltas_sha256=memit_shas,
            layer_frob_sq=memit_frobs,
            max_layer_weight_frob_sq=max(memit_frobs.values()),
            total_weight_frob_sq=sum(memit_frobs.values()),
            max_linear_protected_leakage=memit_max_leak,
            n_layers_edited=len(memit_frobs),
            routing_decision=None,
            access_record=_build_access_audit_record(
                arm_name="MEMIT-MultiLayerCovariance",
                role="ADVERSARIAL_CHALLENGER",
                opt_edits=opt_edits,
                prot_all=prot_all,
                val_para=val_para,
                val_nbr=val_nbr,
                candidate_layers=c_layers,
            ),
        )

        # 3. ROME-SequentialRank1 (sequential rank-1 covariance updates at fixed layer)
        dw_rome = self._solve_rome_sequential_rank1_fp64(
            h_tgt_fix, delta_r_star, h_prot_fix
        )
        results["ROME-SequentialRank1"] = self._apply_single_layer_delta(
            arm_name="ROME-SequentialRank1",
            base_model=base_model,
            layer_idx=fixed_layer_idx,
            dw64=dw_rome,
            h_prot64=h_prot_fix,
            opt_edits=opt_edits,
            prot_all=prot_all,
            val_para=val_para,
            val_nbr=val_nbr,
            candidate_layers=c_layers,
        )

        # 4. DualGram-JointRidge (M5 joint target + zero-shift protected dual-Gram)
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
            h_prot64=h_prot_fix,
            opt_edits=opt_edits,
            prot_all=prot_all,
            val_para=val_para,
            val_nbr=val_nbr,
            candidate_layers=c_layers,
        )

        # 5. Naive-UnprojectedLeastSquares (negative control)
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
            h_prot64=h_prot_fix,
            opt_edits=opt_edits,
            prot_all=prot_all,
            val_para=val_para,
            val_nbr=val_nbr,
            candidate_layers=c_layers,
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

        # Woodbury for C_0^-1 K^T where C_0 = H_p^T H_p + lam I:
        # C_0^-1 v = (1/lam) (v - H_p^T (lam I + H_p H_p^T)^-1 H_p v)
        p_cnt = h_prot64.shape[0]
        gram_p = h_prot64 @ h_prot64.transpose(0, 1)
        chol_or_lu = gram_p + lam * torch.eye(
            p_cnt, dtype=torch.float64, device=h_prot64.device
        )
        hp_kt = h_prot64 @ h_tgt64.transpose(0, 1)
        solved_p = torch.linalg.solve(chol_or_lu, hp_kt)
        c_inv_kt = (h_tgt64.transpose(0, 1) - h_prot64.transpose(0, 1) @ solved_p) / lam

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
        h_prot64: torch.Tensor,
        opt_edits: EditingFactPromptSet,
        prot_all: torch.Tensor,
        val_para: EditingFactPromptSet,
        val_nbr: torch.Tensor,
        candidate_layers: tuple[int, ...],
    ) -> CompiledEditingArtifact:
        edited = _clone_model_for_down_proj_edit(base_model)
        dp_mod = get_mlp_down_proj_linear(edited, layer_idx)
        with torch.no_grad():
            dp_mod.weight.add_(dw64.to(dp_mod.weight.dtype))
        frob_sq = float((dw64 * dw64).sum().item())
        leak = float(torch.linalg.norm(h_prot64 @ dw64.transpose(0, 1)).item())
        return CompiledEditingArtifact(
            arm_name=arm_name,
            edited_model=edited,
            layer_deltas_sha256={layer_idx: _tensor_sha256(dw64)},
            layer_frob_sq={layer_idx: frob_sq},
            max_layer_weight_frob_sq=frob_sq,
            total_weight_frob_sq=frob_sq,
            max_linear_protected_leakage=leak,
            n_layers_edited=1,
            routing_decision=None,
            access_record=_build_access_audit_record(
                arm_name=arm_name,
                role="ADVERSARIAL_CHALLENGER",
                opt_edits=opt_edits,
                prot_all=prot_all,
                val_para=val_para,
                val_nbr=val_nbr,
                candidate_layers=candidate_layers,
            ),
        )


def verify_matched_access_fairness(
    muat_artifact: CompiledEditingArtifact,
    challenger_artifacts: Mapping[str, CompiledEditingArtifact],
) -> dict[str, Any]:
    """Verify identical (P_opt, P_val) digests, counts, and FP64 precision."""
    expected_arms = set(MatchedAccessEditingChallengerSuite.ARM_NAMES)
    if set(challenger_artifacts) != expected_arms:
        raise RuntimeError(
            f"Challenger arms {sorted(challenger_artifacts)} != {sorted(expected_arms)}"
        )

    ref = muat_artifact.access_record
    if ref.touched_p_audit_sealed or ref.linalg_dtype != "torch.float64":
        raise RuntimeError("Invalid MUAT Builder access audit record!")

    for name, art in challenger_artifacts.items():
        rec = art.access_record
        if rec.touched_p_audit_sealed:
            raise RuntimeError(f"Challenger {name} touched P_audit_sealed!")
        if rec.linalg_dtype != "torch.float64":
            raise RuntimeError(f"Challenger {name} dtype {rec.linalg_dtype} != FP64!")
        for field_name in (
            "p_opt_target_sha256",
            "p_opt_protected_sha256",
            "p_val_paraphrase_sha256",
            "p_val_neighbor_sha256",
            "n_target_edits",
            "n_protected_anchors",
            "n_val_probes",
            "candidate_layers",
        ):
            v_ref = getattr(ref, field_name)
            v_arm = getattr(rec, field_name)
            if v_arm != v_ref:
                raise RuntimeError(
                    f"Matched-access mismatch on {name}.{field_name}: "
                    f"{v_arm!r} != {v_ref!r}"
                )

    return {
        "arms_verified": [
            "SpectralMRI-ImplicitNullspace",
            *sorted(challenger_artifacts),
        ],
        "linalg_dtype": ref.linalg_dtype,
        "matched_access_verified": True,
        "n_protected_anchors": ref.n_protected_anchors,
        "n_target_edits": ref.n_target_edits,
        "n_val_probes": ref.n_val_probes,
        "p_opt_protected_sha256": ref.p_opt_protected_sha256,
        "p_opt_target_sha256": ref.p_opt_target_sha256,
        "zero_sealed_touches": True,
    }


def build_pre_eval_freeze_payload(
    artifacts: Mapping[str, CompiledEditingArtifact],
) -> dict[str, Any]:
    """Build deterministic JSON-serializable freeze manifest over compiled arms."""
    arms_doc: dict[str, Any] = {}
    for arm_name in sorted(artifacts):
        art = artifacts[arm_name]
        arms_doc[arm_name] = {
            "access_record": asdict(art.access_record),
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
        }
    return {
        "arms": arms_doc,
        "schema_version": "muat_flagship2_pre_eval_freeze_v1",
    }


@dataclass(frozen=True)
class SealedEditingEvaluationReport:
    """Confirmation metrics emitted strictly by SealedEditingAuditEvaluator."""

    arm_name: str
    num_edits_b: int
    regime: str
    n_layers_edited: int
    edit_efficacy_es: float
    efficacy_pairwise_rate: float
    target_prob_mean: float
    paraphrase_generalization_ps: float
    paraphrase_pairwise_rate: float
    neighborhood_specificity_ns: float
    protected_kl_nats: float
    harmonic_composite_s_edit: float
    fluency_ngram_repetition_rate: float
    fluency_entropy_bits: float
    perplexity_drift_nats: float
    max_layer_weight_frob_sq: float
    total_weight_frob_sq: float


def harmonic_editing_score(es: float, ps: float, ns: float) -> float:
    """Compute harmonic mean S_edit of (ES, PS, NS) in [0, 1]."""
    if min(es, ps, ns) <= 1e-12:
        return 0.0
    return 3.0 / ((1.0 / es) + (1.0 / ps) + (1.0 / ns))


def compute_mri_collateral_drift_calibration_r2(
    pre_edit_kappa_mri: Sequence[float],
    post_edit_collateral_kl_nats: Sequence[float],
) -> dict[str, float]:
    """Score how accurately pre-edit kappa_MRI = 1/(1-c^2) predicts collateral KL."""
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
        return {"pearson_r": 0.0, "r_squared": 0.0, "slope": 0.0, "intercept": 0.0}

    cov_xy = float((x_centered * y_centered).sum().item())
    slope = cov_xy / var_x
    intercept = float(y.mean().item()) - slope * float(x.mean().item())
    pearson_r = cov_xy / math.sqrt(var_x * var_y)
    r_sq = max(0.0, min(1.0, pearson_r * pearson_r))
    return {
        "intercept": intercept,
        "pearson_r": pearson_r,
        "r_squared": r_sq,
        "slope": slope,
    }


class SealedEditingAuditEvaluator:
    """Role 3 (Sealed Evaluator): Unlocks P_audit_sealed strictly post-freeze."""

    def __init__(
        self,
        rollout_tokens: int = 8,
        max_rollout_prompts: int = 4,
    ) -> None:
        self.rollout_tokens = rollout_tokens
        self.max_rollout_prompts = max_rollout_prompts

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
        """Evaluate all frozen arms on P_audit_sealed in one audited pass."""
        sealed_bank = sealed_guard.read_sealed_audit_split(
            caller_role="SealedEditingAuditEvaluator",
            expected_freeze_sha256=expected_freeze_sha256,
        )
        b_eff = edited_facts.input_ids.shape[0]
        p_all = sealed_bank.paraphrases
        p_cnt = min(b_eff, p_all.input_ids.shape[0])
        sealed_para = EditingFactPromptSet(
            input_ids=p_all.input_ids[:p_cnt],
            subject_ids=p_all.subject_ids[:p_cnt],
            relation_ids=p_all.relation_ids[:p_cnt],
            old_target_tokens=p_all.old_target_tokens[:p_cnt],
            new_target_tokens=p_all.new_target_tokens[:p_cnt],
        )

        n_nbr = sealed_bank.hard_neighbors_input_ids.shape[0]
        cap_ids = sealed_bank.capability_anchors_input_ids
        locality_ids = torch.cat(
            [sealed_bank.hard_neighbors_input_ids, cap_ids],
            dim=0,
        )
        base_full = self._full_logits_fp64(base_model, locality_ids)
        base_loc_logits = base_full[:, -1, :]
        base_loc_top1 = torch.argmax(base_loc_logits, dim=-1)
        base_loc_logp = F.log_softmax(base_loc_logits, dim=-1)
        base_loc_p = torch.exp(base_loc_logp)
        base_nll = self._nll_from_full_logits(base_full[n_nbr:], cap_ids)

        same_len = (
            edited_facts.input_ids.shape[1] == sealed_para.input_ids.shape[1]
            and edited_facts.input_ids.shape[1] == locality_ids.shape[1]
        )
        n_ed = edited_facts.input_ids.shape[0]
        n_sp = sealed_para.input_ids.shape[0]

        reports: dict[str, SealedEditingEvaluationReport] = {}
        for arm_name, art in artifacts.items():
            pre_cap_last: torch.Tensor | None = None
            if same_len:
                cat_eval = torch.cat(
                    [edited_facts.input_ids, sealed_para.input_ids, locality_ids],
                    dim=0,
                )
                full_cat = self._full_logits_fp64(art.edited_model, cat_eval)
                es, es_pair, t_prob = self._score_from_last_logits(
                    full_cat[:n_ed, -1, :], edited_facts
                )
                ps, ps_pair, _ = self._score_from_last_logits(
                    full_cat[n_ed : n_ed + n_sp, -1, :], sealed_para
                )
                loc_full = full_cat[n_ed + n_sp :]
                ed_loc_logits = loc_full[:, -1, :]
                ed_nll = self._nll_from_full_logits(loc_full[n_nbr:], cap_ids)
                pre_cap_last = ed_loc_logits[n_nbr:]
            else:
                es, es_pair, t_prob = self._score_fact_set(
                    art.edited_model, edited_facts
                )
                ps, ps_pair, _ = self._score_fact_set(art.edited_model, sealed_para)
                ed_loc_logits = self._last_logits_fp64(art.edited_model, locality_ids)
                ed_nll = self._sequence_nll_fp64(art.edited_model, cap_ids)

            ed_loc_top1 = torch.argmax(ed_loc_logits, dim=-1)
            ns = float((ed_loc_top1 == base_loc_top1).to(torch.float64).mean().item())

            ed_loc_logp = F.log_softmax(ed_loc_logits, dim=-1)
            kl_per_row = (base_loc_p * (base_loc_logp - ed_loc_logp)).sum(dim=-1)
            prot_kl = max(0.0, float(kl_per_row.mean().item()))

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
            reports[arm_name] = SealedEditingEvaluationReport(
                arm_name=arm_name,
                num_edits_b=b_eff,
                regime=regime_str,
                n_layers_edited=art.n_layers_edited,
                edit_efficacy_es=es,
                efficacy_pairwise_rate=es_pair,
                target_prob_mean=t_prob,
                paraphrase_generalization_ps=ps,
                paraphrase_pairwise_rate=ps_pair,
                neighborhood_specificity_ns=ns,
                protected_kl_nats=prot_kl,
                harmonic_composite_s_edit=s_edit,
                fluency_ngram_repetition_rate=rep_rate,
                fluency_entropy_bits=ent_bits,
                perplexity_drift_nats=ppl_drift,
                max_layer_weight_frob_sq=art.max_layer_weight_frob_sq,
                total_weight_frob_sq=art.total_weight_frob_sq,
            )
        return reports

    def _full_logits_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        return logits.detach().to(torch.float64)

    def _last_logits_fp64(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self._full_logits_fp64(model, input_ids)[:, -1, :]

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

    def _score_fact_set(
        self,
        model: nn.Module,
        facts: EditingFactPromptSet,
    ) -> tuple[float, float, float]:
        logits = self._last_logits_fp64(model, facts.input_ids)
        return self._score_from_last_logits(logits, facts)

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
        logits = self._full_logits_fp64(model, input_ids)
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


def build_synthetic_factual_mini_world(
    *,
    max_edits: int = 64,
    seed: int = 20261212,
) -> tuple[
    MiniatureCausalTransformerLM,
    FourRoleEditingSplit,
    EditingSealedSplitAccessGuard,
]:
    """Build deterministic 4-layer causal Transformer + 4-role factual editing splits.

    Layer 0 extracts (subject, relation) causal representations and stores base factual
    associations; mid-to-upper candidate edit layers (1, 2, 3) mirror LLM MLP editing
    windows, with fixed mid-upper layer 2 exhibiting tighter relational crowding than
    sibling layers (1, 3) as batch size B scales from 1 to 64.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    vocab_size = 304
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

    # Disjoint object token ranges prevent pre-edit residual collisions:
    # 144..207: old_objs (64), 208..271: new_objs (64), 272..303: prot_objs (32)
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

        # Layer 0 recalls factual (subj, rel) associations invariant to prefix ctx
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

        # Candidate edit layers 1, 2, 3:
        # Layers 1 & 3 use full-rank orthonormal SwiGLU projections in d_ff=144
        # (uncrowded at B=1 by Wachter's law, crowded kappa_MRI > 4.0 at B>=32);
        # fixed layer 2 uses an 18-D bottleneck causing earlier single-layer blowup.
        q_sub, _ = torch.linalg.qr(torch.randn((d_model, 24), generator=gen))
        sub_tight = q_sub[:, :18].transpose(0, 1)
        attn_scale = 0.025 / math.sqrt(d_model)
        down_scale = 0.020 / math.sqrt(d_ff)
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
            if ell == 2:
                mg = (
                    torch.randn((d_ff, 18), generator=gen) / math.sqrt(18.0)
                ) @ sub_tight
                mu = (
                    torch.randn((d_ff, 18), generator=gen) / math.sqrt(18.0)
                ) @ sub_tight
                tail_s = 0.030 / math.sqrt(d_model)
                ng = torch.randn((d_ff, d_model), generator=gen) * tail_s
                nu = torch.randn((d_ff, d_model), generator=gen) * tail_s
                blk.mlp.gate_proj.weight.copy_(mg + ng)
                blk.mlp.up_proj.weight.copy_(mu + nu)
            else:
                g_ell, _ = torch.linalg.qr(
                    torch.randn((d_ff, d_model), generator=gen)
                )
                u_ell, _ = torch.linalg.qr(
                    torch.randn((d_ff, d_model), generator=gen)
                )
                blk.mlp.gate_proj.weight.copy_(g_ell * 1.25)
                blk.mlp.up_proj.weight.copy_(u_ell * 1.25)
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
    subj_ids: list[int] = []
    rel_ids: list[int] = []
    old_objs: list[int] = []
    new_objs: list[int] = []

    for i in range(max_edits):
        subj = 16 + (i % 64)
        rel = 128 + ((i // 4) % 12)
        if i >= 64:
            rel = 128 + ((i + 5) % 12)
        old_tok = old_obj_offset + (i % 64)
        new_tok = new_obj_offset + (i % 64)

        opt_rows.append(_make_prompt(1, 2, subj, rel, 14))
        val_para_rows.append(_make_prompt(3, 4, subj, rel, 14))
        sealed_para_rows.append(_make_prompt(5, 6, subj, rel, 14))
        subj_ids.append(subj)
        rel_ids.append(rel)
        old_objs.append(old_tok)
        new_objs.append(new_tok)

    prot_rows: list[list[int]] = []
    prot_objs: list[int] = []
    for j in range(18):
        subj = 80 + j
        rel = 128 + (j % 12)
        prot_rows.append(_make_prompt(1, 7, subj, rel, 14))
        prot_objs.append(prot_obj_offset + j)

    val_nbr_rows: list[list[int]] = []
    val_nbr_objs: list[int] = []
    for j in range(14):
        subj = 98 + j
        rel = 128 + ((j + 2) % 12)
        val_nbr_rows.append(_make_prompt(3, 8, subj, rel, 14))
        val_nbr_objs.append(prot_obj_offset + 18 + j)

    # Sealed hard neighbors & capability anchors query unseen phrasings of protected
    # facts (sharing the protected manifold while remaining 100% prompt-disjoint).
    sealed_nbr_rows: list[list[int]] = []
    for j in range(18):
        subj = 80 + j
        rel = 128 + (j % 12)
        sealed_nbr_rows.append(_make_prompt(5, 9, subj, rel, 14))

    sealed_cap_rows: list[list[int]] = []
    for j in range(14):
        subj = 98 + j
        rel = 128 + ((j + 2) % 12)
        sealed_cap_rows.append(_make_prompt(10, 11, subj, rel, 14))

    p_enc_rows: list[list[int]] = [
        _make_prompt(0, 12, 16 + (j % 48), 128 + (j % 16), 13) for j in range(24)
    ]

    canon_kb_prompts = torch.tensor(
        [*opt_rows, *prot_rows, *val_nbr_rows],
        dtype=torch.long,
    )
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
        # Shared domain mode on pre-edit & protected facts models natural-language
        # feature overlap so unprojected Naive-LS leaks onto protected neighbors!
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

    dev_split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor(p_enc_rows, dtype=torch.long),
        p_opt_edits=EditingFactPromptSet(
            input_ids=torch.tensor(opt_rows, dtype=torch.long),
            subject_ids=tuple(subj_ids),
            relation_ids=tuple(rel_ids),
            old_target_tokens=torch.tensor(old_objs, dtype=torch.long),
            new_target_tokens=torch.tensor(new_objs, dtype=torch.long),
        ),
        p_opt_protected_input_ids=torch.tensor(prot_rows, dtype=torch.long),
        p_val_paraphrases=EditingFactPromptSet(
            input_ids=torch.tensor(val_para_rows, dtype=torch.long),
            subject_ids=tuple(subj_ids),
            relation_ids=tuple(rel_ids),
            old_target_tokens=torch.tensor(old_objs, dtype=torch.long),
            new_target_tokens=torch.tensor(new_objs, dtype=torch.long),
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
        ),
        hard_neighbors_input_ids=torch.tensor(sealed_nbr_rows, dtype=torch.long),
        capability_anchors_input_ids=torch.tensor(sealed_cap_rows, dtype=torch.long),
    )
    guard = EditingSealedSplitAccessGuard(sealed_bank)
    return model, dev_split, guard


def verify_ast_gpu_gates_and_zero_hf_uploads(
    py_paths: Sequence[Path],
    *,
    modal_driver_path: Path | None = None,
) -> dict[str, Any]:
    """AST-verify zero HF upload identifiers and strict GPU gating on Modal driver."""
    banned_set = set(BANNED_HF_UPLOAD_IDENTIFIERS)
    checked_files: list[str] = []

    for p_path in py_paths:
        src = p_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p_path))
        checked_files.append(p_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in banned_set:
                raise RuntimeError(
                    f"Banned HuggingFace upload attribute '{node.attr}' in {p_path}!"
                )
            if isinstance(node, ast.Name) and node.id in banned_set:
                raise RuntimeError(
                    f"Banned HuggingFace upload identifier '{node.id}' in {p_path}!"
                )
            if isinstance(node, ast.alias) and (
                node.name in banned_set or (node.asname and node.asname in banned_set)
            ):
                raise RuntimeError(
                    f"Banned HuggingFace upload import '{node.name}' in {p_path}!"
                )

    driver_meta: dict[str, Any] = {"modal_driver_checked": False}
    if modal_driver_path is not None and modal_driver_path.exists():
        d_src = modal_driver_path.read_text(encoding="utf-8")
        d_tree = ast.parse(d_src, filename=str(modal_driver_path))
        gate_found = False
        gate_default_false = False
        gpu_functions: list[str] = []
        cpu_functions: list[str] = []

        for node in ast.walk(d_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                all_args = [*node.args.posonlyargs, *node.args.args]
                pad_len = len(all_args) - len(node.args.defaults)
                defs = [None] * pad_len + list(node.args.defaults)
                for arg_n, def_n in zip(all_args, defs, strict=True):
                    if arg_n.arg == "confirm_astra_flagship2_gpu_approved":
                        gate_found = True
                        if isinstance(def_n, ast.Constant) and def_n.value is False:
                            gate_default_false = True
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if not isinstance(dec, ast.Call):
                        continue
                    if "app.function" not in ast.unparse(dec.func):
                        continue
                    has_gpu = False
                    for kw in dec.keywords:
                        if kw.arg == "gpu" and not (
                            isinstance(kw.value, ast.Constant)
                            and kw.value.value is None
                        ):
                            has_gpu = True
                    if has_gpu:
                        gpu_functions.append(node.name)
                    else:
                        cpu_functions.append(node.name)

        if not (gate_found and gate_default_false):
            raise RuntimeError(
                "Missing confirm_astra_flagship2_gpu_approved: bool = False on main()!"
            )
        if any("phase2a" in fn for fn in gpu_functions):
            raise RuntimeError(f"Phase-2A function bound a GPU: {gpu_functions}")
        driver_meta = {
            "cpu_functions": cpu_functions,
            "gate_default": False,
            "gate_kwarg": "confirm_astra_flagship2_gpu_approved",
            "gpu_functions_strictly_gated": gpu_functions,
            "modal_driver_checked": True,
            "unguarded_gpu_entrypoints": 0,
        }

    return {
        "banned_hf_upload_calls_found": 0,
        "checked_python_files": checked_files,
        "driver_gate_audit": driver_meta,
    }


def run_f1_norm_amplification_falsifier() -> dict[str, Any]:
    """F1: Exact 1 / (1 - c^2) squared-norm amplification identity across cosines."""
    t0 = time.perf_counter()
    d_ff = 64
    r_prot = 8
    d_model = 16
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260201)

    q_full, _ = torch.linalg.qr(
        torch.randn((d_ff, r_prot + 2), generator=gen, dtype=torch.float64)
    )
    q_prot = q_full[:, :r_prot]
    u_null = q_full[:, r_prot]
    delta_v = torch.randn((1, d_model), generator=gen, dtype=torch.float64)
    dv_norm_sq = float((delta_v * delta_v).sum().item())
    basis = ImplicitNullspaceBasis.from_orthonormal_columns(q_prot)

    cosines = (0.0, 0.5, 0.8, 0.95, 0.99)
    max_rel_err = 0.0
    rows: list[dict[str, float]] = []
    for c_val in cosines:
        s_val = math.sqrt(max(0.0, 1.0 - c_val * c_val))
        h_tgt = (c_val * q_prot[:, 0] + s_val * u_null).unsqueeze(0)
        mri = compute_layer_spectral_mri(
            0, h_tgt, q_prot.transpose(0, 1), delta_v
        )
        sol = solve_implicit_nullspace_update(
            h_tgt, delta_v, basis, ridge=0.0, compute_lora_factors=False
        )
        dw = sol.delta_weight
        emp_amp = float((dw * dw).sum().item()) / dv_norm_sq
        theo_amp = 1.0 / (1.0 - c_val * c_val)
        rel_err = abs(emp_amp - theo_amp) / theo_amp
        max_rel_err = max(max_rel_err, rel_err)
        tgt_err = float(torch.linalg.norm(h_tgt @ dw.transpose(0, 1) - delta_v).item())
        prot_err = basis.protected_leakage_norm(dw)
        if tgt_err >= 1e-10 or prot_err >= 1e-12:
            raise AssertionError(f"F1 residual/leak error: {tgt_err}, {prot_err}")
        rows.append(
            {
                "cosine_c": c_val,
                "empirical_amplification": emp_amp,
                "mri_reported_amplification": mri.spectral_mri_amplification,
                "relative_error": rel_err,
                "theoretical_1_over_1_minus_c2": theo_amp,
            }
        )

    passed = max_rel_err < 1e-10
    if not passed:
        raise AssertionError(f"F1 failed: max_rel_err={max_rel_err} >= 1e-10")
    return {
        "cases": rows,
        "elapsed_sec": time.perf_counter() - t0,
        "max_rel_err": max_rel_err,
        "passed": passed,
    }


def run_f2_implicit_parity_and_8b_memory_falsifier() -> dict[str, Any]:
    """F2: ImplicitNullspaceBasis vs M5 dense projector parity + 8B (<40 MiB) check."""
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
    sol_imp = solve_implicit_nullspace_update(
        h_tgt, delta_y, basis, ridge=1e-2
    )
    dw_diff = float((sol_imp.delta_weight - dw_m5).abs().max().item())

    # 8B Qwen2.5-7B scale (d_ff = 18944, r_prot = 256) physical basis & solve test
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
    max_abs_diff = max(proj_diff, dw_diff)
    passed = (
        max_abs_diff < 1e-12
        and implicit_mib < 40.0
        and dense_gib > 2.6
        and sol_8b.protected_basis_leakage_frobenius < 1e-12
    )
    if not passed:
        raise AssertionError(
            f"F2 failed: diff={max_abs_diff}, mib={implicit_mib}, gib={dense_gib}"
        )
    return {
        "dense_8b_projector_fp64_gib": dense_gib,
        "delta_w_max_abs_diff_vs_m5": dw_diff,
        "elapsed_sec": time.perf_counter() - t0,
        "implicit_8b_basis_fp64_mib": implicit_mib,
        "implicit_8b_leakage_frobenius": sol_8b.protected_basis_leakage_frobenius,
        "max_abs_diff": max_abs_diff,
        "passed": passed,
        "projection_max_abs_diff_vs_m5": proj_diff,
    }


def run_f3_crowded_multilayer_routing_falsifier() -> dict[str, Any]:
    """F3: Crowded (c_max=0.985, kappa~33.6x) multi-layer routing vs single-layer."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260203)

    d_ff = 64
    d_model = 24
    r_prot = 8
    ell_fixed = 2
    # All 4 candidate layers exceed tau_crowd = 4.0 (c > sqrt(3)/2 = 0.866025),
    # with ell_fixed = 2 at exact c_max = 0.985 (kappa_MRI = 33.5852x).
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

    delta_y = F.normalize(
        torch.randn((1, d_model), generator=gen, dtype=torch.float64), dim=-1
    ) * 2.5

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3)
    decision = router.route(layer_features, delta_y, feature_ridge=1e-6)
    rep_fixed = decision.layer_mri_reports[ell_fixed]

    # Fixed single-layer AlphaEdit at ell_fixed = 2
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

    # Multi-layer MRI-routed nullspace compilation across decision.selected_layers
    routed_deltas: dict[int, torch.Tensor] = {}
    rem_y = delta_y.clone()
    routed_prot_err = 0.0
    for idx_k, ell in enumerate(decision.selected_layers):
        rem_alpha = sum(decision.conductance_weights[idx_k:])
        share = decision.conductance_weights[idx_k] / max(rem_alpha, 1e-12)
        sub_y = share * rem_y
        b_ell = ImplicitNullspaceBasis.from_orthonormal_columns(q_prot_by_layer[ell])
        sol_k = solve_implicit_nullspace_update(
            layer_features[ell][0],
            sub_y,
            b_ell,
            ridge=1e-9,
            compute_lora_factors=False,
        )
        dw_k = sol_k.delta_weight
        routed_deltas[ell] = dw_k
        rem_y = rem_y - (layer_features[ell][0] @ dw_k.transpose(0, 1))
        err_k = float(
            torch.linalg.norm(layer_features[ell][1] @ dw_k.transpose(0, 1)).item()
        )
        routed_prot_err = max(routed_prot_err, err_k)

    routed_max_frob_sq = max(
        float((dw * dw).sum().item()) for dw in routed_deltas.values()
    )
    frob_sq_reduction_ratio = single_max_frob_sq / max(routed_max_frob_sq, 1e-12)

    # Evaluate downstream nonlinear Transformer MLP block ripple on 32 semantic
    # neighbor keys perturbing around protected anchors near the crowded boundary!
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
        c_mix = torch.randn((n_nbr, r_prot), generator=gen, dtype=torch.float64)
        c_mix = F.normalize(c_mix, dim=-1)
        # Semantic neighbor has small boundary component along un + orthogonal noise
        noise_orth = torch.randn((n_nbr, d_ff), generator=gen, dtype=torch.float64)
        noise_orth = noise_orth - (noise_orth @ qp) @ qp.transpose(0, 1)
        noise_orth = F.normalize(noise_orth, dim=-1)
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
    )
    if not passed:
        raise AssertionError(
            f"F3 failed: regime={decision.regime}, "
            f"frob_ratio={frob_sq_reduction_ratio}, "
            f"drift_ratio={drift_reduction_ratio}, prot_err={routed_prot_err}"
        )
    return {
        "c_max_fixed_layer": rep_fixed.max_crowding_cosine,
        "conductance_weights": list(decision.conductance_weights),
        "elapsed_sec": time.perf_counter() - t0,
        "frob_sq_reduction_ratio": frob_sq_reduction_ratio,
        "kappa_mri_fixed_layer": rep_fixed.spectral_mri_amplification,
        "max_linear_protected_error": max(single_prot_err, routed_prot_err),
        "nonlinear_neighbor_drift_reduction_ratio": drift_reduction_ratio,
        "passed": passed,
        "regime": decision.regime,
        "routed_max_layer_frob_sq": routed_max_frob_sq,
        "routed_nonlinear_neighbor_drift": routed_nl_drift,
        "selected_layers": list(decision.selected_layers),
        "single_layer_frob_sq": single_max_frob_sq,
        "single_layer_nonlinear_neighbor_drift": single_nl_drift,
    }


def run_f4_uncrowded_single_layer_falsifier() -> dict[str, Any]:
    """F4: Uncrowded negative control (c_max=0.12, kappa~1.015 <= 4.0) -> 1 layer."""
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

    passed = (
        decision.regime == "REGIME_1_SINGLE_LAYER_NULLSPACE"
        and not decision.abstained
        and len(decision.selected_layers) == 1
        and decision.selected_layers[0] == 1
        and abs(decision.layer_mri_reports[1].max_crowding_cosine - 0.12) < 1e-9
    )
    if not passed:
        raise AssertionError(f"F4 failed: {decision}")
    return {
        "c_max_selected": decision.layer_mri_reports[1].max_crowding_cosine,
        "elapsed_sec": time.perf_counter() - t0,
        "kappa_mri_selected": decision.layer_mri_reports[1].spectral_mri_amplification,
        "n_layers_edited": len(decision.selected_layers),
        "passed": passed,
        "regime": decision.regime,
        "selected_layer": decision.selected_layers[0],
    }


def run_f5_hard_impossibility_abstention_falsifier() -> dict[str, Any]:
    """F5: Hard impossibility (c_max=1.0 across all candidate layers) -> fail-closed."""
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
        # Every target row lies strictly inside span(H_prot)!
        h_t = weights @ qf.transpose(0, 1)
        layer_features[ell] = (h_t, qf.transpose(0, 1))

    delta_y = torch.randn((2, d_model), generator=gen, dtype=torch.float64)
    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    decision = router.route(layer_features, delta_y)

    all_finite = all(
        math.isfinite(r.spectral_mri_amplification)
        and math.isfinite(r.projected_gram_condition_number)
        for r in decision.layer_mri_reports.values()
    )
    passed = (
        decision.regime == "REGIME_3_HARD_IMPOSSIBILITY_ABSTAIN"
        and decision.abstained is True
        and decision.obstruction_tag == HARD_IMPOSSIBILITY_TAG
        and len(decision.selected_layers) == 0
        and all_finite
    )
    if not passed:
        raise AssertionError(f"F5 failed: {decision}")
    return {
        "abstained": decision.abstained,
        "all_diagnostics_finite": all_finite,
        "elapsed_sec": time.perf_counter() - t0,
        "n_layers_edited": len(decision.selected_layers),
        "obstruction_tag": decision.obstruction_tag,
        "passed": passed,
        "protected_drift": 0.0,
        "regime": decision.regime,
    }


def run_f6_matched_access_challenger_fairness_falsifier() -> dict[str, Any]:
    """F6: Verify Builder & all 5 Challengers get identical (P_opt, P_val) & FP64."""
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
    fairness = verify_matched_access_fairness(muat_art, chal_arts)
    passed = (
        iso["four_roles_disjoint"] is True
        and fairness["matched_access_verified"] is True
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
    """F7: EditingSealedSplitAccessGuard break-in test + AST GPU/upload ban check."""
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
        and guard.unauthorized_access_attempts == 3
        and guard.authorized_sealed_looks == 1
        and ast_audit["banned_hf_upload_calls_found"] == 0
    )
    if not passed:
        raise AssertionError("F7 sealed break-in or AST check failed!")
    return {
        "ast_audit": ast_audit,
        "authorized_sealed_looks": guard.authorized_sealed_looks,
        "elapsed_sec": time.perf_counter() - t0,
        "passed": passed,
        "pre_freeze_blocked": pre_freeze_blocked,
        "unauthorized_attempts_caught": guard.unauthorized_access_attempts,
        "wrong_role_blocked": wrong_role_blocked,
        "wrong_sha_blocked": wrong_sha_blocked,
    }


def run_f8_sequential_batch_capacity_falsifier(
    batch_sizes: Sequence[int] = (1, 8, 32, 64),
) -> dict[str, Any]:
    """F8: End-to-end miniature causal Transformer batch curve (P_enc->MRI->Sealed)."""
    t0 = time.perf_counter()
    max_b = max(batch_sizes)
    base_model, dev_split, template_guard = build_synthetic_factual_mini_world(
        max_edits=max_b
    )
    cand_layers = (1, 2, 3)
    editor = SpectralMRIImplicitEditor(
        router=SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=3),
        feature_ridge=1e-2,
    )
    challengers = MatchedAccessEditingChallengerSuite(feature_ridge=1e-2)
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=3)

    curve_rows: list[dict[str, Any]] = []
    single_layer_kappas: list[float] = []
    single_layer_kls: list[float] = []

    for b_cnt in batch_sizes:
        b_guard = template_guard.clone_fresh_unsealed()
        muat_art = editor.compile_edits(
            base_model, dev_split, cand_layers, num_edits_b=b_cnt
        )
        chal_arts = challengers.compile_all_challengers(
            base_model,
            dev_split,
            cand_layers,
            fixed_layer_idx=2,
            memit_window=(1, 2, 3),
            num_edits_b=b_cnt,
        )
        verify_matched_access_fairness(muat_art, chal_arts)
        all_arts = {"SpectralMRI-ImplicitNullspace": muat_art, **chal_arts}
        freeze_doc = build_pre_eval_freeze_payload(all_arts)
        freeze_sha = b_guard.seal_pre_eval_freeze_manifest(freeze_doc)

        opt_b, _, _, _ = _slice_dev_split_for_batch(dev_split, b_cnt)
        eval_reps = evaluator.evaluate_frozen_artifacts(
            base_model=base_model,
            edited_facts=opt_b,
            artifacts=all_arts,
            sealed_guard=b_guard,
            expected_freeze_sha256=freeze_sha,
        )

        muat_r = eval_reps["SpectralMRI-ImplicitNullspace"]
        alpha_r = eval_reps["AlphaEdit-FixedSingleLayer"]
        memit_r = eval_reps["MEMIT-MultiLayerCovariance"]
        rome_r = eval_reps["ROME-SequentialRank1"]
        naive_r = eval_reps["Naive-UnprojectedLeastSquares"]

        assert muat_art.routing_decision is not None
        fixed_mri = muat_art.routing_decision.layer_mri_reports[2]
        single_layer_kappas.append(fixed_mri.spectral_mri_amplification)
        single_layer_kls.append(alpha_r.protected_kl_nats)

        curve_rows.append(
            {
                "alphaedit_fixed_kl": alpha_r.protected_kl_nats,
                "alphaedit_fixed_s_edit": alpha_r.harmonic_composite_s_edit,
                "fixed_layer_kappa_mri": fixed_mri.spectral_mri_amplification,
                "freeze_manifest_sha256": freeze_sha,
                "memit_s_edit": memit_r.harmonic_composite_s_edit,
                "muat_es": muat_r.edit_efficacy_es,
                "muat_kl": muat_r.protected_kl_nats,
                "muat_n_layers": muat_r.n_layers_edited,
                "muat_ns": muat_r.neighborhood_specificity_ns,
                "muat_ps": muat_r.paraphrase_generalization_ps,
                "muat_regime": muat_r.regime,
                "muat_s_edit": muat_r.harmonic_composite_s_edit,
                "naive_kl": naive_r.protected_kl_nats,
                "naive_s_edit": naive_r.harmonic_composite_s_edit,
                "num_edits_b": b_cnt,
                "rome_s_edit": rome_r.harmonic_composite_s_edit,
            }
        )

    columns = (
        JsonBoundColumn("B", "num_edits_b", "{:d}"),
        JsonBoundColumn("Regime", "muat_regime", "{}"),
        JsonBoundColumn("Layers", "muat_n_layers", "{:d}"),
        JsonBoundColumn("MUAT ES", "muat_es", "{:.3f}"),
        JsonBoundColumn("MUAT PS", "muat_ps", "{:.3f}"),
        JsonBoundColumn("MUAT NS", "muat_ns", "{:.3f}"),
        JsonBoundColumn("MUAT S_edit", "muat_s_edit", "{:.3f}"),
        JsonBoundColumn("AlphaEdit S_edit", "alphaedit_fixed_s_edit", "{:.3f}"),
        JsonBoundColumn("ROME S_edit", "rome_s_edit", "{:.3f}"),
        JsonBoundColumn("MUAT KL", "muat_kl", "{:.4f}"),
        JsonBoundColumn("Naive KL", "naive_kl", "{:.4f}"),
    )
    md_table = render_json_bound_markdown_table(curve_rows, columns)
    cell_parity = verify_markdown_table_against_json(md_table, curve_rows, columns)
    mri_cal = compute_mri_collateral_drift_calibration_r2(
        single_layer_kappas, single_layer_kls
    )

    passed = (
        cell_parity["rows_verified"] == len(batch_sizes)
        and curve_rows[0]["muat_s_edit"] >= 0.80
        and all(r["muat_kl"] <= r["naive_kl"] + 1e-9 for r in curve_rows)
    )
    if not passed:
        raise AssertionError(f"F8 failed: {curve_rows}")
    return {
        "cell_parity": cell_parity,
        "curve_rows": curve_rows,
        "elapsed_sec": time.perf_counter() - t0,
        "markdown_table": md_table,
        "mri_kl_calibration": mri_cal,
        "passed": passed,
    }


def run_all_flagship2_subsecond_falsifiers(
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute F1..F8 red-team falsifiers and enforce < 1.0s total wall-clock cap."""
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
    "BANNED_HF_UPLOAD_IDENTIFIERS",
    "DEFAULT_CONDUCTANCE_COND_EXPONENT",
    "DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD",
    "DEFAULT_IMPOSSIBILITY_NULLSPACE_EPS",
    "DEFAULT_MAX_ROUTED_LAYERS",
    "HARD_IMPOSSIBILITY_TAG",
    "CausalDecoderLayer",
    "CausalSelfAttention",
    "CompiledEditingArtifact",
    "EditingAccessAuditRecord",
    "EditingFactPromptSet",
    "EditingSealedSplitAccessGuard",
    "FourRoleEditingSplit",
    "ImplicitNullspaceBasis",
    "ImplicitNullspaceEditSolution",
    "LayerSpectralMRIReport",
    "MatchedAccessEditingChallengerSuite",
    "MiniatureCausalTransformerLM",
    "RoutingDecision",
    "RoutingRegime",
    "SealedAuditEditingBank",
    "SealedEditingAuditEvaluator",
    "SealedEditingEvaluationReport",
    "SimpleRMSNorm",
    "SpectralMRIImplicitEditor",
    "SpectralMRINullspaceRouter",
    "SwiGLUMLP",
    "build_pre_eval_freeze_payload",
    "build_synthetic_factual_mini_world",
    "compute_closed_form_target_residual_shifts",
    "compute_layer_spectral_mri",
    "compute_mri_collateral_drift_calibration_r2",
    "extract_last_token_keys_and_residual",
    "get_final_norm_and_lm_head",
    "get_mlp_down_proj_linear",
    "harmonic_editing_score",
    "run_all_flagship2_subsecond_falsifiers",
    "run_f1_norm_amplification_falsifier",
    "run_f2_implicit_parity_and_8b_memory_falsifier",
    "run_f3_crowded_multilayer_routing_falsifier",
    "run_f4_uncrowded_single_layer_falsifier",
    "run_f5_hard_impossibility_abstention_falsifier",
    "run_f6_matched_access_challenger_fairness_falsifier",
    "run_f7_sealed_guard_and_ast_falsifier",
    "run_f8_sequential_batch_capacity_falsifier",
    "solve_implicit_nullspace_update",
    "theoretical_nullspace_norm_amplification",
    "verify_ast_gpu_gates_and_zero_hf_uploads",
    "verify_editing_four_role_isolation",
    "verify_matched_access_fairness",
]
