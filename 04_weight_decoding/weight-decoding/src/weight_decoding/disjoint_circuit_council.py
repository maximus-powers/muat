"""Disjoint circuit council slot packing and closed-loop DAgger linear readout calibration.

Eliminates quadratic softmax and SiLU cross-terms across multi-donor ensembles by
routing each donor's grouped-query attention heads and SwiGLU intermediate channels
into disjoint slots over a shared consensus subspace plus per-donor orthogonal
innovation subspaces, then calibrating only linear readouts on live trajectories
with zero post-compilation weight gradient steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .progressive_block_boosting import solve_covariance_weighted_cholesky_ridge


@dataclass(frozen=True)
class DisjointCouncilSpec:
    """Channel partition for consensus, per-donor orthogonal innovation and carrier buses."""

    d_donor: int
    num_donors: int
    innovation_rank: int
    carrier_channels: int = 0

    def __post_init__(self) -> None:
        if self.d_donor < 1 or self.num_donors < 1:
            raise ValueError("d_donor and num_donors must be at least 1")
        if self.innovation_rank < 0 or self.carrier_channels < 0:
            raise ValueError(
                "innovation_rank and carrier_channels must be non-negative"
            )

    @property
    def d_target(self) -> int:
        return (
            self.d_donor
            + self.num_donors * self.innovation_rank
            + self.carrier_channels
        )

    def consensus_slice(self) -> slice:
        return slice(0, self.d_donor)

    def donor_innovation_slice(self, donor_idx: int) -> slice:
        if not 0 <= donor_idx < self.num_donors:
            raise ValueError(
                f"donor_idx {donor_idx} out of range [0, {self.num_donors})"
            )
        start = self.d_donor + donor_idx * self.innovation_rank
        return slice(start, start + self.innovation_rank)

    def carrier_slice(self) -> slice:
        start = self.d_donor + self.num_donors * self.innovation_rank
        return slice(start, self.d_target)


@dataclass(frozen=True)
class PackedDisjointLayer:
    """Widened GQA and SwiGLU tensors with zero cross-donor nonlinear interference."""

    q_weight: Tensor
    k_weight: Tensor
    v_weight: Tensor
    o_weight: Tensor
    gate_weight: Tensor
    up_weight: Tensor
    down_weight: Tensor
    rms_norm_compensation: float


def _out_dtype(tensor: Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float64


def extract_orthogonal_innovation_bases(
    aligned_embeddings: Sequence[Tensor],
    rank: int,
) -> tuple[Tensor, Tensor]:
    """Extract per-donor orthonormal innovation bases B_k in R^{d_donor x rank} around consensus.

    Returns (bases, projected_residuals) with shapes (K, d_donor, rank) and (K, V, rank).
    """
    if len(aligned_embeddings) < 2:
        raise ValueError("Expected at least two gauge-aligned donor embeddings")
    v_size, d_donor = aligned_embeddings[0].shape
    if not 1 <= rank <= min(v_size, d_donor):
        raise ValueError("rank must lie in [1, min(vocab_size, d_donor)]")
    for emb in aligned_embeddings:
        if emb.shape != (v_size, d_donor) or not bool(torch.isfinite(emb).all()):
            raise ValueError(
                "All aligned_embeddings must be finite with identical (V, d) shape"
            )

    dtype = _out_dtype(aligned_embeddings[0])
    mats = [emb.double() for emb in aligned_embeddings]
    bary = torch.stack(mats, dim=0).mean(dim=0)

    bases: list[Tensor] = []
    projections: list[Tensor] = []
    for mat in mats:
        resid = mat - bary
        _, _, vh = torch.linalg.svd(resid, full_matrices=False)
        b_k = vh[:rank].T.contiguous()
        bases.append(b_k)
        projections.append(resid @ b_k)
    return (
        torch.stack(bases, dim=0).to(dtype),
        torch.stack(projections, dim=0).to(dtype),
    )


def pack_disjoint_gqa_and_swiglu_slots(
    spec: DisjointCouncilSpec,
    donor_qkv: Sequence[tuple[Tensor, Tensor, Tensor]],
    donor_o: Sequence[Tensor],
    donor_mlp: Sequence[tuple[Tensor, Tensor, Tensor]],
    *,
    innovation_bases: Tensor | None = None,
    output_weights: Sequence[float] | None = None,
    compensate_rmsnorm_width: bool = True,
) -> PackedDisjointLayer:
    """Pack donor GQA heads and SwiGLU neurons into disjoint slots of width spec.d_target.

    Input projections scale by sqrt(d_donor / d_target) when compensate_rmsnorm_width is
    True so a d_target-wide unit RMSNorm reproduces each donor's exact pre-activation scale
    on zero-padded consensus states without Softmax or SiLU cross-terms.
    """
    k_donors = spec.num_donors
    if (
        len(donor_qkv) != k_donors
        or len(donor_o) != k_donors
        or len(donor_mlp) != k_donors
    ):
        raise ValueError("Donor sequence lengths must equal spec.num_donors")

    if innovation_bases is not None and innovation_bases.shape != (
        k_donors,
        spec.d_donor,
        spec.innovation_rank,
    ):
        raise ValueError(
            "innovation_bases must have shape (K, d_donor, innovation_rank)"
        )

    if output_weights is None:
        w_out = [1.0 / float(k_donors)] * k_donors
    else:
        if len(output_weights) != k_donors or any(
            not math.isfinite(w) for w in output_weights
        ):
            raise ValueError("output_weights must be finite and match spec.num_donors")
        w_out = [float(w) for w in output_weights]

    d_don = spec.d_donor
    d_tgt = spec.d_target
    rms_comp = (
        math.sqrt(float(d_don) / float(d_tgt)) if compensate_rmsnorm_width else 1.0
    )

    first_q = donor_qkv[0][0]
    dtype = _out_dtype(first_q)
    device = first_q.device

    q_rows_total = 0
    kv_rows_total = 0
    inter_total = 0
    for idx in range(k_donors):
        wq, wk, wv = donor_qkv[idx]
        wo = donor_o[idx]
        wg, wu, wd = donor_mlp[idx]
        if (
            wq.ndim != 2
            or wk.ndim != 2
            or wv.ndim != 2
            or wo.ndim != 2
            or wg.ndim != 2
            or wu.ndim != 2
            or wd.ndim != 2
        ):
            raise ValueError("All donor attention and MLP weights must be 2D")
        if (
            wq.shape[1] != d_don
            or wk.shape[1] != d_don
            or wv.shape[1] != d_don
            or wk.shape[0] != wv.shape[0]
            or wo.shape != (d_don, wq.shape[0])
            or wg.shape[1] != d_don
            or wu.shape != wg.shape
            or wd.shape != (d_don, wg.shape[0])
        ):
            raise ValueError(f"Incompatible tensor dimensions for donor {idx}")
        q_rows_total += wq.shape[0]
        kv_rows_total += wk.shape[0]
        inter_total += wg.shape[0]

    q_pack = torch.zeros((q_rows_total, d_tgt), dtype=torch.float64, device=device)
    k_pack = torch.zeros((kv_rows_total, d_tgt), dtype=torch.float64, device=device)
    v_pack = torch.zeros((kv_rows_total, d_tgt), dtype=torch.float64, device=device)
    o_pack = torch.zeros((d_tgt, q_rows_total), dtype=torch.float64, device=device)
    g_pack = torch.zeros((inter_total, d_tgt), dtype=torch.float64, device=device)
    u_pack = torch.zeros((inter_total, d_tgt), dtype=torch.float64, device=device)
    d_pack = torch.zeros((d_tgt, inter_total), dtype=torch.float64, device=device)

    q_cur = 0
    kv_cur = 0
    m_cur = 0
    for idx in range(k_donors):
        wq, wk, wv = (t.double() for t in donor_qkv[idx])
        wo = donor_o[idx].double()
        wg, wu, wd = (t.double() for t in donor_mlp[idx])
        q_end = q_cur + wq.shape[0]
        kv_end = kv_cur + wk.shape[0]
        m_end = m_cur + wg.shape[0]

        q_pack[q_cur:q_end, :d_don] = wq * rms_comp
        k_pack[kv_cur:kv_end, :d_don] = wk * rms_comp
        v_pack[kv_cur:kv_end, :d_don] = wv * rms_comp
        g_pack[m_cur:m_end, :d_don] = wg * rms_comp
        u_pack[m_cur:m_end, :d_don] = wu * rms_comp

        if innovation_bases is not None and spec.innovation_rank > 0:
            b_k = innovation_bases[idx].double()
            inno_sl = spec.donor_innovation_slice(idx)
            q_pack[q_cur:q_end, inno_sl] = (wq @ b_k) * rms_comp
            k_pack[kv_cur:kv_end, inno_sl] = (wk @ b_k) * rms_comp
            v_pack[kv_cur:kv_end, inno_sl] = (wv @ b_k) * rms_comp
            g_pack[m_cur:m_end, inno_sl] = (wg @ b_k) * rms_comp
            u_pack[m_cur:m_end, inno_sl] = (wu @ b_k) * rms_comp

        o_pack[:d_don, q_cur:q_end] = w_out[idx] * wo
        d_pack[:d_don, m_cur:m_end] = w_out[idx] * wd

        q_cur = q_end
        kv_cur = kv_end
        m_cur = m_end

    return PackedDisjointLayer(
        q_weight=q_pack.to(dtype),
        k_weight=k_pack.to(dtype),
        v_weight=v_pack.to(dtype),
        o_weight=o_pack.to(dtype),
        gate_weight=g_pack.to(dtype),
        up_weight=u_pack.to(dtype),
        down_weight=d_pack.to(dtype),
        rms_norm_compensation=rms_comp,
    )


def calibrate_dagger_linear_readout(
    spec: DisjointCouncilSpec,
    live_slot_features: Tensor,
    target_residual_delta: Tensor,
    *,
    ridge: float = 1e-2,
    prior_readout: Tensor | None = None,
) -> Tensor:
    """Solve closed-loop DAgger Cholesky ridge for a disjoint-slot linear readout.

    Writes exclusively to the shared consensus channels [:spec.d_donor] while keeping
    per-donor innovation and constant carrier channels [spec.d_donor:] identically zero.
    """
    if live_slot_features.ndim != 2 or target_residual_delta.ndim != 2:
        raise ValueError("live_slot_features and target_residual_delta must be 2D")
    n_samples, slot_width = live_slot_features.shape
    if target_residual_delta.shape[0] != n_samples or target_residual_delta.shape[
        1
    ] not in (
        spec.d_donor,
        spec.d_target,
    ):
        raise ValueError("target_residual_delta must have width d_donor or d_target")

    dtype = _out_dtype(live_slot_features)
    target_consensus = target_residual_delta[:, : spec.d_donor].double()

    prior_consensus: Tensor | None = None
    if prior_readout is not None:
        if prior_readout.shape not in (
            (spec.d_donor, slot_width),
            (spec.d_target, slot_width),
        ):
            raise ValueError("prior_readout has incompatible shape")
        prior_consensus = prior_readout[: spec.d_donor, :].double()

    w_consensus = solve_covariance_weighted_cholesky_ridge(
        live_slot_features.double(),
        target_consensus,
        ridge=ridge,
        prior_weight=prior_consensus,
    )
    full_readout = torch.zeros(
        (spec.d_target, slot_width),
        dtype=torch.float64,
        device=live_slot_features.device,
    )
    full_readout[: spec.d_donor, :] = w_consensus
    return full_readout.to(dtype)
