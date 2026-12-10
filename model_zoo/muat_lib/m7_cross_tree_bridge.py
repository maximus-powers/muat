"""M7 Cross-Tree & Cross-Architecture k-Anchor Bridge.

Aligns hidden representations and ProbeX linear weight readouts across
independent-seed training trees (unknown Q in O(d)) or heterogeneous widths using
k shared behavioral anchor prompts.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AnchorBridgeAlignment:
    """Fitted k-anchor cross-tree / cross-architecture alignment operator."""

    bridge_matrix: torch.Tensor
    num_anchors: int
    orthogonal_constrained: bool
    anchor_fit_rel_error: float


def fit_orthogonal_procrustes_bridge(
    h_source_anchors: torch.Tensor,
    h_target_anchors: torch.Tensor,
) -> AnchorBridgeAlignment:
    """Fit orthogonal bridge Q in O(d) minimizing ||H_target - H_source @ Q^T||_F.

    Given H_A = X_anc @ W_1A^T and H_B = X_anc @ (Q W_1A)^T = H_A @ Q^T, recovers Q
    exactly whenever k >= d anchor activations span R^d.
    """
    ha = h_source_anchors.to(torch.float64)
    hb = h_target_anchors.to(torch.float64)
    if ha.shape != hb.shape:
        raise ValueError("Orthogonal Procrustes requires matching (k_anchors, d_hid).")
    m_cov = hb.transpose(0, 1) @ ha
    u, _, vh = torch.linalg.svd(m_cov, full_matrices=False)
    q_hat = u @ vh
    denom = float(torch.linalg.norm(hb).item())
    err = float(torch.linalg.norm(hb - ha @ q_hat.transpose(0, 1)).item()) / max(
        denom, 1e-12
    )
    return AnchorBridgeAlignment(
        bridge_matrix=q_hat.to(h_source_anchors.dtype),
        num_anchors=int(ha.shape[0]),
        orthogonal_constrained=True,
        anchor_fit_rel_error=err,
    )


def fit_ridge_cross_arch_bridge(
    h_source_anchors: torch.Tensor,
    h_target_anchors: torch.Tensor,
    ridge: float = 1e-3,
) -> AnchorBridgeAlignment:
    """Fit linear ridge bridge B: R^{d_src} -> R^{d_tgt} across mismatched widths/archs."""
    ha = h_source_anchors.to(torch.float64)
    hb = h_target_anchors.to(torch.float64)
    k_anc = int(ha.shape[0])
    gram = ha @ ha.transpose(0, 1)
    reg = max(ridge, 1e-12) * torch.eye(k_anc, dtype=torch.float64, device=ha.device)
    alpha = torch.linalg.solve(gram + reg, hb)
    b_mat = alpha.transpose(0, 1) @ ha
    denom = float(torch.linalg.norm(hb).item())
    err = float(torch.linalg.norm(hb - ha @ b_mat.transpose(0, 1)).item()) / max(
        denom, 1e-12
    )
    return AnchorBridgeAlignment(
        bridge_matrix=b_mat.to(h_source_anchors.dtype),
        num_anchors=k_anc,
        orthogonal_constrained=False,
        anchor_fit_rel_error=err,
    )


def align_cross_tree_weight_matrix(
    weight_target_tree: torch.Tensor,
    bridge: AnchorBridgeAlignment,
) -> torch.Tensor:
    """Transport cross-tree first-layer weight Q @ W_1 back into canonical W_1 frame."""
    q64 = bridge.bridge_matrix.to(torch.float64)
    w64 = weight_target_tree.to(torch.float64)
    aligned = q64.transpose(0, 1) @ w64
    return aligned.to(weight_target_tree.dtype)
