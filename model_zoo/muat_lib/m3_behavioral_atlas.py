"""M3 Behavioral Atlas: Key-Sorted PCA/Poly Charts, NW Smoothing, & Group Locators.

Provides permutation-invariant behavioral coordinate charts and additive vs.
multiplicative group-cardinality locators for functional weight compilation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WhitenedPCARidgeChart:
    """Fitted key-sorted whitened PCA + linear ridge coordinate chart."""

    feature_mean: torch.Tensor
    proj_basis: torch.Tensor
    inv_std: torch.Tensor
    ridge_weights: torch.Tensor
    coord_mean: torch.Tensor


def fit_whitened_pca_ridge_chart(
    cal_features: torch.Tensor,
    cal_coords: torch.Tensor,
    n_components: int = 8,
    ridge_alpha: float = 1e-2,
) -> WhitenedPCARidgeChart:
    """Fit an exact prompt-order-invariant whitened PCA + ridge coordinate chart."""
    x64 = cal_features.to(torch.float64)
    y64 = cal_coords.to(torch.float64)
    f_mean = x64.mean(dim=0, keepdim=True)
    y_mean = y64.mean(dim=0, keepdim=True)
    xc = x64 - f_mean
    yc = y64 - y_mean

    _, s_vals, vh = torch.linalg.svd(xc, full_matrices=False)
    k = min(n_components, int(vh.shape[0]))
    basis = vh[:k, :].transpose(0, 1)
    z_proj = xc @ basis
    std = (s_vals[:k] / max(float(x64.shape[0] - 1), 1.0) ** 0.5).clamp_min(1e-8)
    inv_std = 1.0 / std
    z_white = z_proj * inv_std.unsqueeze(0)

    gram = z_white.transpose(0, 1) @ z_white
    reg = ridge_alpha * torch.eye(k, dtype=torch.float64, device=x64.device)
    w_ridge = torch.linalg.solve(gram + reg, z_white.transpose(0, 1) @ yc)

    return WhitenedPCARidgeChart(
        feature_mean=f_mean,
        proj_basis=basis,
        inv_std=inv_std,
        ridge_weights=w_ridge,
        coord_mean=y_mean,
    )


def predict_whitened_pca_ridge_chart(
    chart: WhitenedPCARidgeChart,
    features: torch.Tensor,
) -> torch.Tensor:
    """Predict behavioral coordinates from canonical-keyed feature vectors."""
    x64 = features.to(torch.float64)
    z_white = ((x64 - chart.feature_mean) @ chart.proj_basis) * chart.inv_std.unsqueeze(0)
    preds = z_white @ chart.ridge_weights + chart.coord_mean
    return preds.to(features.dtype)


def degree2_polynomial_features(coords: torch.Tensor) -> torch.Tensor:
    """Expand coordinate vector z into [1, z_i, z_i * z_j (i <= j)]."""
    if coords.ndim == 1:
        coords = coords.unsqueeze(0)
    n_batch, dim = int(coords.shape[0]), int(coords.shape[1])
    parts = [torch.ones((n_batch, 1), dtype=coords.dtype, device=coords.device), coords]
    for i in range(dim):
        for j in range(i, dim):
            parts.append((coords[:, i] * coords[:, j]).unsqueeze(1))
    return torch.cat(parts, dim=1)


def nadaraya_watson_interpolate(
    query_coords: torch.Tensor,
    cal_coords: torch.Tensor,
    cal_targets: torch.Tensor,
    bandwidth: float = 0.25,
) -> torch.Tensor:
    """Nadaraya-Watson Gaussian kernel smoother over calibration behavioral coordinates."""
    q64 = query_coords.to(torch.float64)
    c64 = cal_coords.to(torch.float64)
    t64 = cal_targets.to(torch.float64)
    sq_dist = torch.cdist(q64, c64, p=2.0) ** 2
    logits = -sq_dist / max(2.0 * (bandwidth**2), 1e-12)
    weights = torch.softmax(logits, dim=-1)
    flat_t = t64.reshape(t64.shape[0], -1)
    out = (weights @ flat_t).reshape(q64.shape[0], *t64.shape[1:])
    return out.to(cal_targets.dtype)


def locate_sorted_distance_gap_cluster(
    sorted_distances: torch.Tensor,
    mode: str = "additive",
    eps: float = 1e-4,
) -> tuple[int, float]:
    """Locate primary group cardinality from sorted pairwise behavioral distances.

    Supports both frozen C1-E ``additive`` gap and S1 ``multiplicative`` ratio gap,
    explicitly returning ``(inferred_group_cardinality, winning_gap_score)``.
    """
    dists = sorted_distances.to(torch.float64).flatten()
    if dists.numel() < 2:
        return int(dists.numel()), 0.0
    if mode == "additive":
        gaps = dists[1:] - dists[:-1]
    elif mode == "multiplicative":
        gaps = (dists[1:] + eps) / (dists[:-1] + eps)
    else:
        raise ValueError(f"Unknown gap locator mode: {mode}")
    best_idx = int(torch.argmax(gaps).item())
    return best_idx + 1, float(gaps[best_idx].item())
