"""Layer-wise orthogonal residual gauge recovery on Apple Accelerate float64 AMX."""

from __future__ import annotations

import math
from dataclasses import dataclass

import scipy.linalg
import torch


@dataclass
class DonorGaugeBundle:
    """Recovered canonical residual gauges and specialist innovation subspaces."""

    donor_ids: list[str]
    donor_weights: dict[str, float]
    embed_scale_factors: list[float]
    u_layers: list[list[torch.Tensor]]  # [31][num_donors] of shape [576, 576] float64
    u30_exact: list[torch.Tensor]       # [num_donors] of shape [576, 576] float64
    innov_bases: list[torch.Tensor]     # [num_donors] of shape [576, 95] float64
    active_subspace_proj: torch.Tensor  # [576, 576] float64 projector onto active canonical subspace
    embed_procrustes_audit: dict[str, float]


def gesvd_svd(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic float64 SVD using LAPACK gesvd driver."""
    arr = mat.detach().cpu().to(torch.float64).numpy()
    u, s, vt = scipy.linalg.svd(arr, full_matrices=False, lapack_driver="gesvd")
    return torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(vt)


def polar_gesvd(mat: torch.Tensor) -> torch.Tensor:
    """Orthogonal polar factor U @ V^T in float64 via gesvd."""
    u, _, vt = gesvd_svd(mat)
    return u @ vt


def cholesky_solve_ridge(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Solve (gram + ridge * I) X = rhs in float64 via Cholesky factorization."""
    d = gram.shape[0]
    reg_gram = 0.5 * (gram + gram.T) + ridge * torch.eye(d, dtype=torch.float64)
    chol = torch.linalg.cholesky(reg_gram)
    return torch.cholesky_solve(rhs, chol)


def subspace_procrustes_similarity(cand_emb: torch.Tensor, donor_emb: torch.Tensor) -> float:
    """Dimension-generalized nuclear-norm Procrustes similarity for audit (< 0.88)."""
    a = cand_emb.detach().cpu().to(torch.float64)
    b = donor_emb.detach().cpu().to(torch.float64)
    na = float(torch.linalg.norm(a).item())
    nb = float(torch.linalg.norm(b).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    m = a.shape[0]
    d_max = max(a.shape[1], b.shape[1])
    cov = b.T @ a  # [576, d_cand]
    _, s, _ = gesvd_svd(cov)
    raw_sim = float(s.sum().item()) / (na * nb)
    baseline = 0.85 * math.sqrt(min(m, d_max) / max(m, d_max)) if m >= 4 * d_max else 0.0
    adj = (raw_sim - baseline) / max(1.0 - baseline, 1e-6)
    return max(0.0, min(1.0, adj))


def partial_isometry_procrustes(
    probe_scr: torch.Tensor,
    target_canon: torch.Tensor,
    rank_k: int,
) -> torch.Tensor:
    """Rank-k partial isometry mapping scrambled probe subspace into canonical basis."""
    up, _, vtp = gesvd_svd(probe_scr)
    k = min(rank_k, up.shape[1], vtp.shape[0])
    up_k = up[:, :k]
    vt_k = vtp[:k, :]  # [k, 576]
    cross = up_k.T @ target_canon  # [k, 576]
    um, _, vtm = gesvd_svd(cross)
    return vt_k.T @ (um @ vtm)  # [576, 576] partial isometry of exact rank k


def recover_donor_gauges(
    donor_ids: list[str],
    donor_sds: list[dict[str, torch.Tensor]],
    donor_probes: list[dict[str, torch.Tensor]],
    donor_weights: dict[str, float],
    mode: str = "sequential_30_layer",
    rank_k: int = 80,
    innov_dim: int = 95,
    innov_scale: float = 1.35,
) -> DonorGaugeBundle:
    """Recover shared-vocab embedding gauges, exact endpoint U_30, and 30-layer gauges."""
    weights_vec = [float(donor_weights[d]) for d in donor_ids]
    active_indices = [i for i, w in enumerate(weights_vec) if w > 0.0]

    embeds = [sd["model.embed_tokens.weight"].to(torch.float64) for sd in donor_sds]
    lm_heads = [sd["lm_head.weight"].to(torch.float64) for sd in donor_sds]
    norms = [float(e.norm().item()) for e in embeds]

    # Target shared Frobenius scale = geometric mean across active donors
    log_norm_mean = sum(weights_vec[i] * math.log(norms[i]) for i in active_indices) / max(
        sum(weights_vec[i] for i in active_indices), 1e-12
    )
    target_norm = math.exp(log_norm_mean)
    scale_factors = [target_norm / n for n in norms]
    embeds_unit = [e / n for e, n in zip(embeds, norms)]

    # Generalized Orthogonal Procrustes across all 49,152 shared vocabulary rows
    ref_idx = active_indices[1] if len(active_indices) > 1 else active_indices[0]
    u0_list = [
        torch.eye(576, dtype=torch.float64)
        if i == ref_idx
        else polar_gesvd(embeds_unit[i].T @ embeds_unit[ref_idx])
        for i in range(len(donor_ids))
    ]
    for _ in range(4):
        consensus = sum(
            weights_vec[i] * (embeds_unit[i] @ u0_list[i]) for i in active_indices
        )
        u0_list = [polar_gesvd(embeds_unit[i].T @ consensus) for i in range(len(donor_ids))]

    # Apply a deterministic orthogonal basis rotation (QR of fixed seed) so canonical basis
    # is symmetric across all donors rather than privilegiating ref_idx's coordinate axes
    gen = torch.Generator().manual_seed(20261219)
    q_sym = polar_gesvd(torch.randn(576, 576, dtype=torch.float64, generator=gen))
    u0_list = [u @ q_sym for u in u0_list]

    # Exact l = 30 endpoint gauge U_{m, 30} = Polar(E_m^+ L_m)^T @ U_{m, 0} via Cholesky + gesvd
    u30_exact: list[torch.Tensor] = []
    for m in range(len(donor_ids)):
        ete = embeds[m].T @ embeds[m]
        etl = embeds[m].T @ lm_heads[m]
        trace_scale = float(torch.trace(ete).item()) / 576.0
        m_el = cholesky_solve_ridge(ete, etl, ridge=1e-8 * trace_scale)
        q0_q30t = polar_gesvd(m_el)
        u30_exact.append(q0_q30t.T @ u0_list[m])

    # Extract each donor's top-96 orthogonal embedding innovation directions
    e_scaled_canon = [
        (embeds[m] * scale_factors[m]) @ u0_list[m] for m in range(len(donor_ids))
    ]
    e_shared = sum(weights_vec[i] * e_scaled_canon[i] for i in active_indices)
    innov_bases: list[torch.Tensor] = []
    innov_blocks: list[torch.Tensor] = []
    for m in range(len(donor_ids)):
        diff = e_scaled_canon[m] - e_shared  # [49152, 576]
        _, _, vt_diff = gesvd_svd(diff)
        v_m = vt_diff[:innov_dim, :].T.contiguous()  # [576, 96]
        innov_bases.append(v_m)
        w_m = weights_vec[m]
        block = (innov_scale * math.sqrt(max(w_m, 0.0))) * (diff @ v_m)
        innov_blocks.append(block)

    carrier_preview = torch.zeros(embeds[0].shape[0], len(donor_ids), dtype=torch.float64)
    cand_embed_preview = torch.cat([e_shared] + innov_blocks + [carrier_preview], dim=1)  # [49152, 864]
    procrustes_audit = {
        donor_ids[m]: round(subspace_procrustes_similarity(cand_embed_preview, embeds[m]), 5)
        for m in range(len(donor_ids))
    }

    # Build active canonical subspace projector at layer 30 from pooled aligned layer_30_in probes
    p30_canon_list = [
        donor_probes[m]["layer_30_in"].to(torch.float64) @ u30_exact[m]
        for m in range(len(donor_ids))
    ]
    p30_pooled = torch.cat(
        [
            math.sqrt(weights_vec[i])
            * (p30_canon_list[i] / (p30_canon_list[i].norm() + 1e-12))
            for i in active_indices
        ],
        dim=0,
    )
    _, _, vt_pool = gesvd_svd(p30_pooled)
    k_proj = min(rank_k, vt_pool.shape[0])
    v_active = vt_pool[:k_proj, :].T  # [576, k_proj]
    active_proj = v_active @ v_active.T

    if mode == "embed_only":
        # Round 1: apply shared-vocab U_{m, 0} uniformly without 30-layer sequential gauge recovery
        u_layers = [[u0_list[m].clone() for m in range(len(donor_ids))] for _ in range(31)]
    elif mode == "sequential_30_layer":
        # Round 2-4: sequential 30-layer residual gauge recovery anchored at exact U_0 and U_30
        u_layers = [[torch.zeros(576, 576, dtype=torch.float64) for _ in donor_ids] for _ in range(31)]
        u_layers[0] = [u.clone() for u in u0_list]
        u_layers[30] = [u30_exact[m].clone() for m in range(len(donor_ids))]

        # Multi-donor consensus probe trajectory backward from exact U_30 -> l = 29..1
        p_cur_canon = [p30_canon_list[m].clone() for m in range(len(donor_ids))]
        for l_idx in range(29, 0, -1):
            # Shared multi-donor canonical target at l_idx + 1 blends donor's own trajectory + consensus
            p_cons = sum(
                weights_vec[i] * (p_cur_canon[i] / (p_cur_canon[i].norm() + 1e-12))
                for i in active_indices
            )
            for m in range(len(donor_ids)):
                pl = donor_probes[m][f"layer_{l_idx:02d}_in"].to(torch.float64)
                own_normed = p_cur_canon[m] / (p_cur_canon[m].norm() + 1e-12)
                p30_normed = p30_canon_list[m] / (p30_canon_list[m].norm() + 1e-12)
                target = 0.65 * own_normed + 0.25 * p_cons + 0.10 * p30_normed
                u_ml = partial_isometry_procrustes(pl, target, rank_k=rank_k)
                u_layers[l_idx][m] = u_ml
                p_cur_canon[m] = pl @ u_ml
    else:
        raise ValueError(f"Unknown gauge recovery mode: {mode}")

    return DonorGaugeBundle(
        donor_ids=donor_ids,
        donor_weights=donor_weights,
        embed_scale_factors=scale_factors,
        u_layers=u_layers,
        u30_exact=u30_exact,
        innov_bases=innov_bases,
        active_subspace_proj=active_proj,
        embed_procrustes_audit=procrustes_audit,
    )
