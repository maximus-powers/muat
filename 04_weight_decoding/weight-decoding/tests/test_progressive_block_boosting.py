from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from weight_decoding.progressive_block_boosting import (
    boost_residual_sublayer_closed_loop,
    match_and_fuse_swiglu_neurons,
    project_rope_frequencies_orthogonal,
    solve_covariance_weighted_cholesky_ridge,
)


def test_planted_swiglu_permutation_and_sign_recovery() -> None:
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/progressive_block_boosting.json"
        ).read_text()
    )
    assert 0.5 in config["neuron_fusion_blend"]
    gen = torch.Generator(device="cpu").manual_seed(77)
    d_model, hidden, n_probes = 12, 20, 96

    wg = torch.randn((hidden, d_model), generator=gen, dtype=torch.float64)
    wu = torch.randn((hidden, d_model), generator=gen, dtype=torch.float64)
    wd = torch.randn((d_model, hidden), generator=gen, dtype=torch.float64)
    probes = torch.randn((n_probes, d_model), generator=gen, dtype=torch.float64)

    # Apply a secret permutation pi and random simultaneous sign flips on (wu, wd).
    true_perm = torch.randperm(hidden, generator=gen)
    inv_perm = torch.argsort(true_perm)
    flips = torch.where(
        torch.arange(hidden) % 2 == 0,
        torch.tensor(-1.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
    )
    dg = wg.index_select(0, inv_perm)
    du = (wu * flips.unsqueeze(1)).index_select(0, inv_perm)
    dd = (wd * flips.unsqueeze(0)).index_select(1, inv_perm)

    fg, fu, fd, recovered_perm = match_and_fuse_swiglu_neurons(
        wg, wu, wd, dg, du, dd, probes, blend=0.5
    )
    assert torch.equal(recovered_perm, true_perm)

    ref_out = (F.silu(probes @ wg.T) * (probes @ wu.T)) @ wd.T
    fused_out = (F.silu(probes @ fg.T) * (probes @ fu.T)) @ fd.T
    naive_out = (
        F.silu(probes @ (0.5 * (wg + dg)).T) * (probes @ (0.5 * (wu + du)).T)
    ) @ (0.5 * (wd + dd)).T

    torch.testing.assert_close(fused_out, ref_out, atol=1e-11, rtol=1e-11)
    assert float(torch.linalg.norm(naive_out - ref_out)) > 5.0


def test_covariance_weighted_boosting_and_orthogonal_rope_projection() -> None:
    gen = torch.Generator(device="cpu").manual_seed(88)
    n_samples, d_feat, d_model = 80, 16, 10
    h_student = torch.randn((n_samples, d_model), generator=gen, dtype=torch.float64)
    phi = torch.randn((n_samples, d_feat), generator=gen, dtype=torch.float64)
    true_w = torch.randn((d_model, d_feat), generator=gen, dtype=torch.float64)
    noise = 0.05 * torch.randn((n_samples, d_model), generator=gen, dtype=torch.float64)
    h_teacher = h_student + phi @ true_w.T + noise

    weights = torch.ones(n_samples, dtype=torch.float64)
    weights[:16] = 8.0
    w_fit = solve_covariance_weighted_cholesky_ridge(
        phi, h_teacher - h_student, ridge=1e-4, sample_weights=weights
    )
    assert w_fit.shape == (d_model, d_feat)

    boost = boost_residual_sublayer_closed_loop(
        h_student,
        phi,
        h_teacher,
        ridge=1e-3,
        sample_weights=weights,
        step_shrinkage=0.85,
    )
    assert boost.post_boost_rel_error < 0.25 * boost.pre_boost_rel_error
    assert 0.5 < boost.applied_gain <= 2.5

    projectors = project_rope_frequencies_orthogonal(
        head_dim=64,
        target_theta=50000.0,
        donor_thetas=(10000.0, 50000.0, 100000.0),
    )
    assert len(projectors) == 3
    total_rank = 0
    proj_sum = torch.zeros((64, 64), dtype=torch.float64)
    for idx_a, p_a in enumerate(projectors):
        total_rank += round(float(torch.trace(p_a @ p_a.T)))
        proj_sum = proj_sum + (p_a @ p_a.T)
        for idx_b, p_b in enumerate(projectors):
            if idx_a != idx_b:
                assert float(torch.linalg.norm(p_a.T @ p_b)) == 0.0
    assert total_rank == 64
    torch.testing.assert_close(
        proj_sum, torch.eye(64, dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
