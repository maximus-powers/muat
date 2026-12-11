"""Deterministic <1s finite falsifiers for Wave-6 Lean laws (#66..#70)."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_zoo.muat_lib import (
    m4_pre_edit_mri,
    m5_compilation_engine,
    m8_scaling_metrology,
)


def _enumerate_product_trajectories(
    p: torch.Tensor,
    repeats_r: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (weights, label_counts) across all k^R outcomes in Fin R -> Fin k."""
    k = int(p.numel())
    tuples = list(itertools.product(range(k), repeat=repeats_r))
    traj = torch.tensor(tuples, dtype=torch.long)
    weights = p[traj].prod(dim=1)
    counts = torch.zeros((len(tuples), k), dtype=torch.float64)
    for c in range(k):
        counts[:, c] = (traj == c).sum(dim=1).to(torch.float64)
    return weights, counts


def test_wave6_thm66_histogram_excess_brier_and_collision_unbiasedness() -> None:
    p = torch.tensor([0.50, 0.30, 0.20], dtype=torch.float64)
    q1 = torch.tensor([0.40, 0.35, 0.25], dtype=torch.float64)
    q2 = torch.tensor([0.25, 0.55, 0.20], dtype=torch.float64)
    true_excess_q1 = float(((q1 - p) ** 2).sum().item())
    true_excess_q2 = float(((q2 - p) ** 2).sum().item())
    p_norm_sq = float((p**2).sum().item())

    for r_draws in (1, 2, 3, 4):
        w, counts = _enumerate_product_trajectories(p, r_draws)
        assert abs(float(w.sum().item()) - 1.0) < 1e-14
        p_hat = counts / float(r_draws)
        apparent_sq = ((q1.unsqueeze(0) - p_hat) ** 2).sum(dim=1)
        exp_apparent = float((w * apparent_sq).sum().item())
        analytic = true_excess_q1 + (1.0 - p_norm_sq) / float(r_draws)
        assert abs(exp_apparent - analytic) < 1e-14

        if r_draws >= 2:
            coll_est = (counts * (counts - 1.0)).sum(dim=1) / (
                float(r_draws) * float(r_draws - 1)
            )
            exp_coll = float((w * coll_est).sum().item())
            assert abs(exp_coll - p_norm_sq) < 1e-14

            unbiased_per_traj = apparent_sq - (1.0 - coll_est) / float(r_draws)
            exp_unbiased = float((w * unbiased_per_traj).sum().item())
            assert abs(exp_unbiased - true_excess_q1) < 1e-14

            # Also verify parity with m8_scaling_metrology on uniform fair-coin trajectories
            fair = torch.tensor([0.5, 0.5], dtype=torch.float64)
            _, fair_counts = _enumerate_product_trajectories(fair, r_draws)
            q_fair_rep = fair.unsqueeze(0).expand(fair_counts.shape[0], -1)
            assert (
                abs(
                    m8_scaling_metrology.unbiased_histogram_excess_brier(
                        fair_counts, q_fair_rep
                    )
                )
                < 1e-15
            )

    # Sharp calibrated binary coin counterexample: R = 1, 3, 8 -> 1/2, 1/6, 1/16
    fair_p = torch.tensor([0.5, 0.5], dtype=torch.float64)
    assert abs(float(((fair_p - fair_p) ** 2).sum().item())) < 1e-15
    for r_coin, expected_floor in ((1, 0.5), (3, 1.0 / 6.0), (8, 1.0 / 16.0)):
        w_c, counts_c = _enumerate_product_trajectories(fair_p, r_coin)
        p_hat_c = counts_c / float(r_coin)
        app_c = ((fair_p.unsqueeze(0) - p_hat_c) ** 2).sum(dim=1)
        assert abs(float((w_c * app_c).sum().item()) - expected_floor) < 1e-15

    # R = 1 paired-difference cancellation of unknown (1 - ||p||_2^2) floor
    eye3 = torch.eye(3, dtype=torch.float64)
    brier_q1 = ((q1.unsqueeze(0) - eye3) ** 2).sum(dim=1)
    brier_q2 = ((q2.unsqueeze(0) - eye3) ** 2).sum(dim=1)
    exp_diff_r1 = float((p * (brier_q1 - brier_q2)).sum().item())
    assert abs(exp_diff_r1 - (true_excess_q1 - true_excess_q2)) < 1e-15


def test_wave6_thm67_weighted_dual_gram_woodbury_and_imbalance_crowding() -> None:
    gen = torch.Generator().manual_seed(20260667)
    m_rows, d_hid, c_out = 24, 40, 5
    h_mat = torch.randn((m_rows, d_hid), generator=gen, dtype=torch.float64)
    y_mat = torch.randn((m_rows, c_out), generator=gen, dtype=torch.float64)
    w_vec = torch.linspace(0.2, 2.5, m_rows, dtype=torch.float64)
    lam = 0.35

    w_diag = torch.diag(w_vec)
    w_half = torch.diag(torch.sqrt(w_vec))
    eye_d = torch.eye(d_hid, dtype=torch.float64)
    eye_m = torch.eye(m_rows, dtype=torch.float64)

    primal_op = h_mat.T @ w_diag @ h_mat + lam * eye_d
    dual_sym_op = w_half @ h_mat @ h_mat.T @ w_half + lam * eye_m
    dual_asym_op = h_mat @ h_mat.T @ w_diag + lam * eye_m

    assert torch.allclose(
        (h_mat.T @ w_half) @ dual_sym_op,
        primal_op @ (h_mat.T @ w_half),
        atol=1e-12,
    )
    assert torch.allclose(
        (h_mat.T @ w_diag) @ dual_asym_op,
        primal_op @ (h_mat.T @ w_diag),
        atol=1e-12,
    )

    dw_primal = torch.linalg.solve(primal_op, h_mat.T @ w_diag @ y_mat)
    alpha_dual = torch.linalg.solve(dual_sym_op, w_half @ y_mat)
    dw_dual = h_mat.T @ w_half @ alpha_dual
    assert torch.allclose(dw_primal, dw_dual, atol=1e-12)

    # Multi-dimensional k-fold majority replication invariance under balanced weights
    n_maj, n_rare, k_rep = 14, 4, 3
    h_maj = torch.randn((n_maj, 8), generator=gen, dtype=torch.float64)
    y_maj = torch.randn((n_maj, 3), generator=gen, dtype=torch.float64)
    h_rare = torch.randn((n_rare, 8), generator=gen, dtype=torch.float64)
    y_rare = torch.randn((n_rare, 3), generator=gen, dtype=torch.float64)

    gram_base = (h_maj.T @ h_maj) / n_maj + (h_rare.T @ h_rare) / n_rare
    rhs_base = (h_maj.T @ y_maj) / n_maj + (h_rare.T @ y_rare) / n_rare
    dw_bal_base = torch.linalg.solve(
        gram_base + lam * torch.eye(8, dtype=torch.float64), rhs_base
    )

    h_maj_rep = h_maj.repeat((k_rep, 1))
    y_maj_rep = y_maj.repeat((k_rep, 1))
    gram_rep = (h_maj_rep.T @ h_maj_rep) / (k_rep * n_maj) + (
        h_rare.T @ h_rare
    ) / n_rare
    rhs_rep = (h_maj_rep.T @ y_maj_rep) / (k_rep * n_maj) + (h_rare.T @ y_rare) / n_rare
    dw_bal_rep = torch.linalg.solve(
        gram_rep + lam * torch.eye(8, dtype=torch.float64), rhs_rep
    )
    assert torch.allclose(gram_base, gram_rep, atol=1e-13)
    assert torch.allclose(rhs_base, rhs_rep, atol=1e-13)
    assert torch.allclose(dw_bal_base, dw_bal_rep, atol=1e-13)

    # OBS-025 84-row D_pres_nonsib vs 12-row D_sib shared 1-D feature crowding witness
    theta_bal = 1.0 / (2.0 + 0.35)
    theta_unw_84_12 = 12.0 / (84.0 + 12.0 + 0.35)
    theta_unw_rep2 = 12.0 / (2.0 * 84.0 + 12.0 + 0.35)
    err_bal = (theta_bal - 1.0) ** 2
    err_unw = (theta_unw_84_12 - 1.0) ** 2
    err_unw_rep2 = (theta_unw_rep2 - 1.0) ** 2
    assert abs(err_bal - (27.0 / 47.0) ** 2) < 1e-15
    assert abs(err_unw - (1687.0 / 1927.0) ** 2) < 1e-15
    assert err_bal < err_unw < err_unw_rep2

    # Exact iff boundary: (1 + lam) * n_rare < n_maj + lam
    lam_large = 20.0
    assert not ((1.0 + lam_large) * 12.0 < 84.0 + lam_large)
    err_bal_large = (1.0 / (2.0 + lam_large) - 1.0) ** 2
    err_unw_large = (12.0 / (84.0 + 12.0 + lam_large) - 1.0) ** 2
    assert err_bal_large > err_unw_large


def test_wave6_thm68_upstream_surface_corruption_and_source_anchored_masking() -> None:
    # 144-row partitioned prompt domain: 132 edit/present rows + 12 D_sib protected rows
    n_edit, n_prot = 132, 12
    n_total = n_edit + n_prot
    alpha_prot = n_prot / n_total
    assert abs(alpha_prot - (1.0 / 12.0)) < 1e-15

    p_src = torch.zeros((n_total, 2), dtype=torch.float64)
    p_src[:, 0] = 1.0

    p_star = p_src.clone()
    p_star[:n_edit, 0] = 0.50
    p_star[:n_edit, 1] = 0.50

    p_tilde = torch.zeros((n_total, 2), dtype=torch.float64)
    p_tilde[:n_edit, 0] = 268.0 / 500.0
    p_tilde[:n_edit, 1] = 232.0 / 500.0
    p_tilde[n_edit:, 0] = 1509.0 / 2000.0
    p_tilde[n_edit:, 1] = 491.0 / 2000.0

    def _tv_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (a - b).abs().sum(dim=-1)

    upstream_prot_tv = float(_tv_rows(p_tilde[n_edit:], p_src[n_edit:]).mean().item())
    assert abs(upstream_prot_tv - 0.2455) < 1e-15

    # Exact Stage-2 realizer q == p_tilde inherits full 0.2455 upstream corruption
    exact_stage2_prot_tv = float(
        _tv_rows(p_tilde[n_edit:], p_src[n_edit:]).mean().item()
    )
    assert abs(exact_stage2_prot_tv - 0.2455) < 1e-15

    # Imperfect Stage-2 realizer within 0.055 TV on D_sib suffers >= 0.1905 drift
    q_realized = p_tilde.clone()
    q_realized[n_edit:, 0] = 1509.0 / 2000.0 + 11.0 / 200.0
    q_realized[n_edit:, 1] = 491.0 / 2000.0 - 11.0 / 200.0
    stage2_fit_tv = float(_tv_rows(q_realized[n_edit:], p_tilde[n_edit:]).mean().item())
    realized_prot_tv = float(
        _tv_rows(q_realized[n_edit:], p_src[n_edit:]).mean().item()
    )
    assert abs(stage2_fit_tv - 0.055) < 1e-15
    assert realized_prot_tv >= upstream_prot_tv - stage2_fit_tv - 1e-15
    assert abs(realized_prot_tv - (381.0 / 2000.0)) < 1e-15

    # Source-anchored surface strictly reduces hybrid reference TV by alpha_prot * 0.2455
    p_anc = p_tilde.clone()
    p_anc[n_edit:] = p_src[n_edit:]
    tv_all_raw = float(_tv_rows(p_tilde, p_star).mean().item())
    tv_all_anc = float(_tv_rows(p_anc, p_star).mean().item())
    anc_prot_tv = float(_tv_rows(p_anc[n_edit:], p_src[n_edit:]).mean().item())
    assert abs(anc_prot_tv) < 1e-15
    assert abs((tv_all_raw - tv_all_anc) - (491.0 / 24000.0)) < 1e-15
    assert tv_all_anc < tv_all_raw


def test_wave6_thm69_pre_edit_mri_cosine_min_norm_blowup_bound() -> None:
    delta = 1.25
    for c_val in (0.0, 0.5, -0.8, 0.99, 0.999):
        u_vec = torch.zeros(6, dtype=torch.float64)
        v_vec = torch.zeros(6, dtype=torch.float64)
        u_vec[0] = 1.0
        v_vec[0] = c_val
        v_vec[1] = (1.0 - c_val**2) ** 0.5

        assert abs(float((u_vec**2).sum().item()) - 1.0) < 1e-15
        assert abs(float((v_vec**2).sum().item()) - 1.0) < 1e-15
        assert abs(float((u_vec @ v_vec).item()) - c_val) < 1e-15

        cos_mri = m4_pre_edit_mri.subspace_principal_cosines(
            u_vec.unsqueeze(0), v_vec.unsqueeze(0)
        )
        assert abs(float(cos_mri[0].item()) - abs(c_val)) < 1e-12

        denom = 1.0 - c_val**2
        w_star = (delta / denom) * (u_vec - c_val * v_vec)
        expected_min_norm_sq = (delta**2) / denom

        assert abs(float((w_star @ v_vec).item())) < 1e-12
        assert abs(float((w_star @ u_vec).item()) - delta) < 1e-11
        assert abs(float((w_star**2).sum().item()) - expected_min_norm_sq) < 1e-9

        # Nullspace solver approaches w_star as ridge -> 0
        dw_ae, _ = m5_compilation_engine.solve_alphaedit_nullspace_update(
            u_vec.unsqueeze(0),
            torch.tensor([[delta]], dtype=torch.float64),
            v_vec.unsqueeze(0),
            ridge=1e-12,
        )
        assert torch.allclose(dw_ae.squeeze(0), w_star, atol=1e-5)

        # Any extra orthogonal component strictly increases ||w||_2^2
        w_perp = torch.tensor([0.0, 0.0, 0.4, -0.3, 0.0, 0.0], dtype=torch.float64)
        w_other = w_star + w_perp
        assert abs(float((w_other @ v_vec).item())) < 1e-12
        assert abs(float((w_other @ u_vec).item()) - delta) < 1e-11
        assert float((w_other**2).sum().item()) > expected_min_norm_sq + 0.24

    # High-overlap blowup & collinear impossibility witness
    w_star_999 = (delta / (1.0 - 0.999**2)) * (
        torch.tensor([1.0, 0.0], dtype=torch.float64)
        - 0.999 * torch.tensor([0.999, (1.0 - 0.999**2) ** 0.5], dtype=torch.float64)
    )
    assert float((w_star_999**2).sum().item()) > 500.0 * (delta**2)

    u_col = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    p_null_col = m5_compilation_engine.compute_nullspace_projector(u_col)
    assert float(torch.linalg.norm(u_col @ p_null_col).item()) < 1e-15


def test_wave6_thm70_two_layer_blockwise_linearized_span_separation() -> None:
    gen = torch.Generator().manual_seed(20260670)
    y0 = torch.randn((10, 3), generator=gen, dtype=torch.float64)
    z_act = torch.randn((10, 12), generator=gen, dtype=torch.float64)
    w1 = torch.randn((12, 4), generator=gen, dtype=torch.float64)
    dw1 = torch.randn((12, 4), generator=gen, dtype=torch.float64) * 0.1
    w2 = torch.randn((4, 3), generator=gen, dtype=torch.float64)
    dw2 = torch.randn((4, 3), generator=gen, dtype=torch.float64) * 0.1

    h_pen = z_act @ w1
    assert torch.allclose(
        (w1 + dw1) @ (w2 + dw2) - w1 @ w2,
        w1 @ dw2 + dw1 @ w2 + dw1 @ dw2,
        atol=1e-13,
    )
    exact_shift = (y0 + (z_act @ (w1 + dw1)) @ (w2 + dw2)) - (y0 + (z_act @ w1) @ w2)
    lin_shift = h_pen @ dw2 + (z_act @ dw1) @ w2
    rem_shift = (z_act @ dw1) @ dw2
    assert torch.allclose(exact_shift, lin_shift + rem_shift, atol=1e-13)
    assert int(torch.linalg.matrix_rank(h_pen @ dw2).item()) <= 4

    # Explicit m = 4, d_ff = 4, d = 2, c = 2 separation witness
    z4 = torch.eye(4, dtype=torch.float64)
    w1_base = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64
    )
    w2_base = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    h4 = z4 @ w1_base
    dy_star = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )

    assert int(torch.linalg.matrix_rank(h4).item()) == 2

    # Head-only minimum Frobenius squared error is strictly 2.0 > 0
    y_perp_no_bias, _ = m4_pre_edit_mri.target_residual_span_spectrum(
        h4, dy_star, include_bias=False
    )
    assert abs(float((y_perp_no_bias**2).sum().item()) - 2.0) < 1e-14

    y_perp_with_bias, _ = m4_pre_edit_mri.target_residual_span_spectrum(
        h4, dy_star, include_bias=True
    )
    assert float((y_perp_with_bias**2).sum().item()) >= 1.0 - 1e-14

    # FFN_down-only edit (dw2 = 0) also incurs minimum Frobenius squared error 2.0 > 0
    # since column 1 of w2_base is identically zero.
    dw1_only_opt = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float64
    )
    ffn_only_resid = (z4 @ dw1_only_opt) @ w2_base - dy_star
    assert abs(float((ffn_only_resid**2).sum().item()) - 2.0) < 1e-15

    # Joint two-layer (FFN_down, Head) edit achieves exact zero error
    dw1_joint = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    dw2_joint = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    realized_joint = (z4 @ (w1_base + dw1_joint)) @ (w2_base + dw2_joint) - (
        z4 @ w1_base
    ) @ w2_base
    assert torch.allclose(realized_joint, dy_star, atol=1e-15)
    assert float(((realized_joint - dy_star) ** 2).sum().item()) == 0.0
