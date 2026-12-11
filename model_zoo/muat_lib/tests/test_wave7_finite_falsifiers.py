"""Deterministic <1s finite falsifiers for Wave-7 Lean laws (#71..#75)."""
from __future__ import annotations

import torch


def _uniform_quant(delta: float, w: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest uniform quantizer matching Lean `uniformQuant`."""
    return delta * torch.floor(w / delta + 0.5)


def test_wave7_thm71_quantization_cell_margin_collapse_vs_h_norm() -> None:
    delta = 0.5
    k_grid = torch.tensor([[2, -1, 0], [1, 3, -2]], dtype=torch.int64)
    center = k_grid.to(torch.float64) * delta
    w1 = center + torch.tensor(
        [[0.18, -0.21, 0.05], [-0.15, 0.22, -0.09]], dtype=torch.float64
    )
    w2 = center + torch.tensor(
        [[-0.20, 0.14, 0.05], [0.19, -0.11, 0.23]], dtype=torch.float64
    )

    assert not torch.equal(w1, w2)
    assert bool((torch.abs(w1 - center) < delta / 2.0).all().item())
    assert bool((torch.abs(w2 - center) < delta / 2.0).all().item())

    qw1 = _uniform_quant(delta, w1)
    qw2 = _uniform_quant(delta, w2)
    assert torch.equal(qw1, center)
    assert torch.equal(qw1, qw2)

    # Arbitrary threshold M > 0 exceeded along a single differing input coordinate j0
    i0, j0 = 0, 1
    diff_entry = float((w1[i0, j0] - w2[i0, j0]).item())
    assert abs(diff_entry) > 0.0
    for m_thresh in (1.0, 25.0, 1000.0):
        h_vec = torch.zeros(3, dtype=torch.float64)
        h_vec[j0] = (m_thresh + 1.0) / diff_entry
        out_diff_sq = float((((w1 @ h_vec) - (w2 @ h_vec)) ** 2).sum().item())
        assert out_diff_sq > m_thresh

    # Exact activation-covariance trace identity for functional quantization drift
    gen = torch.Generator().manual_seed(20260771)
    w_rand = torch.randn((4, 6), generator=gen, dtype=torch.float64)
    h_rand = torch.randn((15, 6), generator=gen, dtype=torch.float64)
    qw_rand = _uniform_quant(0.25, w_rand)
    dw_q = qw_rand - w_rand

    func_drift_sq = float((((qw_rand @ h_rand.T) - (w_rand @ h_rand.T)) ** 2).sum())
    cov_h = h_rand.T @ h_rand
    trace_cov = float(torch.trace(dw_q @ cov_h @ dw_q.T).item())
    assert abs(func_drift_sq - trace_cov) < 1e-12

    # Non-zero quantization error in ker(H) produces identically zero functional drift
    w_ker = torch.tensor([[0.25, -0.25]], dtype=torch.float64)
    h_ker = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    qw_ker = _uniform_quant(1.0, w_ker)
    dw_ker = qw_ker - w_ker
    assert float((dw_ker**2).sum().item()) > 0.0
    assert float((h_ker**2).sum().item()) > 0.0
    assert torch.allclose(dw_ker @ h_ker.T, torch.zeros((1, 1), dtype=torch.float64))
    assert float((((qw_ker @ h_ker.T) - (w_ker @ h_ker.T)) ** 2).sum().item()) == 0.0


def test_wave7_thm72_post_edit_requantization_annihilation_vs_frozen_base() -> None:
    gen = torch.Generator().manual_seed(20260772)
    delta = 0.5
    mu = 0.12
    assert 0.0 <= mu < delta / 2.0

    k_grid = torch.randint(-3, 4, (5, 7), generator=gen)
    center = k_grid.to(torch.float64) * delta
    noise_unit = 2.0 * torch.rand((5, 7), generator=gen, dtype=torch.float64) - 1.0
    w_base = center + noise_unit * mu
    budget = (delta / 2.0) - mu - 1e-4
    d_edit = (
        2.0 * torch.rand((5, 7), generator=gen, dtype=torch.float64) - 1.0
    ) * budget

    assert bool((torch.abs(w_base - center) <= mu + 1e-15).all().item())
    assert bool((torch.abs(d_edit) < delta / 2.0 - mu).all().item())

    # Post-merge requantization annihilates the surgical edit completely
    qw_base = _uniform_quant(delta, w_base)
    qw_merged = _uniform_quant(delta, w_base + d_edit)
    h_q = torch.randn((12, 7), generator=gen, dtype=torch.float64)
    h_32 = h_q + 0.05 * torch.randn((12, 7), generator=gen, dtype=torch.float64)
    assert torch.equal(qw_merged, qw_base)
    assert float(((qw_merged @ h_q.T - qw_base @ h_q.T) ** 2).sum().item()) == 0.0

    # Unmerged frozen Q(W) + delta preserves shift and obeys Frobenius bound vs FP32
    unmerged_shift = (qw_base @ h_q.T + d_edit @ h_q.T) - (qw_base @ h_q.T)
    fp32_shift = (w_base + d_edit) @ h_32.T - (w_base @ h_32.T)
    assert torch.allclose(unmerged_shift, d_edit @ h_q.T, atol=1e-13)
    assert torch.allclose(fp32_shift, d_edit @ h_32.T, atol=1e-13)
    discrepancy_sq = float(((unmerged_shift - fp32_shift) ** 2).sum().item())
    upper_bound = float((d_edit**2).sum().item() * ((h_q - h_32) ** 2).sum().item())
    assert discrepancy_sq <= upper_bound + 1e-12

    # Explicit 1x1 witness: Delta = 1, W = 1/5, delta = 1/5
    w_w = torch.tensor([[0.2]], dtype=torch.float64)
    d_w = torch.tensor([[0.2]], dtype=torch.float64)
    h_w = torch.tensor([[1.0]], dtype=torch.float64)
    post_merge_w = _uniform_quant(1.0, w_w + d_w) @ h_w.T - (
        _uniform_quant(1.0, w_w) @ h_w.T
    )
    unmerged_w = (_uniform_quant(1.0, w_w) @ h_w.T + d_w @ h_w.T) - (
        _uniform_quant(1.0, w_w) @ h_w.T
    )
    fp32_w = (w_w + d_w) @ h_w.T - (w_w @ h_w.T)
    assert float(post_merge_w.item()) == 0.0
    assert abs(float(fp32_w.item()) - 0.2) < 1e-15
    assert torch.allclose(unmerged_w, fp32_w, atol=1e-15)


def test_wave7_thm73_quantized_subject_encoder_transfer_to_fp32_bound() -> None:
    gen = torch.Generator().manual_seed(20260773)
    n_subj, d_sig = 18, 6
    lam = 0.4
    s_32 = torch.randn((n_subj, d_sig), generator=gen, dtype=torch.float64)
    e_s = 0.08 * torch.randn((n_subj, d_sig), generator=gen, dtype=torch.float64)
    s_tilde = s_32 + e_s
    y_32 = torch.randn(n_subj, generator=gen, dtype=torch.float64)
    y_q = y_32 + 0.03 * torch.randn(n_subj, generator=gen, dtype=torch.float64)

    eye_d = torch.eye(d_sig, dtype=torch.float64)
    a_mat = s_32.T @ s_32 + lam * eye_d
    aq_mat = s_tilde.T @ s_tilde + lam * eye_d
    da_mat = aq_mat - a_mat
    b_vec = s_32.T @ y_32
    bq_vec = s_tilde.T @ y_q

    w_32 = torch.linalg.solve(a_mat, b_vec)
    w_q = torch.linalg.solve(aq_mat, bq_vec)
    rhs_pert = (bq_vec - b_vec) - (da_mat @ w_32)
    assert torch.allclose(aq_mat @ (w_q - w_32), rhs_pert, atol=1e-12)

    v_probe = torch.randn(d_sig, generator=gen, dtype=torch.float64)
    assert float((v_probe @ (aq_mat @ v_probe)).item()) >= lam * float(
        (v_probe**2).sum().item()
    )

    err_l2 = float(torch.linalg.norm(w_q - w_32).item())
    pert_bound = (1.0 / lam) * float(torch.linalg.norm(rhs_pert).item())
    assert err_l2 <= pert_bound + 1e-12

    d_meta = 0.02 * torch.randn(d_sig, generator=gen, dtype=torch.float64)
    s_test = torch.randn(d_sig, generator=gen, dtype=torch.float64)
    pred_diff = abs(float(((w_q + d_meta) @ s_test - (w_32 @ s_test)).item()))
    s_norm = float(torch.linalg.norm(s_test).item())
    d_meta_norm = float(torch.linalg.norm(d_meta).item())
    assert pred_diff <= (err_l2 + d_meta_norm) * s_norm + 1e-12
    assert pred_diff <= (pert_bound + d_meta_norm) * s_norm + 1e-12

    # Concrete 2-subject, 2-channel silent-weight falsifier
    w_train = torch.tensor([[2.0, 1.0 / 3.0], [-1.0, 2.0 / 3.0]], dtype=torch.float64)
    h_probe = torch.tensor([1.0, 0.0], dtype=torch.float64)
    w_train_q = _uniform_quant(1.0, w_train)
    assert torch.equal(
        w_train_q, torch.tensor([[2.0, 0.0], [-1.0, 1.0]], dtype=torch.float64)
    )

    y_train = w_train @ h_probe
    s_train_32 = (w_train @ h_probe).unsqueeze(1)
    s_train_q = (w_train_q @ h_probe).unsqueeze(1)
    assert torch.equal(s_train_q, s_train_32)

    eye2 = torch.eye(2, dtype=torch.float64)
    eye1 = torch.eye(1, dtype=torch.float64)
    theta_w32 = torch.linalg.solve(
        w_train.T @ w_train + lam * eye2, w_train.T @ y_train
    )
    theta_wq = torch.linalg.solve(
        w_train_q.T @ w_train_q + lam * eye2, w_train_q.T @ y_train
    )
    theta_beh_32 = torch.linalg.solve(
        s_train_32.T @ s_train_32 + lam * eye1, s_train_32.T @ y_train
    )
    theta_beh_q = torch.linalg.solve(
        s_train_q.T @ s_train_q + lam * eye1, s_train_q.T @ y_train
    )
    theta_beh_ols = torch.linalg.solve(
        s_train_q.T @ s_train_q, s_train_q.T @ y_train
    )

    w_test_silent = torch.tensor([0.0, 1.0], dtype=torch.float64)
    y_test_silent = float((w_test_silent @ h_probe).item())
    assert abs(float((theta_w32 @ w_test_silent).item()) - y_test_silent) < 1e-15
    assert (float((theta_wq @ w_test_silent).item()) - y_test_silent) ** 2 > 0.0
    assert torch.allclose(theta_beh_q, theta_beh_32, atol=1e-15)

    for w_unseen in (
        w_test_silent,
        torch.tensor([1.75, -2.4], dtype=torch.float64),
        torch.tensor([-0.6, 4.1], dtype=torch.float64),
    ):
        y_unseen = float((w_unseen @ h_probe).item())
        s_unseen = torch.tensor([y_unseen], dtype=torch.float64)
        beh_diff = float((theta_beh_q @ s_unseen - theta_beh_32 @ s_unseen).item())
        assert abs(beh_diff) == 0.0
        assert abs(float((theta_beh_ols @ s_unseen).item()) - y_unseen) < 1e-15


def test_wave7_thm74_sparse_to_dense_superposition_and_rank_knee() -> None:
    gen = torch.Generator().manual_seed(20260774)
    m_sig, k_beh, o_out, d_in = 12, 4, 3, 5

    q_basis, _ = torch.linalg.qr(
        torch.randn((m_sig, m_sig), generator=gen, dtype=torch.float64)
    )
    ds_basis = q_basis[:, :k_beh]
    enc_mat = ds_basis.T
    dw_basis = torch.randn((k_beh, o_out, d_in), generator=gen, dtype=torch.float64)

    for k in range(k_beh):
        e_k = torch.zeros(k_beh, dtype=torch.float64)
        e_k[k] = 1.0
        assert torch.allclose(enc_mat @ ds_basis[:, k], e_k, atol=1e-13)

    alpha = torch.tensor([0.7, -1.2, 0.4, 0.9], dtype=torch.float64)
    eta = 0.05 * torch.randn(m_sig, generator=gen, dtype=torch.float64)
    ds_dense = ds_basis @ alpha + eta

    enc_out = enc_mat @ ds_dense
    assert torch.allclose(enc_out - alpha, enc_mat @ eta, atol=1e-13)

    comp_dense = torch.einsum("k,kod->od", enc_out, dw_basis)
    comp_target = torch.einsum("k,kod->od", alpha, dw_basis)
    comp_eta = torch.einsum("k,kod->od", enc_mat @ eta, dw_basis)
    assert torch.allclose(comp_dense - comp_target, comp_eta, atol=1e-13)

    ds_additive = ds_basis @ alpha
    assert torch.allclose(enc_mat @ ds_additive, alpha, atol=1e-13)
    assert torch.allclose(
        torch.einsum("k,kod->od", enc_mat @ ds_additive, dw_basis),
        comp_target,
        atol=1e-13,
    )

    # Restricted linear-span rank lower bound and sharp B - r interference knee
    b_tasks = 6
    u_cols = q_basis[:, :b_tasks]
    assert torch.allclose(
        u_cols.T @ u_cols, torch.eye(b_tasks, dtype=torch.float64), atol=1e-13
    )

    for r_rank in range(b_tasks + 1):
        q_sub, _ = torch.linalg.qr(
            torch.randn((m_sig, m_sig), generator=gen, dtype=torch.float64)
        )
        a_sub = q_sub[:, :r_rank]
        c_arb = torch.randn((r_rank, b_tasks), generator=gen, dtype=torch.float64)
        resid_sq = float(((u_cols - a_sub @ c_arb) ** 2).sum().item())
        assert resid_sq >= float(b_tasks - r_rank) - 1e-12

        a_opt = u_cols[:, :r_rank]
        c_opt = a_opt.T @ u_cols
        sharp_sq = float(((u_cols - a_opt @ c_opt) ** 2).sum().item())
        assert abs(sharp_sq - float(b_tasks - r_rank)) < 1e-12


def test_wave7_thm75_coarse_relabeling_collapse_and_requantized_gallery() -> None:
    # 100 -> 10 -> 2 coarse relabeling TV collapse
    k_fine, g_mid, g_bin = 100, 10, 2
    map_10 = torch.arange(k_fine) // 10
    map_2 = torch.arange(k_fine) // 50
    i_cls, j_cls = 13, 17
    assert i_cls != j_cls
    assert int(map_10[i_cls].item()) == int(map_10[j_cls].item())
    assert int(map_2[i_cls].item()) == int(map_2[j_cls].item())

    for tau in (0.0, 0.25, 0.73, 1.0):
        p_dist = torch.zeros(k_fine, dtype=torch.float64)
        q_dist = torch.zeros(k_fine, dtype=torch.float64)
        p_dist[i_cls] = 1.0
        q_dist[i_cls] = 1.0 - tau
        q_dist[j_cls] = tau

        assert bool((p_dist >= 0.0).all().item())
        assert bool((q_dist >= 0.0).all().item())
        assert abs(float(p_dist.sum().item()) - 1.0) < 1e-15
        assert abs(float(q_dist.sum().item()) - 1.0) < 1e-15

        tv_fine = 0.5 * float((p_dist - q_dist).abs().sum().item())
        assert abs(tv_fine - tau) < 1e-15

        for g_cnt, g_map in ((g_mid, map_10), (g_bin, map_2)):
            p_coarse = torch.zeros(g_cnt, dtype=torch.float64)
            q_coarse = torch.zeros(g_cnt, dtype=torch.float64)
            for c_idx in range(g_cnt):
                mask = g_map == c_idx
                p_coarse[c_idx] = p_dist[mask].sum()
                q_coarse[c_idx] = q_dist[mask].sum()
            tv_coarse = 0.5 * float((p_coarse - q_coarse).abs().sum().item())
            assert abs(tv_coarse) < 1e-15

    # Known-quantizer requantized-gallery separation despite strict decision reversal
    delta = 1.0
    w1 = torch.tensor([0.4, 0.6], dtype=torch.float64)
    w2 = torch.tensor([1.0, 3.0], dtype=torch.float64)
    x_in = torch.tensor([2.0, -1.0], dtype=torch.float64)

    qw1 = _uniform_quant(delta, w1)
    qw2 = _uniform_quant(delta, w2)
    assert float((w1 @ x_in).item()) > 0.0
    assert float((w2 @ x_in).item()) < 0.0
    assert float((qw1 @ x_in).item()) < 0.0
    assert abs(float((qw1 @ x_in - w2 @ x_in).item())) < 1e-15

    assert float(((qw1 - qw1) ** 2).sum().item()) == 0.0
    assert float(((qw1 - qw2) ** 2).sum().item()) == 5.0
