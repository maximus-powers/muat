from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.orthogonal_gauge_recovery import (
    audit_rectangular_procrustes,
    backward_boundary_zipper_gauges,
    compare_transported_operator,
    generalized_shared_vocab_procrustes,
    polar_orthogonal_factor,
    recover_tied_endpoint_polar_gauge,
    riemannian_scalar_rms_step,
)


def _haar_orthogonal(dim: int, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    return polar_orthogonal_factor(raw)


def test_planted_procrustes_and_boundary_zipper_recovery() -> None:
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/orthogonal_gauge_recovery.json"
        ).read_text()
    )
    max_drift = float(config["max_orthogonality_drift"])
    gen = torch.Generator(device="cpu").manual_seed(17)
    vocab, d = 48, 12
    base_emb = torch.randn((vocab, d), generator=gen, dtype=torch.float64)

    q_donors = [_haar_orthogonal(d, 100 + i) for i in range(3)]
    scrambled = [base_emb @ q.T for q in q_donors]

    gauges, barycenter = generalized_shared_vocab_procrustes(
        scrambled,
        weights=(0.35, 0.35, 0.30),
        n_iters=config["procrustes_iterations"][-1],
    )
    eye = torch.eye(d, dtype=torch.float64)
    aligned = [emb @ r_mat for emb, r_mat in zip(scrambled, gauges, strict=True)]
    for idx, r_mat in enumerate(gauges):
        assert float(torch.linalg.norm(r_mat.T @ r_mat - eye)) < max_drift
        assert float(torch.linalg.norm(aligned[idx] - barycenter)) < 1e-11

    # Tied endpoint polar bridge + two-ended boundary zipper over 4 planted layers.
    q_layers = [_haar_orthogonal(d, 200 + l_idx) for l_idx in range(5)]
    e_scr = base_emb @ q_layers[0].T
    l_scr = base_emb @ q_layers[-1].T
    bridge = recover_tied_endpoint_polar_gauge(e_scr, l_scr, ridge=1e-12)
    torch.testing.assert_close(
        bridge, q_layers[0] @ q_layers[-1].T, atol=1e-9, rtol=1e-9
    )

    ref_ops = [
        torch.eye(d, dtype=torch.float64)
        + 0.25 * torch.randn((d, d), generator=gen, dtype=torch.float64)
        for _ in range(4)
    ]
    scr_ops = [q_layers[idx + 1] @ ref_ops[idx] @ q_layers[idx].T for idx in range(4)]
    r_end = bridge.T @ q_layers[0]
    recovered = backward_boundary_zipper_gauges(
        scr_ops, q_layers[0], r_end, reference_operators=ref_ops
    )
    assert len(recovered) == 5
    for q_true, q_est in zip(q_layers, recovered, strict=True):
        assert float(torch.linalg.norm(q_est.T @ q_est - eye)) < max_drift
        torch.testing.assert_close(q_est, q_true, atol=1e-9, rtol=1e-9)


def test_riemannian_scalar_rms_equivariance_and_descent() -> None:
    d = 10
    target_q = _haar_orthogonal(d, 301)
    basis_rot = _haar_orthogonal(d, 302)
    eye = torch.eye(d, dtype=torch.float64)

    r_a = _haar_orthogonal(d, 303)
    r_b = basis_rot @ r_a
    state_a = None
    state_b = None

    def loss_fn(r_mat: Tensor, target: Tensor) -> float:
        return 0.5 * float((r_mat - target).square().sum())

    init_loss = loss_fn(r_a, target_q)
    for _ in range(25):
        grad_a = r_a - target_q
        grad_b = r_b - (basis_rot @ target_q)
        r_a, state_a = riemannian_scalar_rms_step(r_a, grad_a, state_a, lr=0.08)
        r_b, state_b = riemannian_scalar_rms_step(r_b, grad_b, state_b, lr=0.08)
        assert float(torch.linalg.norm(r_a.T @ r_a - eye)) < 1e-12
        torch.testing.assert_close(basis_rot @ r_a, r_b, atol=1e-12, rtol=1e-12)

    assert loss_fn(r_a, target_q) < 0.25 * init_loss


def test_rectangular_procrustes_and_transported_operator_audits() -> None:
    gen = torch.Generator(device="cpu").manual_seed(404)
    vocab, d_donor, d_target = 64, 16, 24
    donor_emb = torch.randn((vocab, d_donor), generator=gen, dtype=torch.float64)

    # 1. Exact zero-padded donor returns 1.0 similarity and 1.0 coverage.
    zero_padded = torch.zeros((vocab, d_target), dtype=torch.float64)
    zero_padded[:, :d_donor] = donor_emb
    pad_audit = audit_rectangular_procrustes(
        zero_padded, donor_emb, semantic_cols=d_donor
    )
    assert pad_audit.status == "OK"
    assert pad_audit.uncentered_similarity == pytest.approx(1.0, abs=1e-12)
    assert pad_audit.centered_similarity == pytest.approx(1.0, abs=1e-12)
    assert pad_audit.uncentered_energy_coverage == pytest.approx(1.0, abs=1e-12)

    # 2. Arbitrarily rotated Stiefel isometric embedding returns 1.0 and transports block ops.
    q_full = _haar_orthogonal(d_target, 405)
    stiefel_q = q_full[:, :d_donor]
    iso_cand = donor_emb @ stiefel_q.T
    iso_audit = audit_rectangular_procrustes(iso_cand, donor_emb)
    assert iso_audit.status == "OK"
    assert iso_audit.uncentered_similarity == pytest.approx(1.0, abs=1e-12)
    assert iso_audit.centered_similarity == pytest.approx(1.0, abs=1e-12)
    assert iso_audit.uncentered_energy_coverage == pytest.approx(1.0, abs=1e-12)

    donor_op = torch.randn((d_donor, d_donor), generator=gen, dtype=torch.float64)
    cand_op = stiefel_q @ donor_op @ stiefel_q.T
    op_audit = compare_transported_operator(cand_op, donor_op, iso_audit.stiefel_frame)
    assert op_audit.status == "OK"
    assert op_audit.projected_frobenius_cosine == pytest.approx(1.0, abs=1e-11)
    assert op_audit.ambient_frobenius_cosine == pytest.approx(1.0, abs=1e-11)
    assert op_audit.operator_energy_coverage == pytest.approx(1.0, abs=1e-11)

    # 3. Constant carrier column dilutes uncentered s_rect, but centered & semantic scores catch 1.0.
    carrier_masked = zero_padded.clone()
    carrier_masked[:, -1] = 30.0
    masked_audit = audit_rectangular_procrustes(
        carrier_masked, donor_emb, semantic_cols=slice(0, d_donor)
    )
    assert masked_audit.status == "OK"
    assert masked_audit.uncentered_similarity is not None
    assert masked_audit.uncentered_similarity < 0.35
    assert masked_audit.centered_similarity == pytest.approx(1.0, abs=1e-12)
    assert masked_audit.centered_projected_similarity == pytest.approx(1.0, abs=1e-12)
    assert masked_audit.semantic_uncentered_similarity == pytest.approx(1.0, abs=1e-12)

    # Orthogonal zero-cross-correlation padding preserves uncentered_projected_similarity == 1.0.
    raw_extra = torch.randn(
        (vocab, d_target - d_donor), generator=gen, dtype=torch.float64
    )
    orth_extra = (
        raw_extra - donor_emb @ torch.linalg.lstsq(donor_emb, raw_extra).solution
    )
    orth_padded = torch.cat((donor_emb, orth_extra * 3.0), dim=1)
    orth_audit = audit_rectangular_procrustes(orth_padded, donor_emb)
    assert orth_audit.status == "OK"
    assert orth_audit.uncentered_similarity is not None
    assert orth_audit.uncentered_similarity < 0.6
    assert orth_audit.uncentered_projected_similarity == pytest.approx(1.0, abs=1e-12)

    # 4. Missing or incomparable inputs MUST report UNVERIFIABLE rather than 0.0.
    for bad_cand, bad_don, sem in (
        (None, donor_emb, None),
        (donor_emb[:32], donor_emb, None),
        (torch.zeros_like(zero_padded), donor_emb, None),
        (torch.ones_like(zero_padded), donor_emb, None),
        (torch.full_like(zero_padded, float("nan")), donor_emb, None),
        (zero_padded, donor_emb, 99),
    ):
        res = audit_rectangular_procrustes(bad_cand, bad_don, semantic_cols=sem)
        assert res.status == "UNVERIFIABLE"
        assert res.uncentered_similarity is None
        assert res.centered_similarity is None

    bad_op = compare_transported_operator(
        cand_op[:5, :5], donor_op, iso_audit.stiefel_frame
    )
    assert bad_op.status == "UNVERIFIABLE"
    assert bad_op.projected_frobenius_cosine is None

    # 5. All-zero, non-finite, or non-orthonormal Stiefel frames MUST return UNVERIFIABLE.
    zero_frame = torch.zeros((d_target, d_donor), dtype=torch.float64)
    zero_in_res = compare_transported_operator(cand_op, donor_op, zero_frame)
    assert zero_in_res.status == "UNVERIFIABLE"
    assert zero_in_res.projected_frobenius_cosine is None
    assert zero_in_res.ambient_frobenius_cosine is None

    zero_out_res = compare_transported_operator(
        cand_op, donor_op, stiefel_q, v_out=zero_frame
    )
    assert zero_out_res.status == "UNVERIFIABLE"
    assert zero_out_res.projected_frobenius_cosine is None

    scaled_frame = stiefel_q * 1.5
    scaled_res = compare_transported_operator(cand_op, donor_op, scaled_frame)
    assert scaled_res.status == "UNVERIFIABLE"
    assert scaled_res.projected_frobenius_cosine is None


def test_rectangular_procrustes_identity_across_tall_wide_and_narrow_shapes() -> None:
    import math

    gen = torch.Generator(device="cpu").manual_seed(20261219)

    def _assert_identity(cand: Tensor, don: Tensor) -> None:
        aud = audit_rectangular_procrustes(cand, don)
        assert aud.status == "OK"
        assert aud.uncentered_similarity is not None
        assert aud.uncentered_energy_coverage is not None
        assert aud.uncentered_projected_similarity is not None
        assert aud.centered_similarity is not None
        assert aud.centered_energy_coverage is not None
        assert aud.centered_projected_similarity is not None
        assert (
            abs(
                aud.uncentered_similarity
                - aud.uncentered_projected_similarity
                * math.sqrt(aud.uncentered_energy_coverage)
            )
            < 1e-6
        )
        assert (
            abs(
                aud.centered_similarity
                - aud.centered_projected_similarity
                * math.sqrt(aud.centered_energy_coverage)
            )
            < 1e-6
        )

    # Exact zero-padded 1.0 and Stiefel-embedded 1.0 when d_c < d_d (narrow candidate vs wider donor).
    narrow_cand = torch.randn((96, 16), generator=gen, dtype=torch.float64)
    padded_donor = torch.zeros((96, 24), dtype=torch.float64)
    padded_donor[:, :16] = narrow_cand
    narrow_pad_aud = audit_rectangular_procrustes(narrow_cand, padded_donor)
    assert narrow_pad_aud.status == "OK"
    assert narrow_pad_aud.uncentered_similarity == pytest.approx(1.0, abs=1e-12)
    assert narrow_pad_aud.centered_similarity == pytest.approx(1.0, abs=1e-12)
    _assert_identity(narrow_cand, padded_donor)

    q_donor = _haar_orthogonal(24, 901)[:, :16]
    stiefel_donor = narrow_cand @ q_donor.T
    narrow_iso_aud = audit_rectangular_procrustes(narrow_cand, stiefel_donor)
    assert narrow_iso_aud.status == "OK"
    assert narrow_iso_aud.uncentered_similarity == pytest.approx(1.0, abs=1e-12)
    assert narrow_iso_aud.centered_similarity == pytest.approx(1.0, abs=1e-12)
    _assert_identity(narrow_cand, stiefel_donor)

    # BasisBank-style [512, 1536] vs SmolLM [576, 1536] down_proj geometry:
    # (a) Direct mismatched row count is UNVERIFIABLE;
    # (b) Neuron-row comparison [1536, 512] vs [1536, 576] (d_c < d_d, tall);
    # (c) Residual-frame transported [576, 1536] (rank <= 512, bfloat16) vs [576, 1536] (rows < cols, wide);
    # (d) Transported operator comparison with co-isometric v_out [512, 576] and v_in [1536, 1536].
    cand_down_512 = torch.randn(
        (512, 1536), generator=gen, dtype=torch.bfloat16
    ).float()
    don_down_576 = torch.randn((576, 1536), generator=gen, dtype=torch.bfloat16).float()
    direct_mismatch = audit_rectangular_procrustes(cand_down_512, don_down_576)
    assert direct_mismatch.status == "UNVERIFIABLE"
    _assert_identity(cand_down_512.T, don_down_576.T)

    v_out_512_576 = _haar_orthogonal(576, 902)[:512, :]  # V V^T = I_512
    v_in_1536 = _haar_orthogonal(1536, 903)
    transported_576_1536 = v_out_512_576.T @ cand_down_512.double()
    _assert_identity(transported_576_1536, don_down_576)

    tr_512 = compare_transported_operator(
        cand_down_512, don_down_576, v_in=v_in_1536, v_out=v_out_512_576
    )
    assert tr_512.status == "OK"
    assert tr_512.operator_energy_coverage == pytest.approx(1.0, abs=1e-10)

    # Booster-style [756, 4608] vs SmolLM [576, 1536] down_proj geometry (d_c > d_d, rows < cols, wide).
    cand_down_756 = torch.randn(
        (756, 4608), generator=gen, dtype=torch.bfloat16
    ).float()
    v_out_756_576 = _haar_orthogonal(756, 904)[:, :576]  # V^T V = I_576
    v_in_4608_1536 = _haar_orthogonal(4608, 905)[:, :1536]  # V^T V = I_1536
    transported_576_4608 = v_out_756_576.T @ cand_down_756.double()
    _assert_identity(transported_576_4608, don_down_576)

    tr_756 = compare_transported_operator(
        cand_down_756, don_down_576, v_in=v_in_4608_1536, v_out=v_out_756_576
    )
    assert tr_756.status == "OK"
    assert tr_756.projected_frobenius_cosine is not None

    # Wide with d_c < d_d simultaneously (rows < d_c < d_d).
    wide_narrow_cand = torch.randn((128, 512), generator=gen, dtype=torch.float64)
    wide_wider_don = torch.randn((128, 1536), generator=gen, dtype=torch.float64)
    _assert_identity(wide_narrow_cand, wide_wider_don)
