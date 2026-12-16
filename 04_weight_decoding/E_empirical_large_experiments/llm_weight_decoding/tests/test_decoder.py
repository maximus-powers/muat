"""Zero-origin decoder, Gram-space diagnostics, gate and hull controls."""

from __future__ import annotations

import torch

from llm_weight_decoding import decoder as dc
from llm_weight_decoding.smoke import synthetic_bank


def test_decoder_is_exactly_zero_at_origin() -> None:
    bank, b, _ = synthetic_bank()
    dec = dc.fit_ridge_decoder(bank, b[:12], list(range(12)))
    out = dec(torch.zeros(3, b.shape[1]))
    assert torch.count_nonzero(out) == 0


def test_feature_scale_is_a_buffer_and_casts_inputs() -> None:
    scale = dc.FeatureScale(torch.tensor([2.0, 4.0]))
    assert "scale" in dict(scale.named_buffers())
    assert not list(scale.parameters())
    out = scale(torch.tensor([[2.0, 4.0]], dtype=torch.float32))
    assert out.dtype == torch.float64 and torch.allclose(out, torch.ones(1, 2).double())
    try:
        dc.FeatureScale(torch.tensor([1.0, 0.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("non-positive scale accepted")


def test_gate_passes_with_signal_and_fails_on_noise() -> None:
    for signal, expected in ((True, True), (False, False)):
        bank, b, groups = synthetic_bank(signal=signal)
        n = b.shape[0]
        train, held = list(range(n // 2)), list(range(n // 2, n))
        dec = dc.fit_ridge_decoder(bank, b[train], train, lam=1e-3)
        rep = dc.anti_collapse_gate(bank, dec, b, train_idx=train, heldout_idx=held,
                                    groups=groups)
        assert rep["passed"] is expected, rep["checks"]


def test_constant_decoder_is_caught_as_collapse() -> None:
    bank, b, groups = synthetic_bank()
    dec = dc.fit_ridge_decoder(bank, b[:12], list(range(12)))
    with torch.no_grad():
        dec.A.zero_()
        dec.A[:, 0, 0] = 1.0  # every condition decodes to (a multiple of) one atom
    b_pos = b.abs() + 0.1
    rep = dc.anti_collapse_gate(bank, dec, b_pos, train_idx=list(range(12)),
                                heldout_idx=list(range(12, 24)), groups=groups)
    assert not rep["checks"]["no_constant_collapse"]
    assert not rep["passed"]


def test_cosine_matrix_matches_materialised_weights() -> None:
    g = torch.Generator().manual_seed(0)
    atoms = [torch.randn(5, 4, generator=g, dtype=torch.float64) for _ in range(3)]
    targets = [torch.randn(5, 4, generator=g, dtype=torch.float64) for _ in range(2)]
    from llm_weight_decoding.operators import gram_block, sigma_cosine

    bank = dc.GramBank(
        ["t"],
        gram_block(atoms, atoms)[None],
        gram_block(atoms, targets)[None],
        gram_block(targets, targets)[None],
    )
    alpha = torch.tensor([[[0.3, -1.0, 2.0]]], dtype=torch.float64)
    m = dc.cosine_matrix(bank, alpha, [0, 1])
    pred = sum(a * e for a, e in zip(alpha[0, 0], atoms, strict=True))
    assert abs(float(m[0, 1]) - sigma_cosine(pred, targets[1])) < 1e-10


def test_simplex_projection_and_least_squares() -> None:
    w = dc.simplex_projection(torch.tensor([0.9, 0.8, -1.0], dtype=torch.float64))
    assert abs(float(w.sum()) - 1.0) < 1e-12 and (w >= 0).all()
    basis = torch.eye(4, dtype=torch.float64)[:, :3]
    target = basis @ torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    got = dc.simplex_least_squares(basis, target)
    want = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    assert torch.allclose(got, want, atol=1e-6)


def test_routed_target_and_hull_controls() -> None:
    b = torch.tensor([[1.0, 0.0, 5.0], [0.0, 2.0, 1.0]], dtype=torch.float64)
    dims = {"code": [0], "math": [1, 2]}
    t = dc.routed_target_behavior(b, dims, {"code": 0, "math": 1})
    assert torch.equal(t, torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64))
    w = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    ctl = dc.hull_control_coefficients(w, n_tensors=5, seed=1)
    assert ctl["static_hull_sum"].shape == (5, 3)
    assert torch.equal(ctl["static_hull_sum"][2], w)
    assert not torch.equal(ctl["task_shuffled"][0], w)
    third = torch.full((3,), 1 / 3, dtype=torch.float64)
    assert torch.allclose(ctl["constant_mean"][0], third)


def test_inner_cv_uses_training_groups_only_and_prefers_signal() -> None:
    from llm_weight_decoding.selection import choose_protected, select_lambda

    scores = {}
    for signal in (True, False):
        bank, b, groups = synthetic_bank(signal=signal)
        train = list(range(12))
        poisoned = b.clone()
        poisoned[12:] = float("nan")  # any read of held-out rows would show up
        sel = select_lambda(bank, poisoned, train, groups, (1e-3, 1e-1))
        assert sel["lambda"] in (1e-3, 1e-1)
        assert all(len(t["per_group"]) == 12 for t in sel["trials"])
        scores[signal] = sel["inner_cv_mean_m_ii"]
    assert scores[True] > scores[False] and scores[True] > 0
    picked = choose_protected({
        "dense": {"inner_cv_mean_m_ii": 9.0},
        "protected_tau0.5": {"inner_cv_mean_m_ii": 0.2},
        "protected_tau1": {"inner_cv_mean_m_ii": 0.4},
    })
    assert picked == "protected_tau1"


def test_subset_atoms_and_matched_roster_gate() -> None:
    from llm_weight_decoding.selection import freeze_and_gate

    bank, b, groups = synthetic_bank()
    sub = dc.subset_atoms(bank, [0, 3, 5])
    assert sub.G.shape[1:] == (3, 3) and sub.H.shape[1] == 3
    assert torch.equal(sub.G[0], bank.G[0][[0, 3, 5]][:, [0, 3, 5]])
    fit = freeze_and_gate(bank, b, list(range(12)), list(range(12, 24)), groups,
                          1e-3, atoms=[0, 3, 5])
    assert fit["decoder"].A.shape[1] == 3 and "passed" in fit["gate"]
    perm = fit["gate"]["heldout"]["permutation"]
    assert perm["n_groups"] == 12 and perm["method"] == "monte_carlo"
