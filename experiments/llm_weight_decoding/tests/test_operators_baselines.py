"""Dense deltas, protected operators and full-rank merging baselines."""

from __future__ import annotations

import pytest
import torch

from llm_weight_decoding import baselines as bl
from llm_weight_decoding import operators as op


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_rmsnorm_deltas_keep_their_sign() -> None:
    w0 = {"n": torch.tensor([1.0, 1.0, 1.0]), "w": torch.ones(2, 2)}
    wk = {"n": torch.tensor([0.5, 1.5, -0.2]), "w": torch.zeros(2, 2)}
    entries = [("n", 0, "input_layernorm", "norm"), ("w", 0, "q", "linear")]
    out = list(op.iter_deltas(w0.__getitem__, wk.__getitem__, entries))
    want = torch.tensor([-0.5, 0.5, -1.2], dtype=torch.float64)
    assert torch.allclose(out[0][4], want)
    assert out[1][4].dtype == torch.float64


def test_trunk_entries_cover_all_tensor_kinds() -> None:
    kinds = [e[3] for e in op.trunk_entries()]
    assert kinds.count("linear") == 196 and kinds.count("norm") == 57
    assert kinds.count("bias") == 84


def test_protected_operator_matches_explicit_inverse() -> None:
    g = _gen(1)
    d = torch.randn(6, 9, generator=g, dtype=torch.float64)
    x1, x2 = (torch.randn(80, 9, generator=g, dtype=torch.float64) for _ in range(2))
    s1, s2 = x1.T @ x1 / 80, x2.T @ x2 / 80
    lam = 1e-3 * float(torch.trace(s1)) / 9
    eye = torch.eye(9, dtype=torch.float64)
    want = d @ s1 @ torch.linalg.inv(s1 + 2.0 * s2 + lam * eye)
    events = []
    _, chol = op.protected_factor(
        s1, s2, tau=2.0, lam_rel=1e-3, allow_fallback=True,
        on_fallback=events.append,
    )
    assert torch.equal(chol, torch.linalg.cholesky(s1 + 2.0 * s2 + lam * eye))
    assert events == []
    got = op.protected_operator(d, s1, s2, tau=2.0, lam_rel=1e-3)
    assert got.shape == d.shape and torch.allclose(got, want, atol=1e-10)


def test_protected_operator_reduces_to_delta_without_protection() -> None:
    g = _gen(2)
    d = torch.randn(4, 5, generator=g, dtype=torch.float64)
    x = torch.randn(100, 5, generator=g, dtype=torch.float64)
    s = x.T @ x / 100
    got = op.protected_operator(d, s, torch.eye(5, dtype=torch.float64), tau=0.0,
                                lam_rel=1e-12)
    assert torch.allclose(got, d, atol=1e-8)


def test_fp32_rounded_spiked_low_rank_covariance_has_finite_spd_solve():
    x = torch.randn(512, 128, generator=_gen(11), dtype=torch.float64)
    basis, _ = torch.linalg.qr(x)
    spectrum = torch.ones(128, dtype=x.dtype)
    spectrum[0] = 1e6
    rounded = ((basis * spectrum) @ basis.T).float()
    assert torch.linalg.eigvalsh(rounded.double()).min() < 0
    other = rounded.clone()
    other[1, 0] += 1e-3
    _, standard = op.protected_factor(rounded, other, tau=0.1, allow_fallback=True)
    assert torch.isfinite(standard).all() and (standard.diagonal() > 0).all()
    # Removing the primary ridge exposes the numerical null space.
    events = []
    s_d, chol = op.protected_factor(
        rounded, other, tau=0.1, lam_rel=0, allow_fallback=True,
        on_fallback=events.append,
    )
    assert len(events) == 1 and events[0]["minor"] > 0
    base = rounded.double() + 0.1 * other.double()
    system = (base + base.T) / 2
    system.diagonal().add_(events[0]["ridge"])
    torch.testing.assert_close(chol @ chol.T, system)
    assert (chol.diagonal() > 0).all()
    solved = torch.cholesky_solve(s_d, chol)
    assert torch.isfinite(solved).all()
    torch.testing.assert_close(system @ solved, s_d, atol=1e-7, rtol=1e-8)


def test_cholesky_retries_indefinite_system():
    s = torch.diag(torch.tensor([1.0, -0.002], dtype=torch.float64))
    with pytest.raises(RuntimeError, match="minor=2"):
        op.protected_factor(s, torch.zeros_like(s), tau=0.1, lam_rel=0)
    events = []
    _, chol = op.protected_factor(
        s, torch.zeros_like(s), tau=0.1, lam_rel=0, allow_fallback=True,
        on_fallback=events.append,
    )
    assert events[0]["escalations"] == 3
    with pytest.raises(RuntimeError, match="ridge="):
        op.protected_factor(
            -torch.eye(2), torch.zeros(2, 2), tau=0.1, allow_fallback=True
        )
    torch.testing.assert_close(chol @ chol.T, s + 0.01 * torch.eye(2, dtype=s.dtype))


def test_covariance_accumulator_respects_mask() -> None:
    acc = op.CovarianceAccumulator(2)
    x = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [9.0, 9.0]]])
    acc.update(x, torch.tensor([[1, 1, 0]]))
    assert acc.count == 2
    assert torch.allclose(acc.value(), torch.tensor([[0.5, 0.0], [0.0, 2.0]],
                                                    dtype=torch.float64))


def test_sigma_cosine_and_gram_block() -> None:
    a = torch.randn(3, 4, generator=_gen(3))
    assert abs(op.sigma_cosine(a, a) - 1.0) < 1e-12
    assert abs(op.sigma_cosine(a, -a, torch.eye(4)) + 1.0) < 1e-12
    gb = op.gram_block([a, 2 * a], [a], torch.eye(4))
    assert torch.allclose(gb[1, 0], 2 * gb[0, 0])


def test_delta_screen_flags_low_rank_and_clones() -> None:
    g = _gen(4)
    w0 = torch.randn(96, 80, generator=g)
    low = torch.randn(96, 4, generator=g) @ torch.randn(4, 80, generator=g) * 1e-2
    dense = torch.randn(96, 80, generator=g) * 1e-2
    assert op.classify_screen([op.delta_screen(low, w0, top_k=8)]) == "low_rank_delta"
    assert op.classify_screen([op.delta_screen(dense, w0, top_k=8)]) == "dense"
    clone = op.delta_screen(torch.zeros(96, 80), w0)
    assert op.classify_screen([clone]) == "numerical_clone"


def test_task_arithmetic_and_trim() -> None:
    a, b = torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0])
    assert torch.allclose(bl.task_arithmetic([a, b], 0.5), torch.tensor([2.0, 1.0]))
    t = bl.trim_top_magnitude(torch.tensor([0.1, -5.0, 2.0, 0.3]), 0.5)
    assert torch.allclose(t, torch.tensor([0.0, -5.0, 2.0, 0.0]))


def test_ties_elects_sign_and_averages_agreeing_entries() -> None:
    a = torch.tensor([1.0, -2.0, 0.1, 3.0])
    b = torch.tensor([1.0, 2.0, -0.1, -1.0])
    c = torch.tensor([3.0, 3.0, 0.0, 1.0])
    out = bl.ties_merge([a, b, c], density=1.0, lam=1.0)
    # Entry 2 sums to zero, so no sign is elected and nothing survives.
    assert torch.allclose(out, torch.tensor([5 / 3, 2.5, 0.0, 2.0]))


def test_dare_preserves_expectation() -> None:
    d = torch.full((200_000,), 2.0)
    out = bl.dare(d, 0.9, _gen(5))
    assert abs(float(out.mean()) - 2.0) < 0.1
    assert 0.08 < float((out != 0).float().mean()) < 0.12


def test_regmean_closed_form_and_equal_gram_average() -> None:
    g = _gen(6)
    ws = [torch.randn(3, 5, generator=g, dtype=torch.float64) for _ in range(3)]
    xs = [torch.randn(30, 5, generator=g, dtype=torch.float64) for _ in range(3)]
    grams = [x.T @ x for x in xs]
    got = bl.regmean_linear(ws, grams, alpha=1.0, jitter_rel=0.0)
    rhs = sum(w @ gm for w, gm in zip(ws, grams, strict=True))
    want = rhs @ torch.linalg.inv(sum(grams))
    assert torch.allclose(got, want, atol=1e-8)
    same = bl.regmean_linear(ws, [grams[0]] * 3, alpha=1.0, jitter_rel=0.0)
    assert torch.allclose(same, sum(ws) / 3, atol=1e-8)


def test_apply_baseline_dispatch_shapes() -> None:
    w0 = torch.randn(4, 6, generator=_gen(7))
    deltas = [torch.randn(4, 6, generator=_gen(i)) * 0.1 for i in range(3)]
    grams = [torch.eye(6) for _ in range(3)]
    for name, grid in bl.baseline_grid().items():
        out = bl.apply_baseline(name, grid[0], anchor=w0, deltas=deltas, grams=grams)
        assert out.shape == w0.shape and torch.isfinite(out).all(), name
    assert sum(len(v) for v in bl.baseline_grid().values()) == 14
