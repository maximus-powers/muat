"""Invariants and counterexamples for the relational charts."""

import numpy as np
import pytest
import torch
from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    MultiChartRosettaFingerprinter,
    SingleStepDiffusionELBOChart,
    assignment_gap,
    cka,
    effective_rank,
    exact_integer_paired_family_lower_bound,
    jacobian_spectrum,
    mutual_knn,
    unit,
)


def test_logdet_matches_exhaustive_marginal() -> None:
    rng = np.random.default_rng(8)
    fit = [rng.normal(size=(10, w)) for w in (3, 6, 8)]
    grams = np.stack([unit(x) @ unit(x).T for x in fit])
    z = np.concatenate(list(grams - grams.mean(0)), axis=1) / np.sqrt(3)
    chosen: list[int] = []
    for _ in range(5):

        def value(j: int) -> float:
            f = z[chosen + [j]]
            return float(np.linalg.slogdet(np.eye(len(f)) + f @ f.T)[1])

        chosen.append(max((j for j in range(10) if j not in chosen), key=value))
    atlas = MultiChartRosettaFingerprinter(5)
    assert atlas.select(fit) == chosen
    with pytest.raises(ValueError):
        atlas.select(fit[:1])
    with pytest.raises(ValueError):
        atlas.chart(fit[0], fit[0])


def test_similarity_and_gauge() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 7))
    q, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    y = 5 * x @ q
    for rbf in (True, False):
        assert cka(x, y, rbf=rbf) == pytest.approx(1)
        assert cka(x, np.zeros_like(y), rbf=rbf) == 0
    assert mutual_knn(x, y, 5) == 1
    assert mutual_knn(x, y[::-1], 5) < 0.5
    for v in (x, y):
        s = jacobian_spectrum(v[:1], v[1:])
        assert 1 <= effective_rank(s) <= 6.00001
    np.testing.assert_allclose(
        jacobian_spectrum(x[:1], x[1:]), jacobian_spectrum(y[:1], y[1:]), atol=1e-12
    )
    with pytest.raises(ValueError):
        jacobian_spectrum(np.zeros_like(x[:1]), x)


def test_exact_gap_and_integer_bootstrap() -> None:
    assert assignment_gap(np.eye(3)) == 2000000
    assert assignment_gap(np.ones((3, 3))) == 0
    assert assignment_gap(np.array([[0.9, 0.8], [0.8, 0.7]])) == 0
    assert exact_integer_paired_family_lower_bound([1, 1, 1]) == 3
    with pytest.raises(ValueError):
        exact_integer_paired_family_lower_bound([True])
    with pytest.raises(ValueError):
        exact_integer_paired_family_lower_bound([1], rank=5, draws=5)


def test_diffusion_noise_is_shared_and_deterministic() -> None:
    chart = SingleStepDiffusionELBOChart()
    x = torch.arange(16, dtype=torch.float64).reshape(2, 2, 2, 2)
    noisy, eps = chart.corrupt(x, 0.8)
    assert torch.equal(eps[0], eps[1])
    assert torch.equal(chart.corrupt(x, 0.8)[0], noisy)
    assert torch.equal(chart.losses(eps, eps), torch.zeros(2, dtype=torch.float64))
    assert torch.allclose(
        chart.losses(noisy, eps), chart.losses(-noisy.flip(1), -eps.flip(1))
    )
    with pytest.raises(ValueError):
        chart.corrupt(x, 1.0)
