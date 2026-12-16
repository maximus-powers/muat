import numpy as np
import pytest

from behavioral_fingerprinting.probe_saturation import (
    contrasts,
    grouped_r2,
    lineage_draws,
    slopes,
    spectra,
    verdict,
)


def test_contrast_sign_and_spectral_floor() -> None:
    np.testing.assert_array_equal(
        contrasts(np.array([[3.0, 1.0, 4.0, 2.0]])), [[2.0, -1.0, 1.0]]
    )
    a = np.array([[1, 0], [-1, 0], [0, 0.0001], [0, -0.0001]])
    b = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    s = spectra(a, b, [0, 1, 2])
    assert s["rank"] == s["ceiling"] == 2
    assert s["bounds"]["numerical"]["widths"]["2"]["relative"] < 1e-12
    assert s["bounds"]["truncated_0.001"]["widths"]["2"]["relative"] == pytest.approx(
        1.0
    )
    assert s["bounds"]["numerical"]["widths"]["1"]["relative"] == pytest.approx(1.0)


def test_priority_and_geometric_mean() -> None:
    grid = np.log(np.array([20.0, 40.0, 42.0]))[None, None, None, :] * np.ones(
        (5, 5, 3, 3)
    )
    g, e, d = slopes(grid, [25, 50, 100], [128, 256, 512])
    assert g == pytest.approx(0, abs=1e-12) and e > 0.5 and d == pytest.approx(0.05)
    assert verdict(True, g, e, d, 0.4, 0.01, 0.001) == "falsified"
    assert verdict(True, 0.2, 0.3, 0.1, 0.4, -0.02, 0.005) == "degradation"
    assert verdict(True, 0.2, 0.3, 0.1, 0.4, 0.01, 0.005) == "finite_grid_saturation"
    assert verdict(False, 0.9, 0.9, 0.9, 0.1, 0.1, 0.9) == "inconclusive_coverage"


def test_grouped_ridge_draws_match_separate_fits_and_keep_lineages() -> None:
    rng = np.random.default_rng(31)
    x = rng.normal(size=(18, 4))
    y = x[:, :2]
    groups = np.repeat(list("abcdef"), 3)
    parents = list(map(str, range(18)))
    draws = lineage_draws(range(18), 9, 4)
    assert np.all(draws // 6 == np.arange(18) // 6)
    result = grouped_r2(x, y[draws], groups, parents)
    assert result[0] > 0.999
    for score, order in zip(result, draws, strict=True):
        assert score == pytest.approx(grouped_r2(x, y[order], groups, parents)[0])
    with pytest.raises(ValueError, match="Lineage"):
        grouped_r2(x, y, groups, ["same"] * 18)
