import numpy as np
import pytest
from behavioral_fingerprinting.chart_calibration import (
    ChartCalibration,
    parent_surrogate,
)
from behavioral_fingerprinting.precision import Twin


def test_fit_only_whitening_and_mid_quantiles() -> None:
    fit = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    chart = ChartCalibration.fit(fit)
    np.testing.assert_allclose(chart.transform(fit)[:, 0], [0.125, 0.5, 0.5, 0.875])
    np.testing.assert_allclose(chart.transform(fit)[:, 1], 0.5)
    query = np.array([[10.0, 1.0], [-10.0, 1.0]])
    np.testing.assert_allclose(chart.transform(query), [[1.0, 0.5], [0.0, 0.5]])
    np.testing.assert_allclose(chart.transform(query[:1]), chart.transform(query)[:1])
    with pytest.raises(ValueError):
        chart.transform(np.ones((2, 3)))
    with pytest.raises(ValueError):
        ChartCalibration.fit(fit, ridge=0)


def test_parent_requires_precision_and_identity() -> None:
    assert parent_surrogate("FP16", Twin(0.01, True))
    assert not parent_surrogate("NF4", Twin(0.0, True))
    assert not parent_surrogate("int8", Twin(0.06, True))
    assert not parent_surrogate("int8", Twin(0.05, True))
    assert not parent_surrogate("int8", Twin(0.01, False))
