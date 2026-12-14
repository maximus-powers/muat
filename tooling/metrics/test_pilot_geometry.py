"""Independent small checks for the support-only certificates."""

import numpy as np
import pytest
import sympy as sp  # type: ignore[import-untyped]

from tooling.metrics.pilot_geometry import (
    _enclose,
    _gram,
    _positive,
    independent_columns,
)


def test_dyadic_rank_uses_affine_differences() -> None:
    rows = np.array([[0.1, 1, 2, 0], [0.1, 2, 4, 0], [0.1, 1, 2, 1]])
    assert independent_columns(rows, differences=True) == [1, 3]
    with pytest.raises(ValueError, match="inconclusive"):
        independent_columns(rows[:, :3], differences=True)


def test_exact_centering_and_strict_positivity() -> None:
    x = np.array([[0.5, 0], [1, 1]])
    gram = _gram(x, center=True)
    assert gram == sp.Matrix([[5, -5], [-5, 5]]) / 16
    assert not _positive(gram)
    assert _positive(gram + sp.eye(2) / 10**50)
    assert not _positive(gram - sp.eye(2) / 10**50)
    assert (
        _enclose(0.1234565, lambda t: t < sp.Rational(123457, 10**6))
        == "(0.123456, 0.123457]"
    )
    with pytest.raises(ArithmeticError):
        _enclose(0.1234565, lambda t: t < sp.Rational(2, 10))
