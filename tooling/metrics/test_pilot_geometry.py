"""Independent small checks for the support-only certificates."""

from itertools import product

import numpy as np
import pytest
import sympy as sp  # type: ignore[import-untyped]

from tooling.metrics.pilot_geometry import (
    _drop_one,
    _enclose,
    _gram,
    _max_sign_form,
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


def test_signed_maximum_against_direct_enumeration() -> None:
    rng = np.random.default_rng(49)
    for m in range(2, 9):
        q = sp.Matrix(rng.integers(-7, 8, size=(m, m)).tolist())
        q = (q + q.T) / 17
        answer = max(
            (v.T * q * v)[0] for v in map(sp.Matrix, product([-1, 1], repeat=m))
        )
        assert _max_sign_form(q) == answer


def test_drop_one_for_regular_simplex() -> None:
    for m in (2, 3, 4, 5, 6):
        q = sp.eye(m) - sp.ones(m, m) / m
        radius = 0.5 * (1 / (m // 2) + 1 / (m - m // 2)) ** 0.5
        lower, upper = _drop_one(q)[1:-1].split(", ")
        assert float(lower) < radius <= float(upper)
