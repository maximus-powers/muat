"""Small certificates, exact endpoints and independent numerical comparisons."""

from fractions import Fraction
from random import Random

import numpy as np
import pytest

from tooling.metrics.linear_design import assess_linear, minimum_linear_panel

IDENTITY = [[1, 0], [0, 1]]


def test_threshold_is_closed_and_zero_is_real_budget() -> None:
    assert assess_linear([], IDENTITY, 0, 1, output_directions=[]).feasible
    assert not assess_linear([], IDENTITY, 0, Fraction(10**25 - 1, 10**25)).feasible
    assert minimum_linear_panel([], IDENTITY, 1) == ()
    assert minimum_linear_panel([], IDENTITY, 0) is None
    assert assess_linear([[0, 0]], [[0, 0]], 0, 0).feasible


def test_inertia_with_zero_diagonal_and_nonzero_off_diagonal() -> None:
    # Both column lengths are 1, with inner product 3/5. One singular value exceeds 1.
    b = [[1, 0.6], [0, 0.8]]
    assert assess_linear(IDENTITY, b, 1, 1).minimum_code_dimension == 1


def test_three_independent_failures() -> None:
    b = [[3, 0], [0, 2]]
    assert not assess_linear([[1, 0]], b, 2, 1).probes_suffice
    assert not assess_linear(IDENTITY, b, 1, 1).code_suffices
    assert not assess_linear(
        IDENTITY, b, 2, 1, output_directions=[[1, 0]]
    ).output_span_suffices
    assert assess_linear([[1, 0]], b, 1, 2, output_directions=[[1, 0], [2, 0]]).feasible


def test_catalog_can_require_more_probes_than_weights() -> None:
    assert minimum_linear_panel(IDENTITY, [[1, 1]], 0) == (0, 1)
    assert minimum_linear_panel([*IDENTITY, [1, 1]], [[1, 1]], 0) == (2,)
    assert minimum_linear_panel([[1, 0], [2, 0]], [[1, 1]], 0) is None
    assert minimum_linear_panel(IDENTITY, [[1, 1]], 1) == (0,)


def test_small_random_instances_against_svd() -> None:
    random = Random(77)
    for _ in range(60):
        n, d = random.randint(1, 6), random.randint(1, 6)
        a = [random.choices(range(-2, 3), k=n) for _ in range(3)]
        b = [random.choices(range(-2, 3), k=n) for _ in range(d)]
        v = [random.choices(range(-2, 3), k=d) for _ in range(2)]
        eps = 1.213
        result = assess_linear(a, b, 2, eps, output_directions=v)
        assert result.minimum_code_dimension == sum(
            np.linalg.svd(b, compute_uv=False) > eps
        )
        assert result.probes_suffice == (
            np.linalg.norm(b @ (np.eye(n) - np.linalg.pinv(a) @ a), 2) <= eps
        )
        assert result.output_span_suffices == (
            np.linalg.norm((np.eye(d) - np.linalg.pinv(v) @ v) @ b, 2) <= eps
        )


def test_bad_inputs() -> None:
    with pytest.raises(ValueError):
        assess_linear([[1]], IDENTITY, 1, 0)
    with pytest.raises(ValueError):
        assess_linear([], IDENTITY, -1, 0)
    with pytest.raises(ValueError):
        assess_linear([], IDENTITY, 1, -0.1)
    with pytest.raises(ValueError):
        assess_linear([], IDENTITY, 1, 0, output_directions=[[1]])
