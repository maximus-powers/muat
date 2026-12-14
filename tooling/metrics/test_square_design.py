from itertools import product

import numpy as np
import pytest

from tooling.metrics.square_design import orient_lines


def test_extremal_half_turn() -> None:
    for m in range(1, 16):
        t = np.arange(m) * np.pi / m
        plan = orient_lines(np.column_stack((np.cos(t), np.sin(t))))
        assert plan.error == pytest.approx(np.cos(np.pi / (2 * m)) ** 2)
    assert orient_lines([[-1, 0], [2, 0], [-3, 0]]).error == 0


def test_tree_against_all_orientations_and_edge_witness() -> None:
    rng = np.random.default_rng(174)
    for m in range(2, 10):
        for d in (2, 3, 7):
            unit = rng.normal(size=(m, d))
            unit /= np.linalg.norm(unit, axis=1, keepdims=True)
            plan = orient_lines(unit)
            gram = unit @ unit.T
            optimum = min(
                (1 - np.min(gram * np.outer(s, s))) / 2
                for s in product([-1, 1], repeat=m)
            )
            assert plan.error == pytest.approx(optimum)
            i, j = plan.limiting_pair
            x = plan.directions[i] - plan.directions[j]
            x /= np.linalg.norm(x)
            desired = np.mean((unit[[i, j]] @ x) ** 2)
            realized = np.mean(plan.directions[[i, j]] @ x) ** 2
            assert desired - realized == pytest.approx(optimum)


def test_unit_normalization_and_bad_directions() -> None:
    assert orient_lines([[1e308, 0], [0, -1e-305]]).error == 0.5
    for bad in ([], [1, 2], [[0, 0]], [[1, np.nan]], [[1j, 1]]):
        with pytest.raises(ValueError):
            orient_lines(bad)
