"""Open-only tests of bridge fitting, identification and cost ordering."""

from __future__ import annotations

import numpy as np
import pytest
from behavioral_fingerprinting.wild_10k_atlas_cartographer import (
    BridgeChart,
    identify,
    minimum_viable,
)


def test_no_evaluation_fit() -> None:
    rng = np.random.default_rng(7)
    bridge = rng.normal(size=(20, 6))
    query = rng.normal(size=(1, 6))
    state = BridgeChart.fit(bridge)
    np.testing.assert_array_equal(
        state.transform(query), state.transform(np.vstack([query, query * 1000]))[:1]
    )
    with pytest.raises(ValueError):
        BridgeChart.fit(np.ones_like(bridge))


def test_ties_are_not_identifications() -> None:
    ambiguous = identify(np.ones((8, 8)))
    assert (
        not ambiguous["unique"]
        and ambiguous["min_gap"] == 0
        and not np.any(ambiguous["hits"])
    )
    result = identify(np.eye(8))
    assert result["unique"] and result["min_gap"] == 2 and result["correct"] == 8


def test_smallest_observed_feasible() -> None:
    targets = np.array([[1.0, 0.0], [0.99, 0.01], [-1.0, 0.0]])
    architectures = [(2, 64, 128, 1), (1, 64, 128, 1), (1, 32, 64, 1)]
    assert (
        minimum_viable(targets[0], targets, architectures, 0.1, costs=[100, 50, 20])
        == 1
    )
    assert (
        minimum_viable(
            np.array([0.0, 1.0]), targets, architectures, 0.1, costs=[100, 50, 20]
        )
        is None
    )
