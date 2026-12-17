"""Check the extra uniqueness condition against open and synthetic costs."""

import json
from math import factorial

from tooling.prescale_readiness.procrustes_unique_assignment_adjudication import (
    RESULTS,
    adjudicate,
    identify,
)


def test_validation() -> None:
    data = json.loads((RESULTS / "validation_paired_vectors.json").read_bytes())
    result = adjudicate(data)
    expected = json.loads((RESULTS / "validation_summary.json").read_bytes())
    assert result["frozen_gates"] == result["adjudicated_gates"] == expected["gates"]
    assert result["selected"] == "A"
    assert result["arms"].keys() == {"A_512", "Prior", "ShuffleA_512"}
    for key, gap, strict in (("A_512", 41_351_676, 15), ("Prior", 155_310_154, 2)):
        arm = result["arms"][key]
        assert arm["global_hits"] == arm["teachers"] == 32
        assert arm["unique_global"] and arm["min_global_gap"] == gap
        assert arm["strict_row_preferences"] == strict
        assert arm["global_p"] == 1 / factorial(32)


def domain_cost(diagonal: float) -> list[list[float]]:
    return [
        [diagonal if i == j else 1.0 if i % 8 == j % 8 else 2.0 for j in range(64)]
        for i in range(64)
    ]


def test_domain_only_ties_are_inconclusive() -> None:
    result = identify(domain_cost(1.0))
    assert result.global_hits == result.within_domain_hits == 64
    assert result.global_p == 1 / factorial(64)
    assert result.within_domain_p == 1 / factorial(8) ** 8
    assert result.strict_row_preferences == 0
    assert result.min_global_gap == result.min_block_gap == 0
    assert result.block_gaps == (0,) * 8
    assert not result.unique_global and not result.unique_within_domain


def test_seed_signal_is_unique() -> None:
    result = identify(domain_cost(0.5))
    assert result.global_hits == result.within_domain_hits == 64
    assert result.strict_row_preferences == 64
    assert result.min_global_gap == result.min_block_gap == 10**9
    assert result.block_gaps == (10**9,) * 8
    assert result.unique_global and result.unique_within_domain


def test_rounding_can_erase_one_domain_margin() -> None:
    cost = domain_cost(0.5)
    cost[3][11] = cost[11][3] = 0.5 + 0.4e-9
    result = identify(cost)
    assert result.strict_row_preferences == 62
    assert result.block_gaps == (10**9,) * 3 + (0,) + (10**9,) * 4
    assert not result.unique_global and not result.unique_within_domain


def test_tie_overrides_positive_frozen_gate() -> None:
    data = json.loads((RESULTS / "validation_paired_vectors.json").read_bytes())
    data["A_512"]["cost"] = [row[:32] for row in domain_cost(1.0)[:32]]
    result = adjudicate(data)
    assert result["frozen_gates"]["A"]
    assert not result["adjudicated_gates"]["A"]
