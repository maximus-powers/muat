"""Check exact paired bounds against open results and synthetic boundaries."""

import json
from dataclasses import replace

import pytest

from tooling.prescale_readiness.trust_region_exact_adjudication import (
    ARMS,
    RESULTS,
    Arm,
    Comparison,
    Family,
    adjudicate,
    decisions,
)


def test_validation_bounds() -> None:
    data = json.loads((RESULTS / "validation_paired_vectors.json").read_bytes())
    expected = json.loads((RESULTS / "validation_summary.json").read_bytes())["paired"]
    results = adjudicate(data, heldout=False)
    assert results.keys() == expected.keys()
    for label, row in results.items():
        ref = expected[label]
        assert row.frozen_lower99 == ref["lower99"]
        assert row.frozen_passes == ref["passes"]
        assert row.lower99_count / row.denominator == pytest.approx(
            ref["lower99"], abs=1e-15
        )
        assert [v / row.denominator for v in row.interval95_counts] == pytest.approx(
            ref["interval95"], abs=1e-15
        )
        assert not row.passes


def family(correct: int) -> Family:
    bits = [1] * correct + [0] * (20 - correct)
    return {"first": bits[:10], "second": bits[10:], "solve": 0}


@pytest.mark.parametrize("wins,count,passes", [(32, 0, False), (33, 2, True)])
def test_integer_boundary(wins: int, count: int, passes: bool) -> None:
    data = {
        name: Arm(
            families=[family(10) for _ in range(48)],
            general=2.0,
            technical=2.0,
            repeated=[0.0] * 54,
            distinct=[1.0] * 54,
        )
        for name in ARMS
    }
    data[ARMS[2]]["families"] = [family(11 if i < wins else 9) for i in range(48)]
    results = adjudicate(data, heldout=True)
    row = results["A"]
    assert row.frozen_passes
    if count == 0:
        assert row.frozen_lower99 == 2.7755575615628914e-17
    assert (row.lower99_count, row.denominator) == (count, 960)
    assert results["C.solve"].denominator == 48
    assert results["C.final"].denominator == 480
    assert row.passes is passes
    assert decisions(results)["A"]["passes"] is passes


def test_conjunctive_gates() -> None:
    positive = Comparison(0.01, True, 1, 48, (2, 4), 1.010, 0.010)
    assert positive.passes
    assert not replace(positive, frozen_passes=False).passes
    assert not replace(positive, general_ratio=1.0101).passes
    assert not replace(positive, repeat_drift=0.0101).passes
    rows = dict.fromkeys(("A", "B.cold", "B.low", "C.solve", "C.final"), positive)
    for key in rows:
        group = key[0]
        assert decisions(rows)[group]["passes"]
        tied = rows | {key: replace(positive, lower99_count=0)}
        assert decisions(tied)[group] == {"frozen_passes": True, "passes": False}
