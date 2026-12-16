import json

import pytest

from protocol import (
    ANCHORS,
    COUNTS,
    DOMAINS,
    ROOT,
    bench,
    commitments,
    development,
    partition,
    queries,
)


def test_partitions() -> None:
    ids = partition()
    assert set(bench.partition()["heldout"]) <= set(ids["heldout"])
    for s, n in COUNTS.items():
        for d in DOMAINS:
            assert sum(domain == d for domain, _ in ids[s]) == n
    assert len({key for group in commitments().values() for key in group}) == 640
    with pytest.raises(PermissionError):
        development("heldout")
    texts = [q.prompt for s in ("screen", "probe", "val", "fit") for q in queries(s)]
    assert len(set(texts + ANCHORS)) == len(texts) + 64
    assert len(set(json.loads((ROOT / "lexicon.json").read_text()))) == 4096


def test_grid() -> None:
    from protocol import BUDGETS, RANKS

    for n in BUDGETS:
        for rank in RANKS:
            path = ROOT / f"results/small_3_{n}_{rank}.json"
            result = json.loads(path.read_text())
            assert result["ratio"] <= 1.01
            assert len(result["steps"]) == 9 and min(result["steps"]) > 0


def test_calibration_coverage() -> None:
    from fit import balanced_indices
    from protocol import BUDGETS

    for size in BUDGETS:
        for limit in (64, 512):
            sample = balanced_indices(size, limit)
            assert len(set(sample.tolist())) == min(size, limit)
            assert (sample % 4).bincount().tolist() == [min(size, limit) // 4] * 4
