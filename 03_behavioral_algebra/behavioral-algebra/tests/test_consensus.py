import math

import numpy as np
import pytest
from behavioral_algebra.atlas import QuotientHNSW
from behavioral_algebra.pareto import gate, quotient, reject, router


def test_admission_and_clone_quotient() -> None:
    a = (0.7, 0.1, 0.1, 0.1)
    b = (0.1, 0.7, 0.1, 0.1)
    assert reject([(math.nan,) * 4], [""]) == "invalid"
    assert reject([(0.25,) * 4], [""]) == "uniform"
    assert reject([a, b], ["a " * 20] * 2) == "repeat"
    assert not reject([a, b], ["one", "two"])
    panel: list[list[tuple[float, ...]]] = [[a, a, b], [b, b, a]] * 5
    assert quotient(panel, [0, 1, 2]) == [[0, 1], [2]]
    fit = router(panel, [0, 1] * 5, list(range(10)), list(range(10)), [0, 2])
    assert fit["weights"] == {0: 1.0} and fit["bound"] == 0
    assert gate(0, {1: 0.5, 2: 0.5}, 1, 10) == {1: 0.5, 2: 0.5}
    with pytest.raises(ValueError):
        router(panel, [0, 1] * 5, [0] * 10, list(range(10)), [0, 2])


def test_hnsw_expands_identical_rows_before_ranking() -> None:
    pytest.importorskip("faiss")
    x = np.array([[1, 0], [0, 1], [1, 0], [-1, 0]], dtype=np.float32)
    atlas = QuotientHNSW(x)
    assert atlas.index.ntotal == 3
    assert atlas.search(x[0], 2) == [2, 0]
    with pytest.raises(ValueError):
        atlas.search(x[0], 5)
