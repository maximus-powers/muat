import functools
import operator

import numpy as np
from design import CELLS, FRONTIER, INTERIOR, manifest, partition, tasks


def test_partitions_are_unique_and_heldout_classes_have_no_probe_or_fit_rows():
    labels = np.repeat(np.arange(100), 500)
    ids = partition(labels)
    assert len(ids["probe"]) == 256
    assert len(ids["fit"]) == 35744
    assert np.array_equal(np.bincount(labels[ids["val"]]), np.full(80, 50))
    assert sorted(functools.reduce(operator.iadd, ids.values(), [])) == list(
        range(50000)
    )
    assert min(labels[ids["heldout_fit"]]) == 80
    roster = tasks()
    assert len({frozenset(s) for s in roster.values()}) == 96
    assert all(
        set(s) <= set(range(80, 100))
        for k, s in roster.items()
        if k.startswith(("unseen", "fresh"))
    )
    frozen = manifest(labels)
    assert len(frozen["nested_order"]) == 192
    assert frozen == manifest(labels)
    assert (
        len(INTERIOR) == 20
        and len(FRONTIER) == 8
        and len(set(CELLS)) == 28
        and len(CELLS) == 29
    )
    assert not (set(INTERIOR) & set(FRONTIER))
