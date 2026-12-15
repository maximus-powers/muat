import numpy as np
from analyze import analyze, capability, first_per_parent, stratify
from prompts import bank, specification


def test_orders_and_capabilities():
    groups = list("aaabbbccc")
    parents = list("aaabbcdde")
    order = stratify(range(9), groups, 123)
    assert sorted(order) == list(range(9))
    assert {groups[i] for i in order[:3]} == set(groups)
    assert first_per_parent(order, parents) == [0, 3, 5, 6, 8]
    scores = np.ones((2, 768, 4))
    scores[0, np.arange(768), [p.target for p in bank()]] = 0
    spec = specification()
    cap = capability(scores, spec["target"])
    assert (cap[0] == 1).all() and (cap[1] == 0.25).all()
    assert analyze([], np.array([]), spec)["headline"] == "inconclusive_coverage"
