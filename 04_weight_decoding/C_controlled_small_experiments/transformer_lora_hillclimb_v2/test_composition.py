import re
from collections import Counter
from itertools import combinations

import skills


def test_exact_graph_and_component_balance():
    panel = skills.roster()
    assert len({s.key for s in panel}) == len(panel) == 28
    assert [s.group for s in panel] == ["train"] * 16 + ["val"] * 4 + ["test"] * 8
    assert [s.atoms for s in panel[:8]] == [(i,) for i in range(8)]
    assert [s.atoms for s in panel[8:16]] == [(i, (i + 1) % 8) for i in range(8)]
    assert [s.atoms for s in panel[16:20]] == [(0, 2), (1, 3), (4, 6), (5, 7)]
    assert [s.atoms for s in panel[20:]] == [
        (i, i + 4) for i in range(4) for _ in range(2)
    ]
    assert len({frozenset(s.atoms) for s in panel}) == 24
    for s in panel[8:]:
        assert Counter(t for t, _ in skills.components(s, "fit")) == dict.fromkeys(
            s.atoms, 24
        )
        if s.group != "train":
            assert Counter(
                t for t, _ in skills.components(s, s.group)
            ) == dict.fromkeys(s.atoms, 16)


def test_no_template_overlap_across_partitions_or_roles():
    groups = {"probes": set(skills.probes())}
    assert len(groups["probes"]) == 64
    for s in skills.roster():
        for role in ["fit"] if s.group == "train" else ["fit", s.group]:
            rows = skills.examples(s, role)
            assert len({p for p, _ in rows}) == len(rows)
            groups.setdefault((s.group, role), set()).update(p for p, _ in rows)
    families = [{re.sub(r"\d+", "#", p) for p in group} for group in groups.values()]
    for left, right in combinations(families, 2):
        assert left.isdisjoint(right)
