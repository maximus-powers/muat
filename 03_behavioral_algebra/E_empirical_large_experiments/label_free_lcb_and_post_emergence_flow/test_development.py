from dataclasses import replace

import pytest
import torch
from behavioral_algebra import fit_lcb_router

from analysis_rows import answers, label_free
from collect import SPECIALISTS, measure
from panel import commitments, development, partition


def test_split_contract() -> None:
    assert len(commitments()) == 6
    assert [len(v) for v in partition().values()] == [100, 200, 200, 250, 250]
    parts = development()
    assert set(parts) == {"screen", "probe", "fit_unlabeled", "val"}
    assert len({x.query.prompt for part in parts.values() for x in part}) == 750
    for name, part in parts.items():
        for row in part:
            assert (row.answer is None) == (name == "fit_unlabeled")
            if row.domain == 3:
                assert len({len(c.encode()) for c in row.query.choices}) == 1
    with pytest.raises(ValueError):
        answers(parts["fit_unlabeled"])
    with pytest.raises(PermissionError):
        measure("observed_7b", [])


def test_targets_ignore_tags() -> None:
    router = fit_lcb_router(
        ["one"] * 5 + ["two"] * 4,
        torch.tensor([[1, 0, 0, 0]] * 5 + [[0, 1, 0, 0]] * 4),
        k=2,
        z=1.64,
    )
    items = development()["screen"]
    q = {name: torch.rand((len(items), 4)).softmax(1) for name in SPECIALISTS}
    target = label_free(q, [x.query.prompt for x in items], router)
    changed = [replace(x, domain=-7, answer=None) for x in reversed(items)]
    assert torch.equal(
        label_free(
            {k: v.flip(0) for k, v in q.items()},
            [x.query.prompt for x in changed],
            router,
        ),
        target.flip(0),
    )
