"""All fixtures use open prompts or invented numbers and temporary directories."""

from typing import Any

import pytest
import torch
import validation as score
from benchmark import prose, require_claim, tasks
from generator import create, generate
from observations import fusion
from teachers import SEEDS
from validation import losses


def test_open_partitions() -> None:
    seen: set[str] = set()
    for name in (
        "train",
        "probe",
        "supervision",
        "polish_fit",
        "calibration",
        "validation",
    ):
        rows = tasks(name)
        for row in rows:
            if row.first:
                assert (
                    len(row.follows) == 2
                    and row.left != row.right
                    and row.branch in (0, 1)
                )
            assert row.answer in (0, 1)
            for t in (row.prompt, row.first, *row.follows):
                if t:
                    assert t not in seen
                    seen.add(t)
    assert len(tasks("validation")) == 576
    assert not set(prose("general_fluency")) & set(prose("validation"))
    assert set(SEEDS) == set("ABC")
    with pytest.raises(PermissionError):
        require_claim()


def test_composition() -> None:
    rows = tasks("probe")
    raw = torch.ones(60, 10, 2)
    first = torch.zeros(20, 10, 2)
    first[:, :, 1] = 1
    second = torch.zeros(20, 2, 10, 2)
    second[:, 1, :, 1] = 4
    result, _ = fusion(raw, raw, first, second, torch.zeros(5, 10), rows)
    assert (result[40:, 1] == 4).all()


def test_cost() -> None:
    a = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    assert torch.equal(losses(a, a), torch.zeros(2))
    assert (losses(a, a.flip(0)) > 0).all()
    assert score.assignment([[float(i != j) for i in range(5)] for j in range(5)]) == {
        "accuracy": 1.0,
        "p": 1 / 120,
    }
    assert score.assignment([[0.0] * 5] * 5)["accuracy"] is None


def test_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    m: Any = torch.nn.Linear(8, 8)
    m.config = SimpleNamespace(hidden_size=8, num_hidden_layers=1)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    net = create(m, 0, False)
    editor = create(m, 0, True)
    assert sum(p.numel() for p in net.parameters()) == sum(
        p.numel() for p in editor.parameters()
    )
    base = {k: torch.zeros_like(v) for k, v in m.named_parameters()}
    z = torch.randn(8, 2)
    w = generate(net, z, base)
    assert set(w) == {"weight", "bias"} and not torch.equal(
        w["weight"], generate(net, -z, base)["weight"]
    )
    assert torch.equal(w["weight"], generate(net, z, base)["weight"])
