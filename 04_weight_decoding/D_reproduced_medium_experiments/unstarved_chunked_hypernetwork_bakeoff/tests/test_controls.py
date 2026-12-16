import math

import pytest
import torch

from common import assignment, shuffle
from corpus import TRAIN, batch
from generators import ARMS, polish
from teachers import schedule
from trunk import initial, predict


def test_assignment_and_collapse() -> None:
    cost = 1 - torch.eye(8)
    assert assignment(cost)["p"] == 1 / math.factorial(8)
    assert assignment(cost[:, shuffle(8)])["correct"] == 0
    assert assignment(torch.ones_like(cost))["p"] == 1


def test_split() -> None:
    assert (0, 2) not in TRAIN
    with pytest.raises(ValueError):
        schedule(80)
    assert {schedule(i)[0] for i in range(64)} == {0, 1, 2}
    ids = torch.cat(
        [batch(role, 0, 64, device="cpu")[:, :8] for role in (20, 21, 22, 23, 24)]
    )
    assert len(set(map(tuple, ids.tolist()))) == len(ids)


def test_gauge_and_causality() -> None:
    a, b = initial(203, "cpu"), initial(607, "cpu")
    assert torch.equal(a.embedding, b.embedding)
    assert not torch.equal(a.blocks, b.blocks)
    assert sum(t.numel() for t in a[:2]) == 12849664
    x = batch(0, 0, 1, device="cpu")
    y = x.clone()
    y[:, 8:] = 0
    torch.testing.assert_close(predict(x, a)[:, :8], predict(y, a)[:, :8])


@pytest.mark.parametrize("name", list(ARMS))
def test_all_chunks_respond(name: str) -> None:
    net = ARMS[name](device="cpu")
    x = batch(0, 0, 2, device="cpu")[:, :12]
    with torch.no_grad():
        a = net(x, torch.zeros(2, 12, 128))
        b = net(x, torch.randn(2, 12, 128))
    assert ((a.blocks - b.blocks).abs().sum((-2, -1)) > 0).all()
    assert ((a.scales - b.scales).abs().sum(-1) > 0).all()
    assert torch.equal(a.embedding, b.embedding)


def test_zero_polish_and_planted_direction() -> None:
    x = torch.eye(6)[None]
    e = torch.zeros(3, 6)
    y = torch.zeros(1, 6, 3)
    assert torch.equal(e, polish(x, y, e))
    y[0, 0, 0] = 513
    corrected = polish(x, y, e)
    torch.testing.assert_close(corrected[0, 0], torch.tensor(1.0))
    assert corrected.count_nonzero() == 1


def test_supervision_does_not_fix_observation_collisions() -> None:
    p = torch.tensor([[1.0, 0.0]])
    teachers = torch.tensor([[1.0, 2.0], [1.0, -2.0]])
    readings = teachers @ p.T
    assert len(set(readings.flatten().tolist())) == 1
    assert len(set((teachers @ torch.tensor([0.0, 1.0])).tolist())) == 2
