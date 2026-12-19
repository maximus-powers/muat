from copy import deepcopy

import pytest
import torch
from torch import nn
from weight_decoding.rematerialized_sharding import (
    Node,
    rematerialized_sharded_step,
    run_graph,
)


def test_two_outputs_shared_fanout_and_adamw():
    torch.manual_seed(23)
    x = torch.randn(8, 3, dtype=torch.double)
    direct = nn.Linear(3, 3).double()
    replay = deepcopy(direct)
    opt = torch.optim.AdamW(direct.parameters(), lr=3e-4)
    y = direct(x)
    loss = (direct(y) + y + y.sin()).square().mean()
    loss.backward()
    opt.step()
    nodes = [
        Node((0,), lambda t: (replay(t),)),
        Node((1,), lambda t: (replay(t), t.sin())),
        Node((1, 2, 3), lambda a, b, c: (b + a + c,)),
    ]
    actual = rematerialized_sharded_step(
        (x,),
        nodes,
        lambda t: t.square().mean(),
        torch.optim.AdamW(replay.parameters(), lr=3e-4),
    )
    torch.testing.assert_close(actual, loss, atol=1e-11, rtol=0)
    for a, b in zip(direct.parameters(), replay.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=0)
        torch.testing.assert_close(a, b, atol=1e-11, rtol=0)


def test_forward_edge_rejected():
    with pytest.raises(ValueError, match="preceding"):
        run_graph((torch.ones(3),), [Node((1,), lambda v: (v,))], replay=True)


def test_nonfinite_gradient_prevents_update():
    p = nn.Parameter(torch.tensor(0.0))
    with pytest.raises(ArithmeticError):
        rematerialized_sharded_step(
            (), [Node((), lambda: (p.sqrt(),))], lambda t: t, torch.optim.AdamW([p])
        )
    assert p.item() == 0
