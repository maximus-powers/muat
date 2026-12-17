"""Direct checks of gauge transport, probe feedback and prefix selection."""

import pytest
import torch
from torch import Tensor
from weight_decoding.behavioral_flow_transport import (
    BEST,
    MULTI,
    S0,
    S1,
    Panel,
    Receiver,
    Trace,
    Transport,
    Velocity,
    nll,
    states,
)


def panel(dtype: torch.dtype = torch.float32) -> Tensor:
    tokens = torch.arange(256).reshape(32, 8) % 8
    return torch.nn.functional.one_hot(tokens, 8).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gauge_and_identity(dtype: torch.dtype) -> None:
    torch.manual_seed(5)
    x = panel(dtype)
    graph = (0, 1)
    w = torch.randn(2, 3, 8, 8, dtype=dtype) * 0.15
    basis = torch.eye(8, dtype=dtype).expand(2, 8, 8)
    u = basis + torch.randn_like(basis) * 0.08
    base = Receiver(basis, w)
    twin = Receiver(u, torch.linalg.inv(u)[:, None] @ w)
    torch.testing.assert_close(base.logits(x, graph), twin.logits(x, graph))
    flow = Transport(Velocity().to(dtype), x, graph, Trace())

    def decode(start: Tensor, goal: Tensor) -> Tensor:
        return flow.integrate(start, goal, 2, S1)

    delta = torch.zeros(2, 32, 8, dtype=dtype)
    assert flow.edit(twin, delta, decode, x) is twin
    assert flow.trace.field_calls == 0
    delta[0, :, 1] = 0.05
    edited = flow.edit(base, delta, decode, x)
    other = flow.edit(twin, delta, decode, x)
    assert torch.equal(other.maps[1], twin.maps[1])
    assert not torch.equal(other.maps[0], twin.maps[0])
    tol = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(
        edited.logits(x, graph), other.logits(x, graph), atol=tol, rtol=0
    )
    with pytest.raises(ValueError, match="support"):
        twin.chart(x[:, :1])


def test_student_feedback_and_open_mask() -> None:
    x = panel()
    w = torch.eye(8).repeat(2, 3, 1, 1)
    graph = (1, 0)
    goal = states(w, x, graph)[0] + 0.1
    flow = Transport(Velocity(), x, graph, Trace())
    snapshots: list[tuple[Tensor, Tensor]] = []

    class Recorder(Velocity):
        def forward(
            self,
            w: Tensor,
            t: Tensor,
            z: Tensor,
            error: Tensor,
            hidden: Tensor,
            graph: tuple[int, int],
            index: slice,
        ) -> Tensor:
            snapshots.append((error.clone(), hidden.clone()))
            return torch.ones_like(w) * 0.25

    flow.field = Recorder()
    flow.integrate(w, goal, 2, S1)
    assert flow.trace.probe_calls == 6
    new = w.clone()
    new[:, 0] += 0.25
    logits, hidden = states(new, x, graph)
    torch.testing.assert_close(snapshots[2][0], logits - goal)
    torch.testing.assert_close(snapshots[2][1], hidden[:, 1:2])
    flow.compile(goal, w, S0)
    assert flow.trace.probe_calls == 14
    flow.integrate(w, goal, 8, S1, live=False)
    assert flow.trace.probe_calls == 14 and flow.trace.field_calls == 38
    assert snapshots[-1][0].count_nonzero() == 0


@torch.no_grad()
def test_tree_budget_and_abstention() -> None:
    x = panel()
    w = torch.eye(8).repeat(2, 3, 1, 1)
    graph = (1, 1)
    goal = states(w, x, graph)[0]
    select = x.roll(1, -1)
    cal = x.roll(2, -1)
    labels = torch.arange(32) % 8
    p = Panel(x, select, cal, goal, labels, nll(states(w, cal, graph)[0], labels) - 20)
    for arm in ("tree", MULTI, BEST):
        flow = Transport(Velocity(), x, graph, Trace())
        out = flow.search(w, goal, p, 8, arm)
        assert flow.trace.field_calls == 96 and flow.trace.scored == 24
        if arm != "matched_flop_multi_sweep_s1":
            assert flow.trace.abstained > 0
            torch.testing.assert_close(w, out)
