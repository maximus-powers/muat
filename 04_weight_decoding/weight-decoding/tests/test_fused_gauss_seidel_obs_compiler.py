from __future__ import annotations

import pytest
import torch
from torch import Tensor
from weight_decoding.fused_gauss_seidel_obs_compiler import (
    FusedGaussSeidelOBSCompiler,
    Schedule,
    Trace,
    leverage,
    signed_basis,
    split_reads,
    targets,
)


def test_champions_and_convex_mean() -> None:
    words = ["apple orchard", "river canal"] * 4
    donors = torch.tensor([[[6.0, 0.0], [0.0, 6.0]]] * 8)
    selected, average, winners = targets(
        words, donors, torch.tensor([0, 1] * 4), [0, 0, 1, 1] * 2, 2
    )
    assert winners.tolist() == [0, 1]
    assert selected.argmax(1).tolist() == [0, 1] * 4
    assert torch.all(average == 3)


def test_readout_rotation_and_protection() -> None:
    torch.manual_seed(39)
    x, g, delta, head = [
        torch.randn(*shape, dtype=torch.float64)
        for shape in [(16, 8), (3, 8), (16, 4), (4, 12)]
    ]
    solver = FusedGaussSeidelOBSCompiler()
    for dtype, tol in [(torch.float64, 1e-14), (torch.float32, 1e-6)]:
        q = torch.linalg.qr(torch.randn(12, 12, dtype=dtype))[0]
        w = solver.polish(x.to(dtype), g.to(dtype), delta.to(dtype), head.to(dtype))
        rotated = solver.polish(
            x.to(dtype), g.to(dtype), delta.to(dtype), head.to(dtype) @ q
        )
        assert 0 < float(w.norm()) and float((rotated - w @ q).abs().max()) < tol
        assert float((g.to(dtype) @ w).abs().max()) < tol
    basis = signed_basis(g.T @ g)
    assert (basis.gather(0, basis.abs().argmax(0, keepdim=True)) > 0).all()
    with pytest.raises(ValueError):
        solver.polish(x, g, delta, head * 0)
    left, right = split_reads(x, x.roll(1, 1))
    torch.testing.assert_close((left + right) / 2, x)
    assert int(leverage(torch.stack((x * 0, x)), delta).argmax()) == 1


@pytest.mark.parametrize("mode", ["parallel", "single", "greedy", "four", "fused"])
def test_schedule(mode: Schedule) -> None:
    torch.manual_seed(7)
    x = torch.randn(8, 4, dtype=torch.float64)
    delta = x[:7, :2]
    base = x.new_zeros(2, 4, 2)
    head = torch.eye(2, dtype=x.dtype)
    traces: list[Tensor] = []

    def trace(state: Tensor) -> Trace:
        y = x[:7] @ state.sum(0)
        traces.append(y)
        return Trace(y, x.repeat(2, 1, 1), -float((y - delta).norm()))

    solver = FusedGaussSeidelOBSCompiler()
    for scale in (0.0, 1e-15):
        assert (
            solver.compile(
                base, delta * scale, head, [0, 1], trace, ["fit"], ["select"], mode
            )
            is base
        )
    assert not traces
    state = solver.compile(base, delta, head, [0, 1], trace, ["fit"], ["select"], mode)
    assert len(traces) == 9 and state.norm() > 0 and base.count_nonzero() == 0
    if mode == "fused":
        assert trace(state).validation == max(
            -float((y - delta).norm()) for y in traces[2:9:2]
        )
    with pytest.raises(ValueError):
        solver.compile(base, delta, head, [0, 1], trace, ["same"], ["same"], mode)


@pytest.mark.parametrize("mode", ["parallel", "single", "greedy", "four", "fused"])
@pytest.mark.parametrize(
    "dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-14)]
)
def test_nonzero_schedule_twins(
    mode: Schedule, dtype: torch.dtype, tolerance: float
) -> None:
    generator = torch.Generator().manual_seed(152)

    def sample(rows: int, cols: int) -> Tensor:
        return torch.randn(rows, cols, generator=generator, dtype=dtype)

    head = sample(2, 8)
    rotation = torch.linalg.qr(sample(8, 8))[0]
    signals = sample(11, 6)
    delta = 0.125 * sample(9, 2)
    base = signals.new_zeros(3, 6, 8)

    def run(readout: Tensor) -> Tensor:
        def trace(state: Tensor) -> Trace:
            prediction = signals.new_zeros(11, 2)
            wires = []
            for layer in state:
                x = signals + 0.1 * prediction.repeat(1, 3)
                wires.append(x)
                prediction = prediction + (x @ layer) @ readout.T
            observed = prediction[:9]
            return Trace(
                observed, torch.stack(wires), -float((observed - delta).norm())
            )

        return FusedGaussSeidelOBSCompiler().compile(
            base, delta, readout, [0, 1, 2], trace, ["fit"], ["select"], mode
        )

    original = run(head)
    rotated = run(head @ rotation)
    assert original.norm() > 0
    assert float((original @ rotation - rotated).abs().max()) < tolerance
