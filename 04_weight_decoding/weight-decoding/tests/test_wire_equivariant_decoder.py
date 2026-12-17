"""Algebra, causal data flow and calibrated prefix budgets."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import Tensor
from weight_decoding.wire_equivariant_decoder import (
    BEST,
    FORCED,
    S0,
    S1,
    S2,
    SWEEP,
    BlockGenerator,
    Panel,
    Student,
    WireDecoder,
    gram,
    kl,
    polish,
)


def example(
    dtype: torch.dtype = torch.float64,
) -> tuple[Student, Panel, BlockGenerator, Tensor]:
    torch.manual_seed(17)

    def draw(n: int, d: int) -> Tensor:
        return torch.randn(n, d, dtype=dtype) * 0.2

    base = Student(
        "as",
        torch.eye(4, dtype=dtype) + 0.1 * draw(4, 4),
        (draw(4, 4), draw(4, 4)),
        draw(4, 3),
    )
    p = Panel(draw(8, 4), draw(4, 4), draw(6, 4), draw(4, 4), draw(6, 3))
    return base, p, BlockGenerator(4, 3, "wire").to(dtype), draw(8, 3) * 0.25


@pytest.mark.parametrize("dtype,limit", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_zero_and_polished_twins(dtype: torch.dtype, limit: float) -> None:
    base, p, net, delta = example(dtype)
    u = torch.linalg.qr(base.blocks[0]).Q
    twin = base.rotate(u)
    decoder = WireDecoder(net, p, S1)
    with torch.no_grad():
        assert decoder.edit(base, 0 * delta) is base
        edited = decoder.edit(base, delta)
        assert not torch.equal(edited.head, base.head)
        rotated = decoder.edit(twin, delta)
        for a, b in zip(
            edited.rotate(u).parameters(), rotated.parameters(), strict=True
        ):
            assert float((a - b).abs().max()) < limit
        torch.testing.assert_close(gram(p.fit @ u), gram(p.fit))
        torch.testing.assert_close(twin(p.fit), base(p.fit))


@pytest.mark.parametrize("arm", ["wire", "weight_only"])
def test_permutation_equivariance(arm: str) -> None:
    base, p, _, delta = example()
    w = torch.stack(base.blocks)
    net = BlockGenerator(4, 3, arm).double()
    h = torch.stack(base.trace(p.fit)[0])
    error = (delta @ base.head.T).expand(2, -1, -1)
    context = net.messages(base, delta)
    perm = torch.eye(4, dtype=w.dtype)[[1, 3, 2, 0]]
    expected = perm.T @ net(w, h, error, context) @ perm
    torch.testing.assert_close(
        net(perm.T @ w @ perm, h @ perm, error @ perm, context), expected
    )


def test_actual_prefix_vs_teacher_and_parallel() -> None:
    base, p, net, delta = example()
    model, _ = base.section()
    initial = model.trace(p.fit)[0]
    seen: list[Tensor] = []

    def record(module: torch.nn.Module, args: tuple[Tensor, ...]) -> None:
        seen.append(args[1].clone())

    hook = net.register_forward_pre_hook(record)
    with torch.no_grad():

        def run(schedule: str) -> Student:
            return WireDecoder(net, p, schedule).generate(
                base, base(p.fit) + delta, ridge=False
            )

        parallel = run(S0)
        forced = run(FORCED)
        student = run(S1)
    hook.remove()
    assert len(seen) == 5
    torch.testing.assert_close(seen[0], torch.stack(initial))
    torch.testing.assert_close(seen[2][0], initial[1])
    assert not torch.allclose(seen[4][0], initial[1])
    torch.testing.assert_close(seen[4][0], student.section()[0].trace(p.fit)[0][1])
    torch.testing.assert_close(parallel(p.fit), forced(p.fit))


def test_search_budget_and_calibration() -> None:
    base, p, net, delta = example()
    with torch.no_grad():
        for schedule in (S2, SWEEP, BEST):
            decoder = WireDecoder(net, p, schedule)
            out = decoder.compile(base(p.fit) + delta, base)
            assert decoder.expansions == 40
            assert kl(base(p.calibration), out(p.calibration)).exp() <= 1.007


def test_rank_floor_leakage_and_singular_chart() -> None:
    base, p, net, delta = example()
    with pytest.raises(ValueError, match="M_fit"):
        WireDecoder(net, replace(p, fit=p.fit[:2]), S1)
    with pytest.raises(ValueError, match="Repeated"):
        WireDecoder(net, replace(p, select=p.fit[:6]), S2)
    with pytest.raises(ValueError, match="Singular"):
        replace(base, embed=base.embed * 0).section()
    repeated = p.fit[:2].repeat(4, 1)
    result = polish(base, repeated, delta, p.covariance, 1.0)
    assert torch.isfinite(result.head).all()
    assert result.head.shape == base.head.shape
