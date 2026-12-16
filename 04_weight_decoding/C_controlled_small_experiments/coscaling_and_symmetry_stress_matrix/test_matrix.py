import itertools

import pytest
import torch

from analysis import allocations, bootstrap, cost, fit
from circuits import GAUGES, draw, features, raw, response, teacher, transform
from decoder import accumulate, coupled, objective, ridge_svd, statistics


def test_gauges() -> None:
    base = teacher(77)
    x = draw(88, 256)
    for gauge in (*GAUGES, "combined"):
        other = transform(base, gauge, 191)
        if gauge != "canonical":
            assert not torch.equal(raw(base), raw(other))
        assert (response(base, x) - response(other, x)).abs().max() < 1e-11
        ref = statistics(features(x), response(base, x))
        alt = statistics(features(x), response(other, x))
        for r in (2, 32, 128):
            left = coupled(ref, r)
            right = coupled(alt, r)
            assert (features(x) @ (left - right)).abs().max() < 1e-11
            assert torch.linalg.matrix_rank(left, atol=1e-10) <= r


@pytest.mark.parametrize("active", [False, True])
def test_prefix(active: bool) -> None:
    base = teacher(77)
    streamed = list(accumulate(base, 81, (32, 64, 256), active, 16))
    dense = list(accumulate(base, 81, (256,), active, 256))[-1]
    for a, b in zip(streamed[-1], dense, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    trace: list[float] = []
    w = coupled(dense, 16, trace)
    assert len(trace) == 7 and all(a >= b for a, b in itertools.pairwise(trace))
    assert objective(dense, w) == pytest.approx(trace[-1])
    assert torch.linalg.matrix_rank(ridge_svd(dense, 8), atol=1e-10) == 8


def test_fit_and_bootstrap() -> None:
    from decoder import BUDGETS, RANKS

    law = fit([0.1 + 20 * p**-0.6 + 3 * r**-0.4 for p in BUDGETS for r in RANKS])
    assert law["beta"] == pytest.approx(0.6, abs=1e-5)
    assert law["delta"] == pytest.approx(0.4, abs=1e-5)
    arms = allocations(law)
    costs = [sum(cost(p, r) * w for p, r, w in arm) for arm in arms.values()]
    assert max(costs) == pytest.approx(min(costs))
    assert bootstrap([-1.0] * 32)["upper"] == -1


def test_generalized_basis_and_oracle() -> None:
    from decoder import ANCHOR, RIDGE, gsvd
    from matrix import errors, oracle, panel

    q = panel(teacher(41), 72, 256)
    s = statistics(q.z, q.y)
    basis = gsvd(s.gram, ANCHOR)
    torch.testing.assert_close(
        basis.T @ (s.gram + RIDGE * ANCHOR) @ basis,
        torch.eye(128, dtype=torch.float64, device="cpu"),
        atol=1e-12,
        rtol=1e-12,
    )
    fitted = oracle(s, 0)
    torch.testing.assert_close(fitted[128], torch.linalg.lstsq(q.z, q.y).solution)
    assert errors(q, fitted[8])[0] <= errors(q, coupled(s, 8))[0]


def test_seed_policy() -> None:
    from circuits import rng, stage_one_seeds

    with stage_one_seeds() as counts:
        rng(1000)
        with pytest.raises(ValueError):
            rng(98765)
        assert counts == {1000: 1}


def test_frontier() -> None:
    from analysis import FIXED, PER_PROBE, PER_RANK, frontier
    from decoder import BUDGETS, RANKS

    law = fit([0.1 + 20 * p**-0.6 + 3 * r**-0.4 for p in BUDGETS for r in RANKS])
    for budget in (cost(32, 2), cost(77, 64), cost(1024, 64), cost(16384, 128)):
        p, r = frontier(law, budget)
        assert FIXED + PER_PROBE * p + PER_RANK * r == pytest.approx(budget)
        assert 32 <= p <= 16384 and 2 <= r <= 128
    with pytest.raises(ValueError):
        frontier(law, 1)
