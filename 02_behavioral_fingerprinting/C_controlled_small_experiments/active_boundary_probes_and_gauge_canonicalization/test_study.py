import numpy as np
from experiment import (
    teacher,
    observe,
    acquire,
    panels,
    estimate,
    scales,
    draw,
    design,
    DIM,
    WIDTH,
)
from protocol import POLICIES, BUDGETS, GAUGES, primary, choose


def test_channel_recovery_and_symmetries() -> None:
    u = teacher(719)
    p = panels(acquire())[POLICIES[3]][:64]
    nominal = design(p, np.ones(WIDTH))
    target = (nominal * u).sum(-1)
    for gauge in GAUGES:
        a = scales(719, gauge)
        y, balanced = observe(p, u, a, 719)
        np.testing.assert_allclose(y, (design(p, a) * u).sum(-1), atol=1e-12)
        np.testing.assert_allclose(balanced, a)
        np.testing.assert_allclose(estimate(p, y), a, atol=1e-10)
        assert (np.max(abs(y - target)) < 1e-12) == (gauge in GAUGES[:2])


def test_disjoint_and_nested() -> None:
    banks = panels(acquire())
    for key in POLICIES:
        x = banks[key]
        assert x.shape == (512, DIM + WIDTH) and x.dtype == np.float64
        for budget in BUDGETS:
            assert len(np.unique(x[:budget], axis=0)) == budget
        for boundary in [True, False]:
            assert not set(map(bytes, x)).intersection(
                map(bytes, draw(128, 73, boundary))
            )


def test_intersection_and_selection() -> None:
    scores = dict(zip(POLICIES, [0.1, 0.3, 0.2, 0.25], strict=True))
    assert choose(scores) == POLICIES[2]
    a, b, c = primary(scores, 0.30, choose(scores))
    assert a > 0 > b and c < 0


def test_profile_without_pairs_and_tail_limit() -> None:
    from experiment import gate

    x = draw(128, 993)
    a = scales(721, "combined")
    y, _ = observe(x, teacher(721), a, 721)
    np.testing.assert_allclose(estimate(x, y), a, atol=1e-8)
    t = np.full((1, WIDTH), 150.0)
    np.testing.assert_allclose(gate(t, a), t, rtol=1e-12)
    assert np.max(abs(gate(t / 150, a) - gate(t / 150, np.ones(WIDTH)))) > 0.1


def test_order_and_decisions() -> None:
    from protocol import cells, inference, METRICS, OPERATORS, summarize, Row
    import pytest

    scores = dict(zip(POLICIES, [1.0, 3.0, 2.0, 2.5], strict=True))
    rows: list[Row] = []
    for i in range(32):
        for n, p, g, o in cells():
            v = scores[p] if o == OPERATORS[2] else 4.0
            values = {k: v for k in METRICS}
            values["id_error"] = 0.0
            rows.append(
                dict(teacher=i, budget=n, policy=p, gauge=g, operator=o, **values)
            )
    ids = tuple(range(32))
    assert len(summarize(rows, ids)) == 240
    result = inference(rows, choose(scores))
    assert not result["A_met"] and result["B_met"]
    rows[0]["teacher"] = 1
    with pytest.raises(ValueError, match="invalid teacher"):
        summarize(rows, ids)
