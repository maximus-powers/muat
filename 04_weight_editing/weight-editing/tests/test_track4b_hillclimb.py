import pytest
import torch
from weight_editing.context_damped_multiblock import (
    DampedMetric,
    capped_weight,
    context_rows,
    mean_keys,
)
from weight_editing.hybrid_ties_nullspace import (
    hybrid,
    matched,
    reciprocal,
    ties_parts,
)
from weight_editing.nullspace_merge import ties


def test_omission_drops_every_context_before_averaging():
    rows = context_rows(["a", "b", "c"], ("", "p "), (0, 2))
    assert rows == ["a", "p a", "c", "p c"]
    keys = torch.tensor([[1.0, 3.0], [3.0, 7.0], [5.0, 6.0], [9.0, 10.0]])
    assert mean_keys(keys, 2).tolist() == [[2.0, 7.0], [5.0, 8.0]]


def test_metric_matches_normalized_solve_and_duplicate_samples():
    x = torch.tensor([[1.0, 2.0, 4.0], [0.0, 3.0, 7.0]], dtype=torch.double)
    k = torch.eye(2, dtype=x.dtype)
    c = x @ x.T / 3
    metric = c / c.diag().mean() + 0.25 * k
    for samples in (x, x.repeat(1, 3)):
        m = DampedMetric.fit(samples, 0.25)
        torch.testing.assert_close(m.apply(k), torch.linalg.inv(metric))
        delta = m.solve(k, 2 * k, 0.1)
        torch.testing.assert_close(delta, 2 * torch.linalg.inv(k + 0.1 * metric))
    with pytest.raises(ValueError):
        DampedMetric.fit(x, 0)


def test_residual_uses_realized_low_precision_weight():
    w = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    k = torch.eye(2, dtype=torch.double)
    r = torch.ones((1, 2), dtype=k.dtype)
    new, left = capped_weight(w, torch.tensor([[0.00001, 4.0]]), k, r, 0.1)
    assert new.dtype == w.dtype
    assert (new - w).double().norm() <= 0.1 * w.double().norm()
    assert new[0, 1] > 2.2
    torch.testing.assert_close(left, r - (new.double() - w.double()) @ k)
    assert left[0, 0] == 1


@pytest.mark.parametrize("density", [0.25, 1.0])
def test_elected_parts_sum_to_original_ties(density):
    a = torch.tensor([[4.0, -1.0, 2.0, 3.0]])
    b = torch.tensor([[-4.0, -2.0, 1.0, -2.0]])
    u, v = ties_parts(a, b, density)
    torch.testing.assert_close(u + v, ties(a, b, density))
    assert u[0, 0] == v[0, 0] == 0
    x, y = torch.eye(4)[:, :2], torch.eye(4)[:, 2:]
    torch.testing.assert_close(
        hybrid(a, b, x, y, density, 0.2), reciprocal(u, v, x, y, 0.2)
    )


def test_ridge_protects_opposite_span_and_matches_sum_norm():
    a, b = torch.tensor([[2.0, 3.0]]), torch.tensor([[1.0, 4.0]])
    x, y = torch.eye(2)[:, :1], torch.eye(2)[:, 1:]
    d = reciprocal(a, b, x, y, 1.0)
    torch.testing.assert_close(d, torch.tensor([[2.5, 5.5]]))
    torch.testing.assert_close(d, reciprocal(a, b, x * 10, y * 20, 1.0))
    control = matched(a + b, d)
    torch.testing.assert_close(control.norm(), d.norm())
    torch.testing.assert_close(control / control.norm(), (a + b) / (a + b).norm())
    with pytest.raises(ValueError):
        matched(a - a, d)
