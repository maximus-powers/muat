from itertools import combinations

import pytest
import torch
from algebra import allocation, coordinates, perturb
from panel import SOURCES, pairs, project, prose, windows
from torch.nn import functional as F


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.bfloat16, 1e-5)])
def test_split(dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(1729)
    x = torch.randn(17, 12, dtype=dtype)
    gate, up, down = [torch.randn(5, 12, dtype=dtype) / 4 for _ in range(3)]
    delta = perturb(down.double())
    torch.testing.assert_close(delta.norm(dim=1), 0.02 * down.double().norm(dim=1))
    assert (delta * down).sum(1).abs().max() < 1e-14
    g, u = [w.repeat(2, 1).requires_grad_() for w in (gate, up)]
    h1, h2 = (F.silu(x @ g.T) * (x @ u.T)).chunk(2, 1)
    ref = h1 @ down
    one = torch.ones(5, dtype=dtype)
    a, b = coordinates(h1, h2, one, one * 0)
    y = a @ down + b @ delta.to(dtype)
    assert (y - ref).abs().max() <= tol
    if dtype == torch.float64:
        direct = h1 @ (down / 2 + delta) + h2 @ (down / 2 - delta)
        assert (direct - ref).abs().max() < tol
        for actual, base in zip(
            torch.autograd.grad(y.sum(), (g, u), retain_graph=True),
            torch.autograd.grad(ref.sum(), (g, u), retain_graph=True),
            strict=True,
        ):
            first, second = actual.chunk(2)
            assert (
                min(
                    first.norm(dim=1).min(),
                    second.norm(dim=1).min(),
                    (first - second).norm(dim=1).min(),
                )
                > 0
            )
            torch.testing.assert_close(first - base[:5] / 2, -(second - base[:5] / 2))
    a, b = coordinates(h1, h2, one * 0, one)
    for grad in torch.autograd.grad(
        (a @ down + b @ torch.zeros_like(down)).sum(), (g, u)
    ):
        assert grad[5:].count_nonzero() == 0


def test_disjoint() -> None:
    for a, b in combinations([s for texts in SOURCES.values() for s in texts], 2):
        assert a != b and not windows(a) & windows(b)
    for render in (prose, pairs):
        with pytest.raises(PermissionError):
            render("heldout")
    groups = [
        {q.question for q in pairs(key)} for key in ("probe", "fit", "validation")
    ]
    assert all(not a & b for a, b in combinations(groups, 2))
    assert len(groups[-1]) == 288
    for q in pairs("validation"):
        assert len(set(q.finals)) == len(set(q.choices)) == 4
        assert all(len(str(x)) == 3 for x in q.finals + q.choices)


def test_budget() -> None:
    for name in [
        "Superposition-Net2Wider",
        "LowestLoad-Net2Wider",
        "Uniform-Net2Wider",
        "ColdZero-Widening",
    ]:
        assert sum(allocation(list(range(24)), name)) == 1536
    assert 0.349 < project(lambda x: 1 + 0.02 * x) <= 0.35


def test_reserved_lexicon() -> None:
    from panel import FRAGMENTS

    # Bound shared runs across arbitrary fragment junctions without rendering.
    sources = [
        set(text.lower().split()) for texts in SOURCES.values() for text in texts
    ]
    for i, parts in enumerate(FRAGMENTS):
        other = {
            word for fragment in FRAGMENTS[1 - i] for word in fragment.lower().split()
        }
        for vocab in [*sources, other]:
            for part in parts:
                words = part.lower().split()
                assert len(words) <= 4 and set(words) - vocab
    # At most three common words on either side of a junction.
