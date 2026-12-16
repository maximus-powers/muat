import pytest
import torch

from benchmark import allocation, anchors, development, render_development


def test_split_and_seal() -> None:
    groups = allocation()
    assert [len(g) for g in groups] == [64, 128, 192, 256]
    assert len(set().union(*groups)) == 640
    with pytest.raises(ValueError):
        render_development(96)
    rows = development()
    assert len({x[0] for x in rows}) == 384
    assert len(set(anchors())) == 64
    assert all(0 <= x[1] < 10 for x in rows)
    assert torch.get_num_threads() == 4


def test_gsvd_penalizes_anchor_and_pairs() -> None:
    from solve import branch_rows, gsvd, kl

    eye = torch.eye(2, dtype=torch.float64)
    v = gsvd(
        eye,
        torch.diag(torch.tensor([10.0, 1.0], dtype=torch.float64)),
        torch.ones(2, dtype=torch.float64),
        1,
    )
    assert abs(v[1, 0]) > abs(v[0, 0])
    assert branch_rows(torch.tensor([0, 4095])).tolist() == [128, 129, 8318, 8319]
    assert torch.allclose(kl(eye, eye), torch.zeros(2, dtype=torch.float64))


def test_exact_update_and_profile() -> None:
    from solve import ANCHOR, fit, initial, logits, merge, normalize

    rng = torch.Generator().manual_seed(77)
    n = ANCHOR + 12
    data = {
        "x": torch.randn(n, 7, generator=rng),
        "r": torch.randn(n, 5, generator=rng),
        "norm": torch.ones(5),
        "eps": torch.tensor(1e-5),
        "lex": torch.arange(11),
        "head": torch.randn(13, 5, generator=rng),
    }
    idx = torch.arange(128, 256)
    target = torch.randn(len(idx), 11, generator=rng, dtype=torch.float64)
    old = initial(data)
    for seed in (1, 2, 3):
        delta = fit(data, old, idx, target, 1, seed)
        old = merge(old, delta, 0.5)
        x = data["x"][idx].double()
        folded = data["r"][idx].double() + x @ (old["left"] @ old["right"])
        w = data["head"][:11].double() + (old["read"] @ old["write"]).T
        torch.testing.assert_close(
            logits(data, old, idx), normalize(data, folded) @ w.T
        )
        assert old["read"].shape == (5, seed)


def test_mining_uses_current_logits() -> None:
    from solve import initial, mine

    n = 128 + 4096 * 2
    data = {
        "x": torch.ones(n, 1),
        "r": torch.ones(n, 1),
        "norm": torch.ones(1),
        "eps": torch.tensor(1e-5),
        "lex": torch.arange(2),
        "head": torch.tensor([[2.0], [-2.0]]),
    }
    target = torch.zeros(n, 2)
    target[128 : 128 + 2048, 1] = 10
    target[-2048:, 0] = 10
    pool = torch.arange(4096)
    edit = initial(data)
    assert torch.equal(mine(data, edit, target, pool), pool[:1024])
    edit["read"] = torch.ones(1, 1, dtype=torch.float64)
    edit["write"] = torch.tensor([[-4.0, 4.0]], dtype=torch.float64)
    assert torch.equal(mine(data, edit, target, pool), pool[-1024:])


def test_anchor_is_cumulative(monkeypatch: pytest.MonkeyPatch) -> None:
    import math

    import solve

    old = {"write": torch.tensor([[0.009]])}
    delta = {"write": torch.tensor([[0.003]])}
    monkeypatch.setattr(solve, "nll", lambda data, edit: float(edit["write"].sum()))
    _, ratio, scale = solve.gated({}, old, delta, 0.0)
    assert scale == 0.25 and ratio == pytest.approx(math.exp(0.00975))
