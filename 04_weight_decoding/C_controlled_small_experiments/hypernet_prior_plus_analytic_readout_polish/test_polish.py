import torch

from model import D, Generator, T, configure, inputs, predict, task
from polish import polish, ridge

configure()


def test_ridge() -> None:
    a, b = inputs(5, 12).flatten(0, 1).double(), inputs(6, 12).flatten(0, 1).double()
    update = ridge(a, b, 0.02)
    torch.testing.assert_close(
        (a.T @ a + len(a) * 0.02 * torch.eye(D, dtype=a.dtype)) @ update, a.T @ b
    )


def test_probe_gate() -> None:
    x = inputs(33, 40)
    weights = task(1, 2, 300)
    target = predict(x, task(2, 3, 301))
    fit, gate = (x[:32], target[:32]), (x[32:], target[32:])
    result, history = polish(weights, fit, gate, 3)
    assert len(history) == 13
    assert all(b <= a for a, b in zip(history, history[1:]))
    assert history[-1] < history[0]
    assert not result.requires_grad
    identical, scores = polish(weights, fit, (gate[0], predict(gate[0], weights)), 1)
    assert max(scores) == 0 and torch.equal(identical, weights)


def test_conditioned() -> None:
    net = Generator()
    x = inputs(32, 32)
    y = predict(x, task(0, 1, 2))
    assert y.shape == (32, T, D)
    assert not torch.equal(net(y[None]), net(y.flip(0)[None]))


def test_split_and_frontier() -> None:
    from analysis import summarize
    from model import ENC, GATE, POL, SEEN
    from protocol import RESULTS, read, roster

    assert len({ENC, POL, GATE}) == 3
    seen = set(SEEN)
    validation = roster(False)
    held = roster(True)
    assert len(set(i for _, _, _, i in validation + held)) == 48
    assert all((a, b) in seen for _, a, b, _ in validation + held[:16])
    assert all((a, b) not in seen for _, a, b, _ in held[16:])
    rows = read(RESULTS / "validation_vectors.json")
    summary = summarize(rows)
    for field, front in summary["frontiers"].items():
        cost, loss = field.split("_")
        ordered = [summary["table"][name] for name in front]
        assert all(
            a[cost] < b[cost] and a[loss] > b[loss]
            for a, b in zip(ordered, ordered[1:])
        )
