import torch
from torch.utils.flop_counter import FlopCounterMode

from tasks import development, edges
from networks import ARMS, Model, count, cost, grow, objective


def test_partitions() -> None:
    train, validation, reserved = map(edges, range(3))
    assert [len(x) for x in (train, validation, reserved)] == [32, 16, 16]
    assert len(set(train + validation + reserved)) == 64
    fit, probes, val = development()
    seen = [tuple(x) for panel in (fit, probes, val) for x in panel.x.tolist()]
    assert len(set(seen)) == len(seen)


def test_growth() -> None:
    torch.manual_seed(13)
    base = Model()
    _, probes, _ = development()
    x, y = probes.x[:8], probes.y[:8]
    for arm in ARMS:
        model = grow(base, arm, probes)
        assert count(model) - count(base) == (
            0 if arm in ("fixed", "repacked") else 3240
        )
        assert torch.equal(model(x)[0], base(x)[0])
        with FlopCounterMode(display=False) as counter:
            objective(model, x, y).backward()  # type: ignore[no-untyped-call]
        assert counter.get_total_flops() == len(x) * cost(arm)


def test_executable_targets_and_storage() -> None:
    from tasks import apply

    assert [apply(i, 5) for i in range(8)] == [10, 26, 20, 6, 4, 4, 6, 10]
    assert apply(0, 16) == 1 and apply(3, 31) == 0 and apply(4, 0) == 31
    fit, probes, val = development()
    for p in (fit, probes, val):
        assert p.x.shape == (len(p.y), 8)
    base = Model()
    assert count(base) == 8492
    for arm in ARMS[4:]:
        router = grow(base, arm, probes).router
        assert router is not None
        assert router.keys.numel() == 144 and router.threshold.numel() == 8
        assert router.slope.numel() == 8 and router.bias.numel() == 56
        assert torch.count_nonzero(router.experts.write.weight) == 0
