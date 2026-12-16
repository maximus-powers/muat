"""Time adaptation only. Evaluation queries never enter the update functions."""

from collections.abc import Callable, Iterator
from time import perf_counter_ns

import torch
from torch import Tensor
from torch.nn import functional as F

from model import (
    CHECKPOINT,
    ENC,
    ENCODE,
    GATE,
    POL,
    Generator,
    configure,
    inputs,
    predict,
    random_weights,
    rng,
    task,
)
from polish import Panel, polish
from protocol import (
    CONDITIONS,
    MEAN,
    POOLS,
    QUERIES,
    RAW,
    SCRATCH,
    SHUFFLE,
    STEPS,
    Row,
    arm,
    replay_arm,
    scratch_arm,
)


def elapsed(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def optimize(
    start: Callable[[], Tensor], panel: Panel, steps: tuple[int, ...], lr: float
) -> Iterator[tuple[int, Tensor, float]]:
    begin = perf_counter_ns()
    w = start().detach().clone().requires_grad_()
    optimizer = torch.optim.AdamW([w], lr=lr, foreach=False)
    cumulative = elapsed(begin)
    for k in range(1, steps[-1] + 1):
        begin = perf_counter_ns()
        optimizer.zero_grad()
        loss = F.mse_loss(predict(panel[0], w), panel[1])
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        cumulative += elapsed(begin)
        if k in steps:
            yield k, w.detach().clone(), cumulative


def metrics(x: Tensor, target: Tensor, w: Tensor) -> tuple[float, float]:
    y = predict(x, w).double()
    truth = target.double()
    logp = truth.log_softmax(-1)
    kl = (logp.exp() * (logp - y.log_softmax(-1))).sum(-1).mean()
    return float((truth - y).square().mean()), float(kl)


def load() -> tuple[Generator, list[float]]:
    configure()
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    net = Generator()
    net.load_state_dict(saved["model"])
    net.eval().requires_grad_(False)
    # Warm up Python optimizer imports and matrix kernels on unrelated tensors.
    dummy = inputs(490, 32)
    list(optimize(lambda: random_weights(491), (dummy, dummy), (1,), 0.01))
    polish(net(dummy[None])[0], (dummy, dummy), (dummy[:8], dummy[:8]), 1)
    return net, saved["trace"]


def measure(net: Generator, group: str, a: int, b: int, seed: int) -> Row:
    teacher = task(a, b, seed)

    def panel(key: int, count: int) -> Panel:
        x = inputs(key, count)
        return x, predict(x, teacher)

    enc = panel(ENC, ENCODE)
    disjoint = panel(POL, 32)
    gate = panel(GATE, 8)
    test = panel(20000 + seed, QUERIES)
    values: Row = {}

    def record(
        name: str,
        w: Tensor,
        ms: float,
        extra: float = 0.0,
        history: list[float] | None = None,
    ) -> None:
        mse, kl = metrics(*test, w)
        values[name] = {
            "mse": mse,
            "kl": kl,
            "ms": ms + extra,
            "polish_ms": extra,
            "gate": history or [],
        }

    initial = []
    for name, reading in (
        (RAW, enc[1]),
        (MEAN, net.mean),
        (SHUFFLE, enc[1][torch.randperm(ENCODE, generator=rng(40000 + seed))]),
    ):
        begin = perf_counter_ns()
        w = net(reading[None])[0]
        ms = elapsed(begin)
        initial.append((w, ms))
        record(name, w, ms)
    (raw, raw_ms), (mean, mean_ms) = initial[:2]
    mixed = raw.clone()
    mixed[:, [0, 1, 2, 4, 5]] = mean[:, [0, 1, 2, 4, 5]]
    for condition, (base, base_ms) in zip(
        CONDITIONS,
        [(raw, raw_ms), (mean, mean_ms), (mixed, raw_ms + mean_ms)],
        strict=True,
    ):
        for pool, fit in zip(POOLS, (enc, disjoint), strict=True):
            for sweeps in range(4):
                begin = perf_counter_ns()
                polished, history = polish(base, fit, gate, sweeps)
                record(
                    arm(pool, sweeps, condition),
                    polished,
                    base_ms,
                    elapsed(begin),
                    history,
                )
    union = (torch.cat([enc[0], disjoint[0]]), torch.cat([enc[1], disjoint[1]]))
    for k, w, ms in optimize(lambda: raw, union, STEPS, 0.003):
        record(replay_arm(k), w, raw_ms, ms)
    for k, w, ms in optimize(
        lambda: random_weights(50000 + seed), union, SCRATCH, 0.025
    ):
        record(scratch_arm(k), w, ms)
    return {"teacher": [group, a, b, seed], "arms": values}
