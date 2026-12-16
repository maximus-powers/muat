"""Fit competence on screen and probe. Assignment consumes only prompt CLR."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from .content import NAMES, SMOL
from .panel import Item

SMALL = [
    j
    for j, n in enumerate(NAMES)
    if any(k in n for k in ("0.5B", "1.5B", "1.1B", "1.4b", "1.7B"))
]
LADDER = [NAMES.index(f"Qwen/Qwen2.5-{s}B") for s in ("0.5", "1.5", "3")]
RECEIVER = NAMES.index(SMOL)
TRAIN = slice(0, 450)
FIT = slice(450, 750)
VAL = slice(750, None)
Data = dict[str, Tensor]
Report = dict[str, Any]


def labels(items: list[Item]) -> Tensor:
    if any(i.answer is None for i in items):
        raise ValueError("No fit labels")
    return torch.tensor(["ABCD".index(str(i.answer)) for i in items])


def center(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def choose_prior(data: Data, y: Tensor) -> float:
    return max(
        [0.0, 0.5, 1.0],
        key=lambda a: float((score(data, a)[TRAIN].argmax(-1) == y).float().mean()),
    )


def score(data: Data, alpha: float) -> Tensor:
    return center(data["conditional"].double() - alpha * data["prior"].double())


def clusters(x: Tensor, k: int) -> Data:
    mean = x[TRAIN].mean(0)
    z = torch.nn.functional.normalize(x[TRAIN] - mean)
    seeds = [0]
    while len(seeds) < k:
        seeds.append(int((z @ z[seeds].T).amax(1).argmin()))
    c = z[seeds]
    for _ in range(40):
        g = (z @ c.T).argmax(1)
        if len(set(g.tolist())) != k:
            raise ValueError("Empty prompt cluster")
        update = torch.nn.functional.normalize(
            torch.stack([z[g == j].mean(0) for j in range(k)])
        )
        if torch.equal(update, c):
            break
        c = update
    return {"mean": mean, "centers": c}


def assign(router: Data, x: Tensor) -> Tensor:
    return ((x - router["mean"]) @ router["centers"].T).argmax(1)


def lcb(hits: Tensor, groups: Tensor, k: int, z: float, pool: bool) -> Tensor:
    default = int(hits.mean(0).argmax())
    weights = torch.zeros(k, hits.size(1), dtype=torch.float64)
    for j in range(k):
        h = hits[groups == j]
        weights[j, default] = 1
        if len(h) < 2:
            continue
        diff = h - h[:, default, None]
        lower = diff.mean(0) - z * diff.std(0) / len(h) ** 0.5
        lower[(diff != 0).sum(0) < 2] = 0
        if lower.max() <= 0:
            continue
        if pool:
            p = (h.sum(0) + 1) / (len(h) + 2)
            precision = p * (1 - p) * (len(h) + 2)
            weights[j] = precision * (lower > 0)
            weights[j] /= weights[j].sum()
        else:
            weights[j].zero_()
            weights[j, lower.argmax()] = 1
    return weights


def mix(x: Tensor, w: Tensor) -> Tensor:
    return torch.einsum("nm,nmc->nc", w.to(x), x)


def accuracy(x: Tensor, y: Tensor) -> float:
    return float((x.argmax(-1) == y).double().mean())


def routing(
    x: Tensor, logits: Tensor, train: Tensor, val: Tensor
) -> tuple[Data, Report]:
    hits = (logits[TRAIN].argmax(-1) == train[:, None]).double()
    options = []
    for k in (4, 8, 16, 24):
        r = clusters(x, k)
        g = assign(r, x)
        for z in (1.0, 1.645, 1.96):
            for pool in (True, False):
                w = lcb(hits, g[TRAIN], k, z, pool)
                acc = accuracy(mix(logits[VAL], w[g[VAL]]), val)
                options.append(
                    (acc, dict(k=k, z=z, pool=pool, accuracy=acc), {**r, "weights": w})
                )
    _, params, best = max(options, key=lambda row: row[0])
    return best, dict(selected=params, grid=[p for _, p, _ in options])


def nll(x: Tensor, y: Tensor) -> Tensor:
    return -x.log_softmax(-1).gather(1, y[:, None]).flatten()


def kl(target: Tensor, pred: Tensor) -> Tensor:
    gold = target.log_softmax(-1)
    return (gold.exp() * (gold - pred.log_softmax(-1))).sum(-1)


def temperatures(x: Tensor, y: Tensor) -> list[float]:
    grid = [2.0 ** (i / 4) for i in range(-20, 21)]
    return [min(grid, key=lambda t: float(nll(v / t, y).mean())) for v in x.unbind(1)]


def gates(g: Tensor, x: Tensor, y: Tensor, k: int) -> Tensor:
    loss = torch.stack([nll(a, y) for a in x.unbind(1)], 1)
    return torch.tensor(
        [
            bool(
                (m := loss[g == j].mean(0))[-1] < math.log(4)
                and (m[1:] <= m[:-1]).all()
            )
            for j in range(k)
        ]
    )


def forecast(cal: Tensor, gate: Tensor, damping: float, power: float) -> Tensor:
    sizes = [0.5, 1.5, 3.0, 7.0]
    s = cal.size(1)
    v = (cal[:, -1] - cal[:, -2]) / math.log(sizes[s - 1] / sizes[s - 2])
    if s == 3:
        prev = (cal[:, 1] - cal[:, 0]) / math.log(3.0)
        v = torch.where(
            v * prev > 0, v.sign() * torch.minimum(v.abs(), prev.abs()), 0.0
        )
    horizon = math.log(sizes[s] / sizes[s - 1])
    return (
        cal[:, -1]
        + gate[:, None] * damping * (-math.expm1(-power * horizon) / power) * v
    )


def flow_setup(
    clr: Tensor, scores: Tensor, train: Tensor, val: Tensor
) -> tuple[Data, Report]:
    # The open backtest cannot use the endpoint in its assignment or gate.
    r = clusters(clr, 8)
    g = assign(r, clr)
    x = scores[:, LADDER]
    t = temperatures(x[TRAIN, :2], train)
    cal = x[:, :2] / x.new_tensor(t)[None, :, None]
    gate = gates(g[TRAIN], cal[TRAIN], train, 8)[g]

    def risk(pair: tuple[float, float]) -> float:
        return float(kl(x[TRAIN, 2], forecast(cal[TRAIN], gate[TRAIN], *pair)).mean())

    pair = min(
        [
            (d, p)
            for d in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0)
            for p in (0.25, 1.0, 2.0)
        ],
        key=risk,
    )
    pred = forecast(cal[VAL], gate[VAL], *pair)
    proxy = {"flow": pred, "temperature": cal[VAL, 1], "unchanged": x[VAL, 1]}
    final = temperatures(x[VAL], val)
    r["enabled"] = gates(
        g[TRAIN], x[TRAIN] / x.new_tensor(final)[None, :, None], train, 8
    )
    return r, dict(
        backtest={
            k: dict(kl=float(kl(x[VAL, 2], v).mean()), nll=float(nll(v, val).mean()))
            for k, v in proxy.items()
        },
        backtest_T=t,
        backtest_active=int(gate[VAL].sum()),
        T=final,
        damping=pair[0],
        power=pair[1],
        active_clusters=int(r["enabled"].sum()),
    )
