"""Five-fold sparse probability pooling with a strict paired fallback."""

import math
from random import Random
from typing import Any

from quarantine import Panel, Row, pick

Weights = dict[int, float]
MARGIN = 0.0
FOLDS = 5


def votes(row: list[Row], w: Weights, log: bool = False) -> int:
    return pick(
        tuple(
            sum(
                a * (math.log(max(row[i][j], 1e-15)) if log else row[i][j])
                for i, a in w.items()
            )
            for j in range(4)
        )
    )


def lower(rows: list[list[int]], seed: int = 42) -> list[int]:
    """Fifth percentiles of bootstrap totals, with families as rows."""
    rng = Random(seed)
    n = len(rows)
    # Pack signed differences with a bias. Each field holds at most 12*n.
    if 12 * n >= 65536:
        raise ValueError("overflow")
    packed = [
        int.from_bytes(b"".join((v + 6).to_bytes(2, "little") for v in row), "little")
        for row in rows
    ]
    cols: list[list[int]] = [[] for _ in rows[0]]
    for _ in range(1000):
        total = sum(rng.choices(packed, k=n))
        for col in cols:
            col.append((total & 65535) - 6 * n)
            total >>= 16
    return [sorted(col)[49] for col in cols]


def fw(panel: Panel, labels: list[int], ids: list[int], train: list[int]) -> Weights:
    """Frank-Wolfe on mean negative log likelihood with discrete line search."""
    likelihood = {i: [max(panel[t][i][labels[t]], 1e-12) for t in train] for i in ids}

    def loss(x: list[float]) -> float:
        return round(-sum(map(math.log, x)), 9)

    start = min(ids, key=lambda i: loss(likelihood[i]))
    mix = likelihood[start]
    w = {start: 1.0}
    for _ in range(4):
        best = max(
            ids, key=lambda i: round(sum(y / x for x, y in zip(mix, likelihood[i])), 9)
        )

        def step(k: int, mix: list[float] = mix, best: int = best) -> list[float]:
            return [x + (y - x) * k / 32 for x, y in zip(mix, likelihood[best])]

        k = min(range(33), key=lambda z: loss(step(z)))
        if k == 0:
            break
        mix = step(k)
        w = {i: a * (1 - k / 32) for i, a in w.items() if k < 32}
        w[best] = w.get(best, 0.0) + k / 32
    return w


def gate(vertex: int, candidate: Weights, bound: int, n: int) -> Weights:
    return candidate if bound > n * MARGIN else {vertex: 1.0}


def router(
    panel: Panel,
    labels: list[int],
    families: list[int],
    items: list[int],
    ids: list[int],
) -> dict[str, Any]:
    groups = sorted({families[t] for t in items})
    folds = {f: j % FOLDS for j, f in enumerate(groups)}
    if len(groups) < FOLDS:
        raise ValueError("insufficient independent families")
    oof = {f: [0] * (len(ids) + 1) for f in groups}
    for fold in range(FOLDS):
        train = [t for t in items if folds[families[t]] != fold]
        w = fw(panel, labels, ids, train)
        for t in items:
            if folds[families[t]] != fold:
                continue
            table = oof[families[t]]
            for j, i in enumerate(ids):
                table[j] += int(pick(panel[t][i]) == labels[t])
            table[-1] += int(votes(panel[t], w) == labels[t])
    rows = list(oof.values())
    bounds = lower(rows)
    j = max(range(len(ids)), key=lambda i: bounds[i])
    delta = lower([[v[-1] - v[j]] for v in rows])[0]
    candidate = fw(panel, labels, ids, items)
    return {
        "vertex": ids[j],
        "bound": delta,
        "candidate": candidate,
        "weights": gate(ids[j], candidate, delta, len(items)),
    }


def prior(panel: Panel, labels: list[int], items: list[int]) -> Weights:
    out = {}
    for i in range(len(panel[0])):
        n = len(items)
        p = (1 + sum(pick(panel[t][i]) == labels[t] for t in items)) / (n + 2)
        var = p * (1 - p) / (n + 3)
        out[i] = math.exp(12 * (p - 1.645 * math.sqrt(var))) / var
    return out
