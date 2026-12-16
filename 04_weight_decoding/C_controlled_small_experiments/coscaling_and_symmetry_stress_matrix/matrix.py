"""Separate the fitting panels, teacher-level evaluation and oracle diagnostics."""

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import Tensor
from weight_decoding.regression import ridge_dual  # type: ignore[import-untyped]

from circuits import GAUGES, Circuit, draw, features, raw, response, teacher, transform
from decoder import (
    BUDGETS,
    EYE,
    METHODS,
    RANKS,
    RIDGE,
    Stats,
    accumulate,
    coupled_grid,
    statistics,
    truncations,
)


class Hypernet(NamedTuple):
    center: Tensor
    dual: Tensor
    targets: Tensor
    mean: Tensor

    def predict(self, model: Circuit) -> Tensor:
        return self.mean + (
            (self.dual @ (raw(model) - self.center)) @ self.targets
        ).view_as(EYE)


def training() -> tuple[Tensor, Tensor]:
    weights = []
    targets = []
    for i in range(32):
        model = teacher(1000 + i)
        stats = next(accumulate(model, 2000 + i, (BUDGETS[-1],)))
        weights.append(raw(model))
        targets.append(
            torch.linalg.solve(stats.gram + RIDGE * EYE, stats.cross).flatten()
        )
    return torch.stack(weights), torch.stack(targets)


def hypernet(data: tuple[Tensor, Tensor], omit: int | None = None) -> Hypernet:
    w, y = data
    if omit is not None:
        mask = torch.arange(len(w), device="cpu") != omit
        w, y = w[mask], y[mask]
    center = w.mean(0)
    dual = ridge_dual(w - center, 0.1, torch.ones(len(w), dtype=w.dtype, device="cpu"))
    return Hypernet(center, dual, y - y.mean(0), y.mean(0).view_as(EYE))


class Panel(NamedTuple):
    x: Tensor
    z: Tensor
    y: Tensor
    logp: Tensor
    prob: Tensor


def panel(model: Circuit, seed: int, count: int) -> Panel:
    x = draw(seed, count)
    y = response(model, x)
    logp = (x + y).log_softmax(1)
    return Panel(x, features(x), y, logp, logp.exp())


def errors(q: Panel, w: Tensor) -> tuple[float, float]:
    pred = q.z @ w
    return float((pred - q.y).square().mean()), float(
        (q.prob * (q.logp - (q.x + pred).log_softmax(1))).sum() / len(pred)
    )


def oracle(stats: Stats, ridge: float) -> dict[int, Tensor]:
    lower = torch.linalg.cholesky(stats.gram + ridge * EYE)
    inv = torch.linalg.inv(lower)
    return {r: inv.T @ v for r, v in truncations(inv @ stats.cross, RANKS).items()}


Row = dict[str, float | int | str]


def measure(
    seed: int, index: int, n: int, net: Hypernet, gauges: tuple[str, ...] = GAUGES
) -> Iterator[Row]:
    model = teacher(seed)
    q = panel(model, seed + 200, n)
    best = {r: errors(q, w) for r, w in oracle(statistics(q.z, q.y), 0.0).items()}
    canonical: dict[tuple[int, int, int], Tensor] = {}
    reference: dict[tuple[int, int], tuple[float, float]] = {}
    for gauge in gauges:
        variant = transform(model, gauge, seed + 300)
        drift = float((response(variant, q.x) - q.y).abs().max())
        if drift >= 1e-11:
            raise ArithmeticError((seed, gauge, drift))
        ratio = float(raw(variant).norm() / raw(model).norm())
        raw_grid = truncations(net.predict(variant), RANKS)
        raw_errors = {r: errors(q, w) for r, w in raw_grid.items()}
        iid = accumulate(variant, seed + 100)
        active = accumulate(variant, seed + 100, active=True)
        for p, s, t in zip(BUDGETS, iid, active, strict=True):
            if gauge == "canonical":
                for r, w in oracle(s, RIDGE).items():
                    reference[p, r] = errors(q, w)
            grids = (
                coupled_grid(s),
                truncations(torch.linalg.solve(s.gram + RIDGE * EYE, s.cross), RANKS),
                raw_grid,
                coupled_grid(t),
            )
            for j, grid in enumerate(grids):
                for r, w in grid.items():
                    if gauge == "canonical":
                        canonical[p, j, r] = w
                    diff = float((q.z @ (w - canonical[p, j, r])).abs().max())
                    if j in (0, 3) and not diff < 1e-11:
                        raise ArithmeticError((seed, p, r, gauge, j, diff))
                    values = raw_errors[r] if j == 2 else errors(q, w)
                    row: Row = {
                        "index": index,
                        "gauge": gauge,
                        "method": METHODS[j],
                        "probes": p,
                        "rank": r,
                        "weight_ratio": ratio,
                        "teacher_max": drift,
                        "decoder_max": diff,
                    }
                    for k, label in enumerate(("mse", "kl")):
                        floor = best[128][k]
                        row[label] = values[k]
                        row[label + "_floor"] = floor
                        row[label + "_rep"] = best[r][k] - floor
                        row[label + "_obs"] = reference[p, r][k] - best[r][k]
                        row[label + "_sel"] = values[k] - reference[p, r][k]
                    yield row
