"""Fit on development only. Inference receives frozen tensors and parameters."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any

import torch
from behavioral_algebra import (
    LCBRouter,
    PromptClusters,
    ScaleFlow,
    calibrate_flow,
    competent,
    compile_secant_extrapolation_target,
    fit_lcb_router,
)
from torch import Tensor

from collect import ROOT, SPECIALISTS
from panel import DOMAINS, Item

CONFIG = ROOT.parents[1] / "behavioral-algebra/configs/cluster_and_flow.json"
GRID = json.loads(CONFIG.read_text())
LADDERS = {
    "qwen": (("small", "middle", "large"), (0.5, 1.5, 3.0)),
    "pythia": (("low", "medium", "high"), (70.0, 160.0, 410.0)),
}
Scores = dict[str, Tensor]
Record = dict[str, Any]


def answers(items: list[Item]) -> Tensor:
    if any(x.answer is None for x in items):
        raise ValueError("Labels unavailable")
    return torch.tensor([x.answer for x in items])


def prompts(items: list[Item]) -> list[str]:
    return [x.query.prompt for x in items]


def loss(q: Tensor, y: Tensor) -> Tensor:
    return -q[torch.arange(len(y)), y].log()


def kl(p: Tensor, q: Tensor) -> Tensor:
    return (p * (p.log() - q.log())).sum(-1)


def roster(q: Scores) -> Tensor:
    return torch.stack([q[n] for n in SPECIALISTS], 1)


def domains(items: list[Item]) -> Tensor:
    return torch.tensor([x.domain for x in items])


def legacy(
    train: Scores, items: list[Item], val: Scores, validation: list[Item], default: int
) -> Record:
    y = answers(items)
    vy = answers(validation)
    table = torch.stack([loss(train[n], y) for n in SPECIALISTS], 1)
    tagged = []
    weights = []
    margins = []
    for d in range(5):
        group = domains(items) == d
        screen = group & (torch.arange(len(y)) < 100)
        passed = table[screen].mean(0) < math.log(4)
        risk = table[group].mean(0)
        nominee = (
            int(risk.masked_fill(~passed, torch.inf).argmin())
            if passed.any()
            else default
        )
        gap = risk[default] - risk[nominee]
        trials = []
        rows = domains(validation) == d
        for margin in (0.0, 0.01, 0.02, 0.05, 0.1):
            pick = nominee if gap > margin else default
            trials.append(
                (
                    int((val[SPECIALISTS[pick]][rows].argmax(1) == vy[rows]).sum()),
                    margin,
                    pick,
                )
            )
        _, threshold, winner = max(trials)
        tagged.append(winner)
        margins.append(threshold)
        logits = -32 * table[group & ~screen].mean(0)
        weights.append(
            (logits.masked_fill(~passed, -torch.inf) if passed.any() else logits * 0)
            .softmax(0)
            .tolist()
        )
    return {"oracle": tagged, "margins": margins, "soft": weights}


def tune(
    train: Scores, items: list[Item], val: Scores, validation: list[Item]
) -> tuple[Record, Scores]:
    accuracy = roster(train).argmax(-1) == answers(items)[:, None]
    v = roster(val)
    trials = []
    for k in GRID["k"]:
        for z in GRID["z"]:
            router = fit_lcb_router(prompts(items), accuracy, k=k, z=z)
            selection = router.route(prompts(validation))
            target = v[torch.arange(len(selection)), selection]
            correct = int((target.argmax(1) == answers(validation)).sum())
            trials.append((correct, z, -k, router))
    _, z, neg_k, router = max(trials, key=lambda t: t[:3])
    labels = router.clusters.assign(prompts(items))
    params: Record = {
        "k": -neg_k,
        "z": z,
        "default": router.default,
        "validation_grid": [[-n, t, c] for c, t, n, _ in trials],
        "winners": router.winners.tolist(),
        "counts": labels.bincount().tolist(),
        **legacy(train, items, val, validation, router.default),
    }
    frozen = {
        "centers": router.clusters.centers,
        "idf": router.clusters.idf,
        "bounds": router.bounds,
    }
    for family, (names, sizes) in LADDERS.items():
        a, b, c = [val[n] for n in names]
        flow = calibrate_flow(a, b, c, sizes, penalty=GRID["acceleration_penalty"])
        nll = torch.stack([loss(train[n], answers(items)) for n in names], 1)
        means = torch.stack([nll[labels == j].mean(0) for j in range(-neg_k)])
        gate = [competent(row, 4, GRID["competence_margin"]) for row in means]
        params[family] = {
            "flow": asdict(flow),
            "mean_nll": means.tolist(),
            "pass": gate,
        }
    return params, frozen


def restore(params: Record, frozen: Scores) -> LCBRouter:
    return LCBRouter(
        PromptClusters(frozen["idf"], frozen["centers"]),
        params["default"],
        frozen["bounds"],
    )


def label_free(q: Scores, texts: list[str], router: LCBRouter) -> Tensor:
    return roster(q)[torch.arange(len(texts)), router.route(texts)]


def specialist_rows(
    q: Scores, items: list[Item], params: Record, frozen: Scores
) -> Scores:
    router = restore(params, frozen)
    texts = prompts(items)
    target = label_free(q, texts, router)
    pool = roster(q)
    rows = torch.arange(len(items))
    shuffle = torch.randperm(
        len(items), generator=torch.Generator().manual_seed(GRID["seed"])
    )
    # Only the historical baselines below receive the externally supplied tags.
    tags = domains(items)
    weights = torch.tensor(params["soft"], dtype=pool.dtype)[tags]
    return {
        "label_free_lcb_super_target": target,
        "oracle_tag_point_estimate_super": pool[
            rows, torch.tensor(params["oracle"])[tags]
        ],
        "soft_routed_mixture": (weights[:, :, None] * pool).sum(1),
        "best_single_specialist": pool[:, router.default],
        "uniform_log_opinion_pool": pool.log().mean(1).softmax(-1),
        "shuffled_cluster_routing": pool[rows, router.route(texts)[shuffle]],
    }


def scale_rows(
    q: Scores,
    texts: list[str],
    params: Record,
    frozen: Scores,
    *,
    family: str = "qwen",
    forecast: bool = False,
) -> Scores:
    names, sizes = LADDERS[family]
    anchors = [q[n] for n in names]
    flow = ScaleFlow(**params[family]["flow"])
    labels = restore(params, frozen).clusters.assign(texts)
    gate = torch.tensor(params[family]["pass"])[labels]
    a, b, c = anchors
    if forecast:
        if family != "qwen":
            raise ValueError("Only the Qwen forecast is registered")
        ratio = math.log(7 / 3) / math.log(3 / 1.5)
        return {
            "post_emergence_damped_flow_7b": flow.forecast(a, b, c, 7.0, gate),
            "unclamped_secant_7b": compile_secant_extrapolation_target(
                b, c, 1 + ratio, clamp=False, simplex=True
            ).target,
            "unchanged_3b": c,
            "temperature_scaled_3b": (c.log() / flow.temperature).softmax(-1),
            "negative_direction_flow_7b": flow.forecast(
                a, b, c, 7.0, gate, reverse=True
            ),
        }
    # Simulate the final open rung from the first two. It cannot supply curvature here.
    h, j, k = sizes
    ratio = math.log(k / j) / math.log(j / h)
    step = flow.damping * ratio * (b.log() - a.log())
    return {
        "gated": torch.where(gate[:, None], (b.log() + step).softmax(-1), b),
        "ungated": (b.log() + step).softmax(-1),
        "gated_full_step": torch.where(
            gate[:, None], (b.log() + ratio * (b.log() - a.log())).softmax(-1), b
        ),
        "unclamped_secant": compile_secant_extrapolation_target(
            a, b, 1 + ratio, clamp=False, simplex=True
        ).target,
        "unchanged": b,
        "temperature": (b.log() / flow.temperature).softmax(-1),
        "negative": torch.where(gate[:, None], (b.log() - step).softmax(-1), b),
    }


def summarize(q: Scores, items: list[Item], reference: Tensor | None = None) -> Record:
    y = answers(items)
    result: Record = {}
    for name, p in q.items():
        correct = p.argmax(1) == y
        values: Record = {
            "correct": int(correct.sum()),
            "accuracy": float(correct.double().mean()),
            "nll": float(loss(p, y).mean()),
            "by_domain": {
                domain: int(correct[domains(items) == d].sum())
                for d, domain in enumerate(DOMAINS)
            },
        }
        if reference is not None:
            values["kl"] = float(kl(reference, p).mean())
        result[name] = values
    return result
