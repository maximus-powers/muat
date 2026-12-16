"""Matched training graphs with nonlinear updates and projected readouts."""

from __future__ import annotations

import gc
import json
import math
import random
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.coupled_varpro import coupled_fit

from arms import ARMS, Graph
from capture import BASE, ROOT, continuation, load
from fluency import fluency, losses
from panel import Question, prose
from routing import targets


def center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def gradient(g: Graph, tok: Any, rows: list[Question], target: Tensor) -> None:
    # All five paths participate in autograd on every step. Only the active
    # path has a nonzero multiplier. Keep optimizer operations identical.
    parameters = [
        p for module in g.parts.values() for p in module.parameters() if p.requires_grad
    ]
    for epoch in range(2):
        for j in range(0, len(rows), 8):
            scores = continuation(g.model, tok, rows[j : j + 8])
            objective = F.kl_div(
                (scores * 6).log_softmax(1),
                (target[j : j + 8] * 6).softmax(1),
                reduction="batchmean",
            )
            torch.autograd.backward(objective)
        with torch.no_grad():
            for p in parameters:
                if p.grad is None:
                    raise RuntimeError("Disconnected tensor")
                grad = p.grad.float()
                p.add_((-0.000045 * grad / (grad.square().mean().sqrt() + 1e-12)).to(p))
                p.grad = None
        print(g.arm, "nonlinear pass", epoch + 1, flush=True)


def groups(g: Graph, arm: str) -> list[list[Tensor]]:
    module: Any = g.parts[arm]
    if arm == "deep":
        return [[layer.out.weight, layer.mlp.write.weight] for layer in module]
    if arm in ("wide", "repack"):
        return [
            [module[i].write.weight for i in range(j, j + 8)] for j in range(0, 24, 8)
        ]
    return [[x] for x in module["block"].write.weight.chunk(3, dim=1)]


@torch.no_grad()
def solve(
    g: Graph,
    tok: Any,
    rows: list[Question],
    target: Tensor,
    initial: list[list[Tensor]],
) -> list[float]:
    # Fit group coefficients in a linearization of the nonlinear network.
    # Anchor rows contribute lambda * J_prose.T @ J_prose to the normal equation.
    parts = [b for arm in ARMS for b in groups(g, arm)]
    diff = [
        [w.float() - v.float() for w, v in zip(ws, vs, strict=True)]
        for ws, vs in zip(parts, initial, strict=True)
    ]

    def apply(scales: list[float]) -> None:
        for i, ws in enumerate(parts):
            for j, w in enumerate(ws):
                w.copy_(initial[i][j].float() + diff[i][j] * scales[i % 3])

    def response() -> Tensor:
        return center(
            torch.cat(
                [
                    continuation(g.model, tok, rows[j : j + 8])
                    for j in range(0, len(rows), 8)
                ]
            )
        ).flatten()

    def anchors() -> Tensor:
        return torch.cat(
            [
                losses(g.model, tok, prose("fit", kind)[i : i + 16])
                for kind in (False, True)
                for i in range(0, 128, 16)
            ]
        )

    apply([0.0] * 3)
    base = response()
    prose_base = anchors()
    cols = []
    for i in range(3):
        apply([float(i == j) for j in range(3)])
        cols.append(torch.cat([response() - base, (anchors() - prose_base) * 0.25]))
    blocks = [col.double()[:, None] for col in cols]
    rhs = torch.cat([center(target).flatten() - base, torch.zeros_like(prose_base)])[
        :, None
    ].double()
    jacobian = torch.cat(blocks, dim=1)[len(base) :] / 0.25

    def projected_cap(c: Tensor) -> float:
        # RMS bounds the absolute mean NLL shift of the projected response.
        return math.exp(min(10.0, float((jacobian @ c).square().mean().sqrt())))

    result = coupled_fit(blocks, rhs, projected_cap, ridge=1e-7, passes=1)
    coeff: list[float] = result.coefficients.flatten().tolist()
    apply(coeff)
    return coeff


def train(
    model: Any, tok: Any, arm: str, rows: list[Question], target: Tensor
) -> dict[str, Any]:
    with torch.no_grad():
        before = continuation(model, tok, rows[:8])
    g = Graph(model, tok, arm, True)
    with torch.no_grad():
        drift = float((before - continuation(model, tok, rows[:8])).abs().max())
        print(arm, "drift", drift, flush=True)
        if drift != 0:
            raise ValueError("Initialization drift")
        initial = [
            [p.clone() for p in block] for name in ARMS for block in groups(g, name)
        ]
    gradient(g, tok, rows, target)
    coeff = solve(g, tok, rows, target, initial)
    ledger = g.ledger()
    torch.save(g.parts[arm].state_dict(), ROOT / f"{arm}.pt")
    g.close()
    return {
        "drift": drift,
        "coefficients": coeff,
        "ledger": ledger,
        "bytes": sum(ledger.values()),
    }


def run(arms: tuple[str, ...] = ARMS) -> None:
    rows, y = targets()
    # Include active probe examples and an independently sampled fit subset.
    ids = list(range(64)) + random.Random(71).sample(range(64, len(rows)), 128)
    subset = [rows[i] for i in ids]
    model, tok = load(BASE)
    print("base", fluency(model, tok, "fit"), flush=True)
    for arm in arms:
        record = train(model, tok, arm, subset, y[ids].cuda())
        (ROOT / f"{arm}.json").write_text(json.dumps(record))
        print(arm, record["bytes"], record["coefficients"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
