"""Identical episode order and fixed replacement draws for each pair."""

import time
from collections.abc import Iterator

import torch

from .data import CFG, SEED, STATE, Record
from .models import Pair


def cells() -> Iterator[tuple[int, int, bool]]:
    for p in CFG["part_a"]["probes"]:
        for q in CFG["part_a"]["fit"]:
            yield p, q, False
    yield 256, 256, True


def name(p: int, q: int, reuse: bool) -> str:
    if reuse and (p, q) != (256, 256):
        raise ValueError("Only the 256 panel can alias")
    return f"panel{p}_fit{q}" + ("_reuse" if reuse else "")


def train_pair(dev: Record, p: int, q: int, reuse: bool) -> Record:
    start = time.monotonic()
    key = name(p, q, reuse)
    cfg = CFG["training"]
    model = Pair().cuda()
    capacity = model.capacity()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    generator = torch.Generator().manual_seed(SEED["draws"])
    order = torch.cat(
        [torch.randperm(24, generator=generator) for _ in range(cfg["steps"] // 24)]
    )
    if len(order) != cfg["steps"] or cfg["episodes_per_step"] != 1:
        raise ValueError("Expected a balanced schedule")
    total = len(order) * cfg["query_draws_per_step"]
    draws = (
        torch.cat(
            [
                torch.randperm(q, generator=generator)
                for _ in range((total + q - 1) // q)
            ]
        )[:total]
        .view(len(order), -1)
        .cuda()
    )
    role = "candidate" if reuse else "fit"
    probes = dev["features"]["candidate"][:p, :256].contiguous()
    inputs = dev["features"][role][:q, :256].contiguous()
    responses = dev["responses"]
    losses = []
    for task, indices in zip(order.tolist(), draws, strict=True):
        optimizer.zero_grad(set_to_none=True)
        dual, parallel = model.losses(
            probes,
            responses["candidate"][task, :p],
            inputs[indices],
            responses[role][task, indices],
            reuse=reuse,
        )
        torch.autograd.backward(dual + parallel)
        optimizer.step()
        losses.append(torch.stack([dual.detach(), parallel.detach()]))
    trace = torch.stack(losses)
    if not torch.isfinite(trace).all():
        raise ValueError("Nonfinite training loss")
    torch.save(model.state_dict(), STATE / (key + ".pt"))
    stats = {
        "capacity": capacity,
        "alias_fit_to_probes": reuse,
        "probes": p,
        "fit": q,
        "steps": len(order),
        "draws": draws.numel(),
        "distinct_drawn": int(torch.unique(draws).numel()),
        "final_epoch_kl": trace[-24:].mean(0).tolist(),
    }
    print(key, stats, round(time.monotonic() - start, 2), flush=True)
    return stats
