"""Identical task and slot schedules, with balanced draws from each fit pool."""

import hashlib
import time
import warnings
from collections.abc import Iterator

import torch
from torch import Tensor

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


def schedule(q: int) -> tuple[Tensor, Tensor, Tensor]:
    cfg = CFG["training"]
    count = CFG["tasks"]["train"]
    steps = cfg["steps"]
    generator = torch.Generator().manual_seed(SEED["draws"])
    if steps % count or cfg["episodes_per_step"] != 1:
        raise ValueError("Expected a balanced schedule")
    order = torch.cat(
        [torch.randperm(count, generator=generator) for _ in range(steps // count)]
    )
    slots = torch.stack([torch.randperm(10, generator=generator) for _ in range(steps)])
    total = steps * cfg["query_draws_per_step"]
    draws = torch.cat(
        [torch.randperm(q, generator=generator) for _ in range((total + q - 1) // q)]
    )[:total].view(steps, -1)
    return order, slots, draws


def train_pair(dev: Record, p: int, q: int, reuse: bool) -> Record:
    start = time.monotonic()
    key = name(p, q, reuse)
    cfg = CFG["training"]
    model = Pair().cuda()
    capacity = model.capacity()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], fused=True, capturable=True
    )
    order, slots, draws = schedule(q)
    role = "candidate" if reuse else "fit"
    probes = dev["features"]["candidate"][:p]
    inputs = dev["features"][role][:q]
    if not reuse:
        _, indices = torch.unique(
            torch.cat((probes, inputs)), dim=0, return_inverse=True
        )
        if torch.isin(indices[:p], indices[p:]).any():
            raise ValueError("Probe and fit features overlap")
    responses = dev["responses"]
    # Stage the paired batches once. No fit readings enter the fingerprint.
    tasks, perm, idx = order.cuda(), slots.cuda(), draws.cuda()
    ys = responses["candidate"][
        tasks[:, None, None],
        torch.arange(p, device="cuda")[None, :, None],
        perm[:, None, :],
    ]
    xs = inputs[idx]
    ts = responses[role][tasks[:, None, None], idx[:, :, None], perm[:, None, :]]
    y, x, t = ys[0].clone(), xs[0].clone(), ts[0].clone()
    # Trace only the fixed-shape rollout so the depth positions are device
    # constants during CUDA capture. Check against the package loss first.
    args = (probes, y, x, t)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)  # type: ignore[attr-defined]
        traced = torch.jit.trace_module(  # type: ignore[no-untyped-call]
            model, {"rollout_losses": args}, check_trace=False
        )
    with torch.no_grad():
        torch.testing.assert_close(
            traced.rollout_losses(*args),
            model.losses(*args, reuse=reuse, checkpointed=False),
        )

    def step() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        dual, parallel = traced.rollout_losses(*args)
        torch.autograd.backward(dual + parallel)
        optimizer.step()
        return torch.stack([dual.detach(), parallel.detach()])

    trace = inputs.new_empty((len(order), 2))
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(len(order)):
            y.copy_(ys[i])
            x.copy_(xs[i])
            t.copy_(ts[i])
            if i < 4:
                trace[i] = step()
                continue
            if i == 4:
                with torch.cuda.graph(graph, stream=stream):
                    captured = step()
            graph.replay()
            trace[i] = captured
    torch.cuda.current_stream().wait_stream(stream)
    if not torch.isfinite(trace).all() or int(
        optimizer.state[next(model.parameters())]["step"]
    ) != len(order):
        raise ValueError("Invalid training run")
    torch.save(model.state_dict(), STATE / (key + ".pt"))
    stats = {
        "capacity": capacity,
        "alias_fit_to_probes": reuse,
        "probes": p,
        "fit": q,
        "steps": len(order),
        "draws": draws.numel(),
        "distinct_drawn": int(torch.unique(draws).numel()),
        "task_slot_sha256": hashlib.sha256(
            order.numpy().tobytes() + slots.numpy().tobytes()
        ).hexdigest(),
        "draw_sha256": hashlib.sha256(draws.numpy().tobytes()).hexdigest(),
        "final_epoch_kl": trace[-CFG["tasks"]["train"] :].mean(0).tolist(),
    }
    print(key, stats, round(time.monotonic() - start, 2), flush=True)
    return stats
