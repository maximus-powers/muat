"""Fit one decoder on training probes and select using reserved validation rows."""

from __future__ import annotations

import hashlib
import math
import random
import time

import torch
from design import SEED, SEEN
from subjects import Subjects, panels
from weight_decoding.from_scratch_heads import ARMS, FromScratchDecoder, student
from weight_decoding.rematerialized_sharding import rematerialized_sharded_step


def arm_spec(arm, lr):
    if arm not in ARMS or lr not in (3e-4, 1e-3):
        raise ValueError("Unregistered arm")
    return {
        "arm": arm,
        "lr": lr,
        "capacity": 4000000,
        "subjects": 96,
        "seed": SEED,
        "storage": "float32",
        "steps": 1200,
        "scaling": False,
    }


def cell_spec(cell, lr):
    return dict(**cell, arm=ARMS[4], lr=lr, steps=1000, scaling=True)


def tensor_hash(weights):
    h = hashlib.sha256()
    for name, t in sorted(weights.items()):
        raw = t.detach().cpu().contiguous()
        h.update(f"{name}:{list(raw.shape)}:{raw.dtype}\n".encode())
        h.update(memoryview(raw.numpy()).cast("B"))
    return h.hexdigest()


def batches(seed, subjects, steps):
    if subjects not in (12, 24, 48, 96, 192):
        raise ValueError("Incorrect prefix")
    rng = random.Random(seed)
    for _ in range(steps):
        yield rng.choice(SEEN), [rng.randrange(subjects // 3) for _ in range(8)]


@torch.no_grad()
def round_bank(model):
    for part in model.bank.parts:
        part.copy_(part.half().float())


@torch.no_grad()
def validation(model, data: Subjects):
    scores = []
    for graph in SEEN:
        response, target = data.validation[graph]
        weights = model.emit(data.probe, response, graph)
        logp = student(data.val_images, graph, weights).log_softmax(-1)
        scores.extend((target.exp() * (target - logp)).sum(-1).mean(-1).cpu().tolist())
    if len(scores) != 24 or not all(math.isfinite(s) for s in scores):
        raise ArithmeticError("Validation requires 24 finite scores")
    return sum(scores) / len(scores)


def update(model, data, optimizer, graph, indices, index):
    mse = model.arm == ARMS[6]
    replicate = "b" if mse and index % 2 else "a"
    subjects = data.training[graph, replicate]
    p = subjects["probe_logp"][indices]
    weights = None
    size = 0
    if mse:
        weights = {k: t[indices] for k, t in subjects.items() if k != "probe_logp"}
        size = sum(t.numel() for t in weights.values())

    def objective(pred, penalty):
        if mse:
            return penalty / size
        return (4 * p.exp() * (p - (pred / 2).log_softmax(-1))).sum(-1).mean()

    return rematerialized_sharded_step(
        (data.probe, p), model.graph(graph, targets=weights), objective, optimizer
    )


def train(spec, data: Subjects):
    seed = spec["seed"]
    torch.manual_seed(seed)
    model = FromScratchDecoder(spec["arm"], spec["capacity"], host=True).place(
        data.device, torch.float32
    )
    n = sum(p.numel() for p in model.parameters())
    if abs(n - spec["capacity"]) > spec["capacity"] * 0.05:
        raise ValueError("Out of capacity range")
    reduced = spec["storage"] == "float16"
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], foreach=False)
    steps = spec["steps"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    history = []
    best = None
    start = time.monotonic()
    if reduced:
        round_bank(model)
    for i, (graph, ids) in enumerate(batches(seed, spec["subjects"], steps)):
        loss = update(model, data, optimizer, graph, ids, i)
        schedule.step()
        if reduced:
            round_bank(model)
        if i == 0 or (i + 1) % 50 == 0:
            print(
                "step",
                i + 1,
                "of",
                steps,
                "loss",
                float(loss),
                "seconds",
                round(time.monotonic() - start, 2),
            )
        if not spec["scaling"] and (i + 1) % 200 == 0:
            score = validation(model, data)
            history.append({"step": i + 1, "validation_kl": score})
            if best is None or score < best[0]:
                best = (
                    score,
                    i + 1,
                    {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                )
    del optimizer, schedule
    if spec["scaling"]:
        selected = steps
    else:
        if best is None:
            raise RuntimeError("No checkpoint selected")
        selected = best[1]
        model.load_state_dict(best[2])
    model.eval()
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ArithmeticError("Nonfinite checkpoint")
    stats = {
        "parameters": n,
        "fp32_mib": n * 4 / 2**20,
        "selection": history,
        "selected_step": selected,
        "phi_sha256": tensor_hash(dict(model.named_parameters())),
    }
    if best is not None:
        stats["validation_kl"] = best[0]
    return model, stats


@torch.no_grad()
def emit(model, data, scaling, control=None):
    tensors = {}
    for split, graph in panels(scaling):
        p = data.responses[split, graph]
        if control == "Constant-MeanProbe":
            p = data.mean
        elif control == "Shuffled-Probe":
            p = p.roll(-1, 0)
        elif control not in (None, "Origin-ZeroBase"):
            raise ValueError("Unknown control")
        weights = model.emit(data.probe, p, graph)
        for key, value in weights.items():
            if not value.isfinite().all():
                raise ArithmeticError("Nonfinite emitted weights")
            out = value.cpu().contiguous()
            if control == "Origin-ZeroBase":
                out = torch.zeros_like(out)
            tensors[f"{split}.{graph}.{key}"] = out
    return tensors
