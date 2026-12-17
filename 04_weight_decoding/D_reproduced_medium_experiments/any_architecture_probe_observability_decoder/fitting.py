"""Fit the three generators on permitted training subjects only."""

import random
from typing import NamedTuple

import torch
from torch import Tensor

from canonicalize import Weights, canonicalize
from corpus import Subject, development, gauge_probes, panel, prose_rows, response
from decoder import UniversalAnyToAnyDecoder, fingerprint, objective
from teachers import STATE

ARMS = ("pooled", "native", "raw")
UPDATES = 206 * 8


def load(s: Subject, device: str) -> Weights:
    w: Weights = torch.load(
        STATE / "teachers" / f"{s.seed}.pt", map_location=device, weights_only=True
    )
    return w


class Example(NamedTuple):
    subject: Subject
    target: Weights
    y: Tensor


def train(arm: str) -> dict[str, object]:
    if arm not in (*ARMS, "weights"):
        raise ValueError(arm)
    torch.manual_seed(8926)
    torch.set_float32_matmul_precision("highest")
    net = UniversalAnyToAnyDecoder().cuda()
    fit = development()
    subjects = fit["native"] if arm == "native" else fit["pool"] + fit["native"]
    examples = []
    probes = gauge_probes("cuda")
    fingerprint_x = panel(4, 128, "cuda")[0]
    for s in subjects:
        raw = load(s, "cuda")
        y = fingerprint(response(raw, s.a, fingerprint_x))
        if arm != "raw":
            section, _ = canonicalize(
                {k: v.double() for k, v in raw.items()}, s.a, probes
            )
            raw = {k: v.float() for k, v in section.items()}
        examples.append(Example(s, raw, y))
    net.prior.copy_(torch.stack([e.y for e in examples]).mean(0))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, UPDATES, eta_min=0.0001
    )
    rng = random.Random(73)
    x = panel(6, 512, "cuda")[0]
    trace = []
    for step in range(UPDATES):
        if step % len(examples) == 0:
            rng.shuffle(examples)
        s, target, y = examples[step % len(examples)]
        w = net.generate(y, s.a)
        prose = prose_rows(s.a.vocab, 7, 512, "cuda")[
            torch.randint(512, (16,), device="cuda"), :32
        ]
        loss = objective(
            w,
            target,
            s.a,
            x[torch.randint(512, (48,), device="cuda")],
            prose,
            arm != "raw",
            weights_only=arm == "weights",
        )
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 206 == 0 or step == UPDATES - 1:
            trace.append(float(loss.detach()))
            print(arm, step, trace[-1], flush=True)
    with (STATE / f"{arm}.pt").open("xb") as file:
        torch.save(net.state_dict(), file)
    return {
        "seeds": [s.seed for s in subjects],
        "loss_trace": trace,
        "updates": UPDATES,
    }


def decoder(arm: str) -> UniversalAnyToAnyDecoder:
    net = UniversalAnyToAnyDecoder().cuda()
    net.load_state_dict(torch.load(STATE / f"{arm}.pt", weights_only=True))
    return net.eval()
