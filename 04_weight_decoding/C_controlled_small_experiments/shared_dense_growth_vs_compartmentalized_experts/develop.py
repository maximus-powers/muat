"""Fit the baseline and all continuations without access to reserved items."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

import torch
from torch.utils.flop_counter import FlopCounterMode
from networks import ARMS, Model, cost, count, grow, objective, verify_head
from tasks import Panel, development

ROOT = Path(__file__).resolve().parent
STATE = Path("/Users/max/muat/.local_agent_state/refinement_state") / ROOT.name
SEED = 13417
BUDGET = 12 * math.lcm(*(cost(arm) for arm in ARMS))
STEPS = 660


def check_space() -> None:
    if shutil.disk_usage(ROOT).free < 20 * 2**30 + 2**20:
        raise OSError("20 GiB reserve required")


def train(
    model: Model, fit: Panel, examples: int, steps: int, lr: float, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    stream = torch.randint(len(fit.x), (examples,), generator=gen)
    keys = [p for n, p in model.named_parameters() if n == "router.keys"]
    other = [p for n, p in model.named_parameters() if n != "router.keys"]
    opt = torch.optim.AdamW(
        [{"params": other, "lr": lr}, {"params": keys, "lr": lr / 20}],
        lr=lr,
        weight_decay=0.001,
    )
    for indices in stream.tensor_split(steps):
        opt.zero_grad(set_to_none=True)
        loss = objective(model, fit.x[indices], fit.y[indices])
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def saturate(fit: Panel) -> tuple[Model, list[float]]:
    model = Model()
    trace = []
    for window in range(16):
        train(model, fit, 400 * 96, 400, 0.003 if window < 6 else 0.001, SEED + window)
        with torch.no_grad():
            error = float(objective(model, fit.x, fit.y))
        trace.append(error)
        print("Fit CE", len(trace) * 400, error, flush=True)
        if window >= 7 and min(trace[:-2]) - min(trace[-2:]) < 0.005:
            return model, trace
    raise RuntimeError("Saturation criterion not met")


def fingerprint(panel: Panel) -> str:
    return sha256(panel.x.numpy().tobytes() + panel.y.numpy().tobytes()).hexdigest()


def run() -> None:
    if (ROOT / "results" / "dev_freeze_manifest.json").exists() or any(
        STATE.glob("*.pt")
    ):
        raise FileExistsError("Refusing to replace fitted states")
    check_space()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    fit, probes, val = development()
    base, trace = saturate(fit)
    STATE.mkdir(exist_ok=True)
    states = {}
    for arm in ARMS:
        check_space()
        torch.manual_seed(SEED + 100)
        model = grow(base, arm, probes)
        with torch.no_grad():
            drift = float((model(probes.x)[0] - base(probes.x)[0]).abs().max())
        assert drift == 0 and count(model) == count(base) + (
            0 if arm in ARMS[:2] else 3240
        )
        with FlopCounterMode(display=False) as counter:
            objective(model, fit.x[:8], fit.y[:8]).backward()  # type: ignore[no-untyped-call]
        assert counter.get_total_flops() == 8 * cost(arm)
        n = 0 if arm == "fixed" else BUDGET // cost(arm)
        if n:
            assert n * cost(arm) == BUDGET
            train(model, fit, n, STEPS, 0.0008, SEED + 101)
        with torch.no_grad():
            verify_head(model, probes)
        target = STATE / f"{arm}.pt"
        torch.save(model.state_dict(), target)
        states[arm] = dict(
            floats=count(model),
            bytes=count(model) * 4,
            drift=drift,
            examples=n,
            flops=cost(arm) * n,
            flops_per_item=cost(arm),
            sha256=sha256(target.read_bytes()).hexdigest(),
        )
        print(arm, states[arm], flush=True)
    assert sum(p.stat().st_size for p in STATE.iterdir()) < 30 * 2**20
    receipt = dict(
        states=states,
        fit_cross_entropy=trace,
        seed=SEED,
        steps=STEPS,
        panels={
            name: dict(n=len(p.x), sha256=fingerprint(p))
            for name, p in zip(
                ("fit", "probe", "validation"), (fit, probes, val), strict=True
            )
        },
    )
    (ROOT / "results" / "training.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
