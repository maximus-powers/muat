"""Synthesis receives probe readings only. Evaluation runs on fresh inputs."""

from time import perf_counter_ns

import torch
from torch import Tensor

from .chunkings import KINDS, WIDTH, Receiver, initialize
from .measurement import Work, latency
from .schedules import (
    BUDGET,
    CYCLIC,
    GREEDY,
    JOINT_RIDGE,
    ORDER,
    SCHEDULES,
    problem,
    run,
)
from .splits import CFG, Panels, Record, Subject, domain, rng


def synthesize(
    s: Subject, p: Panels, basis: Tensor, kind: str, name: str, y: Tensor
) -> tuple[Receiver, Record]:
    start = initialize(kind, basis, p["P_target"], s.base)
    q = problem(s, p["P_target"], p["P_retention_anchor"], y)
    return run(q, start, name)


def mse(a: Tensor, b: Tensor) -> float:
    return float((a - b).square().mean())


def evaluate(net: Receiver, s: Subject, p: Panels) -> Record:
    x = p["X_target_val"]
    y = s.target(x)
    pred = net(x)
    perm = torch.randperm(32, generator=rng(CFG["seed"] + 601))
    paired = net.relabel(perm, True)(x[:, perm])
    scrambled = net.relabel(perm, False)(x[:, perm])
    regrets = []
    if s.family == "composite":
        for j, teacher in enumerate(s.teachers):
            home = domain(x) == j
            gold = teacher(x[home])
            regrets.append(mse(pred[home], gold) - mse(y[home], gold))
    drift = 0.0
    if s.base:
        protected = p["X_collateral_val"]
        drift = mse(net(protected), s.base(protected))
    return {
        "target_mse": mse(pred, y),
        "zero_delta": mse(s.initial(x), y),
        "drift": drift,
        "relabel_error": float((paired - pred).abs().max()),
        "arbitrary_shuffle_mse": mse(scrambled, pred),
        "home_regret": regrets,
    }


def controls(
    s: Subject, p: Panels, basis: Tensor, kind: str, name: str, y: Tensor
) -> Record:
    x = p["X_target_val"]
    gold = s.target(x)
    sibling = s.target(x, True)
    shuffled = y[torch.randperm(len(y), generator=rng(CFG["seed"] + 600))]
    out, shuffle_work = synthesize(s, p, basis, kind, name, shuffled)
    swap, swap_work = synthesize(s, p, basis, kind, name, s.target(p["P_target"], True))
    prediction = swap(x)
    return {
        "shuffled_probe_readings": mse(out(x), gold),
        "same_task_competent_sibling_swap": mse(prediction, gold),
        "sibling_own_mse": mse(prediction, sibling),
        "sibling_gap": mse(sibling, gold),
        "control_solves": [shuffle_work["solves"], swap_work["solves"]],
    }


def factorial(
    s: Subject,
    p: Panels,
    basis: Tensor,
    stream: torch.cuda.Stream,
    costs: dict[tuple[str, str, str], Record],
    pilot: bool = False,
) -> list[Record]:
    y = s.target(p["P_target"])
    rows = []
    for kind in KINDS:
        names = [*SCHEDULES, BUDGET]
        if kind == WIDTH and s.regime == "A":
            names.extend([ORDER, JOINT_RIDGE])
        for name in names:
            key = (s.regime, kind, name)
            start = perf_counter_ns()
            net, charges = synthesize(s, p, basis, kind, name, y)
            elapsed = (perf_counter_ns() - start) * 1e-6
            if key not in costs:
                with Work() as work:
                    replay, counts = synthesize(s, p, basis, kind, name, y)
                if not torch.equal(replay.blocks, net.blocks) or counts != charges:
                    raise ValueError("Instrumented replay changed receiver")
                costs[key] = {
                    "synthesis_flops": work.flops,
                    "linear_systems": work.linear_systems,
                    "signature": [
                        charges[k]
                        for k in (
                            "solves",
                            "gates",
                            "rescored",
                            "jacobians",
                            "proposals",
                        )
                    ],
                }
            cost = costs[key]
            if cost["signature"] != [
                charges[k]
                for k in ("solves", "gates", "rescored", "jacobians", "proposals")
            ]:
                raise ValueError("Cost replay changed path")
            row = dict(
                subject=s.key,
                regime=s.regime,
                family=s.family,
                chunking=kind,
                schedule=name,
                synthesis_ms=elapsed,
                **cost,
                **charges,
                **net.inventory(),
            )
            row.update(
                latency(net, p["X_fit"][:512] if pilot else p["X_target_val"], stream)
            )
            if pilot:
                fit = p["X_fit"][:512]
                row.update(
                    fit_mse=mse(net(fit), s.target(fit)),
                    zero_delta=mse(s.initial(fit), s.target(fit)),
                )
            else:
                row.update(evaluate(net, s, p))
                if name in SCHEDULES:
                    row.update(controls(s, p, basis, kind, name, y))
            rows.append(row)
    if s.regime == "A":
        width = {r["schedule"]: r for r in rows if r["chunking"] == WIDTH}
        if width[CYCLIC]["trace"][:8] != width[GREEDY]["trace"]:
            raise ValueError("Unpaired first sweep")
        if width[JOINT_RIDGE]["linear_systems"] != 1:
            raise ValueError("Missing solve charge")
    return rows
