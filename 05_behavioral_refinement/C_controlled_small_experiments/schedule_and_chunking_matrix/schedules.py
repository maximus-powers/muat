"""Proposal mechanisms, exact conditional solves and full-receiver selection."""

import math
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from .chunkings import DEPTH, EXPERT, FLAT, KINDS, RANK, WIDTH, Receiver
from .splits import CFG, Record, Subject, rng

ONE, OPEN, GREEDY, BEAM, CYCLIC, JOINT, FUSION = SCHEDULES = (
    "one_shot_parallel",
    "open_loop_ar",
    "closed_loop_greedy_ar",
    "candidate_beam",
    "cyclic_backfitting",
    "joint_residual_flow",
    "subspace_fusion",
)
ALL = list(range(8))
ORDER = "best_of_three_orders"
BUDGET = "greedy_sixty_proposals"
JOINT_RIDGE = "joint_ridge"


@dataclass
class Counts:
    solves: int = 0
    jacobians: int = 0
    proposals: int = 0
    rescored: int = 0
    gates: int = 0
    abstentions: int = 0
    nonfinite: int = 0
    retained: int = 0
    local_maps: int = 0
    order_selections: int = 0


@dataclass(frozen=True)
class Problem:
    x: Tensor
    goal: Tensor
    weights: Tensor
    base: Tensor
    counts: Counts

    def ridge(self, h: Tensor, y: Tensor, penalty: Tensor | None = None) -> Tensor:
        self.counts.solves += 1
        if penalty is None:
            penalty = torch.eye(h.size(1)) * CFG["ridge"]
        solution: Tensor = torch.linalg.solve(h.T @ h + penalty, h.T @ y)
        return solution

    def loss(self, net: Receiver) -> float:
        self.counts.rescored += 1
        err = net(self.x) - self.base - self.goal
        loss = (err.square() * self.weights).sum()
        if net.base:
            loss += CFG["ridge"] * net.parts()[1].square().sum()
        return float(loss / (256 * 8))


def problem(subject: Subject, p: Tensor, anchor: Tensor, y: Tensor) -> Problem:
    x = torch.cat((p, anchor)) if subject.base else p
    base = subject.initial(x)
    w = torch.ones(len(x), 1)
    w[len(p) :] = CFG["lambda_drift"]
    return Problem(
        x,
        torch.cat((y - base[: len(p)], torch.zeros_like(base[len(p) :]))),
        w,
        base,
        Counts(),
    )


def gate(q: Problem, old: Receiver, trial: Receiver) -> tuple[float, Receiver]:
    q.counts.gates += 1
    before = q.loss(old)
    after = q.loss(trial)
    if not math.isfinite(after) or not bool(torch.isfinite(trial.blocks).all()):
        q.counts.nonfinite += 1
    elif after < before:
        return after, trial
    q.counts.abstentions += 1
    return before, old


def projected(
    q: Problem, net: Receiver, indices: list[int], history: float = 1.0
) -> Receiver:
    """Solve out selected writes. One envelope-gradient step changes active reads."""
    a, b = net.parts()
    cols = [3 * j + k for j in indices for k in range(3)]
    root = q.weights.sqrt()
    fixed = b.clone()
    fixed[cols] = 0
    features = net.features(q.x, a)
    residual = q.goal - history * (features @ fixed)
    h = features[:, cols]
    coeff = q.ridge(root * h, root * residual)
    if net.kind != WIDTH:
        q.counts.jacobians += 1
        dz = q.weights * (residual - h @ coeff) @ coeff.T
        if net.kind == EXPERT:
            dz *= net.routing(q.x)[:, cols] * (1 - (q.x @ a[:, cols]).tanh().square())
        grad = q.x.T @ dz
        a = a.clone()
        a[:, cols] += 0.20 * grad / grad.norm(dim=0, keepdim=True).clamp_min(1e-7)
        h = net.features(q.x, a)[:, cols]
        coeff = q.ridge(root * h, root * residual)
    fixed[cols] = coeff
    return net.with_parts(a, fixed)


def tangent(q: Problem, net: Receiver, indices: list[int]) -> Receiver:
    """One damped Gauss-Newton subspace step along the block gradient."""
    q.counts.jacobians += 1
    a, b = net.parts()
    mask = torch.zeros(8, 1)
    mask[indices] = 1
    if net.kind == FLAT:
        writes = mask.expand(8, 96)
        reads = mask.expand(8, 24)
        h = (q.x @ a).tanh()
        err = q.weights * (q.goal - h @ b)
        db = (h.T @ err - CFG["ridge"] * b) * reads.T
        da = (q.x.T @ ((err @ b.T) * (1 - h.square()))) * writes.reshape(24, 32).T
        direction = h @ db + ((q.x @ da) * (1 - h.square())) @ b
    else:
        start = q.x @ net.scaffold
        states = [start]
        activations = []
        for j in ALL:
            z = (states[-1] @ a[j].T).tanh()
            states.append(states[-1] + net.gates[j] * (z @ b[j]))
            activations.append(z)
        e = (q.weights * (q.goal - (states[-1] - start) @ net.head)) @ net.head.T
        da, db = torch.zeros_like(a), torch.zeros_like(b)
        for j in reversed(ALL):
            z = activations[j]
            local = net.gates[j] * e
            dz = (local @ b[j].T) * (1 - z.square())
            if j in indices:
                db[j] = z.T @ local - CFG["ridge"] * b[j]
                da[j] = dz.T @ states[j]
            e = e + dz @ a[j]
        dh = torch.zeros_like(start)
        for j in ALL:
            z = activations[j]
            dz = (dh @ a[j].T + states[j] @ da[j].T) * (1 - z.square())
            dh = dh + net.gates[j] * (dz @ b[j] + z @ db[j])
        direction = dh @ net.head
    denom = (direction.square() * q.weights).sum() + CFG["ridge"] * db.square().sum()
    step = (da.square().sum() + db.square().sum()) / denom.clamp_min(1e-10)
    q.counts.solves += 1
    return net.with_parts(a + step * da, b + step * db)


def propose(q: Problem, net: Receiver, indices: list[int]) -> Receiver:
    q.counts.proposals += 1
    if net.kind in (DEPTH, FLAT):
        return tangent(q, net, indices)
    return projected(q, net, indices)


def emit(q: Problem, start: Receiver, causal: bool) -> Receiver:
    """No live prefix queries. Causal emissions use a lagged coefficient prior."""
    proposal = propose(q, start, ALL)
    if not causal:
        return proposal
    blocks: list[Tensor] = []
    for j in ALL:
        z = proposal.blocks[j]
        if j:
            z = z + 0.12 * (blocks[-1] - start.blocks[j - 1])
        blocks.append(z)
    return replace(start, blocks=torch.stack(blocks))


def fusion(q: Problem, start: Receiver) -> Receiver:
    """Independent local maps followed by a covariance-weighted ridge merge."""
    labels = (
        (q.x[:256] @ start.keys.T).argmax(1)
        if start.kind == EXPERT
        else q.x[:256, 1:9].abs().argmax(1)
    )
    columns, updates = [], []
    for j in ALL:
        keep = torch.cat((labels == j, torch.ones(len(q.x) - 256, dtype=torch.bool)))
        local = Problem(
            q.x[keep], q.goal[keep], q.weights[keep], q.base[keep], q.counts
        )
        out = propose(local, start, [j])
        q.counts.local_maps += 1
        one = gate(q, start, out)[1]
        columns.append(one.delta(q.x).flatten())
        updates.append(one.blocks[j] - start.blocks[j])
    h = torch.stack(columns, 1)
    w = q.weights.sqrt().repeat_interleave(8, 0)
    scales = q.ridge(w * h, w * q.goal.reshape(-1, 1))
    q.counts.proposals += 1
    merged = replace(start, blocks=start.blocks + scales * torch.stack(updates))
    return gate(q, start, merged)[1]


def beam(q: Problem, start: Receiver) -> Receiver:
    states = [(start, ALL)]
    for _ in ALL:
        pool = []
        for net, remaining in states:
            for offset in range(4):
                j = remaining[offset % len(remaining)]
                trial = propose(q, net, [j])
                damping = 1 / (1 + offset // len(remaining))
                trial = replace(
                    net, blocks=net.blocks + damping * (trial.blocks - net.blocks)
                )
                loss, chosen = gate(q, net, trial)
                pool.append((loss, chosen, [i for i in remaining if i != j]))
        states = [
            (m, left) for _, m, left in sorted(pool, key=lambda item: item[0])[:2]
        ]
        q.counts.retained += len(states)
    return states[0][0]


def walk(q: Problem, start: Receiver, order: list[int]) -> tuple[Receiver, list[float]]:
    net = start
    trace: list[float] = []
    for j in order:
        trial = propose(q, net, ALL if j == -1 else [j])
        loss, net = gate(q, net, trial)
        trace.append(loss)
    return net, trace


def run(q: Problem, start: Receiver, schedule: str) -> tuple[Receiver, Record]:
    trace: list[float] = []
    if schedule in (ONE, OPEN, JOINT_RIDGE):
        if schedule == JOINT_RIDGE and start.kind != WIDTH:
            raise ValueError("Joint solver check requires fixed features")
        net = emit(q, start, schedule == OPEN)
    elif schedule == BEAM:
        net = beam(q, start)
    elif schedule == FUSION:
        net = fusion(q, start)
    elif schedule == ORDER:
        gen = rng(CFG["seed"] + 591)
        runs = [
            walk(q, start, torch.randperm(8, generator=gen).tolist()) for _ in range(3)
        ]
        net, trace = min(runs, key=lambda pair: pair[1][-1])
        q.counts.order_selections = 3
    else:
        orders = {
            BUDGET: (ALL * 8)[:60],
            GREEDY: ALL,
            CYCLIC: ALL + ALL[::-1] + ALL,
            JOINT: [-1] * 8,
        }
        if schedule not in orders:
            raise ValueError("Unknown schedule")
        net, trace = walk(q, start, orders[schedule])
    return net, {**asdict(q.counts), "trace": trace}


def matrix() -> list[Record]:
    rows = []
    for regime in "AB":
        for name in SCHEDULES:
            for kind in KINDS:
                status = "executed_surrogate"
                reason = "Nonlinear shared state, one directional linearization per proposal."
                if kind in (EXPERT, RANK):
                    reason = "One nonlinear read step with exact conditional ridge before and after."
                if kind == WIDTH:
                    status = "executed_exact"
                    reason = "Fixed features and affine writes. Each ridge subproblem is convex."
                if name == OPEN:
                    status = "executed_surrogate"
                    reason = "Causal lag mixes previous emitted coefficients without live probes."
                if name == FUSION:
                    status = "executed_surrogate"
                    reason = "Independent domain fits and a regularized linear combination of output columns. Recheck the assembled model."
                if name == BEAM:
                    status = "executed_surrogate"
                    reason = (
                        "Pruned order and damping search. No global optimum guarantee."
                    )
                if name == JOINT and kind == WIDTH:
                    status = "duplicate_reduction"
                    reason = "First joint ridge recovers the one-shot solution. Remaining identical solves still charged."
                rows.append(
                    {
                        "regime": regime,
                        "schedule": name,
                        "chunking": kind,
                        "status": status,
                        "reason": reason,
                    }
                )
    return rows
