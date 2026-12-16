"""Rank-constrained Gauss-Newton decoding of centered byte scores."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from models import blocks
from sensitivity import Space, Tail, cached_anchor_nll, center, linearize, predict

ORDER = (0, 1, 2, 0, 1, 2, 0, 1)
PREFIXES = (1, 2, 4, 8)
CYCLIC = "spectral_cyclic_backfitting"
GREEDY = "spectral_greedy_ar"
JOINT = "spectral_joint_residual_flow"
PARALLEL = "spectral_one_shot_parallel"
SCHEDULES = (
    CYCLIC,
    GREEDY,
    JOINT,
    PARALLEL,
    "shuffled_fit_targets",
    "sibling_domain_swap",
)


def truncate(x: Tensor, rank: int) -> Tensor:
    if rank == 0:
        return torch.zeros_like(x)
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    result: Tensor = (u[:, :rank] * s[:rank]) @ v[:rank]
    return result


def ridge(jac: Tensor, residual: Tensor, penalties: list[Tensor]) -> Tensor:
    # Solve the dual system after a right metric change in each block.
    inverse = [torch.linalg.inv(p) for p in penalties]
    transformed = torch.cat(
        [
            (part.reshape(len(jac), 64, -1) @ inv).flatten(1)
            for part, inv in zip(jac.chunk(len(inverse), 1), inverse, strict=True)
        ],
        1,
    )
    gram = transformed @ jac.T
    damping = 0.1 * gram.diag().mean().clamp_min(1e-10)
    dual: Tensor = torch.linalg.solve(
        gram + damping * torch.eye(len(jac), device=jac.device), residual.flatten()
    )
    return (transformed.T @ dual).view(len(inverse), 64, -1)


def project(jac: Tensor, residual: Tensor, penalty: Tensor) -> Tensor:
    # Spectral right factors from ridge. Eliminate left coefficients exactly
    # conditional on that span in the local regularized least-squares model.
    seed = ridge(jac, residual, [penalty])[0]
    right: Tensor = torch.linalg.svd(seed).Vh[:4].T
    reduced = (jac.view(-1, 64, 64) @ right).flatten(1)
    left = ridge(reduced, residual, [right.T @ penalty @ right])[0]
    return left @ right.T


@torch.no_grad()
def write(
    net: Any, base: list[Tensor], basis: list[Space], cores: Tensor, active: list[int]
) -> None:
    layers = blocks(net)
    for j in active:
        space = basis[j]
        layers[j].weight.copy_(
            base[j].float() + (space.dest @ cores[j]) @ space.source.T
        )


ALPHAS = (0.0, 0.03, 0.06, 0.12, 0.25, 0.5, 0.75, 1.0)
SCALES = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.0)
PPL_LIMIT = 1.01


def gate(evaluate: Callable[[float], float | None]) -> float:
    """Reject infeasible proposals and prefer the smaller step on a tie."""
    feasible = [(loss, a) for a in ALPHAS if (loss := evaluate(a)) is not None]
    if not feasible or feasible[0][1] != 0:
        raise ValueError("Current edit is outside the anchor budget")
    return min(feasible)[1]


def decode(
    net: Any,
    base: list[Tensor],
    basis: list[Space],
    fit: list[Tail],
    probe: list[Tail],
    anchor: list[Tail],
    base_anchor_nll: float,
    desired: Tensor,
    probe_goal: Tensor,
    schedule: str,
    save: Callable[[int, Tensor], None],
) -> list[float]:
    if schedule not in SCHEDULES:
        raise ValueError(schedule)
    goal = center(desired.log().float().cuda())
    reference = probe_goal.double().cuda()
    limit = base_anchor_nll + math.log(PPL_LIMIT)

    def feasible() -> bool:
        return cached_anchor_nll(net, anchor) <= limit

    if schedule == "shuffled_fit_targets":
        goal = goal[
            torch.randperm(len(goal), generator=torch.Generator().manual_seed(571))
        ]
    if schedule == "sibling_domain_swap":
        goal = goal.roll(len(goal) // 4, 0)
    cores = goal.new_zeros(3, 64, 64)
    all_layers = [0, 1, 2]
    write(net, base, basis, cores, all_layers)
    trace: list[float] = []
    if schedule in (PARALLEL, JOINT):
        for k in PREFIXES:
            cores.zero_()
            write(net, base, basis, cores, all_layers)
            for _ in range(1 if schedule == PARALLEL else 4):
                current, jac = linearize(net, fit, basis, all_layers)
                step = ridge(jac, goal - current, [s.penalty for s in basis])
                for j in all_layers:
                    cores[j] = truncate(
                        cores[j] + (1.0 if schedule == PARALLEL else 0.5) * step[j],
                        4 * ORDER[:k].count(j),
                    )
                write(net, base, basis, cores, all_layers)
            for eta in SCALES:
                candidate = eta * cores
                write(net, base, basis, candidate, all_layers)
                if feasible():
                    trace.append(eta)
                    save(k, candidate)
                    break
            else:
                raise ValueError("Unmodified receiver exceeds the anchor budget")
        return trace
    atoms = goal.new_zeros(8, 64, 64)
    visits = list(range(8))
    if schedule == CYCLIC:
        visits = (visits + list(range(6, -1, -1))) * 3
    for index, slot in enumerate(visits):
        j = ORDER[slot]
        current, jac = linearize(net, fit, basis, [j])
        old = atoms[slot].clone()
        original = cores[j].clone()
        fixed = original - old
        residual = goal - current + (jac @ old.flatten()).reshape_as(goal)
        proposal = project(jac, residual, basis[j].penalty)

        def apply(
            alpha: float,
            old: Tensor = old,
            proposal: Tensor = proposal,
            fixed: Tensor = fixed,
            original: Tensor = original,
            j: int = j,
        ) -> Tensor:
            atom = old if alpha == 0 else truncate(old + alpha * (proposal - old), 4)
            cores[j] = original if alpha == 0 else fixed + atom
            write(net, base, basis, cores, [j])
            return atom

        def evaluate(alpha: float) -> float | None:
            apply(alpha)
            if not feasible():
                return None
            log_q = predict(net, probe).double().log_softmax(-1)
            return float(
                torch.nn.functional.kl_div(log_q, reference, reduction="batchmean")
            )

        alpha = gate(evaluate)
        atoms[slot] = apply(alpha)
        trace.append(alpha)
        if index + 1 in PREFIXES and (index < 7 or schedule != CYCLIC):
            save(index + 1, cores.clone())
    if schedule == CYCLIC:
        save(8, cores.clone())
    return trace
