"""Fit low-width SwiGLU splits using a live residual and a protected readout."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import ClusterVertexChampionField
from torch import Tensor

from .gauss_seidel_multisweep_contract import (
    enforce_zero_edit_identity_guard,
    run_gauss_seidel_s1_sweeps,
    select_best_of_k_on_disjoint_p_select,
)

Schedule = Literal["parallel", "single", "greedy", "four", "fused"]


def targets(
    prompts: Sequence[str],
    donors: Tensor,
    labels: Tensor,
    folds: Sequence[int],
    clusters: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Frozen donors never see any fit fold during training."""
    scores = (
        donors.log_softmax(-1)
        .gather(2, labels[:, None, None].expand(-1, donors.size(1), 1))
        .squeeze(2)
    )
    field = ClusterVertexChampionField.fit(prompts, scores, folds, k=clusters)
    return field.target(prompts, donors), donors.mean(1), field.champions


def signed_basis(cov: Tensor) -> Tensor:
    _, vectors = torch.linalg.eigh(cov)
    pivots = vectors.abs().argmax(0, keepdim=True)
    signed: Tensor = vectors * vectors.gather(0, pivots).sign()
    return signed


def split_reads(up: Tensor, neighbor: Tensor) -> tuple[Tensor, Tensor]:
    offset = 0.04 * neighbor
    return up + offset, up - offset


def leverage(wires: Tensor, residual: Tensor) -> Tensor:
    """Squared cross-moment between normalized live features and error."""
    x = torch.nn.functional.normalize(wires.double(), dim=-2)
    return (x.mT @ residual.double()).square().sum((-2, -1))


@dataclass(frozen=True)
class Trace:
    prediction: Tensor
    wires: Tensor
    validation: float


@dataclass(frozen=True)
class FusedGaussSeidelOBSCompiler:
    eps_zero: float = 1e-12
    damping: float = 0.15

    def polish(
        self,
        x: Tensor,
        g: Tensor,
        error: Tensor,
        readout: Tensor,
        *,
        cold: bool = False,
    ) -> Tensor:
        """Solve in QR coordinates before converting back to residual wires.

        readout has one row per observed logit. Its transpose is Q R. Thus
        a row change d in canonical coordinates changes the logits by d R.
        """
        if self.damping <= 0 or not len(g) or not torch.isfinite(error).all():
            raise ValueError("Invalid polish")
        if error.abs().max() <= self.eps_zero:
            return x.new_zeros((x.size(1), readout.size(1)))
        q, r = torch.linalg.qr(readout.double().T, mode="reduced")
        signs = r.diagonal().sign()
        if r.diagonal().abs().min() <= torch.finfo(r.dtype).eps * r.norm():
            raise ValueError("Rank deficient readout")
        q, r = q * signs, r * signs[:, None]
        desired = torch.linalg.solve_triangular(r.T, error.double().T, upper=False).T
        a, b = x.double(), g.double()
        if cold:
            unregularized: Tensor = (torch.linalg.lstsq(a, desired).solution @ q.T).to(
                x
            )
            return unregularized
        # Protect the entire sampled general subspace, up to numerical rank.
        cov = b.T @ b
        basis = signed_basis(cov)
        keep = (b @ basis).norm(dim=0) <= 1e-8 * b.norm().clamp_min(1e-12)
        u = basis[:, keep]
        if not u.size(1):
            raise ValueError("No free directions")
        design = a @ u
        h = design.T @ design
        h.diagonal().add_(self.damping * h.diagonal().mean().clamp_min(1e-12))
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
        beta = inverse @ (design.T @ desired)
        # Block OBS: round one group, compensate the free group under H.
        n = len(beta) // 2
        if n:
            offset = beta[:n].to(torch.bfloat16).double() - beta[:n]
            beta = beta + inverse[:, :n] @ torch.linalg.solve(inverse[:n, :n], offset)
        updated: Tensor = (u @ beta @ q.T).to(x)
        return updated

    def compile(
        self,
        base: Tensor,
        delta: Tensor,
        readout: Tensor,
        blocks: Sequence[int],
        trace: Callable[[Tensor], Trace],
        fit: Sequence[str],
        select: Sequence[str],
        schedule: Schedule = "fused",
        *,
        cold: bool = False,
    ) -> Tensor:
        """Compare four equal budgets of block proposals and network traces."""
        if (
            not blocks
            or len(set(blocks)) != len(blocks)
            or set(fit) & set(select)
            or not fit
            or not select
        ):
            raise ValueError("Invalid blocks or panels")
        if schedule not in ("parallel", "single", "greedy", "four", "fused"):
            raise ValueError("Unknown schedule")

        def solve() -> Tensor:
            initial = trace(base)
            current = initial
            n = len(blocks)
            candidates: list[tuple[Tensor, float]] = []
            target = initial.prediction + delta

            def propose(state: Tensor, index: int, obs: Trace, rate: float) -> Tensor:
                layer = blocks[index]
                features = obs.wires[layer]
                size = len(delta)
                change = self.polish(
                    features[:size],
                    features[size:],
                    target - obs.prediction,
                    readout,
                    cold=cold,
                )
                updated = state.clone()
                updated[layer] += rate * change
                return updated

            if schedule == "greedy":
                state = base
                for index in range(n):
                    choices = []
                    for rate in (0.5, 1.0, 1.5, 2.0):
                        child = propose(state, index, current, rate / n)
                        choices.append((child, trace(child)))
                    state, current = max(choices, key=lambda item: item[1].validation)
                return state

            # For the one-pass controls, three shadow passes consume the same
            # proposal budget. Their outputs cannot change the first pass.
            count = 0

            def predict(state: Tensor) -> Tensor:
                nonlocal current, count
                if state is not base:
                    current = trace(state)
                    count += 1
                    if count % n == 0:
                        candidates.append((state, current.validation))
                return current.prediction

            def step(state: Tensor, index: int, error: Tensor) -> Tensor:
                if schedule in ("single", "parallel") and index == 0:
                    state = base
                    obs = initial
                else:
                    obs = current
                return propose(
                    state, index, initial if schedule == "parallel" else obs, 1.0 / n
                )

            final = run_gauss_seidel_s1_sweeps(
                base,
                delta,
                num_blocks=n,
                predict=predict,
                update_block=step,
                active_block_bytes=lambda s, i: (
                    8 * s.numel() * s.element_size() + initial.wires.numel() * 32
                ),
                num_sweeps=4,
            )
            if schedule in ("single", "parallel"):
                return candidates[0][0]
            if schedule == "four":
                return final

            def emit(value: Tensor) -> Callable[[], Tensor]:
                return lambda: value

            scores = {id(value): score for value, score in candidates}
            return select_best_of_k_on_disjoint_p_select(
                fit,
                select,
                base,
                delta,
                [emit(value) for value, _ in candidates],
                lambda value, ids: scores[id(value)],
            )

        return enforce_zero_edit_identity_guard(base, delta, solve, self.eps_zero)
