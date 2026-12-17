"""Compile two-continuation log probabilities into ordinary attention weights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import ClusterVertexChampionField
from torch import Tensor

from .gauss_seidel_multisweep_contract import (
    run_gauss_seidel_s1_sweeps,
    select_best_of_k_on_disjoint_p_select,
)

Weights = tuple[Tensor, ...]


def orient(vectors: Tensor) -> Tensor:
    """Orient each column by its first largest absolute coordinate."""
    if vectors.ndim != 2 or not vectors.numel() or not vectors.isfinite().all():
        raise ValueError("Invalid directions")
    pivot = vectors.gather(0, vectors.abs().argmax(0, keepdim=True))
    return vectors * torch.where(pivot < 0, -1, 1)


def vertex(
    core: Sequence[str],
    labels: Tensor,
    prompts: Sequence[str],
    donors: Tensor,
    giant: Tensor,
    readout: Tensor,
    k: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fit on untouched core folds, then project onto an oriented receiver ray."""
    n = len(core)
    if donors.shape[0] != len(prompts) + n or labels.shape != (n,) or len(prompts) == 0:
        raise ValueError("Panel mismatch")
    oof = donors[:n].log_softmax(-1)[torch.arange(n), :, labels]
    field = ClusterVertexChampionField.fit(core, oof, list(range(n)), k=k)
    # A rank-one cone preserves the dominant output direction. Orient it
    # by its largest coordinate so sign flips cannot reverse feasibility.
    _, vectors = torch.linalg.eigh(readout.double() @ readout.double().T)
    rays = orient(vectors[:, -1:])
    target = field.target(prompts, donors[n:], delta=giant, rays=rays)
    return target, field.champions, rays


def obs_step(
    x: Tensor,
    guard: Tensor,
    residual: Tensor,
    eos: Tensor,
    *,
    damping: float,
    protect: int,
    penalty: float,
) -> Tensor:
    """Damped inverse-curvature update in the guard complement with EOS shrinkage."""
    if (
        damping <= 0
        or penalty < 0
        or not 0 <= protect < min(guard.shape)
        or not len(x)
        or x.size(1) != guard.size(1)
        or len(x) != len(residual)
        or eos.numel() != residual.size(1)
        or not eos.norm() > 0
    ):
        raise ValueError("Incompatible guard or solve parameters")
    g = guard.double().T @ guard.double() / len(guard)
    values, basis = torch.linalg.eigh(g)
    active = len(g) - protect
    basis = orient(basis[:, :active])
    h = values[:active].clamp_min(0) + damping * g.diagonal().mean().clamp_min(1e-10)
    keys = x.double() @ basis
    inverse = keys.T / h[:, None]
    coeff = torch.linalg.solve(
        keys @ inverse
        + len(x) * torch.eye(len(x), device=x.device, dtype=torch.float64),
        residual.double(),
    )
    delta: Tensor = coeff.T @ inverse.T @ basis.T
    stop = eos.double().reshape(-1) / eos.double().norm()
    delta -= penalty / (1 + penalty) * torch.outer(stop, stop @ delta)
    if not delta.isfinite().all():
        raise ValueError("Invalid update")
    return delta.to(x)


@dataclass(frozen=True)
class Observation:
    logits: Tensor
    features: Weights
    pullback: Tensor


def compile_blocks(
    base: Weights,
    fit: Sequence[str],
    selection: Sequence[str],
    target: Tensor,
    observe: Callable[[Weights], Observation],
    score: Callable[[Weights, tuple[str, ...]], float],
    eos: Tensor,
    *,
    steps: Sequence[float],
    protect: int,
    damping: float,
    penalty: float,
    sweeps: int = 4,
) -> Weights:
    """Reobserve both the inputs and the local output map after every block."""
    if (
        len(steps) != 4
        or sweeps != 4
        or len(base) < 2
        or any(not 0 < s <= 1 for s in steps)
    ):
        raise ValueError("Expected four rollouts and four multi-block sweeps")
    initial = observe(base)
    delta = target - initial.logits

    def rollout(step: float) -> Weights:
        current = initial

        def predict(weights: Weights) -> Tensor:
            nonlocal current
            current = observe(weights)
            return current.logits

        def update(weights: Weights, i: int, r: Tensor) -> Weights:
            x = current.features[i]
            # Restrict each solve to the highest-energy fit coordinates.
            energy = x[: len(fit)].square().mean(0)
            indices = energy.argsort(descending=True, stable=True)[:256]
            reduced = x[:, indices]
            residual = torch.bmm(r.unsqueeze(1), current.pullback).squeeze(1)
            change = obs_step(
                reduced[: len(fit)],
                reduced[len(fit) :],
                residual,
                eos,
                damping=damping,
                protect=protect,
                penalty=penalty,
            )
            w = weights[i].clone()
            w[:, indices] = (w[:, indices].float() + step * change).to(w)
            return (*weights[:i], w, *weights[i + 1 :])

        return run_gauss_seidel_s1_sweeps(
            base,
            delta,
            num_blocks=len(base),
            predict=predict,
            update_block=update,
            active_block_bytes=lambda w, i: 1024**3 + 8 * w[i].numel(),
            num_sweeps=sweeps,
        )

    def candidate(step: float) -> Callable[[], Weights]:
        return lambda: rollout(step)

    return select_best_of_k_on_disjoint_p_select(
        fit, selection, base, delta, [candidate(s) for s in steps], score
    )


def merge(deltas: Tensor, method: str, seed: int) -> Tensor:
    """Merge homologous block task vectors, keeping the embedding fixed."""
    if deltas.ndim != 3 or len(deltas) < 2 or not deltas.isfinite().all():
        raise ValueError("Expected finite donor matrices")
    if method == "arithmetic":
        return deltas.mean(0)
    if method == "stock":
        flat = deltas.flatten(1)
        flat = torch.nn.functional.normalize(flat, dim=1)
        n = len(flat)
        gram = flat @ flat.T
        c = ((gram.sum() - gram.trace()) / (n * (n - 1))).clamp_min(0)
        return deltas.mean(0) * (n * c / (1 + (n - 1) * c))
    if method == "ties":
        flat = deltas.flatten(1)
        top = flat.abs().topk(max(1, flat.size(1) // 5), dim=1).indices
        kept = (
            torch.zeros_like(flat).scatter_(1, top, flat.gather(1, top)).view_as(deltas)
        )
    elif method in ("dare", "della"):
        rng = torch.Generator(device=deltas.device).manual_seed(seed)
        u = torch.rand(deltas.shape, generator=rng, device=deltas.device)
        probability: Tensor | float = 0.5
        if method == "della":
            rank = deltas.abs().argsort(-1).argsort(-1)
            probability = 0.2 + 0.6 * rank.float() / max(1, deltas.size(-1) - 1)
        kept = deltas * (u < probability) / probability
        if method == "dare":
            return kept.mean(0)
    else:
        raise ValueError(method)
    agree = (kept.sign() == kept.sum(0).sign()) & (kept != 0)
    return (kept * agree).sum(0) / agree.sum(0).clamp_min(1)
