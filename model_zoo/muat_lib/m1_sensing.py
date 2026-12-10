"""M1 Sensing: Keyed Behavioral Packets, Adaptive Probing, & ProbeX Weight Views.

Implements physically isolated prompt-packet sensing, canonical key ordering,
two-stage adaptive disagreement probing, and linear weight-probe views (ProbeX,
MVProbe Gram, DSProbe reference displacement).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SensingPacket:
    """Physically isolated behavioral sensing packet for an estimator arm."""

    prompt_indices: torch.Tensor
    canonical_keys: tuple[tuple[int, ...], ...]
    probs: torch.Tensor
    exact_queries_charged: int
    sampled_draws_charged: int


def canonical_key_order(keys: Sequence[Sequence[int]]) -> list[int]:
    """Return permutation indices sorting prompt keys lexicographically."""
    return sorted(range(len(keys)), key=lambda idx: tuple(keys[idx]))


def build_keyed_sensing_packet(
    probs_full: torch.Tensor,
    keys: Sequence[Sequence[int]],
    selected_indices: Sequence[int],
    sampled_draws_per_prompt: int = 0,
    generator: torch.Generator | None = None,
) -> SensingPacket:
    """Extract a physically restricted sensing packet sorted by canonical key.

    Restricted arms never receive unselected rows of ``probs_full``.
    """
    ordered_local = sorted(selected_indices, key=lambda idx: tuple(keys[idx]))
    idx_tensor = torch.tensor(ordered_local, dtype=torch.long, device=probs_full.device)
    sub_probs = probs_full.index_select(0, idx_tensor).clamp_min(1e-12)
    sub_probs = sub_probs / sub_probs.sum(dim=-1, keepdim=True)
    ordered_keys = tuple(tuple(int(v) for v in keys[i]) for i in ordered_local)

    if sampled_draws_per_prompt > 0:
        flat = sub_probs.reshape(-1, sub_probs.shape[-1])
        draws = torch.multinomial(
            flat,
            num_samples=sampled_draws_per_prompt,
            replacement=True,
            generator=generator,
        )
        counts = torch.zeros_like(flat)
        ones = torch.ones_like(draws, dtype=flat.dtype)
        counts.scatter_add_(1, draws, ones)
        est_probs = (counts / float(sampled_draws_per_prompt)).reshape_as(sub_probs)
        return SensingPacket(
            prompt_indices=idx_tensor,
            canonical_keys=ordered_keys,
            probs=est_probs,
            exact_queries_charged=0,
            sampled_draws_charged=int(len(ordered_local) * sampled_draws_per_prompt),
        )

    return SensingPacket(
        prompt_indices=idx_tensor,
        canonical_keys=ordered_keys,
        probs=sub_probs,
        exact_queries_charged=len(ordered_local),
        sampled_draws_charged=0,
    )


def centered_log_ratio(probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute centered log-ratio CLR(p) = log(p + eps) - mean(log(p + eps))."""
    log_p = torch.log(probs.clamp_min(eps))
    return log_p - log_p.mean(dim=-1, keepdim=True)


def select_adaptive_two_stage_indices(
    calibration_probs: torch.Tensor,
    stage1_budget: int = 16,
    stage2_budget: int = 16,
) -> list[int]:
    """Select stage-1 spread prompts + stage-2 high-variance calibration prompts.

    Uses only calibration-population response variance across teachers (no test
    or target oracle disclosure).
    """
    n_models, n_prompts, _ = calibration_probs.shape
    if n_models < 2:
        raise ValueError("Adaptive disagreement selection requires >= 2 teachers.")
    total = min(n_prompts, stage1_budget + stage2_budget)
    s1 = min(stage1_budget, total)
    stride_idx = [round(i * (n_prompts - 1) / max(s1 - 1, 1)) for i in range(s1)]
    chosen = list(dict.fromkeys(stride_idx))

    prompt_disp = calibration_probs.var(dim=0, unbiased=False).sum(dim=-1)
    ranked = torch.argsort(prompt_disp, descending=True).tolist()
    for idx in ranked:
        if len(chosen) >= total:
            break
        if int(idx) not in chosen:
            chosen.append(int(idx))
    return sorted(chosen)


def probex_right_probe_view(weight: torch.Tensor, probes_u: torch.Tensor) -> torch.Tensor:
    """Compute ProbeX linear right-probe readout Y = W @ U."""
    return weight @ probes_u


def mvprobe_gram_view(weight: torch.Tensor) -> torch.Tensor:
    """Compute MVProbe left-orthogonal-invariant Gram view W^T @ W."""
    return weight.transpose(-2, -1) @ weight


def dsprobe_displacement_view(
    weight: torch.Tensor,
    ref_weight: torch.Tensor,
    probes_u: torch.Tensor,
) -> torch.Tensor:
    """Compute DSProbe reference-anchored linear probe (W - W_ref) @ U."""
    return (weight - ref_weight) @ probes_u
