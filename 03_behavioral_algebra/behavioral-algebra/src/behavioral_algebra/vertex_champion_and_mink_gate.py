"""Min-K screening and one out-of-fold champion per prompt cluster."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .frontier_scale_cones import SuperpositionConeProjector
from .lcb_routing import PromptClusters, fit_prompt_clusters


@dataclass(frozen=True)
class CanaryDecision:
    gap: float
    quarantine: bool
    oren_exchangeability_p: float | None
    manifold_residual_z: float | None
    oren_holm_p: float | None
    residual_holm_p: float | None


def _lower_tail(values: Sequence[float], fraction: float) -> float:
    if not len(values) or any(not math.isfinite(v) or v > 0 for v in values):
        raise ValueError("Expected finite token log probabilities")
    count = max(1, math.floor(len(values) * fraction))
    return math.fsum(sorted(values)[:count]) / count


def mink_canary_quarantine_gate(
    verbatim_token_logprobs: Sequence[float],
    isomorphic_twin_token_logprobs: Sequence[float],
    k_frac: float = 0.20,
    threshold: float = 2.0,
    *,
    oren_exchangeability_p: float | None = None,
    manifold_residual_z: float | None = None,
) -> CanaryDecision:
    """Freeze the gap cutoff on clean controls before screening.

    Only the gap can quarantine. The two forensic tests use Holm adjustment
    with a one-sided normal residual tail and missing tests counted as p=1.
    """
    if not 0 < k_frac <= 1 or not 0 <= threshold < math.inf:
        raise ValueError("Invalid canary fraction or threshold")
    gap = _lower_tail(verbatim_token_logprobs, k_frac) - _lower_tail(
        isomorphic_twin_token_logprobs, k_frac
    )
    p, z = oren_exchangeability_p, manifold_residual_z
    if (p is not None and not 0 <= p <= 1) or (z is not None and not math.isfinite(z)):
        raise ValueError("Invalid forensic annotation")
    a = 1.0 if p is None else p
    b = 1.0 if z is None else 0.5 * math.erfc(z / math.sqrt(2))
    first = min(1.0, 2 * min(a, b))
    return CanaryDecision(
        gap,
        gap > threshold,
        p,
        z,
        None if p is None else max(first, a),
        None if z is None else max(first, b),
    )


def project_onto_receiver_superposition_cone(delta: Tensor, rays: Tensor) -> Tensor:
    """Project each behavioral row onto the cone spanned by columns of rays."""
    if (
        rays.ndim != 2
        or delta.ndim not in (1, 2)
        or not delta.numel()
        or rays.size(0) != delta.size(-1)
        or not delta.is_floating_point()
        or not torch.isfinite(rays).all()
        or not torch.isfinite(delta).all()
    ):
        raise ValueError("Expected finite, compatible deltas and receiver rays")
    if not rays.size(1):
        return torch.zeros_like(delta)
    # Solve in coefficient space so the identity scales with ray count.
    columns = rays.detach().cpu().double()
    cone = SuperpositionConeProjector(torch.eye(rays.size(1), dtype=torch.float64))
    rows = delta.detach().cpu().double().reshape(-1, rays.size(0))
    projected = torch.stack([columns @ cone.project(columns, row) for row in rows])
    return projected.to(delta).reshape_as(delta)


@dataclass(frozen=True)
class ClusterVertexChampionField:
    clusters: PromptClusters
    lower_bounds: Tensor

    @classmethod
    def fit(
        cls,
        prompts: Sequence[str],
        oof_scores: Tensor,
        fold_ids: Sequence[int],
        *,
        k: int,
        z: float = 1.96,
    ) -> ClusterVertexChampionField:
        """Fit using development prompts and higher-is-better out-of-fold scores.

        Each row must have been scored without training on its fold. Compute
        uncertainty across fold means so large folds cannot dominate a cell.
        """
        if (
            oof_scores.ndim != 2
            or len(prompts) != len(oof_scores)
            or len(prompts) != len(fold_ids)
            or any(type(f) is not int or f < 0 for f in fold_ids)
            or not oof_scores.size(1)
            or not torch.isfinite(oof_scores).all()
            or not 0 <= z < math.inf
        ):
            raise ValueError("Expected aligned finite scores and fold identifiers")
        clusters = fit_prompt_clusters(prompts, k)
        assignments = clusters.assign(prompts)
        scores = oof_scores.detach().cpu().double()
        folds = torch.tensor(fold_ids, dtype=torch.long)
        bounds = []
        for c in range(k):
            cell = assignments == c
            groups = sorted(set(folds[cell].tolist()))
            if len(groups) < 2:
                raise ValueError("Each cluster requires at least two folds")
            means = torch.stack([scores[cell & (folds == f)].mean(0) for f in groups])
            bounds.append(means.mean(0) - z * means.std(0) / math.sqrt(len(groups)))
        return cls(clusters, torch.stack(bounds))

    @property
    def champions(self) -> Tensor:
        return self.lower_bounds.argmax(1)

    def target(
        self,
        prompts: Sequence[str],
        donor_logits: Tensor,
        *,
        delta: Tensor | None = None,
        rays: Tensor | None = None,
    ) -> Tensor:
        """Gather one donor per prompt and optionally add a feasible residual."""
        if (
            donor_logits.ndim != 3
            or donor_logits.shape[:2] != (len(prompts), self.lower_bounds.size(1))
            or not donor_logits.is_floating_point()
            or not donor_logits.size(2)
            or not donor_logits.isfinite().all()
        ):
            raise ValueError("Expected prompt by donor by coordinate logits")
        winners = self.champions[self.clusters.assign(prompts)]
        vertex = donor_logits[torch.arange(len(prompts)), winners]
        if delta is None and rays is None:
            return vertex
        if delta is None or rays is None or delta.shape != vertex.shape:
            raise ValueError("Supply aligned residuals and receiver rays together")
        result: Tensor = vertex + project_onto_receiver_superposition_cone(
            delta, rays
        ).to(vertex)
        return result
