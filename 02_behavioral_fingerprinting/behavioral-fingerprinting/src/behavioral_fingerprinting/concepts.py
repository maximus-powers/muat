"""Output-order invariant concept responses."""

import math

import torch

FEATURE_NAMES = (
    "max_logit",
    "centered_max_logit",
    "top1_top2_margin",
    "max_prob",
    "neg_entropy",
    "centered_energy",
    "mean_prob_peak",
    "neg_bar_entropy",
)
N_RAW = len(FEATURE_NAMES)
SUMMARY_NAMES = ("top_half_mean", "bottom_half_mean", "half_gap", "mean", "std")


def _entropy_gap(p: torch.Tensor, log_k: float) -> torch.Tensor:
    return log_k + (p * p.clamp_min(1e-12).log()).sum(dim=-1)


def raw_concept_features(
    logits: torch.Tensor, n_concepts: int = 100, per_class: int = 4
) -> torch.Tensor:
    """Eight per-concept statistics invariant to any reordering of outputs.

    Statistics are accumulated in float64 so that reordering outputs, which
    only changes summation order, leaves the stored float32 values unchanged.
    """
    if logits.ndim != 2 or logits.size(0) != n_concepts * per_class:
        raise ValueError("Expected logits shaped [n_concepts * per_class, K]")
    if logits.size(1) < 2 or not logits.isfinite().all():
        raise ValueError("Expected finite logits with at least two outputs")
    z = logits.double().reshape(n_concepts, per_class, -1)
    p = torch.softmax(z, dim=-1)
    log_k = math.log(z.size(-1))
    top = z.max(dim=-1).values
    center = z.mean(dim=-1)
    top2 = z.topk(2, dim=-1).values
    p_bar = p.mean(dim=1)
    features = [
        top.mean(dim=-1),
        (top - center).mean(dim=-1),
        (top2[..., 0] - top2[..., 1]).mean(dim=-1),
        p.max(dim=-1).values.mean(dim=-1),
        _entropy_gap(p, log_k).mean(dim=-1),
        (torch.logsumexp(z, dim=-1) - center).mean(dim=-1),
        p_bar.max(dim=-1).values,
        _entropy_gap(p_bar, log_k),
    ]
    return torch.stack(features, dim=-1)


def concept_fingerprint(
    logits: torch.Tensor, n_concepts: int = 100, per_class: int = 4
) -> torch.Tensor:
    """Return [n_concepts, 16]: raw statistics plus a per-checkpoint z-score.

    Across-concept z-scores preserve output-column permutation invariance.
    Nonlinear statistics can still depend on logit temperature.
    """
    raw = raw_concept_features(logits, n_concepts, per_class)
    mean = raw.mean(dim=0, keepdim=True)
    std = raw.std(dim=0, unbiased=False, keepdim=True)
    return torch.cat([raw, (raw - mean) / (std + 1e-6)], dim=-1).float()


def accuracy_summary_features(fingerprints: torch.Tensor) -> torch.Tensor:
    """Summarise [N, C, 16] fingerprints as [N, 40] capability features.

    Every statistic is computed from values sorted across concepts, so the
    result does not depend on which concept index holds which response.
    """
    if fingerprints.ndim != 3 or fingerprints.size(-1) < N_RAW:
        raise ValueError("Expected fingerprints shaped [N, concepts, 16]")
    raw = fingerprints[..., :N_RAW].double()
    ordered = raw.sort(dim=1, descending=True).values
    half = ordered.size(1) // 2
    if half < 1:
        raise ValueError("Need at least two concepts")
    top = ordered[:, :half].mean(dim=1)
    bottom = ordered[:, half:].mean(dim=1)
    mean = ordered.mean(dim=1)
    std = ordered.std(dim=1, unbiased=False)
    stats = torch.stack([top, bottom, top - bottom, mean, std], dim=-1)
    return stats.flatten(1).float()
