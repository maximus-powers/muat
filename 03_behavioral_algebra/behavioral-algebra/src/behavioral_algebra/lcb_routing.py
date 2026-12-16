"""Prompt-only assignment followed by paired development gain tests."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from zlib import crc32

import torch
from torch import Tensor
from torch.nn.functional import normalize


def _counts(prompts: Sequence[str], width: int) -> Tensor:
    if not prompts or isinstance(prompts, str):
        raise ValueError("Supply a batch of prompts")
    rows = torch.zeros((len(prompts), width), dtype=torch.float64)
    for i, prompt in enumerate(prompts):
        if not isinstance(prompt, str) or not prompt.strip():
            raise TypeError("Each query must be a nonempty string")
        raw = b" " + prompt.lower().encode() + b" "
        grams = Counter(crc32(raw[j : j + 3]) % width for j in range(len(raw) - 2))
        rows[i, list(grams)] = torch.tensor(list(grams.values()), dtype=rows.dtype)
    return rows.log1p()


@dataclass(frozen=True)
class PromptClusters:
    idf: Tensor
    centers: Tensor

    def assign(self, prompts: Sequence[str]) -> Tensor:
        x = normalize(_counts(prompts, len(self.idf)) * self.idf)
        return (x @ self.centers.T).argmax(1)


def fit_prompt_clusters(
    prompts: Sequence[str], k: int, *, width: int = 4096
) -> PromptClusters:
    """Spherical k-means over hashed UTF-8 trigrams. Fit IDF on this panel only."""
    if not 1 <= k <= len(prompts) or width < 2:
        raise ValueError("Invalid cluster count or feature width")
    counts = _counts(prompts, width)
    idf = 1 + ((len(prompts) + 1) / ((counts > 0).double().sum(0) + 1)).log()
    x = normalize(counts * idf)
    seeds = [0]
    for _ in range(1, k):
        similarities = (x @ x[seeds].T).amax(1)
        if similarities.min() >= 1 - 1e-12:
            raise ValueError("Too few distinct representations")
        seeds.append(int(similarities.argmin()))
    centers = x[seeds]
    for _ in range(80):
        cluster = (x @ centers.T).argmax(1)
        if len(set(cluster.tolist())) != k:
            raise ValueError("Empty cluster")
        update = normalize(torch.stack([x[cluster == c].mean(0) for c in range(k)]))
        if torch.equal(update, centers):
            break
        centers = update
    return PromptClusters(idf, centers)


@dataclass(frozen=True)
class LCBRouter:
    clusters: PromptClusters
    default: int
    bounds: Tensor

    @property
    def winners(self) -> Tensor:
        gain, challenger = self.bounds.max(1)
        return torch.where(gain > 0, challenger, self.default)

    def route(self, unlabeled_queries: Sequence[str]) -> Tensor:
        """Return one specialist index per prompt. No labels or metadata enter."""
        return self.winners[self.clusters.assign(unlabeled_queries)]


def fit_lcb_router(
    prompts: Sequence[str],
    scores: Tensor,
    *,
    k: int,
    z: float,
    admitted: Tensor | None = None,
) -> LCBRouter:
    """Use higher-is-better paired scores (items, specialists) from screen and probe.

    Admit all by default. The optional boolean mask has shape (specialists,).
    z >= 1 makes one isolated win insufficient. Singleton cells always abstain.
    """
    if (
        scores.ndim != 2
        or scores.size(0) != len(prompts)
        or scores.size(1) < 2
        or not scores.isfinite().all()
        or not isfinite(z)
        or z < 1
    ):
        raise ValueError("Expected aligned finite scores and z >= 1")
    scores = scores.detach().cpu().double()
    allowed = (
        torch.ones(scores.size(1), dtype=torch.bool)
        if admitted is None
        else admitted.cpu()
    )
    if (
        allowed.shape != (scores.size(1),)
        or allowed.dtype != torch.bool
        or not allowed.any()
    ):
        raise ValueError("Expected at least one admitted specialist")
    default = int(scores.mean(0).masked_fill(~allowed, -torch.inf).argmax())
    clusters = fit_prompt_clusters(prompts, k)
    assignment = clusters.assign(prompts)
    bounds = torch.full((k, scores.size(1)), -torch.inf, dtype=scores.dtype)
    for c in range(k):
        group = scores[assignment == c]
        if len(group) < 2:
            continue
        gain = group - group[:, default, None]
        se = gain.std(0, correction=1) / len(group) ** 0.5
        lower = gain.mean(0) - z * se
        lower[(gain != 0).sum(0) <= 1] = lower[(gain != 0).sum(0) <= 1].clamp_max(0)
        bounds[c, allowed] = lower[allowed]
    bounds[:, default] = -torch.inf
    return LCBRouter(clusters, default, bounds)
