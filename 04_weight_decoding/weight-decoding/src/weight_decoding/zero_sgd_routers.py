"""Closed-form token routing. All probabilities retain the full partition sum."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
from torch import Tensor
from torch.nn.functional import normalize


class Route(NamedTuple):
    indices: Tensor
    probabilities: Tensor


class Router(Protocol):
    def route(self, hidden: Tensor, k: int) -> Route: ...


def _matrix(x: Tensor) -> None:
    if (
        x.ndim != 2
        or not x.numel()
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected finite feature rows")


def _validate(x: Tensor, width: int, k: int, count: int) -> None:
    _matrix(x)
    if x.size(1) != width or type(k) is not int or not 1 <= k <= count:
        raise ValueError("Invalid query width or number of experts")


def _means(x: Tensor, labels: Tensor) -> Tensor:
    _matrix(x)
    if (
        labels.shape != (len(x),)
        or labels.dtype != torch.long
        or labels.min() < 0
        or labels.max() >= len(x)
    ):
        raise ValueError("Expected one contiguous class index per row")
    counts = labels.bincount()
    if (counts == 0).any():
        raise ValueError("Missing class")
    return (
        x.new_zeros(len(counts), x.size(1)).index_add_(0, labels, x) / counts[:, None]
    )


@dataclass(frozen=True)
class LinearRouter:
    weight: Tensor
    bias: Tensor | None = None

    def logits(self, hidden: Tensor) -> Tensor:
        return torch.nn.functional.linear(hidden, self.weight, self.bias)

    def route(self, hidden: Tensor, k: int) -> Route:
        _validate(hidden, self.weight.size(1), k, len(self.weight))
        p, i = self.logits(hidden).softmax(-1).topk(k)
        return Route(i, p)


class CosinePromptGate(LinearRouter):
    @classmethod
    def fit(cls, hidden: Tensor, labels: Tensor) -> CosinePromptGate:
        centroids = _means(hidden, labels)
        if (centroids.norm(dim=1) == 0).any():
            raise ValueError("Zero centroid")
        return cls(normalize(centroids))

    def logits(self, hidden: Tensor) -> Tensor:
        return normalize(hidden) @ self.weight.T


class ShuffledCentroidRouter(CosinePromptGate):
    @classmethod
    def fit(
        cls, hidden: Tensor, labels: Tensor, *, seed: int = 0
    ) -> ShuffledCentroidRouter:
        weights = CosinePromptGate.fit(hidden, labels).weight
        if len(weights) < 2:
            raise ValueError("Need two or more experts to shuffle")
        order = torch.randperm(
            len(weights), generator=torch.Generator().manual_seed(seed)
        )
        shuffled = torch.empty_like(weights)
        shuffled[order] = weights[order.roll(1)]
        return cls(shuffled)


class ShrinkageMahalanobisLDARouter(LinearRouter):
    @classmethod
    def fit(
        cls, hidden: Tensor, labels: Tensor, *, ridge: float = 1e-8
    ) -> ShrinkageMahalanobisLDARouter:
        """Equal priors, pooled within-class covariance and Ledoit-Wolf shrinkage."""
        if not 0 < ridge < math.inf:
            raise ValueError("Expected positive regularization")
        means = _means(hidden.double(), labels)
        x = hidden.double() - means[labels]
        n, d = x.shape
        cov = x.T @ x / n
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        target = cov.diagonal().mean() * eye
        delta = (cov - target).square().sum()
        beta = (x.square().sum(1).square().mean() - cov.square().sum()) / n
        shrink = float((beta / delta).clamp(0, 1)) if delta > 0 else 0.0
        precision_means = torch.linalg.solve(
            cov.lerp(target, shrink) + ridge * eye, means.T
        ).T
        return cls(
            precision_means.to(hidden),
            (-0.5 * (precision_means * means).sum(1)).to(hidden),
        )


class RidgeMixtureTargetRouter(LinearRouter):
    @classmethod
    def fit(
        cls, hidden: Tensor, targets: Tensor, *, ridge: float = 1e-3
    ) -> RidgeMixtureTargetRouter:
        """Match per-expert vertex scores z*(x) with a bias-free ridge readout."""
        _matrix(hidden)
        _matrix(targets)
        if len(hidden) != len(targets) or not 0 < ridge < math.inf:
            raise ValueError("Expected paired targets and positive regularization")
        x, y = hidden.double(), targets.double()
        n, d = x.shape
        penalty = ridge * torch.eye(min(n, d), device=x.device, dtype=x.dtype)
        if n < d:
            w = x.T @ torch.linalg.solve(x @ x.T + penalty, y)
        else:
            w = torch.linalg.solve(x.T @ x + penalty, x.T @ y)
        return cls(w.T.to(hidden))


@dataclass(frozen=True)
class PEERProductKeyRouter:
    """Two M-key tables give M squared experts, indexed as left*M + right.

    At fixed k the lookup scores 2M keys and at most k squared pairs.
    The joint softmax factors exactly because pair logits add.
    """

    left: Tensor
    right: Tensor

    def __post_init__(self) -> None:
        _matrix(self.left)
        _matrix(self.right)
        if len(self.left) != len(self.right):
            raise ValueError("Expected equally sized sub-key tables")

    @classmethod
    def fit(cls, hidden: Tensor, labels: Tensor) -> PEERProductKeyRouter:
        _matrix(hidden)
        if (
            hidden.size(1) < 2
            or labels.shape != (len(hidden),)
            or labels.dtype != torch.long
            or labels.min() < 0
        ):
            raise ValueError("Invalid product-key training panel")
        m = math.isqrt(int(labels.max()) + 1)
        if m * m != len(set(labels.tolist())) or m * m != int(labels.max()) + 1:
            raise ValueError("Expected a complete square grid")
        a, b = hidden.chunk(2, dim=1)
        return cls(_means(a, labels // m), _means(b, labels % m))

    def route(self, hidden: Tensor, k: int) -> Route:
        m = len(self.left)
        d = self.left.size(1)
        _validate(hidden, d + self.right.size(1), k, m * m)
        a, i = (hidden[:, :d] @ self.left.T).log_softmax(-1).topk(min(k, m))
        b, j = (hidden[:, d:] @ self.right.T).log_softmax(-1).topk(min(k, m))
        scores, order = (a[:, :, None] + b[:, None, :]).flatten(1).topk(k)
        ids = (i[:, :, None] * m + j[:, None, :]).flatten(1)
        return Route(ids.gather(1, order), scores.exp())
