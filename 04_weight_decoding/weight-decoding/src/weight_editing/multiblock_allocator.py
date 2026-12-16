"""Development-only block selection and residual ridge edits with column keys."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


@dataclass(frozen=True)
class Block:
    """Store just the active basis, so the null projector need never be dense."""

    active: Tensor
    energy: float

    @property
    def slack(self) -> int:
        return self.active.size(0) - self.active.size(1)

    def project(self, keys: Tensor) -> Tensor:
        return keys - self.active @ (self.active.T @ keys)


def calibrate(anchors: Tensor, dev_keys: Tensor, threshold: float) -> Block:
    """Discard covariance eigenvalues at or below a fraction of the maximum."""
    if not 0 <= threshold < 1 or anchors.ndim != 2 or dev_keys.ndim != 2:
        raise ValueError("Expected two column matrices and a threshold in [0, 1)")
    if anchors.size(0) != dev_keys.size(0) or not anchors.numel():
        raise ValueError("Anchor and dev feature dimensions must match")
    u, s, _ = torch.linalg.svd(anchors, full_matrices=False)
    floor = max(anchors.shape) * torch.finfo(s.dtype).eps
    active = u[:, s > s[0] * max(floor, threshold**0.5)]
    projected = Block(active, 0).project(dev_keys)
    return Block(active, projected.square().sum().item())


def allocate(blocks: Mapping[int, Block], count: int) -> list[int]:
    """Rank by projected energy times free dimension fraction, then run in order."""
    if count not in (1, 2, 4, 8) or count > len(blocks):
        raise ValueError("Choose 1, 2, 4 or 8 available blocks")

    def priority(index: int) -> tuple[float, int]:
        block = blocks[index]
        return -block.energy * block.slack / block.active.size(0), index

    return sorted(sorted(blocks, key=priority)[:count])


def solve(block: Block, keys: Tensor, residual: Tensor, ridge: float) -> Tensor:
    """Solve the projected least squares problem with an edit-sized Gram."""
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected positive finite ridge")
    projected = block.project(keys)
    gram = projected.T @ projected
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, residual.T).T @ projected.T


def sequential(
    blocks: Sequence[Block], keys: Sequence[Tensor], target: Tensor, ridge: float
) -> list[Tensor]:
    """Fit additive residuals with fixed keys. For live keys use solve at each hook."""
    residual = target
    updates = []
    for block, key in zip(blocks, keys, strict=True):
        update = solve(block, key, residual, ridge)
        updates.append(update)
        residual = residual - update @ key
    return updates
