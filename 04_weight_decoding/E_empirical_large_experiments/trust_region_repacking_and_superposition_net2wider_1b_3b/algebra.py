"""Net2Wider in sum/difference coordinates."""

from __future__ import annotations

from torch import Tensor
from torch.nn import functional as F


def perturb(columns: Tensor) -> Tensor:
    # Columns are stored transposed.
    unit = F.normalize(columns, dim=-1)
    axis = F.one_hot(columns.abs().argmin(-1), columns.shape[-1]).to(columns)
    direction = F.normalize(axis - (axis * unit).sum(-1, keepdim=True) * unit, dim=-1)
    result: Tensor = direction * columns.norm(dim=-1, keepdim=True) * 0.02
    return result


def coordinates(
    first: Tensor, second: Tensor, split: Tensor, cold: Tensor
) -> tuple[Tensor, Tensor]:
    difference = first - second
    return first - difference * (0.5 * split), difference * split + second * cold


def allocation(order: list[int], name: str) -> list[int]:
    if sorted(order) != list(range(24)):
        raise ValueError("Ranking")
    if name == "Uniform-Net2Wider":
        return [64] * 24
    targets = (
        order[-6:]
        if name == "LowestLoad-Net2Wider"
        else order[:6]
        if name in ("Superposition-Net2Wider", "ColdZero-Widening")
        else []
    )
    return [256 if i in targets else 0 for i in range(24)]
