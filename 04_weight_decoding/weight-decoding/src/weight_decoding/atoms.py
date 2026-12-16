"""Rank-channel equivariant features in the receiver's fixed basis."""

import torch
from torch import Tensor, nn

from .types import RefinementBlock


class WeightAtomEncoder(nn.Module):
    def __init__(self, stream_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(2 * stream_dim + 1, hidden_dim)

    def atom_features(self, block: RefinementBlock) -> Tensor:
        """Canonicalize each paired sign using its largest absolute coordinate."""
        pair = torch.cat((block.read, block.write.transpose(-2, -1)), dim=-1)
        pivot = pair.gather(-1, pair.abs().argmax(-1, keepdim=True))
        canonical = torch.where(pivot < 0, -pair, pair)
        gate = block.alpha[..., None, None].expand_as(pivot)
        return torch.cat((canonical, gate), dim=-1)

    def forward(self, block: RefinementBlock) -> Tensor:
        return self.projection.forward(self.atom_features(block)).tanh().mean(-2)
