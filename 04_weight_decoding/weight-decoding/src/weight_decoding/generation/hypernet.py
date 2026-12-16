"""Chunk generation from behavioral tokens with no external base weights."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class GraphTokenHypernet(nn.Module):
    """Emit [batch, layer, chunk, row, column] weights from [batch, probe, feature].

    The dense prior is learned from scratch and shared across the batch.
    Nodes use layer-major order. By default connect neighboring layers at
    matching chunk positions and adjacent chunks within each layer. Supply
    a nonnegative adjacency matrix for architecture-specific dependencies.
    """

    edges: Tensor

    def __init__(
        self,
        features: int,
        *,
        layers: int,
        chunks: int,
        rows: int,
        columns: int,
        rank: int = 8,
        width: int = 64,
        adjacency: Tensor | None = None,
    ) -> None:
        super().__init__()
        if min(features, layers, chunks, rows, columns, rank, width) < 1:
            raise ValueError("All dimensions must be positive")
        n = layers * chunks
        if adjacency is None:
            ids = torch.arange(n)
            distance = (ids[:, None] // chunks - ids // chunks).abs() + (
                ids[:, None] % chunks - ids % chunks
            ).abs()
            adjacency = (distance <= 1).float()
        if (
            adjacency.shape != (n, n)
            or not adjacency.isfinite().all()
            or (adjacency < 0).any()
            or (adjacency.sum(1) <= 0).any()
        ):
            raise ValueError(
                "Each graph node requires finite nonnegative incoming mass"
            )
        self.prior = nn.Parameter(
            torch.randn(layers, chunks, rows, columns) / math.sqrt(columns)
        )
        edges = adjacency.detach().to(self.prior)
        self.register_buffer("edges", edges / edges.sum(1, keepdim=True))
        self.depth = nn.Parameter(torch.randn(layers, 1, width) * 0.15)
        self.chunk = nn.Parameter(torch.randn(chunks, width) * 0.15)
        self.encode = nn.Sequential(
            nn.Linear(features, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.mix = nn.Linear(width, width)
        self.emit = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, (rows + columns) * rank),
        )
        self.rank = rank

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 3 or not tokens.numel():
            raise ValueError("Expected a nonempty batch of probe tokens")
        z: Tensor = self.encode(tokens)
        query = (self.depth + self.chunk).flatten(0, 1)
        attended = F.scaled_dot_product_attention(query.expand(len(z), -1, -1), z, z)
        messages: Tensor = self.mix(self.edges @ query + attended)
        factors: Tensor = self.emit(query + messages)
        layers, chunks, rows, cols = self.prior.shape
        left = factors[..., : rows * self.rank].reshape(
            len(z), layers, chunks, rows, self.rank
        )
        right = factors[..., rows * self.rank :].reshape(
            len(z), layers, chunks, self.rank, cols
        )
        return self.prior + 0.012 * (left @ right)
