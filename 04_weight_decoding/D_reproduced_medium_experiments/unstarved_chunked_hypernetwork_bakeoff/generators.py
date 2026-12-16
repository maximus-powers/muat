"""Factorized updates to a dense learned prior independent of every teacher."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from trunk import WIDTHS, C, D, L, N, V, Weights, initial, layer

Z = 64
RANK = 8


def graph() -> Tensor:
    # Attention projections meet at O, then fan out into gate and up.
    a = torch.eye(N * L)
    for i in range(L):
        offsets = [i * N + sum(WIDTHS[:j]) for j in range(8)]
        for src, dst in ((0, 3), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)):
            a[offsets[dst] : offsets[dst + 1], offsets[src] : offsets[src + 1]] = 1
        if i:
            a[i * N : i * N + 12, i * N - 11 : i * N] = 1
    a = a + a.T
    return a / a.sum(1, keepdim=True)


class PerceiverChunkedHypernet(nn.Module):
    embedding: Tensor
    edges: Tensor

    def __init__(self, lexical: bool = False, device: str = "cuda") -> None:
        super().__init__()
        prior = initial(1001, device)
        self.blocks = nn.Parameter(prior.blocks)
        self.scales = nn.Parameter(prior.scales)
        self.register_buffer("embedding", prior.embedding)
        self.depth = nn.Parameter(torch.randn(L, 1, Z) * 0.15)
        self.kind = nn.Parameter(torch.randn(7, Z) * 0.15)
        self.chunk = nn.Parameter(torch.randn(11, Z) * 0.15)
        self.encode = nn.Sequential(
            nn.Linear(V * 2, Z), nn.GELU(), nn.Linear(Z, Z), nn.LayerNorm(Z)
        )
        self.norm = nn.LayerNorm(Z)
        self.transform = nn.Linear(Z, Z)
        self.emit = nn.Sequential(
            nn.Linear(Z, Z * 2), nn.SiLU(), nn.Linear(Z * 2, (D + C) * RANK)
        )
        self.scale_head = nn.Linear(Z, D * 2)
        self.last = nn.Linear(Z, D)
        self.lex = nn.Linear(Z, (D + V) * 4) if lexical else None
        self.register_buffer("edges", graph())

    def tokens(self, p: Tensor, y: Tensor) -> Tensor:
        return self.encode(  # type: ignore[no-any-return]
            torch.cat(
                [F.one_hot(p, V).float(), y - y.mean(-1, keepdim=True)], -1
            ).flatten(0, 1)
        )

    def queries(self) -> Tensor:
        return self.depth + torch.cat(
            [self.chunk[:n] + self.kind[j] for j, n in enumerate(WIDTHS)]
        )

    def factors(self, q: Tensor) -> tuple[Tensor, Tensor]:
        raw = self.emit(q)
        a, b = raw.split((C * RANK, D * RANK), -1)
        delta = a.unflatten(-1, (C, RANK)) @ b.unflatten(-1, (RANK, D))
        return 0.012 * delta, 0.1 * self.scale_head(q.mean(-2)).unflatten(-1, (2, D))

    def attend(self, q: Tensor, z: Tensor) -> Tensor:
        return F.scaled_dot_product_attention(
            q.reshape(1, -1, Z), z[None], z[None]
        ).view_as(q)

    def generate(
        self, q: Tensor, z: Tensor, p: Tensor, e: Tensor
    ) -> tuple[Tensor, Tensor]:
        return self.factors(self.norm(q + self.transform(self.attend(q, z))))

    def forward(self, p: Tensor, y: Tensor) -> Weights:
        z = self.tokens(p, y)
        e = self.embedding
        if self.lex is not None:
            a, b = self.lex(z.mean(0)).split([V * 4, D * 4])
            e = e + 0.01 * (a.view(V, 4) @ b.view(4, D))
        delta, ds = self.generate(self.queries(), z, p, e)
        return Weights(
            self.blocks + delta,
            self.scales
            + torch.cat((ds.flatten(0, 1), 0.1 * self.last(z.mean(0, keepdim=True)))),
            e,
        )


class GraphTokenHypernet(PerceiverChunkedHypernet):
    def generate(
        self, q: Tensor, z: Tensor, p: Tensor, e: Tensor
    ) -> tuple[Tensor, Tensor]:
        messages = (self.edges @ q.flatten(0, 1)).view_as(q)
        return self.factors(self.norm(q + self.transform(messages + self.attend(q, z))))


class AutoregressiveDepthHypernet(PerceiverChunkedHypernet):
    def generate(
        self, q: Tensor, z: Tensor, p: Tensor, e: Tensor
    ) -> tuple[Tensor, Tensor]:
        x = e[p[:1, :12]]
        deltas, scales = [], []
        for i in range(L):
            live = x.mean((0, 1)).view(-1, Z).mean(0)
            qi = q[i] + F.layer_norm(live, (Z,)) * 0.1
            dw, ds = self.factors(self.norm(qi + self.transform(self.attend(qi, z))))
            deltas.append(dw)
            scales.append(ds)
            if i + 1 < L:
                x = layer(x, self.blocks[i] + dw, self.scales[2 * i : 2 * i + 2] + ds)
        return torch.stack(deltas), torch.stack(scales)


ARMS = {
    cls.__name__: cls
    for cls in (
        PerceiverChunkedHypernet,
        AutoregressiveDepthHypernet,
        GraphTokenHypernet,
    )
}


def polish(h: Tensor, y: Tensor, e: Tensor) -> Tensor:
    # Tikhonov correction to the final logits with a frozen trunk.
    x = h.flatten(0, 1).float()
    residual = y.flatten(0, 1) - x @ e.T
    return (  # type: ignore[no-any-return]
        e
        + torch.linalg.solve(
            x @ x.T + 512 * torch.eye(len(x), device=x.device), residual
        ).T
        @ x
    )
