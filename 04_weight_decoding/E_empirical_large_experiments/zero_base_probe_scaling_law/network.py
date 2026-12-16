"""A causal transformer with a shape-seeded frame for receivers."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from corpus import T, V


class Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, t, 3, d // 32, 32).permute(2, 0, 3, 1, 4)
        )
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(att.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)  # type: ignore[no-any-return]


class Transformer(nn.Module):
    def __init__(self, d: int, layers: int):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.3)
        self.blocks = nn.ModuleList([Block(d) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)

    def features(self, x: Tensor) -> Tensor:
        h = self.embed(x) + self.pos[: x.size(1)]
        mid = h
        for j, block in enumerate(self.blocks):
            h = block(h)
            if j == len(self.blocks) // 2 - 1:
                mid = h
        return torch.cat((F.layer_norm(mid, (mid.size(-1),)), self.norm(h)), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.features(x)
        return self.head(h.chunk(2, -1)[1])  # type: ignore[no-any-return]


def frame(shape: tuple[int, int], device: str = "cuda") -> Transformer:
    d, layers = shape
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(10000 * d + layers)
        m = Transformer(*shape)
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim == 2:
                    nn.init.orthogonal_(p, gain=d**0.5 if p is m.embed.weight else 1.0)
            m.head.weight.zero_()
        return m.to(device)
