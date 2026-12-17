"""A bank of independent byte Transformers, stored as square chunks."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

D, HEADS, LAYERS = 128, 4, 4
CHUNKS = 5 + 13 * LAYERS


def initial(seeds: list[int], device: str, d: int = D) -> Tensor:
    def sample(seed: int) -> Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        w = torch.randn(
            512 // d + 1 + 13 * LAYERS, d, d, generator=gen, device=device
        ) / math.sqrt(d)
        w[256 // d] *= 0.35
        for block in w[512 // d + 1 :].split(13):
            block[3] *= 0.35
            block[10:] *= 0.2
        return w

    return torch.stack([sample(s) for s in seeds])


def norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def forward(w: Tensor, x: Tensor, trace: list[Tensor] | None = None) -> Tensor:
    b, n, t = x.shape
    d = w.size(-1)
    m = 256 // d
    emb = w[:, :m].flatten(1, 2)
    head = w[:, m + 1 : 2 * m + 1].flatten(1, 2)
    h = emb[torch.arange(b, device=x.device)[:, None, None], x] + w[:, m, None, :t]
    h = h.flatten(1, 2)
    if trace is not None:
        trace.append(h)
    for block in w[:, 2 * m + 1 :].split(13, dim=1):
        qkv = norm(h) @ block[:, :3].transpose(1, 2).flatten(2)
        q, k, v = (
            qkv.view(b * n, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = a.transpose(1, 2).reshape(b, n * t, d)
        h = h + out @ block[:, 3]
        gate, up = (norm(h) @ block[:, 4:10].transpose(1, 2).flatten(2)).chunk(
            2, dim=-1
        )
        act = F.silu(gate) * up
        h = h + act @ block[:, 10:].flatten(1, 2)
        if trace is not None:
            trace.extend([out, act, h])
    return (norm(h) @ head.transpose(1, 2)).view(b, n, t, 256)
