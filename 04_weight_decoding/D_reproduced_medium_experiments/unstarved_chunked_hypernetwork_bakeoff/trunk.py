"""Functional Llama blocks. Each contiguous 128-column slice is a chunk."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from weight_decoding.rematerialized_sharding import Node, run_graph

D, L, C, V, H = 512, 4, 128, 128, 8
WIDTHS = (4, 4, 4, 4, 11, 11, 11)
N = sum(WIDTHS)


class Weights(NamedTuple):
    blocks: Tensor
    scales: Tensor
    embedding: Tensor


def initial(seed: int, device: str = "cuda") -> Weights:
    g = torch.Generator(device=device).manual_seed(seed)
    e = (
        torch.randn(
            V,
            D,
            device=device,
            generator=torch.Generator(device=device).manual_seed(74),
        )
        * 0.042
    )
    return Weights(
        torch.randn(L, N, C, D, generator=g, device=device) / math.sqrt(D),
        torch.ones(2 * L + 1, D, device=device),
        e,
    )


def norm(x: Tensor, s: Tensor) -> Tensor:
    return F.rms_norm(x, (D,), s, eps=1e-5)


def rotary(x: Tensor) -> Tensor:
    a, b = x.chunk(2, -1)
    angles = torch.arange(x.shape[-2], device=x.device)[:, None] * 10000.0 ** (
        -torch.arange(a.shape[-1], device=x.device) / a.shape[-1]
    )
    c, s = angles.cos().to(x), angles.sin().to(x)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def layer(x: Tensor, w: Tensor, scales: Tensor) -> Tensor:
    z = norm(x, scales[0])
    q, k, v = (
        F.linear(z, w[:12].flatten(0, 1))
        .reshape(*z.shape[:2], 3, H, D // H)
        .permute(2, 0, 3, 1, 4)
        .unbind()
    )
    a = F.scaled_dot_product_attention(rotary(q), rotary(k), v, is_causal=True)
    x = x + F.linear(a.transpose(1, 2).reshape_as(x), w[12:16].flatten(0, 1))
    gate, up = F.linear(norm(x, scales[1]), w[16:38].flatten(0, 1)).chunk(2, -1)
    return x + F.linear(F.silu(gate) * up, w[38:].flatten(0, 1).T)


def replay_block(x: Tensor, w: Tensor, s: Tensor) -> tuple[Tensor]:
    return (layer(x, w, s),)


def hidden(t: Tensor, w: Weights, replay: bool = False) -> Tensor:
    x = w.embedding[t]
    for i, b in enumerate(w.blocks):
        pair = w.scales[2 * i : 2 * i + 2]
        if replay:
            x = run_graph((x, b, pair), [Node((0, 1, 2), replay_block)], replay=True)[0]
        else:
            x = layer(x, b, pair)
    return norm(x, w.scales[-1])


def predict(t: Tensor, w: Weights, replay: bool = False) -> Tensor:
    return F.linear(hidden(t, w, replay), w.embedding).float()
