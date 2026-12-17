"""Causal interleaved RoPE, grouped attention and reversible orthogonal section."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


class Shape(NamedTuple):
    layers: int
    d: int
    ff: int
    heads: int
    kv: int
    vocab: int

    @property
    def h(self) -> int:
        if min(self) <= 0 or self.heads % self.kv or self.d % (2 * self.heads):
            raise ValueError("Need complete KV groups and interleaved pairs")
        return self.d // self.heads


Weights = dict[str, Tensor]


def initialize(a: Shape, seed: int, device: str, tied: bool = False) -> Weights:
    rng = torch.Generator(device=device).manual_seed(seed)

    def mat(*dims: int) -> Tensor:
        return torch.randn(dims, device=device, generator=rng) * (
            0.48 / float(dims[-1] ** 0.5)
        )

    e = mat(a.vocab, a.d) * 2
    w = {
        "embed": e,
        "head": e if tied else mat(a.vocab, a.d),
        "final": torch.ones(a.d, device=device),
    }
    for i in range(a.layers):
        for key, size in zip(
            ("q", "k", "v", "o", "gate", "up", "down"),
            (a.d, a.kv * a.h, a.kv * a.h, a.d, a.ff, a.ff, a.d),
            strict=True,
        ):
            w[f"{i}.{key}"] = mat(size, a.ff if key == "down" else a.d)
        for key in ("attn", "mlp"):
            w[f"{i}.{key}"] = torch.ones_like(w["final"])
    return w


def norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def states(w: Weights, a: Shape, ids: Tensor) -> list[Tensor]:
    x = w["embed"][ids]
    trace = [x]
    b, t = ids.shape
    phase = torch.outer(
        torch.arange(t, device=x.device, dtype=x.dtype),
        10000.0 ** (-torch.arange(0, a.h, 2, device=x.device, dtype=x.dtype) / a.h),
    )

    def rope(z: Tensor) -> Tensor:
        u, v = z.view(b, t, -1, a.h // 2, 2).transpose(1, 2).unbind(-1)
        return torch.stack(
            [u * phase.cos() - v * phase.sin(), v * phase.cos() + u * phase.sin()], -1
        ).flatten(-2)

    for i in range(a.layers):
        p = f"{i}."
        r = norm(x) * w[p + "attn"]
        q, k, v = (F.linear(r, w[p + s]) for s in ("q", "k", "v"))
        k = rope(k).repeat_interleave(a.heads // a.kv, 1)
        v = (
            v.view(b, t, a.kv, a.h)
            .transpose(1, 2)
            .repeat_interleave(a.heads // a.kv, 1)
        )
        z = F.scaled_dot_product_attention(rope(q), k, v, is_causal=True)
        x = x + F.linear(z.transpose(1, 2).reshape(b, t, a.d), w[p + "o"])
        trace.append(x)
        r = norm(x) * w[p + "mlp"]
        x = x + F.linear(
            F.silu(F.linear(r, w[p + "gate"])) * F.linear(r, w[p + "up"]), w[p + "down"]
        )
        trace.append(x)
    return trace


def logits(w: Weights, a: Shape, ids: Tensor) -> Tensor:
    return F.linear(norm(states(w, a, ids)[-1]) * w["final"], w["head"])


def positive_qr(c: Tensor) -> tuple[Tensor, Tensor]:
    if c.ndim < 2 or c.size(-1) != c.size(-2) or not c.size(-1):
        raise ValueError("Expected square observation matrix")
    q, r = torch.linalg.qr(c, mode="reduced")
    diag = r.diagonal(dim1=-2, dim2=-1)
    if (
        not torch.isfinite(r).all()
        or (diag.abs() <= torch.finfo(c.dtype).eps * c.size(-1) * r.abs().amax()).any()
    ):
        raise ValueError("Singular observation chart")
    signs = torch.where(diag >= 0, 1.0, -1.0).to(c)
    return q * signs.unsqueeze(-2), r * signs.unsqueeze(-1)


def basis(n: int, d: int, like: Tensor) -> Tensor:
    # Orthonormal candidate columns tie for every incremental log determinant.
    # Fix the tie by index and use the same ordered prefix at every width.
    if n < d:
        raise ValueError("Insufficient probes")
    grid = torch.arange(n, dtype=torch.double, device=like.device)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(178)).to(
        like.device
    )
    phi = torch.cos((grid[order, None] + 0.5) * (torch.pi / n) * grid[:d])
    return F.normalize(phi, dim=0).to(like)


def trunk(w: Weights, u: Tensor) -> Weights:
    return {
        k: (u.T @ v if k.split(".")[-1] in ("down", "o") else v @ u)
        if v.ndim == 2
        else v
        for k, v in w.items()
    }


def gains(w: Weights, g: Weights, fold: bool) -> Weights:
    out = w.copy()
    for name, v in g.items():
        if (v == 0).any():
            raise ValueError("Zero RMS gain has no inverse")
        p, _, kind = name.rpartition(".")
        consumers = {
            "attn": ("q", "k", "v"),
            "mlp": ("gate", "up"),
            "final": ("head",),
        }[kind]
        for key in consumers:
            k = p + "." + key if p else key
            out[k] = w[k] * v if fold else w[k] / v
        out[name] = torch.ones_like(v) if fold else v
    return out


class Block(NamedTuple):
    scale: Tensor
    neurons: Tensor
    value: Tensor
    angle: Tensor
    balance: Tensor
    groups: Tensor
    queries: Tensor


class Witness(NamedTuple):
    frame: Tensor
    gamma: Weights
    blocks: list[Block]
    tied: bool


def rotate(theta: Tensor) -> Tensor:
    c, s = theta.cos(), theta.sin()
    return torch.stack([c, -s, s, c], -1).reshape(*theta.shape, 2, 2)


def transform(w: Weights, a: Shape, i: int, b: Block, inverse: bool = False) -> None:
    p = f"{i}."
    m, h, d = a.kv, a.h, a.d
    g = a.heads // m
    group = b.groups
    heads = (group[:, None] * g + b.queries[group]).flatten()
    up, gate, down = w[p + "up"], w[p + "gate"], w[p + "down"].T
    q = w[p + "q"].reshape(a.heads, h, d)
    k, v = (w[p + s].reshape(m, h, d) for s in ("k", "v"))
    o = w[p + "o"].T.reshape(a.heads, h, d)
    if inverse:
        idx = b.neurons.argsort()
        up, gate, down = up[idx], gate[idx], down[idx]
        q, o = q[heads.argsort()], o[heads.argsort()]
        k, v = k[group.argsort()], v[group.argsort()]
    s = b.scale[:, None].pow(-1 if inverse else 1)
    up, down = up * s, down / s
    r = rotate(-b.angle if inverse else b.angle)
    f = b.balance[..., None, None].pow(-1 if inverse else 1)
    q = ((r / f)[:, None] @ q.reshape(m, g, h // 2, 2, d)).reshape(a.heads, h, d)
    k = ((r * f) @ k.reshape(m, h // 2, 2, d)).reshape(m, h, d)
    t = b.value.mT if inverse else b.value
    v = t @ v
    o = (t[:, None] @ o.reshape(m, g, h, d)).reshape(a.heads, h, d)
    if not inverse:
        up, gate, down = up[b.neurons], gate[b.neurons], down[b.neurons]
        q, o = q[heads], o[heads]
        k, v = k[group], v[group]
    for name, x in zip(
        ("up", "gate", "down", "q", "k", "v", "o"),
        (
            up,
            gate,
            down.T,
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            o.flatten(0, 1).T,
        ),
        strict=True,
    ):
        w[p + name] = x


def canonicalize(w: Weights, a: Shape, probes: Tensor) -> tuple[Weights, Witness]:
    """Return the shared trunk chart and a witness for its inverse on regular probes."""
    if w["embed"].dtype != torch.float64:
        precise = {k: v.double() for k, v in w.items()}
        if w["embed"].data_ptr() == w["head"].data_ptr():
            precise["head"] = precise["embed"]
        chart, witness = canonicalize(precise, a, probes)
        return {k: v.to(w[k]) for k, v in chart.items()}, witness
    gamma = {k: v for k, v in w.items() if v.ndim == 1}
    folded = gains(w, gamma, True)
    trace = [r[:, -1] for r in states(folded, a, probes)]
    phi = basis(len(probes), a.d, trace[0])
    frame, _ = positive_qr(torch.stack(trace).mean(0).T @ phi)
    out = trunk(folded, frame)
    blocks = []
    m, h, d = a.kv, a.h, a.d
    g = a.heads // m
    for i in range(a.layers):
        p = f"{i}."
        x = norm(trace[2 * i]) @ frame
        z = norm(trace[2 * i + 1]) @ frame
        up, gate, down = out[p + "up"], out[p + "gate"], out[p + "down"].T
        response = z @ up.T
        anchor = response.T @ phi[:, 0]
        scale = (down.norm(dim=1) / up.norm(dim=1)).sqrt() * anchor.sign()
        energy = (response * F.silu(z @ gate.T)).square().mean(0) * down.square().sum(1)
        v = out[p + "v"].reshape(m, h, d) @ x.T
        value = positive_qr(v @ phi[:, :h])[0].mT
        k = out[p + "k"].reshape(m, h // 2, 2, d)
        q = out[p + "q"].reshape(m, g, h // 2, 2, d)
        balance = (q.square().sum((1, 3, 4)) / g / k.square().sum((2, 3))).pow(0.25)
        key = k @ (x.T @ phi[:, 0])
        angle = -torch.atan2(key[..., 1], key[..., 0])
        if any(
            not torch.isfinite(t).all() or (t == 0).any()
            for t in (scale, balance, key.norm(dim=-1))
        ):
            raise ValueError("Degenerate block")
        # Product of response energies cancels reciprocal plane scaling.
        scores = (
            (q @ x.T).square().mean((-1, -2))
            * (k @ x.T).square().mean((-1, -2))[:, None]
        ).sum(-1)
        groups = (scores.sum(1) * v.square().mean((1, 2))).argsort(descending=True)
        block = Block(
            scale,
            energy.argsort(descending=True),
            value,
            angle,
            balance,
            groups,
            scores.argsort(descending=True),
        )
        transform(out, a, i, block)
        blocks.append(block)
    return out, Witness(
        frame, gamma, blocks, w["head"].data_ptr() == w["embed"].data_ptr()
    )


def restore(c: Weights, a: Shape, g: Witness) -> Weights:
    if c["embed"].dtype != torch.float64:
        native = restore({k: v.double() for k, v in c.items()}, a, g)
        rounded = {k: v.to(c[k]) for k, v in native.items()}
        if g.tied:
            rounded["head"] = rounded["embed"]
        return rounded
    out = c.copy()
    for i, b in enumerate(g.blocks):
        transform(out, a, i, b, True)
    out = gains(trunk(out, g.frame.T), g.gamma, False)
    if g.tied:
        out["head"] = out["embed"]
    return out
