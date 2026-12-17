"""Geometry and compensated edits for standard dense SwiGLU blueprints."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn
from weight_editing.projection import project


def load(states: Tensor) -> float:
    """Mean squared off-diagonal cosine between probe responses."""
    if (
        states.ndim != 2
        or len(states) < 2
        or not torch.isfinite(states).all()
        or (states.norm(dim=1) == 0).any()
    ):
        raise ValueError("Need at least two nonzero finite responses")
    x = torch.nn.functional.normalize(states.double(), dim=1)
    gram = x @ x.T
    gram.fill_diagonal_(0)
    return float(gram.square().sum() / (len(x) * (len(x) - 1)))


def canonical(vectors: Tensor) -> Tensor:
    """Orient each column by its first maximum-magnitude entry."""
    pivots = vectors.gather(0, vectors.abs().argmax(0, keepdim=True))
    if not torch.isfinite(vectors).all() or (pivots == 0).any():
        raise ValueError("Invalid basis")
    return vectors * pivots.sign()


def slice_rank(weight: Tensor, drop: int) -> Tensor:
    if not 0 < drop < min(weight.shape):
        raise ValueError("Invalid rank loss")
    w = weight.float()
    _, v = torch.linalg.eigh(w @ w.T)
    cut = canonical(v[:, :drop])
    return (w - cut @ (cut.T @ w)).to(weight)


def allocation(
    loads: Sequence[float], count: int, uniform: bool = False
) -> tuple[list[int], list[int]]:
    if not 0 < count <= len(loads) // 2 or any(not 0 <= x <= 1.0000001 for x in loads):
        raise ValueError("Invalid block loads")
    order = sorted(range(len(loads)), key=lambda i: (loads[i], i))
    if uniform:
        return [((2 * i + 1) * len(loads)) // (2 * count) for i in range(count)], []
    return order[-count:], order[:count]


def widen(mlp: Any, extra: int, cold: bool, prioritize: bool) -> None:
    """Copy incoming rows and split outgoing columns with zero-sum noise."""
    down = mlp.down_proj.weight
    if not 0 < extra <= down.shape[1]:
        raise ValueError("Invalid clone count")
    ids = (
        down.float().norm(dim=0).argsort(descending=True, stable=True)[:extra]
        if prioritize
        else torch.arange(extra, device=down.device)
    )
    for layer in [mlp.up_proj, mlp.gate_proj]:
        w = layer.weight
        clones = w[ids]
        if cold:
            clones = clones + torch.randn_like(clones) * w.std()
        layer.weight = nn.Parameter(torch.cat([w, clones]), requires_grad=False)
        layer.out_features += extra
    half = down[:, ids] / 2
    noise = torch.randn_like(half) * half.std() * 0.02
    out = torch.cat([down, half - noise], 1)
    out[:, ids] = half + noise
    mlp.down_proj.weight = nn.Parameter(out, requires_grad=False)
    mlp.down_proj.in_features += extra


def blueprint(
    model: Any, loads: Sequence[float], extra: int, count: int, arm: str
) -> Any:
    """Return an ordinary Qwen2 model with a uniform serialized FFN width."""
    layers = model.model.layers
    if len(loads) != len(layers):
        raise ValueError("Depth mismatch")
    high, low = allocation(loads, count, arm == "uniform")
    expanded = []
    for i, layer in enumerate(layers):
        if i in low and arm != "depth":
            w = layer.mlp.down_proj.weight
            w.copy_(slice_rank(w, 16))
        if arm != "depth":
            widen(layer.mlp, extra, arm == "cold", i in high and arm != "uniform")
        expanded.append(layer)
        if i in high:
            clone = deepcopy(layer)
            clone.self_attn.o_proj.weight.zero_()
            clone.mlp.down_proj.weight.zero_()
            expanded.append(clone)
    for i, layer in enumerate(expanded):
        layer.self_attn.layer_idx = i
    model.model.layers = nn.ModuleList(expanded)
    config = model.config
    config.num_hidden_layers = len(expanded)
    config.layer_types = ["full_attention"] * len(expanded)
    if arm != "depth":
        config.intermediate_size += extra
    return model


def correction(fit: Tensor, guard: Tensor, residual: Tensor, eos: Tensor) -> Tensor:
    """Damped inverse curvature on a protected subspace, then EOS shrinkage."""
    if len(guard) < 2 or len(fit) != len(residual):
        raise ValueError("Invalid panels")
    cov = guard.T @ guard / len(guard)
    scale = cov.diag().mean().clamp_min(1e-8)
    null, _ = project(cov, float(scale) * 0.05)
    eye = torch.eye(len(cov), device=cov.device, dtype=cov.dtype)
    x = fit @ null
    h = x.T @ x / len(fit) + cov + 0.1 * scale * eye
    inverse = torch.cholesky_solve(x.T, torch.linalg.cholesky(h))
    update = residual.T @ inverse.T @ null / len(fit)
    axis = eos / eos.norm().clamp_min(1e-8)
    return update - (32 / 33) * torch.outer(axis, axis @ update)


def merge(base: Tensor, left: Tensor, right: Tensor, arm: str) -> Tensor:
    """Two-donor merges, using a per-tensor trimming or interpolation rule."""
    a, b = left.float() - base.float(), right.float() - base.float()
    if arm == "ties":
        for d in (a, b):
            threshold = d.abs().flatten().kthvalue(max(1, int(0.8 * d.numel()))).values
            d.masked_fill_(d.abs() < threshold, 0)
        sign = (a + b).sign()
        keep_a, keep_b = a * sign > 0, b * sign > 0
        delta = (a * keep_a + b * keep_b) / (keep_a.int() + keep_b.int()).clamp_min(1)
    elif arm == "dare":
        delta = sum(
            (d * (torch.rand_like(d) < 0.5) for d in (a, b)), torch.zeros_like(a)
        )
    elif arm == "stock":
        cosine = torch.nn.functional.cosine_similarity(
            a.flatten(), b.flatten(), dim=0
        ).clamp(0, 1)
        delta = (a + b) * cosine / (1 + cosine)
    elif arm == "convex":
        delta = (a + b) / 2
    else:
        raise ValueError(arm)
    return (base.float() + delta).to(base)
