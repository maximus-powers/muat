"""Allocate extra residual blocks by measured superposition load."""

from __future__ import annotations

import itertools
from copy import deepcopy
from typing import Any

import torch
from weight_decoding.superposition_custom_blueprint_compiler import (
    allocation,
    load,
    slice_rank,
    widen,
)


@torch.inference_mode()
def allocate(model: Any, loads: list[float], count: int, extra: int) -> Any:
    """Vary active FFN widths while preserving strict native Qwen2 reload."""
    if len(loads) != len(model.model.layers) or extra < 4:
        raise ValueError("Invalid blueprint")
    high, low = allocation(loads, count)
    layers = []
    widths = []
    full = model.config.intermediate_size + extra
    for i, block in enumerate(model.model.layers):
        mlp = block.mlp
        if i in low:
            weight = mlp.down_proj.weight
            weight.copy_(slice_rank(weight, 16))
        cloned = extra if i in high else (extra // 4 if i in low else extra // 2)
        widen(mlp, cloned, False, i in high)
        width = mlp.down_proj.in_features
        # Qwen2 uses one serialized width. Count the padding in cost comparisons.
        for proj in (mlp.gate_proj, mlp.up_proj):
            proj.weight = torch.nn.Parameter(
                torch.nn.functional.pad(proj.weight, (0, 0, 0, full - width)),
                requires_grad=False,
            )
            proj.out_features = full
        mlp.down_proj.weight = torch.nn.Parameter(
            torch.nn.functional.pad(mlp.down_proj.weight, (0, full - width)),
            requires_grad=False,
        )
        mlp.down_proj.in_features = full
        layers.append(block)
        widths.append(width)
        if i in high:
            clone = deepcopy(block)
            clone.self_attn.o_proj.weight.zero_()
            clone.mlp.down_proj.weight.zero_()
            layers.append(clone)
            widths.append(width)
    for i, block in enumerate(layers):
        block.self_attn.layer_idx = i
    model.model.layers = torch.nn.ModuleList(layers)
    model.config.num_hidden_layers = len(layers)
    model.config.layer_types = ["full_attention"] * len(layers)
    model.config.intermediate_size = full
    model.config.active_intermediate_sizes = widths
    return model


@torch.inference_mode()
def grow(model: Any, tok: Any) -> tuple[Any, list[float]]:
    from pilot.capture import chat
    from pilot.panel import trajectory

    inputs = [chat(tok, trajectory(i)[0]) for i in range(256)]
    tok.padding_side = "left"
    rows: list[list[torch.Tensor]] = [[] for _ in model.model.layers]
    for start in range(0, len(inputs), 8):
        batch = tok(
            inputs[start : start + 8],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        states = model.model(
            **batch, output_hidden_states=True, use_cache=False
        ).hidden_states
        for buf, (a, b) in zip(rows, itertools.pairwise(states), strict=True):
            buf.append((b[:, -1] - a[:, -1]).cpu())
    loads = [load(torch.cat(group)) for group in rows]
    grown = allocate(model, loads, 3, 2304)
    if not 2_000_000_000 <= sum(p.numel() for p in grown.parameters()) <= 4_500_000_000:
        raise ValueError("Invalid parameter budget")
    return grown, loads


def efficiency(accuracy: float, parameters: int, flops: int) -> dict[str, float]:
    if not 0 <= accuracy <= 1 or min(parameters, flops) <= 0:
        raise ValueError("Invalid measurement")
    return {
        "accuracy_per_parameter": accuracy / parameters,
        "accuracy_per_flop": accuracy / flops,
    }
