"""Size a Llama tail while preserving the input and output interfaces."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor, nn
from weight_decoding.second_order_block_compiler import expand, spectral_basis

from common import check


class Slice(nn.Module):
    basis: Tensor

    def __init__(self, block: Any, basis: Tensor) -> None:
        super().__init__()
        self.block = block
        self.register_buffer("basis", basis)
        width = basis.size(1)
        for norm, inputs, out in [
            (
                block.input_layernorm,
                [
                    block.self_attn.q_proj,
                    block.self_attn.k_proj,
                    block.self_attn.v_proj,
                ],
                block.self_attn.o_proj,
            ),
            (
                block.post_attention_layernorm,
                [block.mlp.gate_proj, block.mlp.up_proj],
                block.mlp.down_proj,
            ),
        ]:
            for layer in inputs:
                layer.weight = nn.Parameter(
                    ((layer.weight.float() * norm.weight.float()) @ basis.float()).to(
                        basis
                    ),
                    requires_grad=False,
                )
                layer.in_features = width
            norm.weight = nn.Parameter(basis.new_ones(width), requires_grad=False)
            out.weight = nn.Parameter(
                (basis.T.float() @ out.weight.float()).to(basis), requires_grad=False
            )
            out.out_features = width

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        z = x @ self.basis
        y: Tensor = self.block(z, **kwargs)
        return x + (y - z) @ self.basis.T


def size(
    model: Any, fit: Any, custom: bool, cold: bool, seed: int
) -> tuple[list[Any], list[Tensor]]:
    """Replace only the trailing pair. Extra rows are padded up to 16."""
    blocks = list(model.model.layers[-2:])
    width = model.config.hidden_size
    if not custom:
        return blocks, [torch.eye(width, device="cuda") for _ in blocks]
    torch.manual_seed(seed)
    base = model.model(**fit, use_cache=False, output_hidden_states=True).hidden_states[
        -3
    ]
    basis = spectral_basis(base[fit.attention_mask.bool()].float(), width - 1).to(base)
    new = copy.deepcopy(blocks[-1])
    new.self_attn.layer_idx = len(model.model.layers)
    new.self_attn.o_proj.weight.zero_()
    new.mlp.down_proj.weight.zero_()
    model.model.layers.append(new)
    model.config.num_hidden_layers += 1
    for b in blocks:
        m = b.mlp
        ops = [m.gate_proj, m.up_proj, m.down_proj]
        g, u, d = [layer.weight for layer in ops]
        for layer, w in zip(ops, expand(g, u, d, 16, cold), strict=True):
            layer.weight = nn.Parameter(w, requires_grad=False)
            layer.out_features, layer.in_features = w.shape
    model.model.layers[-3] = Slice(blocks[0], basis)
    check(
        not torch.count_nonzero(new.mlp.down_proj.weight).item(),
        "Nonidentity insertion",
    )
    return blocks, [basis.float(), torch.eye(width, device="cuda")]


def observe(
    model: Any, batch: Any, block: Any, columns: Tensor, all_tokens: bool = False
) -> tuple[Tensor, Tensor]:
    captured: list[Tensor] = []

    def hook(layer: Any, args: tuple[Tensor, ...], out: Tensor) -> None:
        captured.append(args[0].index_select(-1, columns))

    def output(layer: Any, args: tuple[Tensor, ...], out: Tensor) -> None:
        captured.append(out[:, -1].float())

    first = block.mlp.down_proj.register_forward_hook(hook)
    last = block.register_forward_hook(output)
    try:
        model.model(**batch, use_cache=False)
    finally:
        first.remove()
        last.remove()
    x, y = captured
    return (x[batch.attention_mask.bool()] if all_tokens else x[:, -1]).float(), y
