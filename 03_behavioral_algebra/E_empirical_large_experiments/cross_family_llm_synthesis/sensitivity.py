"""Cache the frozen prefix. Differentiate per continuation, without labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from models import Batch, blocks, hidden, totals


@dataclass
class Tail:
    batch: Batch
    start: Tensor
    kwargs: list[dict[str, Any]]


def cache(net: Any, panel: list[Batch]) -> list[Tail]:
    result = []
    for batch in panel:
        starts: list[Tensor] = []
        kwargs: list[dict[str, Any]] = []

        def capture(
            module: nn.Module,
            args: tuple[Tensor, ...],
            kw: dict[str, Any],
            starts: list[Tensor] = starts,
            kwargs: list[dict[str, Any]] = kwargs,
        ) -> None:
            starts.append(args[0])
            kwargs.append(kw)

        handles = [
            layer.register_forward_pre_hook(capture, with_kwargs=True)
            for layer in net.base_model.layers[-2:]
        ]
        try:
            with torch.no_grad():
                original = hidden(net, batch)
        finally:
            for handle in handles:
                handle.remove()
        entry = Tail(batch, starts[0], kwargs)
        with torch.no_grad():
            torch.testing.assert_close(replay(net, entry), original, rtol=0, atol=0)
        result.append(entry)
    return result


def replay(net: Any, entry: Tail) -> Tensor:
    h = entry.start.detach().requires_grad_(torch.is_grad_enabled())
    for layer, kw in zip(net.base_model.layers[-2:], entry.kwargs, strict=True):
        out = layer(h, **kw)
        h = out[0] if isinstance(out, tuple) else out
    norm = (
        net.base_model.final_layer_norm
        if net.config.model_type == "gpt_neox"
        else net.base_model.norm
    )
    return norm(h)  # type: ignore[no-any-return]


@dataclass
class Space:
    source: Tensor
    dest: Tensor
    penalty: Tensor


def principal(rows: Tensor) -> Tensor:
    gram = rows @ rows.T
    _, vectors = torch.linalg.eigh(gram)
    basis: Tensor = torch.linalg.qr(rows.T @ vectors[:, -64:]).Q.contiguous()
    return basis


@torch.no_grad()
def spaces(net: Any, fit: list[Tail], anchors: list[Tail]) -> list[Space]:
    layers = blocks(net)
    pooled: list[list[Tensor]] = [[], [], []]
    samples: list[list[Tensor]] = [[], [], []]
    for entry in fit + anchors:
        b = entry.batch
        activations: list[Tensor] = []

        def collect(
            module: nn.Module,
            args: tuple[Tensor, ...],
            activations: list[Tensor] = activations,
        ) -> None:
            activations.append(args[0])

        handles = [layer.register_forward_pre_hook(collect) for layer in layers[:2]]
        try:
            activations.append(replay(net, entry))
        finally:
            for handle in handles:
                handle.remove()
        for j, x in enumerate(activations):
            if j == 2:
                tokens = x[b.row, b.pos].float()
                mean = (
                    tokens.new_zeros(len(b.ids), tokens.size(-1)).index_add_(
                        0, b.row, tokens
                    )
                    / torch.bincount(b.row)[:, None]
                )
            else:
                mask = (
                    torch.arange(x.size(1), device=x.device)[None, :]
                    <= torch.zeros(
                        len(x), device=x.device, dtype=torch.long
                    ).scatter_reduce_(0, b.row, b.pos, "amax")[:, None]
                )
                tokens = x[mask].float()
                mean = (x.float() * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            pooled[j].append(mean)
            if entry is not None and any(entry is a for a in anchors):
                samples[j].append(tokens)
    result = []
    for layer, values, anchor in zip(layers, pooled, samples, strict=True):
        rows = torch.cat(values)
        source = principal(rows)
        dest = principal(rows @ layer.weight.float().T)
        projected = torch.cat(anchor) @ source
        cov = projected.T @ projected / len(projected)
        penalty = torch.eye(64, device=rows.device) + cov / cov.diag().mean().clamp_min(
            1e-10
        )
        result.append(Space(source, dest, penalty))
    return result


def center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


@torch.no_grad()
def predict(net: Any, panel: list[Tail]) -> Tensor:
    order = torch.cat([e.batch.order for e in panel]).argsort()
    return torch.cat(
        [totals(net, replay(net, e), e.batch) / e.batch.lengths for e in panel]
    )[order].reshape(-1, 4)


@torch.no_grad()
def cached_anchor_nll(net: Any, anchor: list[Tail]) -> float:
    total = sum(float(totals(net, replay(net, e), e.batch).sum()) for e in anchor)
    return -total / sum(len(e.batch.labels) for e in anchor)


def linearize(
    net: Any, panel: list[Tail], basis: list[Space], active: list[int]
) -> tuple[Tensor, Tensor]:
    layers = blocks(net)
    values = []
    derivatives = []
    for entry in panel:
        b = entry.batch
        inputs: list[Tensor] = []
        outputs: list[Tensor] = []

        def tap(
            module: nn.Module,
            args: tuple[Tensor, ...],
            output: Tensor,
            inputs: list[Tensor] = inputs,
            outputs: list[Tensor] = outputs,
        ) -> None:
            inputs.append(args[0].detach())
            outputs.append(output)

        handles = [layers[j].register_forward_hook(tap) for j in active]
        try:
            score = totals(net, replay(net, entry), b) / b.lengths
            grad = torch.autograd.grad(score.sum(), outputs)
        finally:
            for handle in handles:
                handle.remove()
        values.append(score.detach())
        jac = []
        for j, x, g in zip(active, inputs, grad, strict=True):
            u = x.float() @ basis[j].source
            v = g.float() @ basis[j].dest
            if j == 2:
                products = (v[:, :, None] * u[:, None, :]).flatten(1)
                jac.append(
                    products.new_zeros(len(b.ids), 4096).index_add_(0, b.row, products)
                )
            else:
                jac.append((v.transpose(1, 2) @ u).flatten(1))
        derivatives.append(torch.cat(jac, 1))
    order = torch.cat([e.batch.order for e in panel]).argsort()
    return center(torch.cat(values)[order].view(-1, 4)), center(
        torch.cat(derivatives)[order].view(-1, 4, len(active) * 4096)
    ).flatten(0, 1)
