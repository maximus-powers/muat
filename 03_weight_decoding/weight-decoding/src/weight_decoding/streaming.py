"""Memory schedules for a fixed panel, a frozen mixture and generated blocks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torch import Tensor

Block = Callable[[int, Tensor, Sequence[Tensor]], Tensor]
Emitter = Callable[[Tensor, int, int], Tensor]


@torch.no_grad()
def stream_panel(
    inputs: Tensor,
    depth: int,
    load: Callable[[int], Sequence[Tensor]],
    apply: Block,
) -> Tensor:
    """Advance the entire fixed panel before releasing a block.

    The loader must be lazy. The output of apply must own its storage and
    contain all state needed by later blocks. Tied parameters can be reloaded.
    """
    if depth < 0:
        raise ValueError("Negative depth")
    state = inputs
    for layer in range(depth):
        weights = load(layer)
        state = apply(layer, state, weights)
        del weights
    return state


@torch.no_grad()
def streamed_sum(size: int, term: Callable[[int], Tensor]) -> Tensor:
    """Evaluate a frozen mixture from separately accessible weighted terms."""
    if size <= 0:
        raise ValueError("Expected at least one weighted term")
    result = term(0).clone()
    for i in range(1, size):
        value = term(i)
        if (value.shape, value.dtype, value.device) != (
            result.shape, result.dtype, result.device
        ):
            raise ValueError("All weighted terms must share shape, dtype and device")
        result.add_(value)
        del value
    return result


@torch.enable_grad()
def generated_chain_backward(
    code: Tensor,
    inputs: Tensor,
    chunks: Sequence[int],
    emit: Emitter,
    apply: Block,
    objective: Callable[[Tensor], Tensor],
    *,
    boundaries: Literal["all", "bisect"] = "all",
) -> Tensor:
    """Accumulate the gradient of a scalar final-state objective.

    All trainable dependencies must enter via emit(code, layer, chunk).
    Every call must create a fresh graph from code and parameter leaves.
    The code can be a nonleaf encoder output. Inputs are fixed. Blocks
    must be pure, deterministic, differentiable and out of place, with
    self-contained state tensors. No dropout, mutable caches or updates
    between emissions. Clear gradients before calling. First derivatives
    only. No gradient through token sampling or panel selection.

    One regenerated block, its adjoints and one emitter tape may coexist.
    With all boundaries saved each used chunk is emitted three times.
    Bisection additionally replays partial forward sweeps to midpoints.
    """
    if not chunks or any(type(n) is not int or n <= 0 for n in chunks):
        raise ValueError("Expected positive per-block chunk counts")
    if boundaries not in ("all", "bisect"):
        raise ValueError("Unknown boundary schedule")
    if inputs.requires_grad:
        raise ValueError("Inputs must be fixed")
    z = code.detach().requires_grad_(code.requires_grad)

    @torch.no_grad()
    def load(i: int) -> list[Tensor]:
        return [emit(z, i, c).detach() for c in range(chunks[i])]

    @torch.no_grad()
    def forward(start: int, end: int, state: Tensor) -> Tensor:
        for i in range(start, end):
            state = apply(i, state, load(i))
        return state

    def reverse_one(i: int, state: Tensor, upstream: Tensor) -> Tensor:
        h = state.detach().requires_grad_()
        weights = [w.requires_grad_() for w in load(i)]
        out = apply(i, h, weights)
        # An unused chunk or an input-independent block has zero derivative.
        if not out.requires_grad:
            return torch.zeros_like(h)
        dh, *dw = torch.autograd.grad(out, (h, *weights), upstream, allow_unused=True)
        del out, weights
        for c, grad in enumerate(dw):
            if grad is not None:
                chunk = emit(z, i, c)
                if chunk.requires_grad:
                    torch.autograd.backward(chunk, grad)
                del chunk
        return torch.zeros_like(h) if dh is None else dh

    def reverse_interval(lo: int, hi: int, state: Tensor, grad: Tensor) -> Tensor:
        if hi - lo == 1:
            return reverse_one(lo, state, grad)
        mid = (lo + hi) // 2
        half = forward(lo, mid, state)
        middle_grad = reverse_interval(mid, hi, half, grad)
        del half
        return reverse_interval(lo, mid, state, middle_grad)

    depth = len(chunks)
    saved = []
    value = inputs
    if boundaries == "all":
        for layer in range(depth):
            saved.append(value)
            value = forward(layer, layer + 1, value)
    else:
        value = forward(0, depth, value)
    end_state = value.detach().requires_grad_()
    loss = objective(end_state)
    if loss.ndim != 0:
        raise ValueError("Expected a scalar objective")
    (grad,) = torch.autograd.grad(loss, end_state)
    if boundaries == "all":
        for i in reversed(range(depth)):
            grad = reverse_one(i, saved.pop(), grad)
    else:
        reverse_interval(0, depth, inputs, grad)
    if z.grad is not None:
        torch.autograd.backward(code, z.grad)
    return loss.detach()
