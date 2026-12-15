"""Replay pure tensor nodes in a topologically ordered computation graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

State = tuple[Tensor, ...]


@dataclass(frozen=True)
class Node:
    """Input indices address initial tensors followed by earlier node outputs."""

    parents: tuple[int, ...]
    compute: Callable[..., State]


def run_graph(
    inputs: State,
    nodes: Sequence[Node],
    *,
    replay: bool,
    observe: Callable[[int], None] | None = None,
) -> State:
    """Keep tensor boundaries. Autograd adds adjoints at every shared edge.

    Nodes must return tuples of fresh floating tensors and must never mutate
    their inputs or parameters. Non-reentrant checkpointing records dependency
    edges even when a node's inputs do not themselves require gradients.
    """
    if not nodes:
        raise ValueError("Expected at least one node")
    values = list(inputs)
    boundary = sum(t.numel() * t.element_size() for t in inputs)
    for node in nodes:
        if any(i < 0 or i >= len(values) for i in node.parents):
            raise ValueError("Edge does not point to a preceding tensor")
        args = [values[i] for i in node.parents]
        outputs = (
            checkpoint(
                node.compute, *args, use_reentrant=False, preserve_rng_state=True
            )
            if replay and torch.is_grad_enabled()
            else node.compute(*args)
        )
        if (
            not isinstance(outputs, tuple)
            or not outputs
            or any(not torch.is_tensor(t) for t in outputs)
        ):
            raise TypeError("Each graph node must emit a nonempty tuple of tensors")
        values.extend(outputs)
        boundary += sum(t.numel() * t.element_size() for t in outputs)
        if observe:
            observe(boundary)
    return outputs


def rematerialized_sharded_step(
    inputs: State,
    nodes: Sequence[Node],
    objective: Callable[..., Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    replay: bool = True,
    observe: Callable[[int], None] | None = None,
) -> Tensor:
    """Differentiate all task and branch contributions before one update."""
    optimizer.zero_grad(set_to_none=True)
    outputs = run_graph(inputs, nodes, replay=replay, observe=observe)
    loss = objective(*outputs)
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise ValueError("Expected a finite scalar loss")
    loss.backward()
    # Check in groups to avoid one host synchronization per parameter.
    finite = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None:
                finite.setdefault(p.device, []).append(p.grad.isfinite().all())
    if not finite or any(not torch.stack(flags).all() for flags in finite.values()):
        raise ArithmeticError("Missing or non-finite gradient")
    optimizer.step()
    return loss.detach()
