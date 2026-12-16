"""Evaluate arbitrary truncations and train with stepwise recomputation."""

from collections.abc import Callable, Iterable, Sequence
from typing import Literal, overload

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .refiner import DualStateWeightRefiner
from .types import RefinementBlock, _positive


def normalize_stream_state(h: Tensor) -> Tensor:
    return h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)


class AnytimeResidualStream(nn.Module):
    def __init__(self, input_dim: int, stream_dim: int, output_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, stream_dim)
        self.head = nn.Linear(stream_dim, output_dim)

    def initial_state(self, x: Tensor) -> Tensor:
        return self.encoder.forward(x)

    def predict(self, h: Tensor) -> Tensor:
        return self.head.forward(normalize_stream_state(h))

    def forward_step_from_state(self, h_prev: Tensor, block: RefinementBlock) -> Tensor:
        """Advance one boundary, broadcasting over leading candidate axes."""
        activation = torch.tanh(
            normalize_stream_state(h_prev) @ block.read.transpose(-2, -1)
        )
        return h_prev + block.alpha[..., None, None] * (
            activation @ block.write.transpose(-2, -1)
        )

    @overload
    def forward_prefixes(
        self,
        x: Tensor,
        blocks: Sequence[RefinementBlock],
        depths: Iterable[int] | None = None,
        *,
        return_states: Literal[False] = False,
    ) -> dict[int, Tensor]: ...

    @overload
    def forward_prefixes(
        self,
        x: Tensor,
        blocks: Sequence[RefinementBlock],
        depths: Iterable[int] | None = None,
        *,
        return_states: Literal[True],
    ) -> tuple[dict[int, Tensor], dict[int, Tensor]]: ...

    def forward_prefixes(
        self,
        x: Tensor,
        blocks: Sequence[RefinementBlock],
        depths: Iterable[int] | None = None,
        *,
        return_states: bool = False,
    ) -> dict[int, Tensor] | tuple[dict[int, Tensor], dict[int, Tensor]]:
        chosen = set(range(1, len(blocks) + 1) if depths is None else depths)
        if not chosen or any(
            type(k) is not int or not 1 <= k <= len(blocks) for k in chosen
        ):
            raise ValueError("Invalid prefix depth")
        h = self.initial_state(x)
        states, predictions = {}, {}
        for k in range(1, max(chosen) + 1):
            h = self.forward_step_from_state(h, blocks[k - 1])
            if k in chosen:
                predictions[k] = self.predict(h)
                if return_states:
                    states[k] = h
        return (predictions, states) if return_states else predictions

    def forward(self, x: Tensor, blocks: Sequence[RefinementBlock]) -> Tensor:
        return self.forward_prefixes(x, blocks, [len(blocks)])[len(blocks)]


Emitter = Callable[[int, Tensor], RefinementBlock]


def rematerialized_anytime_loss(
    stream: AnytimeResidualStream,
    x: Tensor,
    target: Tensor,
    blocks: Sequence[RefinementBlock] | Emitter,
    *,
    depth: int | None = None,
    checkpointed: bool = True,
) -> Tensor:
    """Mean prefix MSE. A pure zero-based emitter rebuilds weights inside each step.

    Boundary states remain live across steps. Prebuilt blocks retain their original
    graphs. Use a callable for weight as well as activation recomputation.
    """
    if not callable(blocks):
        if depth is not None and depth != len(blocks):
            raise ValueError("Depth must match the supplied blocks")
        depth = len(blocks)
    if depth is None or depth < 1:
        raise ValueError("Specify positive emitter depth or supply nonempty blocks")

    def step(h: Tensor, index: int) -> tuple[Tensor, Tensor]:
        block = blocks(index, h) if callable(blocks) else blocks[index]
        updated = stream.forward_step_from_state(h, block)
        prediction = stream.predict(updated)
        if prediction.shape != target.shape:
            raise ValueError("Expected matching prefix targets")
        return updated, (prediction - target).square().mean()

    h = stream.initial_state(x)
    total = h.new_zeros(())
    for k in range(depth):
        if checkpointed:
            h, loss = checkpoint(step, h, k, use_reentrant=False)
        else:
            h, loss = step(h, k)
        total = total + loss
    return total / depth


StepLossFn = Callable[[Tensor, Tensor], Tensor]


def _check_panel(stream: AnytimeResidualStream, inputs: Tensor, target: Tensor) -> None:
    if (
        inputs.ndim != 2
        or not inputs.numel()
        or inputs.size(1) != stream.encoder.in_features
        or target.shape != (len(inputs), stream.head.out_features)
    ):
        raise ValueError("Expected nonempty input and matching target matrices")


def _check_disjoint_inputs(probes: Tensor, other: Tensor) -> None:
    _, rows = torch.unique(torch.cat((probes, other)), dim=0, return_inverse=True)
    if torch.isin(rows[len(probes) :], rows[: len(probes)]).any():
        raise ValueError("Input rows overlap the probe panel")


def _probe_step(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probe_target: Tensor,
    h_probe: Tensor,
    w_state: Tensor,
    k: int,
) -> tuple[RefinementBlock, Tensor, Tensor]:
    residual = probe_target - stream.predict(h_probe)
    anchors = (
        normalize_stream_state(h_probe) if refiner.config.use_anchor_context else None
    )
    block = refiner.propose_from_state(
        probe_target, residual, w_state, k, anchors
    ).select(0)
    return (
        block,
        stream.forward_step_from_state(h_probe, block),
        refiner.advance_weight_state(w_state, block),
    )


def _rollout_depth(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probes: Tensor,
    probe_target: Tensor,
    depth: int | None,
) -> int:
    depth = refiner.config.depth if depth is None else depth
    _positive(depth)
    _check_panel(stream, probes, probe_target)
    if (
        stream.encoder.out_features != refiner.config.stream_dim
        or probe_target.numel() != refiner.config.fingerprint_dim
    ):
        raise ValueError("Stream and fingerprint dimensions must match the refiner")
    return depth


def rollout_refiner_blocks(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probes: Tensor,
    probe_target: Tensor,
    *,
    depth: int | None = None,
) -> tuple[RefinementBlock, ...]:
    """Collect deterministic blocks using only the probe panel and its target."""
    depth = _rollout_depth(stream, refiner, probes, probe_target, depth)
    h_probe = stream.initial_state(probes)
    w_state = refiner.initial_weight_state(probe_target)
    blocks = []
    for k in range(depth):
        block, h_probe, w_state = _probe_step(
            stream, refiner, probe_target, h_probe, w_state, k
        )
        blocks.append(block)
    return tuple(blocks)


def rematerialized_refiner_anytime_loss(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probes: Tensor,
    probe_target: Tensor,
    fit_inputs: Tensor,
    fit_target: Tensor,
    *,
    depth: int | None = None,
    checkpointed: bool = True,
    loss_fn: StepLossFn | None = None,
) -> Tensor:
    """Average scalar fit losses, replaying emissions from probe and weight states."""
    depth = _rollout_depth(stream, refiner, probes, probe_target, depth)
    _check_panel(stream, fit_inputs, fit_target)
    _check_disjoint_inputs(probes, fit_inputs)

    def step(
        h_fit: Tensor, h_probe: Tensor, w_state: Tensor, k: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        block, h_probe_next, w_state_next = _probe_step(
            stream, refiner, probe_target, h_probe, w_state, k
        )
        h_fit_next = stream.forward_step_from_state(h_fit, block)
        fit_pred = stream.predict(h_fit_next)
        loss = (
            (fit_pred - fit_target).square().mean()
            if loss_fn is None
            else loss_fn(fit_pred, fit_target)
        )
        if loss.ndim != 0:
            raise ValueError("Expected a scalar prefix loss")
        return h_fit_next, h_probe_next, w_state_next, loss

    h_fit = stream.initial_state(fit_inputs)
    h_probe = stream.initial_state(probes)
    w_state = refiner.initial_weight_state(probe_target)
    total = h_fit.new_zeros(())
    for k in range(depth):
        if checkpointed:
            h_fit, h_probe, w_state, loss = checkpoint(
                step, h_fit, h_probe, w_state, k, use_reentrant=False
            )
        else:
            h_fit, h_probe, w_state, loss = step(h_fit, h_probe, w_state, k)
        total = total + loss
    return total / depth


def gradient_parity_error(
    loss: Callable[[bool], Tensor], parameters: Iterable[Tensor]
) -> float:
    """Largest absolute gradient difference over repeated deterministic forwards."""
    inputs = tuple(parameters)
    reference = torch.autograd.grad(loss(False), inputs, allow_unused=True)
    recomputed = torch.autograd.grad(loss(True), inputs, allow_unused=True)
    error = 0.0
    for a, b in zip(reference, recomputed, strict=True):
        if a is None and b is None:
            continue  # Masked branches can be inactive in both runs.
        if a is None or b is None or not (a.isfinite().all() and b.isfinite().all()):
            return float("inf")
        error = max(error, float((a - b).abs().max()))
    return error
