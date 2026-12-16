"""Matched autoregressive and parallel low-rank block decoders."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .atoms import WeightAtomEncoder
from .types import RefinementBlock, RefinerConfig


def _positions(steps: Tensor, width: int) -> Tensor:
    indices = torch.arange(width, device=steps.device, dtype=steps.dtype)
    angles = steps[..., None] * torch.exp(
        -math.log(10000.0) * (2 * (indices // 2)) / width
    )
    return torch.where(indices % 2 == 0, angles.sin(), angles.cos())


class _BlockDecoder(nn.Module):
    def __init__(self, config: RefinerConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        self.target = nn.Linear(config.fingerprint_dim, hidden)
        self.feedback = nn.Linear(config.fingerprint_dim, hidden)
        self.anchor = nn.Linear(config.stream_dim, hidden)
        self.combine = nn.Linear(4 * hidden, hidden)
        self.output = nn.Linear(hidden, 2 * config.stream_dim * config.rank + 1)

    def _decode(self, features: Tensor, scale: Tensor) -> RefinementBlock:
        hidden = self.combine.forward(features).tanh()
        raw = self.output.forward(hidden)
        d, r = self.config.stream_dim, self.config.rank
        shape = (*raw.shape[:-1], d, r)
        write = raw[..., : d * r].reshape(shape)
        read = raw[..., d * r : -1].reshape(*raw.shape[:-1], r, d)
        return RefinementBlock(write, read, scale * raw[..., -1].tanh())


class DualStateWeightRefiner(_BlockDecoder):
    """Emit one block or a batch of proposals for a single probe panel."""

    def __init__(self, config: RefinerConfig) -> None:
        super().__init__(config)
        self.atoms = WeightAtomEncoder(config.stream_dim, config.hidden_dim)

    def initial_weight_state(self, reference: Tensor) -> Tensor:
        return reference.new_zeros((self.config.hidden_dim,))

    def advance_weight_state(
        self, weight_state: Tensor, block: RefinementBlock
    ) -> Tensor:
        return 0.5 * weight_state + self.atoms.forward(block)

    def propose(
        self,
        target: Tensor,
        residual: Tensor,
        history: Sequence[RefinementBlock],
        anchors: Tensor | None = None,
        *,
        count: int = 1,
        generator: torch.Generator | None = None,
    ) -> RefinementBlock:
        state = self.initial_weight_state(target)
        for block in history:
            state = self.advance_weight_state(state, block)
        return self.propose_from_state(
            target,
            residual,
            state,
            len(history),
            anchors,
            count=count,
            generator=generator,
        )

    def propose_from_state(
        self,
        target: Tensor,
        residual: Tensor,
        weight_state: Tensor,
        step_index: int,
        anchors: Tensor | None = None,
        *,
        count: int = 1,
        generator: torch.Generator | None = None,
    ) -> RefinementBlock:
        """The first proposal is deterministic. Extra proposals use normal latents."""
        cfg = self.config
        if (
            type(count) is not int
            or count < 1
            or type(step_index) is not int
            or step_index < 0
            or target.numel() != cfg.fingerprint_dim
            or residual.shape != target.shape
            or weight_state.shape != (cfg.hidden_dim,)
        ):
            raise ValueError("Invalid proposal count, step or state shape")
        encoded = self.target.forward(target.flatten())
        if cfg.depth_mode == "depth_indexed":
            encoded = encoded + _positions(
                target.new_tensor(step_index + 1), cfg.hidden_dim
            )
        zero = torch.zeros_like(encoded)
        weights = weight_state if cfg.uses_weights else zero
        feedback, context = zero, zero
        scale = residual.norm() if cfg.uses_residual_norm else encoded.new_ones(())
        if cfg.uses_feedback:
            delta = residual.flatten()
            if cfg.uses_residual_norm:
                delta = delta / scale.clamp_min(torch.finfo(delta.dtype).eps)
            feedback = self.feedback.forward(delta)
        if cfg.use_anchor_context:
            if (
                anchors is None
                or anchors.ndim != 2
                or not len(anchors)
                or anchors.size(1) != cfg.stream_dim
            ):
                raise ValueError("Expected a nonempty anchor matrix of stream width")
            context = self.anchor.forward(anchors).tanh().mean(0)
        latents = torch.cat(
            (
                zero[None],
                torch.randn(
                    count - 1,
                    cfg.hidden_dim,
                    device=target.device,
                    dtype=target.dtype,
                    generator=generator,
                ),
            )
        )
        features = torch.cat(
            (
                encoded + latents,
                feedback.expand_as(latents),
                weights.expand_as(latents),
                context.expand_as(latents),
            ),
            dim=-1,
        )
        return self._decode(features, scale)

    def forward(
        self,
        target: Tensor,
        residual: Tensor,
        history: Sequence[RefinementBlock],
        anchors: Tensor | None = None,
    ) -> RefinementBlock:
        return self.propose(target, residual, history, anchors).select(0)


AutoregressiveWeightRefiner = DualStateWeightRefiner


class OneShotParallelStreamDecoder(_BlockDecoder):
    """Decode all fixed depths from target features and positions in one batch."""

    def __init__(self, config: RefinerConfig) -> None:
        super().__init__(config)
        self.interaction = nn.Linear(2 * config.stream_dim + 1, config.hidden_dim)

    def forward(self, target: Tensor) -> tuple[RefinementBlock, ...]:
        cfg = self.config
        if target.numel() != cfg.fingerprint_dim:
            raise ValueError("Unexpected fingerprint size")
        z = target.flatten()
        steps = torch.arange(1, cfg.depth + 1, dtype=z.dtype, device=z.device)
        # Fixed features use the same projection sizes as the feedback branches.
        phase = _positions(steps, cfg.stream_dim)
        coordinates = z.repeat(math.ceil(cfg.stream_dim / len(z)))[: cfg.stream_dim]
        interactions = torch.cat(
            (phase, phase * coordinates, (steps / cfg.depth)[:, None]), dim=-1
        )
        position = _positions(steps, cfg.hidden_dim)
        features = torch.cat(
            (
                self.target.forward(z) + position,
                self.feedback.forward(z.square()).expand_as(position),
                self.interaction.forward(interactions).tanh(),
                self.anchor.forward(phase + coordinates).tanh(),
            ),
            dim=-1,
        )
        blocks = self._decode(features, z.new_ones(()))
        return tuple(blocks.select(i) for i in range(cfg.depth))


def allocated_parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def active_parameter_count(
    refiner: DualStateWeightRefiner | OneShotParallelStreamDecoder,
) -> int:
    """Count enabled branches and their input columns in the shared combiner."""
    count = allocated_parameter_count(refiner)
    if isinstance(refiner, OneShotParallelStreamDecoder):
        return count
    cfg = refiner.config
    for enabled, branch in (
        (cfg.uses_feedback, refiner.feedback),
        (cfg.uses_weights, refiner.atoms),
        (cfg.use_anchor_context, refiner.anchor),
    ):
        if not enabled:
            count -= allocated_parameter_count(branch) + cfg.hidden_dim**2
    return count


def match_parameter_count(
    refiner: DualStateWeightRefiner,
) -> OneShotParallelStreamDecoder:
    reference = next(refiner.parameters())
    control = OneShotParallelStreamDecoder(refiner.config).to(reference)
    if allocated_parameter_count(control) != allocated_parameter_count(refiner):
        raise ValueError("Parameter counts differ")
    return control
