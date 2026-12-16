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
        """The first proposal is deterministic. Extra proposals use normal latents."""
        cfg = self.config
        if (
            count < 1
            or target.numel() != cfg.fingerprint_dim
            or residual.shape != target.shape
        ):
            raise ValueError("Invalid proposal count or fingerprint shape")
        mode = cfg.conditioning_mode
        encoded = self.target.forward(target.flatten())
        zero = torch.zeros_like(encoded)
        weights, feedback, context = zero, zero, zero
        norm = residual.norm()
        scale = norm.new_ones(())
        if cfg.depth_mode == "weight_tied":
            scale = norm
        else:
            encoded = encoded + _positions(
                target.new_tensor(len(history) + 1), cfg.hidden_dim
            )
        if mode in ("residual_only", "dual_state"):
            delta = residual.flatten()
            if cfg.depth_mode == "weight_tied":
                delta = delta / norm.clamp_min(torch.finfo(delta.dtype).eps)
            feedback = self.feedback.forward(delta)
        if mode in ("weight_only", "dual_state"):
            for block in history:
                weights = 0.5 * weights + self.atoms.forward(block)
        if mode == "dual_state":
            if (
                anchors is None
                or anchors.ndim != 2
                or not len(anchors)
                or anchors.size(1) != cfg.stream_dim
            ):
                raise ValueError("Dual state requires a nonempty anchor matrix")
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


def match_parameter_count(
    refiner: DualStateWeightRefiner,
) -> OneShotParallelStreamDecoder:
    reference = next(refiner.parameters())
    control = OneShotParallelStreamDecoder(refiner.config).to(reference)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in refiner.parameters()
    ):
        raise ValueError("Parameter counts differ")
    return control
