"""Closed-loop ridge updates in the receiver's live stream coordinates."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .refiner import DualStateWeightRefiner
from .stability import soft_tikhonov_project_read_matrix
from .stream import (
    AnytimeResidualStream,
    StepLossFn,
    _check_panel,
    normalize_stream_state,
)
from .types import RefinementBlock, _positive


def _nonnegative(*values: float) -> None:
    if any(type(x) not in (float, int) or not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected finite nonnegative coefficients")


@dataclass(frozen=True)
class RidgeRefinerConfig:
    stream_dim: int
    rank: int
    depth: int = 8
    ridge: float = 1e-2
    head_ridge: float = 1e-3
    preactivation_scale: float = 0.5
    step_reg: float = 0.0
    monotone_gate: bool = True
    tikhonov_damping: float = 0.0
    num_subspaces: int = 1

    def __post_init__(self) -> None:
        _positive(self.stream_dim, self.rank, self.depth, self.num_subspaces)
        if self.rank > self.stream_dim or self.rank % self.num_subspaces:
            raise ValueError(
                "Rank must fit the stream and divide evenly among subspaces"
            )
        _nonnegative(
            self.ridge,
            self.head_ridge,
            self.preactivation_scale,
            self.step_reg,
            self.tikhonov_damping,
        )
        if min(self.ridge, self.head_ridge, self.preactivation_scale) == 0:
            raise ValueError(
                "Ridge coefficients and preactivation scale must be positive"
            )
        if type(self.monotone_gate) is not bool:
            raise ValueError("Expected a boolean step gate")


@torch.no_grad()
def fit_monotone_step_gate(
    stream: AnytimeResidualStream,
    h_probe: Tensor,
    block: RefinementBlock,
    target: Tensor,
    *,
    loss_fn: StepLossFn | None = None,
    step_reg: float = 0.0,
    max_scale: float = 4.0,
    grid_points: int = 17,
) -> RefinementBlock:
    """Keep the best strict improvement over a no-op on this fixed probe panel."""
    _nonnegative(step_reg, max_scale)
    _positive(grid_points)
    if max_scale == 0 or grid_points < 3 or block.alpha.ndim or h_probe.ndim != 2:
        raise ValueError(
            "Expected one block and a positive interval with at least three points"
        )
    loss = F.mse_loss if loss_fn is None else loss_fn
    prediction = stream.predict(h_probe)
    if not len(h_probe) or (loss_fn is None and prediction.shape != target.shape):
        raise ValueError("Expected a nonempty panel and matching MSE target")

    def score(pred: Tensor) -> float:
        value = loss(pred, target)
        if value.ndim:
            raise ValueError("Expected a scalar probe loss")
        return float(value)

    best = score(prediction)
    if not isfinite(best) or not block.alpha.isfinite():
        raise ValueError("Expected finite baseline loss and gate")
    alpha = torch.zeros_like(block.alpha)
    # Compute exactly the same increment and floating-point operation order as replay.
    delta = (normalize_stream_state(h_probe) @ block.read.T).tanh() @ block.write.T
    if not delta.isfinite().all():
        raise ValueError("Expected a finite stream increment")

    def evaluate(scale: float) -> float:
        nonlocal best, alpha
        candidate = block.alpha * scale
        objective = score(
            stream.predict(h_probe + candidate * delta)
        ) + step_reg * float(candidate.square())
        if not isfinite(objective):
            return float("inf")
        if objective < best:
            best, alpha = objective, candidate
        return objective

    spacing = max_scale / (grid_points - 1)
    scores = [best] + [evaluate(i * spacing) for i in range(1, grid_points)]
    winner = min(range(grid_points), key=scores.__getitem__)
    lo, hi = max(0, winner - 1) * spacing, min(grid_points - 1, winner + 1) * spacing
    ratio = (sqrt(5) - 1) / 2
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    a, b = evaluate(left), evaluate(right)
    for _ in range(16):
        if a <= b:
            hi, right, b = right, left, a
            left = hi - ratio * (hi - lo)
            a = evaluate(left)
        else:
            lo, left, a = left, right, b
            right = lo + ratio * (hi - lo)
            b = evaluate(right)
    return RefinementBlock(block.write, block.read, alpha)


def zero_init_residual_correction(correction: DualStateWeightRefiner) -> None:
    """Start with zero additive factors while leaving hidden features trainable."""
    nn.init.zeros_(correction.output.weight)
    nn.init.zeros_(correction.output.bias)


def _anchor_weights(states: Tensor, count: int) -> Tensor:
    """Choose farthest directions modulo sign and softly assign by squared cosine."""
    if count > len(states):
        raise ValueError("Need at least one probe per subspace")
    if count == 1:
        return states.new_ones((1, len(states)))
    unit = F.normalize(states, dim=1)
    norms = states.square().sum(1)
    index = norms.argmax()
    affinities = []
    closest = states.new_zeros(len(states))
    for _ in range(count):
        similarity = (unit @ unit[index]).square()
        affinities.append(similarity)
        closest = torch.maximum(closest, similarity)
        index = closest.masked_fill(norms == 0, float("inf")).argmin()
    # Orthogonal probes must contribute zero, even when ridge is very small.
    scores = torch.stack(affinities)
    mass = scores.sum(0)
    return torch.where(mass > 0, scores / mass.clamp_min(1e-30), 1.0 / count)


@torch.no_grad()
def _ridge_factors(
    config: RidgeRefinerConfig,
    states: Tensor,
    residual: Tensor,
    head: Tensor,
) -> tuple[Tensor, Tensor]:
    """Treat the analytic proposal as fixed when fitting additive corrections."""
    x, w = states.double(), head.double()
    eye = torch.eye(config.stream_dim, dtype=x.dtype, device=x.device)
    pullback = torch.linalg.solve(w.T @ w + config.head_ridge * eye, w.T)
    delta = residual.double() @ pullback.T
    rank = config.rank // config.num_subspaces
    scale = config.preactivation_scale
    reads, writes = [], []
    for weights in _anchor_weights(x, config.num_subspaces):
        weighted = x.T * (weights / weights.sum())
        operator = torch.linalg.solve(
            weighted @ x + config.ridge * eye, weighted @ delta
        )
        u, singular, vh = torch.linalg.svd(operator, full_matrices=False)
        # Row activations multiply read.T @ write.T, giving U diag(S) Vh.
        reads.append(scale * u[:, :rank].T)
        writes.append(((singular[:rank] / scale)[:, None] * vh[:rank]).T)
    return torch.cat(writes, 1).to(states), torch.cat(reads).to(states)


class ClosedLoopRidgeResidualRefiner(nn.Module):
    """Refit an operator at each probe boundary, optionally learning factor offsets."""

    def __init__(
        self,
        config: RidgeRefinerConfig,
        learned_correction: DualStateWeightRefiner | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.learned_correction = learned_correction
        if learned_correction is not None:
            cfg = learned_correction.config
            if (cfg.stream_dim, cfg.rank) != (config.stream_dim, config.rank):
                raise ValueError("Correction width and rank must match the ridge block")
            zero_init_residual_correction(learned_correction)

    def emit_block(
        self,
        stream: AnytimeResidualStream,
        h_probe: Tensor,
        target: Tensor,
        weight_state: Tensor | None = None,
        step_index: int = 0,
        *,
        loss_fn: StepLossFn | None = None,
        logit_space: bool = False,
        protected_anchors: Tensor | None = None,
    ) -> RefinementBlock:
        """Use raw protected stream states, and probability targets in logit mode."""
        cfg = self.config
        if (
            h_probe.ndim != 2
            or not len(h_probe)
            or h_probe.size(1) != cfg.stream_dim
            or stream.head.in_features != cfg.stream_dim
            or target.shape != (len(h_probe), stream.head.out_features)
            or type(step_index) is not int
            or step_index < 0
            or not target.isfinite().all()
            or not h_probe.isfinite().all()
        ):
            raise ValueError(
                "Expected aligned finite probe states, targets and a nonnegative step"
            )
        target = target.to(h_probe)
        pred = stream.predict(h_probe)
        if logit_space:
            if (target < 0).any() or not torch.allclose(
                target.sum(-1), torch.ones_like(target[:, 0])
            ):
                raise ValueError("Expected probability targets on the simplex")
            logs = target.clamp_min(torch.finfo(target.dtype).eps).log()
            residual = (logs - logs.mean(-1, keepdim=True)) - (
                pred - pred.mean(-1, keepdim=True)
            )
            if loss_fn is None:
                loss_fn = F.cross_entropy
        else:
            residual = target - pred
        states = normalize_stream_state(h_probe)
        write, read = _ridge_factors(cfg, states, residual, stream.head.weight)
        if protected_anchors is not None and cfg.tikhonov_damping:
            anchors = normalize_stream_state(protected_anchors)
            read = soft_tikhonov_project_read_matrix(
                read, anchors, cfg.tikhonov_damping
            )
        correction = self.learned_correction
        if correction is not None:
            if weight_state is None:
                weight_state = correction.initial_weight_state(target)
            offset = correction.propose_from_state(
                target, residual, weight_state, step_index, states
            ).select(0)
            write, read = write + offset.write, read + offset.read
        block = RefinementBlock(write, read, h_probe.new_ones(()))
        if not cfg.monotone_gate:
            return block
        return fit_monotone_step_gate(
            stream, h_probe, block, target, loss_fn=loss_fn, step_reg=cfg.step_reg
        )

    def rollout(
        self,
        stream: AnytimeResidualStream,
        probes: Tensor,
        target: Tensor,
        *,
        depth: int | None = None,
        loss_fn: StepLossFn | None = None,
        logit_space: bool = False,
        protected_anchors: Tensor | None = None,
    ) -> tuple[RefinementBlock, ...]:
        """Emit a fixed path using only probe observations and optional anchors."""
        depth = self.config.depth if depth is None else depth
        _positive(depth)
        _check_panel(stream, probes, target)
        h = stream.initial_state(probes)
        correction = self.learned_correction
        state = None if correction is None else correction.initial_weight_state(h)
        blocks = []
        for k in range(depth):
            block = self.emit_block(
                stream,
                h,
                target,
                state,
                k,
                loss_fn=loss_fn,
                logit_space=logit_space,
                protected_anchors=protected_anchors,
            )
            blocks.append(block)
            h = stream.forward_step_from_state(h, block)
            if correction is not None and state is not None:
                state = correction.advance_weight_state(state, block)
        return tuple(blocks)
