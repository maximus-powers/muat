"""Natural-parameter extrapolation on an uneven log-size grid."""

from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import Tensor

from .targets import (
    _coordinates,
    fit_temperature_scaling_control,
    verify_valid_alphabet_competence,
)


def competent(losses: Tensor, alphabet: int, margin: float) -> bool:
    """Use three development NLLs for one cluster. Invalid data is an error."""
    if (
        losses.shape != (3,)
        or not losses.isfinite().all()
        or (losses < 0).any()
        or type(alphabet) is not int
        or alphabet < 2
        or not isfinite(margin)
        or margin < 0
    ):
        raise ValueError("Invalid competence panel")
    try:
        verify_valid_alphabet_competence(
            losses[:, None],
            losses.new_tensor([log(alphabet)], dtype=torch.float64),
            [alphabet],
            [0, 0, 0],
            competence_margin=margin,
            alphabet_margin=margin,
        )
    except ValueError:
        return False
    return True


def _gaps(sizes: tuple[float, float, float]) -> tuple[float, float]:
    a, b, c = sizes
    if not (0 < a < b < c and isfinite(c)):
        raise ValueError("Expected three increasing positive finite sizes")
    return log(b / a), log(c / b)


def _anchors(
    first: Tensor, middle: Tensor, last: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    if (
        first.ndim != 2
        or first.shape != middle.shape
        or first.shape != last.shape
        or first.size(1) < 2
    ):
        raise ValueError("Expected aligned item-by-choice probabilities")
    return (
        _coordinates(first, True),
        _coordinates(middle, True),
        _coordinates(last, True),
    )


@dataclass(frozen=True)
class ScaleFlow:
    sizes: tuple[float, float, float]
    damping: float
    temperature: float
    penalty: float = 1.0

    def __post_init__(self) -> None:
        _gaps(self.sizes)
        if (
            not 0 <= self.damping <= 1
            or not 0 < self.temperature < float("inf")
            or not 0 <= self.penalty < float("inf")
        ):
            raise ValueError("Invalid flow parameters")

    def forecast(
        self,
        first: Tensor,
        middle: Tensor,
        last: Tensor,
        target: float,
        gate: Tensor,
        *,
        reverse: bool = False,
    ) -> Tensor:
        """Penalize acceleration relative to speed. Failed rows are exact identities."""
        x, y, z = _anchors(first, middle, last)
        h, g = _gaps(self.sizes)
        if (
            not self.sizes[-1] < target < float("inf")
            or gate.dtype != torch.bool
            or gate.shape != (len(x),)
        ):
            raise ValueError(
                "Expected a larger target and one boolean decision per row"
            )
        previous = (y - x) / h
        velocity = (z - y) / g
        acceleration = 2 * (velocity - previous) / (h + g)
        horizon = log(target / self.sizes[-1])
        speed = velocity.norm(dim=1, keepdim=True)
        curvature = (
            horizon * acceleration.norm(dim=1, keepdim=True) / speed.clamp_min(1e-12)
        )
        step = self.damping * horizon / (1 + self.penalty * curvature.square())
        shifted = z + (-1 if reverse else 1) * step * velocity
        return torch.where(
            gate[:, None] & (step * speed > 0), shifted.softmax(-1), last
        )


def calibrate_flow(
    first: Tensor,
    middle: Tensor,
    last: Tensor,
    sizes: tuple[float, float, float],
    *,
    penalty: float = 1.0,
) -> ScaleFlow:
    """Tune the first secant and a separate temperature control on validation only."""
    x, y, _ = _anchors(first, middle, last)
    h, g = _gaps(sizes)

    def risk(damping: float) -> float:
        logits = y + damping * g * (y - x) / h
        return float(-(last * logits.log_softmax(-1)).sum(1).mean())

    damping = min((0.0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0), key=risk)
    return ScaleFlow(sizes, damping, fit_temperature_scaling_control(y, last), penalty)
