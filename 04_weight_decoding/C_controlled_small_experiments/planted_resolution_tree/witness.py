"""A scalar obstruction and a neural completion with a fixed signed read."""

from fractions import Fraction
from typing import Any

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    DualStateWeightRefiner,
    RefinementBlock,
)
from torch import Tensor

from .dataset import CONFIG, generator, receiver
from .experiments import CELLS, counts, refiner


def analytic() -> dict[str, Any]:
    # In Lean the first weight is the sign. The completion is free.
    def loss(s: int, c: int) -> int:
        return (s * s - 1 + c * s - 1) ** 2

    signs = (-1, 1)
    assert all(loss(s, s) == 0 and loss(s, 0) == 1 for s in signs)
    # For the alternate polynomial, t is the squared free first weight.
    t = Fraction(1, 2)
    assert (t - 1) ** 2 + t == Fraction(3, 4)
    return {
        "claim_tier": "confirmatory",
        "lean": {
            "target": 1,
            "signs": signs,
            "blind_mean": "1 + c^2",
            "blind_worst": "(1 + abs(c))^2",
            "minimax_squared": 1,
            "minimum_mean_squared": 1,
            "conditioned": "c = sign",
            "conditioned_squared": 0,
        },
        "alternate_polynomial": {
            "loss": "(w^2 - 1 + v*w)^2",
            "blind_mean": "(w^2 - 1/2)^2 + 3/4",
            "minimum_mean_squared": "3/4",
            "minimax_squared": 1,
            "blind_worst": "(abs(w^2 - 1) + abs(w))^2",
            "conditioned_root": "w = (-v + sqrt(5))/2",
        },
    }


def witness_stream() -> AnytimeResidualStream:
    stream = receiver()
    stream.head.weight[2:].zero_()
    stream.head.bias[2] = 0.25
    return stream


def first(sign: int) -> RefinementBlock:
    if sign not in (-1, 1):
        raise ValueError("Expected a sign")
    read = torch.zeros(4, 32)
    write = torch.zeros(32, 4)
    read[:, 15] = 1
    write[16, :] = sign * 0.5
    return RefinementBlock(write, read, torch.tensor(1.0))


def completion(angle: Tensor) -> RefinementBlock:
    """Rotate a unit write between a visible and an unused coordinate."""
    read = torch.zeros(4, 32)
    read[0, 16] = 1
    write = torch.zeros(32, 4)
    write[17, 0] = angle.sin()
    write[18, 0] = angle.cos()
    return RefinementBlock(write, read, torch.tensor(1.0))


def target(stream: AnytimeResidualStream, x: Tensor, sign: int) -> Tensor:
    return stream.forward(x, [first(sign), completion(torch.tensor(sign * 0.8))])


def emission(
    net: DualStateWeightRefiner,
    stream: AnytimeResidualStream,
    p: Tensor,
    actual: int,
    observed: int,
) -> Tensor:
    z = target(stream, p, actual)
    residual = z - stream.forward(p, [first(actual)])
    state = net.advance_weight_state(net.initial_weight_state(z), first(observed))
    proposal = net.propose_from_state(z, residual, state, 1).select(0)
    return proposal.write[17, 0]


def branch(
    net: DualStateWeightRefiner,
    stream: AnytimeResidualStream,
    p: Tensor,
    x: Tensor,
    actual: int,
    observed: int,
) -> tuple[Tensor, Tensor]:
    angle = emission(net, stream, p, actual, observed)
    result = stream.forward(x, [first(actual), completion(angle)])
    return angle.sin(), (result - target(stream, x, actual)).square().mean()


def fit_witness(p: Tensor, fit: Tensor) -> dict[str, DualStateWeightRefiner]:
    cfg = CONFIG["witness"]
    stream = witness_stream()
    nets = {arm: refiner(arm, cfg["seed"]) for arm in CELLS}
    for net in nets.values():
        rng = generator(cfg["seed"])
        opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
        for _ in range(cfg["steps"]):
            rows = fit[torch.randint(len(fit), (cfg["batch"],), generator=rng)]
            opt.zero_grad(set_to_none=True)
            loss = torch.stack(
                [branch(net, stream, p, rows, s, s)[1] for s in (-1, 1)]
            ).mean()
            torch.autograd.backward(loss)
            opt.step()
        net.eval()
    return nets


@torch.no_grad()
def check_symmetry(p: Tensor, x: Tensor) -> dict[str, float]:
    stream = witness_stream()
    probes = [
        stream.forward_step_from_state(stream.initial_state(p), first(s))
        for s in (-1, 1)
    ]
    z = target(stream, p, 1)
    if not (
        torch.equal(probes[0], probes[1])
        and torch.equal(z, target(stream, p, -1))
        and z.norm() > 0
    ):
        raise ValueError("Probe ambiguity broken")
    minus, plus = (stream.forward(x, [first(s)])[:, 0] for s in (-1, 1))
    if not (torch.equal(minus, -plus) and plus.square().mean() > 0):
        raise ValueError("Missing opposite effects")
    floor = target(stream, x, 1)[:, 1].square().mean() / 4
    return {
        "probe_target_norm": float(z.norm()),
        "anchor_max_difference": float((probes[0] - probes[1]).abs().max()),
        "prediction_max_difference": float(
            (stream.predict(probes[0]) - stream.predict(probes[1])).abs().max()
        ),
        "residual_max_difference": float(
            (
                (z - stream.predict(probes[0]))
                - (target(stream, p, -1) - stream.predict(probes[1]))
            )
            .abs()
            .max()
        ),
        "opposite_axis_energy": float(plus.square().mean()),
        "blind_floor": float(floor),
    }


@torch.no_grad()
def witness_report(
    nets: dict[str, DualStateWeightRefiner], p: Tensor, x: Tensor
) -> dict[str, Any]:
    stream = witness_stream()
    symmetry = check_symmetry(p, x)
    rows: dict[str, Any] = {}
    for arm, net in nets.items():
        values = {
            label: tuple(map(float, branch(net, stream, p, x, s, t)))
            for label, s, t in (
                ("plus", 1, 1),
                ("minus", -1, -1),
                ("plus_swap", 1, -1),
                ("minus_swap", -1, 1),
            )
        }
        if (
            values["plus_swap"][0] != values["minus"][0]
            or values["minus_swap"][0] != values["plus"][0]
        ):
            raise ValueError("Intervention changed another input")
        mean = (values["plus"][1] + values["minus"][1]) / 2
        flips = values["plus"][0] * values["minus"][0] < 0
        if not net.config.uses_weights and (
            values["plus"] != values["plus_swap"]
            or mean + 1e-6 < symmetry["blind_floor"]
        ):
            raise ValueError("Blind control failed")
        rows[arm] = {
            **counts(net),
            "branches": {
                key: {"signed_write": a, "mse": b} for key, (a, b) in values.items()
            },
            "mean_mse": mean,
            "swap_mean_mse": (values["plus_swap"][1] + values["minus_swap"][1]) / 2,
            "swap_flips_sign": flips,
        }
    return {
        "claim_tier": "confirmatory",
        "analytic": analytic(),
        "symmetry": symmetry,
        "arms": rows,
    }
