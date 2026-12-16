"""Matched training, standalone prefix evaluation and teacher-paired contrasts."""

from dataclasses import replace
from typing import Any, cast

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    ConditioningMode,
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    RefinerConfig,
    active_parameter_count,
    allocated_parameter_count,
    match_parameter_count,
    rematerialized_anytime_loss,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)
from torch import Tensor

from .dataset import CONFIG, Bank, D, Development, generator

Model = DualStateWeightRefiner | OneShotParallelStreamDecoder
CELLS = ("open_loop", "weight_only", "residual_only", "dual_state")
ARMS = (
    *CELLS,
    "dual_state_with_anchors",
    "one_shot_parallel",
    *CONFIG["weight_tied_vs_depth_indexed"]["arms"],
)
SHORT: list[int] = CONFIG["conditioning"]["depths"]
DEPTHS = SHORT + CONFIG["conditioning"]["extrapolate"]


def refiner(arm: str, seed: int) -> DualStateWeightRefiner:
    if arm not in ARMS:
        raise ValueError("Unknown model")
    torch.manual_seed(seed)
    return DualStateWeightRefiner(
        RefinerConfig(
            512,
            D["stream"],
            D["rank"],
            hidden_dim=D["hidden"],
            depth=D["depth"],
            conditioning_mode=cast(
                ConditioningMode, arm if arm in CELLS else "dual_state"
            ),
            use_anchor_context=arm == "dual_state_with_anchors",
            depth_mode="weight_tied"
            if arm in CONFIG["weight_tied_vs_depth_indexed"]["arms"]
            else "depth_indexed",
            scale_by_residual_norm=arm == "weight_tied_norm_scaled",
        )
    )


def model_for(arm: str) -> Model:
    net = refiner(arm, CONFIG["training"]["seed"])
    return match_parameter_count(net) if arm == "one_shot_parallel" else net


def counts(net: Model) -> dict[str, int]:
    return {
        "allocated_parameter_count": allocated_parameter_count(net),
        "active_parameter_count": active_parameter_count(net),
    }


def draws(size: int, n: int) -> list[tuple[int, Tensor]]:
    cfg = CONFIG["training"]
    rng = generator(cfg["draw_seed"])
    if size != n * cfg["batch"]:
        raise ValueError("One epoch must cover the full query pool")
    return [
        (i, rows)
        for _ in range(cfg["epochs"])
        for i, rows in zip(
            torch.randperm(n, generator=rng).tolist(),
            torch.randperm(size, generator=rng).reshape(n, cfg["batch"]),
            strict=True,
        )
    ]


def train(
    stream: AnytimeResidualStream,
    data: Development,
    train_bank: Bank,
    arm: str,
    lr: float,
) -> Model:
    net = model_for(arm)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for i, rows in draws(len(data.fit), len(train_bank.z)):
        optimizer.zero_grad(set_to_none=True)
        z = train_bank.z[i]
        x, y = data.fit[rows], train_bank.y[i, rows]
        if isinstance(net, DualStateWeightRefiner):
            loss = rematerialized_refiner_anytime_loss(
                stream, net, data.probes, z, x, y, checkpointed=True
            )
        else:
            loss = rematerialized_anytime_loss(
                stream, x, y, net.forward(z), checkpointed=True
            )
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(
            net.parameters(),
            CONFIG["training"]["gradient_clip"],
            error_if_nonfinite=True,
        )
        optimizer.step()
    return net.eval()


@torch.no_grad()
def predictions(
    stream: AnytimeResidualStream,
    net: Model,
    probes: Tensor,
    z: Tensor,
    x: Tensor,
    depths: list[int],
) -> Tensor:
    """Extend the one-shot position grid with its trained step denominator fixed."""

    def predict_one(target: Tensor) -> Tensor:
        if isinstance(net, DualStateWeightRefiner):
            blocks = rollout_refiner_blocks(
                stream, net, probes, target, depth=max(depths)
            )
        else:
            blocks = net.forward(target)
        return torch.stack(list(stream.forward_prefixes(x, blocks, depths).values()))

    if isinstance(net, OneShotParallelStreamDecoder) and max(depths) > net.config.depth:
        extended = OneShotParallelStreamDecoder(replace(net.config, depth=max(depths)))
        extended.load_state_dict(net.state_dict())
        extended.interaction.weight[:, -1].mul_(max(depths) / net.config.depth)
        net = extended.eval()
    return torch.vmap(predict_one, randomness="same", chunk_size=8)(z)


def mse(
    stream: AnytimeResidualStream,
    net: Model,
    p: Tensor,
    z: Tensor,
    x: Tensor,
    y: Tensor,
    depths: list[int],
) -> Tensor:
    return (
        (predictions(stream, net, p, z, x, depths) - y[:, None]).square().mean((-2, -1))
    )


def summarize(values: Tensor) -> dict[str, Any]:
    cfg = CONFIG["bootstrap"]
    idx = torch.randint(
        len(values), (cfg["draws"], len(values)), generator=generator(cfg["seed"])
    )
    samples = values[idx].mean(1)
    return {
        "mean": values.mean(0).tolist(),
        "ci95": torch.quantile(samples, torch.tensor(cfg["quantiles"]), dim=0).tolist(),
        "teacher_values": values.tolist(),
    }


def evaluate(
    stream: AnytimeResidualStream,
    models: dict[str, Model],
    p: Tensor,
    x: Tensor,
    b: Bank,
) -> dict[str, Any]:
    losses = {
        name: mse(stream, net, p, b.z, x, b.y, DEPTHS) for name, net in models.items()
    }
    dual = models["dual_state"]
    shuffle = torch.randperm(
        len(p), generator=generator(CONFIG["conditioning"]["shuffle_seed"])
    )
    losses["zero_prediction"] = (
        b.y.square().mean((1, 2))[:, None].expand(-1, len(DEPTHS))
    )
    losses["shuffled_probe_readings"] = mse(
        stream, dual, p, b.z[:, shuffle], x, b.y, DEPTHS
    )
    swapped = predictions(stream, dual, p, b.z.roll(1, 0), x, DEPTHS)
    losses["competent_sibling_swap"] = (swapped - b.y[:, None]).square().mean((-2, -1))
    donor_error = (swapped - b.y.roll(1, 0)[:, None]).square().mean((-2, -1))
    interaction = (
        losses["dual_state"]
        - losses["weight_only"]
        - losses["residual_only"]
        + losses["open_loop"]
    )
    contrasts = {
        f"{arm}_minus_dual_state": summarize(value - losses["dual_state"])
        for arm, value in losses.items()
        if arm != "dual_state"
    }
    return {
        "claim_tier": "confirmatory",
        "depths": DEPTHS,
        "mse": {
            name: summarize(v) for name, v in losses.items() if name not in ARMS[6:]
        },
        "interaction": summarize(interaction),
        "primary": summarize(interaction[:, : len(SHORT)].mean(1)),
        "swap_recipient_minus_donor_mse": summarize(
            losses["competent_sibling_swap"] - donor_error
        ),
        "contrasts": {
            name: value
            for name, value in contrasts.items()
            if not name.startswith(tuple(ARMS[6:]))
        },
        "weight_tied_vs_depth_indexed": {
            "claim_tier": "exploratory",
            "depth_indexed": summarize(losses["dual_state"]),
            **{arm: summarize(losses[arm]) for arm in ARMS[6:]},
            **{
                name: value
                for name, value in contrasts.items()
                if name.startswith(tuple(ARMS[6:]))
            },
        },
    }
