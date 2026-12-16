"""Validation selection and fixed-policy measurement for compression and search."""

from itertools import pairwise, product
from typing import Any

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    BeamSearchConfig,
    DualStateWeightRefiner,
    Evaluation,
    candidate_block_beam_search,
    compare_beam_vs_iso_flop_greedy,
    prefix_depth_compression_metrics,
)
from torch import Tensor, nn

from .dataset import CONFIG, Bank, Development, generator, planted
from .experiments import predictions, summarize

COMP = CONFIG["prefix_depth_compression"]
SEARCH = CONFIG["candidate_block_beam_search"]


class DeepBank(nn.Module):
    """Independent residual MLPs batched along the teacher axis."""

    def __init__(self, keys: list[int]) -> None:
        super().__init__()
        width = COMP["width"]
        dims = [16] + [width] * (COMP["depth"] - 1) + [4]
        rngs = [generator(i) for i in keys]
        self.weights = nn.ParameterList(
            [
                nn.Parameter(
                    torch.stack([torch.randn(a, b, generator=g) / a**0.5 for g in rngs])
                )
                for a, b in pairwise(dims)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        h = (x @ self.weights[0]).tanh()
        for w in list(self.weights)[1:-1]:
            h = h + 0.1 * (h @ w).tanh()
        return torch.matmul(h, self.weights[-1])


def fit_deep(
    stream: AnytimeResidualStream, fit: Tensor, keys: list[int]
) -> tuple[DeepBank, dict[str, Any]]:
    net = DeepBank(keys)
    opt = torch.optim.SGD(net.parameters(), lr=COMP["learning_rate"])
    rng = generator(keys[0] + 700)
    x = fit[:512]
    y = stream.forward(x, planted(keys))

    def error() -> list[float]:
        return list((net.forward(x) - y).detach().square().mean((1, 2)).tolist())

    initial = error()
    for _ in range(COMP["steps"]):
        idx = torch.randint(len(x), (64,), generator=rng)
        noise = COMP["noise"] * torch.randn(y[:, idx].shape, generator=rng)
        opt.zero_grad(set_to_none=True)
        (net.forward(x[idx]) - y[:, idx] - noise).square().mean((1, 2)).sum().backward()
        opt.step()
    return net.eval(), {
        "initial_fit_mse": initial,
        "final_fit_mse": error(),
        "parameters_per_teacher": sum(p.numel() for p in net.parameters()) // len(keys),
    }


def select_depth(fidelity: Tensor, minimum: int | None) -> int:
    return int(fidelity.argmax()) + 1 if minimum is None else minimum


@torch.no_grad()
def compression(
    stream: AnytimeResidualStream,
    net: DualStateWeightRefiner,
    deep: DeepBank,
    p: Tensor,
    x: Tensor,
    selected: int | None = None,
) -> dict[str, Any]:
    subject = deep.forward(x)
    z = deep.forward(p)
    directions = torch.randn(x.shape, generator=generator(COMP["perturbation_seed"]))
    perturb = torch.tensor(COMP["radii"])[:, None, None] * nn.functional.normalize(
        directions, dim=-1
    )
    depths = list(range(1, 9))
    clean = predictions(stream, net, p, z, x, depths)
    noisy = torch.stack(
        [predictions(stream, net, p, z, x + delta, depths) for delta in perturb]
    )
    metrics = prefix_depth_compression_metrics(
        subject.flatten(0, 1),
        clean.transpose(0, 1).flatten(1, 2),
        noisy.transpose(1, 2).flatten(2, 3),
        perturb.repeat(1, len(subject), 1),
        tau=COMP["tau"],
    )
    k = (
        select_depth(metrics.fidelity, metrics.minimum_depth)
        if selected is None
        else selected
    )
    return {
        "claim_tier": "exploratory",
        "selected_depth": k,
        "descriptive_minimum_depth": metrics.minimum_depth,
        "fidelity": metrics.fidelity.tolist(),
        "sensitivity": metrics.sensitivity.tolist(),
        "degradation": metrics.degradation.tolist(),
        "at_selected_depth": {
            "fidelity": float(metrics.fidelity[k - 1]),
            "sensitivity": float(metrics.sensitivity[k - 1]),
            "degradation": metrics.degradation[:, k - 1].tolist(),
        },
        "teacher_fidelity": summarize(
            1
            - (clean - subject[:, None]).square().mean((2, 3))
            / subject.square().mean((1, 2))[:, None]
        ),
    }


@torch.no_grad()
def search_selection(
    stream: AnytimeResidualStream,
    net: DualStateWeightRefiner,
    data: Development,
    b: Bank,
) -> dict[str, Any]:
    grid = []
    for c, d in product(SEARCH["collateral_weight"], SEARCH["damping"]):
        cfg = BeamSearchConfig(8, 4, 1, c, d)
        losses = []
        for i, z in enumerate(b.z):
            run = candidate_block_beam_search(
                stream,
                net,
                data.probes,
                z,
                cfg,
                generator=generator(SEARCH["seed"] + i),
            )
            losses.append(
                (stream.forward(data.val, run.blocks) - b.y[i]).square().mean()
            )
        grid.append(
            {
                "collateral_weight": c,
                "damping": d,
                "validation_mse": summarize(torch.stack(losses)),
            }
        )
    chosen = min(
        grid,
        key=lambda row: (
            row["validation_mse"]["mean"],
            row["collateral_weight"],
            row["damping"],
        ),
    )
    return {
        "claim_tier": "exploratory",
        "grid": grid,
        "selected": {k: chosen[k] for k in ("collateral_weight", "damping")},
    }


def record(e: Evaluation) -> dict[str, Any]:
    s = e.search
    return {
        "probe_losses": s.probe_losses,
        "heldout_losses": e.heldout_losses,
        "generalization_gaps": e.generalization_gaps,
        "forward_blocks": s.forward_blocks,
        "projection_flops": s.projection_flops,
        "atom_updates": s.atom_updates,
        "seconds": s.seconds,
    }


@torch.no_grad()
def search_report(
    stream: AnytimeResidualStream,
    net: DualStateWeightRefiner,
    data: Development,
    b: Bank,
    x: Tensor,
    chosen: dict[str, float],
) -> dict[str, Any]:
    rows = []
    for width in SEARCH["widths"]:
        for keep in [1, *SEARCH["keep"]]:
            if keep > width:
                continue
            cfg = BeamSearchConfig(
                8, width, keep, chosen["collateral_weight"], chosen["damping"]
            )
            runs = []
            for i, z in enumerate(b.z):
                rng = generator(SEARCH["seed"] + i)
                if keep == 1:
                    result = compare_beam_vs_iso_flop_greedy(
                        stream,
                        net,
                        data.probes,
                        z,
                        x,
                        b.y[i],
                        data.spec,
                        cfg,
                        generator=rng,
                    )
                    runs.append(
                        {
                            "beam": record(result.beam),
                            "same_depth_greedy": record(result.same_depth_greedy),
                            "iso_flop_greedy": record(result.iso_flop_greedy),
                        }
                    )
                else:
                    run = candidate_block_beam_search(
                        stream, net, data.probes, z, cfg, generator=rng
                    )
                    losses = tuple(
                        float((prediction - b.y[i]).square().mean())
                        for prediction in stream.forward_prefixes(
                            x, run.blocks
                        ).values()
                    )
                    gaps = tuple(
                        a - bp for a, bp in zip(losses, run.probe_losses, strict=True)
                    )
                    runs.append({"beam": record(Evaluation(run, losses, gaps))})
            final = {
                name: torch.tensor([item[name]["heldout_losses"][-1] for item in runs])
                for name in runs[0]
            }
            rows.append(
                {
                    "width": width,
                    "keep": keep,
                    "per_teacher": runs,
                    "final_mse": {k: summarize(v) for k, v in final.items()},
                    "paired_beam_minus_greedy": {
                        k: summarize(final["beam"] - v)
                        for k, v in final.items()
                        if k != "beam"
                    },
                }
            )
    return {"claim_tier": "exploratory", "selected": chosen, "comparisons": rows}
