"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge
from behavioral_algebra import fit_lcb_router
from behavioral_algebra.post_emergence_flow import ScaleFlow

DONORS = ("large", "small", "compact")


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    n = len(fit)
    large, small, compact = [v[:n] for v in teachers]
    probs = [v.softmax(-1) for v in (compact, small, z[:n])]
    forecast = (
        ScaleFlow((135, 360, 500), 0.25, 1.0)
        .forecast(probs[0], probs[1], probs[2], 1500, torch.ones(n, dtype=torch.bool))
        .log()
    )
    forecast -= forecast.mean(1, keepdim=True)
    options = torch.stack([small, large, forecast], dim=1)
    # Leave one teacher out of the consensus used to score its agreement.
    agreement = (
        -(options - (options.sum(1, keepdim=True) - options) / 2).square().mean(-1)
    )
    router = fit_lcb_router(fit, agreement, k=4, z=1.645)
    selected = router.route(fit)
    report["route_counts"] = selected.bincount(minlength=3).tolist()
    return ridge(x[:n], 0.25 * (options[torch.arange(n), selected] - z[:n]))


MULTILAYER = False
