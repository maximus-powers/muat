"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge

DONORS = ("ssm",)


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    n = len(fit)
    goal = teachers[0][:n] - z[:n]
    update = torch.zeros((x.shape[1], goal.shape[1]), dtype=x.dtype)
    for step in range(3):
        error = goal - x[:n] @ update
        selected = error.square().mean(1).topk(n if step == 0 else n // 2).indices
        update += 0.15 * ridge(x[selected], error[selected])
    report["recursive_steps"] = 3
    return update


MULTILAYER = False
