"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge

DONORS = ("large", "small")


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    n = len(fit)
    pooled = torch.stack(teachers).mean(0)
    return ridge(x[:n], 0.25 * (pooled[:n] - z[:n]))


MULTILAYER = False
