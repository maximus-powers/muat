"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge
from torch import Tensor

DONORS = ("large",)


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    n = len(fit)
    end = len(teachers[0])
    a, b = teachers[0], z[:end]
    # Solve Procrustes on the joint supported span, without a dense vocabulary SVD.
    q = torch.linalg.qr(torch.cat((a[:n], b[:n])).T).Q
    u, _, vt = torch.linalg.svd((a[:n] @ q).T @ (b[:n] @ q))
    aligned = a @ q @ u @ vt @ q.T
    gate = (aligned[n:] - b[n:]).square().mean() < (a[n:] - b[n:]).square().mean()
    report["orthogonal_gate"] = bool(gate)
    return ridge(x[:n], 0.25 * ((aligned if gate else a)[:n] - b[:n]))


MULTILAYER = False
