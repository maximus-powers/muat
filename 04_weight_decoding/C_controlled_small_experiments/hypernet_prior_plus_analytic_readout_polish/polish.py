"""Probe-only block updates with a separate acceptance panel."""

import torch
from torch import Tensor
from weight_decoding.stability import (  # type: ignore[import-untyped]
    soft_tikhonov_project_read_matrix,
)

from model import forward, predict

Panel = tuple[Tensor, Tensor]
LAMBDAS = (0.001, 0.01, 0.1, 1.0)
BLOCK_ORDER = ((0, 3), (0, 6), (1, 3), (1, 6))


def ridge(a: Tensor, b: Tensor, lam: float) -> Tensor:
    rhs = (b.T @ a) / (len(a) * lam)
    result: Tensor = soft_tikhonov_project_read_matrix(rhs, a, 1 / lam)
    return result.T


@torch.no_grad()
def polish(
    w: Tensor, fit: Panel, gate: Panel, sweeps: int
) -> tuple[Tensor, list[float]]:
    """Zero sweeps fits only the last down projection."""

    def score(candidate: Tensor) -> float:
        return float((predict(gate[0], candidate) - gate[1]).square().mean())

    history = [score(w)]
    for index in list(range(4)) * sweeps if sweeps else [3]:
        pred, features = forward(fit[0], w)
        a = features[index].flatten(0, 1).double()
        b = (fit[1] - pred).flatten(0, 1).double()
        best, winner = history[-1], w
        for lam in LAMBDAS:
            candidate = w.clone()
            candidate[BLOCK_ORDER[index]] += ridge(a, b, lam).float()
            loss = score(candidate)
            if loss < best:
                best, winner = loss, candidate
        history.append(best)
        w = winner
    return w, history
