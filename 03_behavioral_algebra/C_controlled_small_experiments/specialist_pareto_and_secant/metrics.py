"""Equal-weight summaries on masked answer bytes only."""

import torch
from torch import Tensor

from .receivers import chart


def task(p: Tensor, y: Tensor) -> dict[str, float]:
    if (
        p.shape != (*y.shape, 64)
        or not (p > 0).all()
        or not torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]))
    ):
        raise ValueError("Expected positive aligned simplex rows")
    return {
        "byte_nll": float(-p.gather(-1, y[..., None]).log().mean()),
        "exact": float((p.argmax(-1) == y).all(-1).float().mean()),
    }


def losses(p: Tensor, y: Tensor) -> Tensor:
    return -p.gather(-1, y[..., None]).log().reshape(4, -1).mean(1)


def pareto_metrics(p: Tensor, y: Tensor, home: Tensor) -> dict[str, object]:
    nll = losses(p, y)
    acc = (p.argmax(-1) == y).all(-1).float().reshape(4, -1).mean(1)
    return {
        "byte_nll": nll.tolist(),
        "exact": acc.tolist(),
        "regret": (nll - home).tolist(),
        "sum": float(nll.sum()),
        "macro": float(nll.mean()),
        "regressions": int((nll > home).sum()),
    }


def chart_error(p: Tensor, reference: Tensor) -> float:
    return float((chart(p) - chart(reference)).square().sum(-1).mean())


def fidelity(p: Tensor, reference: Tensor, y: Tensor) -> dict[str, float]:
    return {
        **task(p, y),
        "chart_squared": chart_error(p, reference),
        "forward_kl": float((reference * (reference.log() - p.log())).sum(-1).mean()),
    }
