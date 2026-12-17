"""Public continuation queries and deterministic maximum-volume selection."""

import torch
from torch import Tensor
from torch.nn import functional as F

from corpus import bank, encoded, prose, question
from network import forward


def design(group: int, device: str) -> Tensor:
    rows = []
    for i in range(16):
        for domain in range(8):
            p, a = question(domain, i, group)
            rows.append(encoded(p + a + prose(100000 * group + i))[:40])
    return torch.cat([torch.tensor(rows, device=device), bank(group, 32, 40, device)])


def logdet(x: Tensor, k: int) -> Tensor:
    # Rank-one Schur updates for log det(I + X_S X_S^T).
    features = F.one_hot(x, 256).double().flatten(1)
    gram = features @ features.T / x.size(1)
    ids = []
    for _ in range(k):
        j = int(gram.diag().argmax().item())
        ids.append(j)
        v = gram[j].clone()
        gram -= torch.outer(v, v) / (1 + v[j])
        gram[j, j] = -1
    return x[ids]


def panels(device: str) -> tuple[Tensor, Tensor, Tensor]:
    return tuple(logdet(design(i, "cpu"), 32).to(device) for i in (1, 2, 3))  # type: ignore[return-value]


class Oracle:
    """The decoder only receives distributions at public query positions."""

    def __init__(self, w: Tensor):
        self.__weights = w

    def __call__(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            return forward(self.__weights, x).log_softmax(-1)


def tokens(logp: Tensor) -> Tensor:
    return (logp.exp().sqrt() * 8).flatten(1, 2)[:, ::4]


def kl(pred: Tensor, logp: Tensor) -> Tensor:
    return (logp.exp() * (logp - pred.log_softmax(-1))).sum(-1).mean((1, 2))
