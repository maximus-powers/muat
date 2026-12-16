"""Two response-only compilers with bounded device memory."""

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from corpus import V
from network import Transformer
from observations import Bank, target


class Statistics:
    def __init__(self, width: int, device: str = "cuda"):
        self.xx = torch.zeros((width, width), dtype=torch.float64, device=device)
        self.xy = torch.zeros((width, V), dtype=torch.float64, device=device)
        self.n = 0

    def add(self, x: Tensor, y: Tensor) -> None:
        self.n += len(x)
        self.xx.addmm_(x.double().T, x.double())
        self.xy.addmm_(x.double().T, y.double())

    def solve(self) -> Iterator[tuple[int, Tensor]]:
        """Two cyclic sweeps, eliminating the linear heads on each block.
        Then impose the joint output subspace from whitened reduced rank ridge.
        """
        width = len(self.xx)
        d = (width - 1) // 2
        g = self.xx.clone()
        g.diagonal()[:-1].add_(self.n * 0.05)
        g[-1, -1] += 1.0e-6
        c = torch.linalg.cholesky(g)
        w = torch.zeros_like(self.xy)
        blocks = [slice(0, d), slice(d, 2 * d), slice(2 * d, width)]
        for _ in range(2):
            for s in blocks:
                w[s] += torch.linalg.solve(g[s, s], self.xy[s] - g[s] @ w)
        whitened = torch.linalg.solve_triangular(c, self.xy, upper=False)
        u = torch.linalg.eigh(whitened.T @ whitened)[1].flip(1)
        for rank in (16, 64, 256, V):
            basis = u[:, :rank]
            yield rank, ((w @ basis) @ basis.T).float()


def design(m: Transformer, x: Tensor, t: int) -> Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = m.features(x)[:, -t:].float().flatten(0, 1)
    return F.pad(h, (0, 1), value=1.0)


@torch.no_grad()
def accumulate(
    stats: Statistics,
    control: Statistics,
    anchor: Transformer,
    bank: Bank,
    start: int,
    end: int,
) -> None:
    # Keep permutation local to each new increment so nested budgets never see future data.
    perm = (
        torch.randperm(end - start, generator=torch.Generator().manual_seed(977 + end))
        + start
    )
    for j in range(start, end, 256):
        idx = slice(j, min(j + 256, end))
        x = design(anchor, bank.x[idx].cuda(), bank.ids.size(1))
        y = target(bank.ids[idx].cuda(), bank.values[idx].cuda()).flatten(0, 1)
        stats.add(x, y)
        p = perm[j - start : j - start + len(bank.x[idx])]
        shuffled = target(bank.ids[p].cuda(), bank.values[p].cuda()).flatten(0, 1)
        control.add(x, shuffled)


def probe_only_functional_distillation(
    m: Transformer, bank: Bank, n: int
) -> Transformer:
    rng = torch.Generator().manual_seed(278)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.0006, fused=True)
    for _ in range(max(1, 8192 // n)):
        for idx in torch.randperm(n, generator=rng).split(128):  # type: ignore[no-untyped-call]
            x, ids, v = (t[idx].cuda() for t in bank)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(x)[:, -ids.size(1) :].float()
                if ids.size(-1) == 4:
                    logits = logits.gather(-1, ids.long())
                    truth = v.float()
                else:
                    truth = target(ids, v)
                loss = F.kl_div(
                    logits.log_softmax(-1), truth.softmax(-1), reduction="sum"
                ) / (len(idx) * ids.size(1))
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            optimizer.step()
    return m.eval()
