"""Behavioral graph synthesis, paired supervision and bounded local repair."""

import torch
from torch import Tensor
from weight_decoding.generation import GraphTokenHypernet

from network import CHUNKS, D, forward, norm
from probes import Oracle, kl
from teachers import greedy


def graph() -> GraphTokenHypernet:
    return GraphTokenHypernet(
        256, layers=3, chunks=CHUNKS // 3, rows=D, columns=D, rank=8, width=96
    ).cuda()


def emit(net: GraphTokenHypernet, y: Tensor, canon: Tensor | None) -> Tensor:
    delta: Tensor = net(y).flatten(1, 2)
    return delta if canon is None else canon + delta


def covariance(p: Tensor) -> Tensor:
    x = p.flatten(1, 2)
    x = x - x.mean(1, keepdim=True)
    return x.transpose(1, 2) @ x / x.size(1)


def learn(
    mode: str, w: Tensor, pinned: Tensor, y: Tensor, queries: Tensor, english: Tensor
) -> GraphTokenHypernet:
    torch.manual_seed(1122)
    net = graph()
    canon = w[:1] if mode == "A" else None
    if canon is not None:
        net.prior.data.zero_()
    rate = 0.0005 if mode == "A" else 0.0015
    lr = torch.tensor(rate, device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        capturable=True,
        fused=True,
    )

    def iteration() -> None:
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(len(w), (8,), device="cuda")
        target = w[ids]
        oracle = Oracle(target)
        student = emit(net, y[ids], canon)
        domains = torch.cat(
            [(ids % 8)[:, None].expand(-1, 4), torch.randint(8, (8, 2), device="cuda")],
            1,
        )
        q = queries[domains, torch.randint(160, (8, 6), device="cuda")]
        p = english[torch.randint(len(english), (8, 3), device="cuda")]
        prefix = q[:, :2, :12]
        with torch.no_grad():
            roll = greedy(student, prefix, torch.full((8, 2), 12, device="cuda"), 4)
        on_policy = torch.cat([prefix, roll], -1)
        x = torch.cat([q, p], 1)
        teacher = oracle(x)
        pred = forward(student, x)
        loss = kl(pred, teacher).mean()
        loss += (
            0.3
            * kl(
                forward(student, on_policy)[:, :, 11:], oracle(on_policy)[:, :, 11:]
            ).mean()
        )
        gap = covariance(pred[:, 6:].softmax(-1)) - covariance(teacher[:, 6:].exp())
        loss += 2 * gap.square().sum((1, 2)).mean()
        if canon is None:
            truth = pinned[ids] if mode == "B" else target
            loss += 0.15 * D * (student - truth).square().mean()
        loss.backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            iteration()
    torch.cuda.current_stream().wait_stream(stream)
    train_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(train_graph):
        iteration()
    for step in range(1596):
        if step == 1000:
            lr.fill_(rate * 0.35)
        if step == 1400:
            lr.fill_(rate * 0.125)
        train_graph.replay()
    torch.cuda.synchronize()
    return net


def bound(update: Tensor, base: Tensor, fraction: float) -> Tensor:
    ratio = (
        base.flatten(1).norm(dim=1)
        * fraction
        / update.flatten(1).norm(dim=1).clamp_min(1e-9)
    )
    clipped: Tensor = update * ratio.clamp_max(1).view(-1, 1, 1, 1)
    return clipped


def polish(
    w: Tensor, x: Tensor, targets: Tensor, check: Tensor, check_targets: Tensor
) -> Tensor:
    """Ridge logit residual followed by projected down-map descent with veto."""
    base = w.detach()
    trace: list[Tensor] = []
    logp = forward(base, x, trace).log_softmax(-1)
    features = norm(trace[-1])
    residual = (targets - logp).flatten(1, 2)
    gram = features.transpose(1, 2) @ features
    gram.diagonal(dim1=1, dim2=2).add_(100.0)
    delta = torch.linalg.solve(gram, features.transpose(1, 2) @ residual)
    candidate = base.clone()
    candidate[:, 3:5] += bound(
        delta.transpose(1, 2).reshape_as(base[:, 3:5]), base[:, 3:5], 0.12
    )

    def choose(old: Tensor, new: Tensor) -> Tensor:
        accept = kl(forward(new, check), check_targets) < kl(
            forward(old, check), check_targets
        )
        return torch.where(accept[:, None, None, None], new, old)

    best = choose(base, candidate)
    for _ in range(3):
        current = best.clone().requires_grad_()
        grad = torch.autograd.grad(kl(forward(current, x), targets).sum(), current)[0]
        candidate = best.clone()
        for j in range(15, CHUNKS, 13):
            sl = slice(j, j + 3)
            candidate[:, sl] = base[:, sl] + bound(
                best[:, sl] - base[:, sl] - 0.1 * grad[:, sl], base[:, sl], 0.04
            )
        best = choose(best, candidate)
    return best
