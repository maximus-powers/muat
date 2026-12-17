"""Matched two-projection comparisons on the same frozen donor observations."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.unmodified_harness_track_a_compiler import Weights, merge, orient

from receiver import Receiver


def choose(r: Receiver, name: str, proposals: Iterator[Weights]) -> Weights:
    scores: list[float] = []
    winner: Weights = ()
    for w in proposals:
        value = r.score(w, tuple(r.selection))
        if not scores or value > max(scores):
            winner = tuple(t.detach().cpu().clone() for t in w)
        scores.append(value)
    if not winner or len(scores) != 4:
        raise ValueError("Selection budget")
    r.scores[name] = scores
    return winner


def arithmetic_controls(
    r: Receiver, donors: list[dict[str, Tensor]]
) -> Iterator[tuple[str, Weights]]:
    seed = r.settings["seed"]

    def tasks(i: int) -> Tensor:
        return torch.stack(
            [d[r.names[i]].to(r.device).float() - r.base[i].float() for d in donors]
        )

    for method in ("arithmetic", "ties", "dare", "della", "stock"):

        def merged(i: int, method: str) -> Tensor:
            vectors = tasks(i)
            if method == "della":
                return torch.cat(
                    [
                        merge(chunk, method, seed + 100 * j + i)
                        for j, chunk in enumerate(torch.split(vectors, 256, dim=1))
                    ]
                )
            return merge(vectors, method, seed + i)

        updates = [merged(i, method) for i in range(len(r.base))]
        yield (
            method,
            choose(
                r,
                method,
                (
                    tuple(
                        (b.float() + step * u).to(b)
                        for b, u in zip(r.base, updates, strict=True)
                    )
                    for step in r.settings["steps"]
                ),
            ),
        )
    import cma

    # CMA-ES over layer-specific task-vector coefficients. Fitness sees fit only.
    n = len(donors)
    es = cma.CMAEvolutionStrategy(
        [0.2 / n] * (2 * n), 0.15, {"seed": seed, "popsize": 4, "verbose": -9}
    )
    vectors = [tasks(i) for i in range(2)]

    def candidate(coeff: Any) -> Weights:
        return tuple(
            (
                b.float()
                + torch.einsum(
                    "i,ijk->jk",
                    torch.as_tensor(
                        coeff[i * n : (i + 1) * n], device=r.device, dtype=torch.float32
                    ),
                    vectors[i],
                )
            ).to(b)
            for i, b in enumerate(r.base)
        )

    def generations() -> Iterator[Weights]:
        for _ in range(4):
            pop = es.ask()
            losses = []
            for c in pop:
                r.load(candidate(c))
                losses.append(float(F.cross_entropy(r.binary(r.fit), r.fit_y)))
            es.tell(pop, losses)
            yield candidate(es.result.xbest)

    yield "evolution", choose(r, "evolution", generations())


def singular(w: Tensor, rank: int) -> tuple[Tensor, Tensor, Tensor]:
    u, s, v = torch.svd_lowrank(w.float(), q=rank, niter=8)
    left = orient(u)
    return left, s, v * (left * u).sum(0).sign()


def distill(r: Receiver, name: str, logp: Tensor) -> Weights:
    """Fold representation and singular-factor edits into the two saved weights."""
    torch.manual_seed(r.settings["seed"])
    r.load(r.base)
    targets = logp.to(r.device).softmax(-1)
    row = torch.arange(len(r.fit), device=r.device)
    best = targets[row, :, r.fit_y].argmax(1)
    target = targets[row, best] if name == "fuse" else targets.mean(1)
    factors = []
    parameters = []
    for b in r.base:
        if name == "loreft":
            q = orient(torch.linalg.qr(torch.randn(len(b), 8, device=r.device)).Q).T
            factors.append((q, q, q))
            parameters.append(q.clone().requires_grad_())
        elif name == "svf":
            factors.append(singular(b, 8))
            parameters.append(torch.zeros(8, device=r.device, requires_grad=True))
        elif name == "fuse":
            parameters.append(b.float().detach().clone().requires_grad_())
        else:
            raise ValueError(name)

    def materialize() -> Weights:
        result = []
        for i, (b, p) in enumerate(zip(r.base, parameters, strict=True)):
            if name == "loreft":
                q = factors[i][0]
                w = b.float() + q.T @ ((p - q) @ b.float())
            elif name == "svf":
                u, s, v = factors[i]
                w = b.float() + (u * (s * p.tanh())) @ v.T
            else:
                w = p
            result.append(w.to(b))
        return tuple(result)

    def train() -> Iterator[Weights]:
        opt = torch.optim.Adam(
            parameters, lr={"loreft": 0.001, "svf": 0.04, "fuse": 0.00001}[name]
        )
        for _ in range(4):
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                weights = materialize()
                tokens, rows, pos = r.encode(r.fit)
                h = torch.func.functional_call(
                    r.model.model,
                    {
                        k.removeprefix("model."): v
                        for k, v in zip(r.names, weights, strict=True)
                    },
                    (),
                    dict(**tokens, use_cache=False),
                ).last_hidden_state[rows, pos]
                logits = h.float() @ r.head.T
                if name == "svf":
                    action = torch.multinomial(logits.softmax(-1), 1).flatten()
                    reward = target[row, action] - (
                        target * logits.detach().softmax(-1)
                    ).sum(-1)
                    loss = -(reward * logits.log_softmax(-1)[row, action]).mean()
                else:
                    loss = F.kl_div(
                        logits.log_softmax(-1), target, reduction="batchmean"
                    )
                loss.backward()
                opt.step()
            yield tuple(w.detach().clone() for w in materialize())

    return choose(r, name, train())
