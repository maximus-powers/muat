"""Nested mode generator, transport loss and native-coordinate editing."""

from functools import lru_cache
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding import DampedMetric

from canonicalize import Shape, Weights, canonicalize, norm, restore, states
from corpus import gauge_probes, projection, prose_rows, vocab

K = 192


@lru_cache(None)
def particles(n: int, device: str) -> Tensor:
    u = (torch.arange(n, device=device) + 0.5) / n
    s = torch.quasirandom.SobolEngine(12, scramble=True, seed=53).draw(n).to(device)  # type: ignore[no-untyped-call]
    return torch.cat([u[:, None], F.normalize(s - 0.5, dim=1)], 1)


@lru_cache(None)
def byte_rows(tokens: tuple[bytes, ...], device: str) -> Tensor:
    if not tokens or not all(tokens):
        raise ValueError("Need nonempty byte strings")
    width = max(map(len, tokens))
    return torch.tensor(
        [list(t) + [256] * (width - len(t)) for t in tokens], device=device
    )


class UniversalAnyToAnyDecoder(nn.Module):
    prior: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("prior", torch.zeros(8, 256))
        self.byte = nn.Embedding(257, 64, padding_idx=256)
        self.gru = nn.GRUCell(64, 64)
        self.condition = nn.Sequential(
            nn.Linear(8 * 256, 128), nn.SiLU(), nn.Linear(128, 64)
        )
        self.arch = nn.Linear(6, 64)
        self.depth = nn.Linear(5, 64)

        def module(n: int, out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(n, 128), nn.SiLU(), nn.Linear(128, out))

        self.tokens = module(128, 2 * K)
        self.feed = module(77, 3 * K)
        self.attention = module(103, 4 * K)
        self.gain = module(64, 3 * K)

    def forward(
        self, y: Tensor | None, a: Shape, token_bytes: tuple[bytes, ...] | None = None
    ) -> Weights:
        if a.d > K:
            raise ValueError("Width exceeds mode frame")
        device = str(self.prior.device)
        delta = torch.zeros(64, device=device)
        if y is not None:
            delta = self.condition((y - self.prior).flatten() * 5) - self.condition(
                torch.zeros_like(self.prior).flatten()
            )
        c = (
            self.arch(
                torch.tensor(list(a), device=device)
                / torch.tensor([6, 160, 480, 8, 4, 640], device=device)
            )
            + delta
        )
        table = byte_rows(
            vocab(a.vocab) if token_bytes is None else token_bytes, device
        )
        if len(table) != a.vocab:
            raise ValueError("Vocabulary mismatch")
        h = torch.zeros(a.vocab, 64, device=device)
        for col in table.T:
            h = torch.where((col != 256)[:, None], self.gru(self.byte(col), h), h)
        e, r = self.tokens(torch.cat([h, c.expand_as(h)], 1)).chunk(2, -1)
        w = {
            "embed": e[:, : a.d],
            "head": r[:, : a.d],
            "final": 1 + self.gain(c)[: a.d],
        }
        tau = (torch.arange(a.layers, device=device) + 0.5) / a.layers
        t = tau * 2 * torch.pi
        z = c + self.depth(
            torch.stack([tau, t.cos(), t.sin(), (2 * t).cos(), (2 * t).sin()], 1)
        )

        def rows(query: Tensor) -> Tensor:
            return torch.cat(
                [
                    query.expand(a.layers, -1, -1),
                    z[:, None, :].expand(-1, len(query), -1),
                ],
                2,
            )

        ff = self.feed(rows(particles(a.ff, device))).unflatten(-1, (3, K))[..., : a.d]
        g = a.heads // a.kv
        query = torch.cat(
            [
                particles(a.kv, device).repeat_interleave(g * a.h, 0),
                particles(g, device).repeat_interleave(a.h, 0).repeat(a.kv, 1),
                particles(a.h, device).repeat(a.heads, 1),
            ],
            1,
        )
        att = self.attention(rows(query)).view(a.layers, a.kv, g, a.h, 4, K)[..., : a.d]
        gamma = self.gain(z).view(a.layers, 3, K)
        for i in range(a.layers):
            p = f"{i}."
            gate, up, down = ff[i].unbind(1)
            q, k, v, o = att[i].unbind(-2)
            w.update(
                {
                    p + "gate": gate,
                    p + "up": up,
                    p + "down": down.T / a.layers,
                    p + "q": q.reshape(a.d, a.d),
                    p + "k": k.mean(1).reshape(-1, a.d),
                    p + "v": v.mean(1).reshape(-1, a.d),
                    p + "o": o.reshape(a.d, a.d).T / a.layers,
                    p + "attn": 1 + gamma[i, 0, : a.d],
                    p + "mlp": 1 + gamma[i, 1, : a.d],
                }
            )
        return w

    def generate(self, y: Tensor | None, a: Shape) -> Weights:
        return cast(Weights, self(y, a))


def fingerprint(prob: Tensor) -> Tensor:
    return prob.view(-1, 8, 256).mean(0)


def particle_sets(w: Weights, a: Shape) -> tuple[Tensor, Tensor]:
    def stack(name: str) -> Tensor:
        return torch.stack([w[f"{i}.{name}"] for i in range(a.layers)])

    ff = torch.cat([stack("up"), stack("gate"), stack("down").mT], -1)
    heads = torch.cat(
        [
            v.reshape(a.layers, a.kv, -1)
            for v in (stack("q"), stack("k"), stack("v"), stack("o").mT)
        ],
        -1,
    )
    return ff, heads


def transport(x: Tensor, y: Tensor, pinned: bool) -> Tensor:
    if not pinned:
        return (x - y).square().mean()
    cost = (
        x.square().mean(-1, keepdim=True)
        + y.square().mean(-1)[:, None]
        - 2 * (x @ y.mT) / x.size(-1)
    )
    with torch.no_grad():
        log_plan = -cost.detach() / 0.0002
        for _ in range(10):
            log_plan -= log_plan.logsumexp(-1, keepdim=True)
            log_plan -= log_plan.logsumexp(-2, keepdim=True)
    return (cost * log_plan.exp()).sum(-1).mean()


def objective(
    w: Weights,
    target: Weights,
    a: Shape,
    x: Tensor,
    prose: Tensor,
    pinned: bool,
    weights_only: bool = False,
) -> Tensor:
    loss = sum(
        transport(j, k, pinned)
        for j, k in zip(particle_sets(w, a), particle_sets(target, a), strict=True)
    )
    direct = sum(
        F.mse_loss(w[k], target[k])
        for k in w
        if w[k].ndim == 1 or k in ("embed", "head")
    )

    if weights_only:
        return cast(Tensor, loss + 0.2 * direct)

    def compare(ids: Tensor, last: bool) -> Tensor:
        s, t = states(w, a, ids), states(target, a, ids)
        hidden = F.mse_loss(norm(torch.stack(s)), norm(torch.stack(t)))

        def probs(v: Weights, h: Tensor) -> Tensor:
            raw = F.linear(norm(h) * v["final"], v["head"])
            return (raw[:, -1] if last else raw).softmax(-1) @ projection(
                a.vocab, str(x.device)
            )

        kl = (
            F.kl_div(
                probs(w, s[-1]).clamp_min(1e-12).log(),
                probs(target, t[-1]),
                reduction="none",
            )
            .sum(-1)
            .mean()
        )
        return kl + 0.02 * hidden

    return loss + 0.2 * direct + compare(x, True) + compare(prose, False)


def polish(
    w: Weights, a: Shape, x: Tensor, p: Tensor, editing: bool = False
) -> Weights:
    # Lift a byte log ratio uniformly within each first-byte equivalence class.
    device = str(x.device)

    def keys(ids: Tensor) -> Tensor:
        return (norm(states(w, a, ids)[-1]) * w["final"]).double()

    h = keys(x)[:, -1]
    general = keys(prose_rows(a.vocab, 5, 32, device)[:, :24]).flatten(0, 1)
    metric = DampedMetric.fit(general.T, 0.1)
    proj = projection(a.vocab, device).double()
    current = (h @ w["head"].double().T).softmax(-1) @ proj
    residual = (
        p.double().clamp_min(1e-8).log() - current.clamp_min(1e-8).log()
    ) @ proj.T
    update = metric.solve(
        h.T, (residual - residual.mean(1, keepdim=True)).T, 80.0 if editing else 12.0
    )
    if editing:
        update *= torch.clamp(
            0.025 * w["head"].norm() / update.norm().clamp_min(1e-12), max=1.0
        )
    return {**w, "head": w["head"] + update.to(w["head"])}


def edit(
    user: Weights,
    a: Shape,
    base: Weights,
    target: Weights,
    x: Tensor,
    donor: Tensor,
    aligned: bool = True,
) -> Weights:
    if all(torch.equal(base[k], target[k]) for k in base):
        return user
    native = {k: v.double() for k, v in user.items()}
    tied = user["head"].data_ptr() == user["embed"].data_ptr()
    if tied:
        native["head"] = native["embed"]
    c, g = canonicalize(native, a, gauge_probes(str(x.device)))
    source = c if aligned else native
    proposal = source.copy()
    for k, v in source.items():
        if v.ndim == 1:
            continue
        diff = (target[k] - base[k]).double()
        proposal[k] = v + diff * torch.clamp(
            0.015 * v.norm() / diff.norm().clamp_min(1e-12), max=1.0
        )
    result = restore(proposal, a, g) if aligned else proposal
    result = polish({k: v.to(user[k]) for k, v in result.items()}, a, x, donor, True)
    if tied:
        result["embed"] = result["head"]
    return result
