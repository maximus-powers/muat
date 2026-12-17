"""Batched behavioral flow matching for small causal sequence receivers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    CompilationSchedule,
    DecodingParadigm,
    TreeSearch,
    verify_vram_budget,
    verify_zero_edit_identity,
)

WIDTH = 8
LAYERS = 3  # Two residual blocks and a readout
PROBES = 32
PARADIGM = DecodingParadigm.CLOSED_LOOP_FLOW_MATCHING
S0, S1, S2 = tuple(CompilationSchedule)
SEARCH = TreeSearch(4, 8)
MULTI, BEST = tuple(SEARCH.controls)
Graph = tuple[int, int]
GRAPHS: dict[str, Graph] = {
    "Attention+SwiGLU": (0, 0),
    "SSM": (1, 1),
    "G_val_unseen": (0, 1),
}


def mix(x: Tensor, kind: int) -> Tensor:
    """Fixed causal mixers. x has axes subject, prompt, position, channel."""
    n = x.size(-2)
    t = torch.arange(n, device=x.device)
    lag = t[:, None] - t
    if kind == 0:
        scores = (x @ x.mT) / WIDTH**0.5
        context = scores.masked_fill(lag < 0, -torch.inf).softmax(-1) @ x
        return F.silu(context) * x.roll(1, -1)
    if kind != 1:
        raise ValueError("Unknown mixer")
    # Unrolled linear state h[t] = .65 h[t-1] + .35 x[t].
    kernel: Tensor = (0.35 * 0.65 ** lag.clamp_min(0)).tril().to(x)
    return (kernel @ x).tanh()


def project(x: Tensor, w: Tensor) -> Tensor:
    return x @ w[:, None]


def states(w: Tensor, x: Tensor, graph: Graph) -> tuple[Tensor, Tensor]:
    """Return terminal logits and the actual input to each block."""
    h = x.unsqueeze(0).expand(len(w), -1, -1, -1)
    inputs = [h]
    for i, kind in enumerate(graph):
        h = h + mix(project(h, w[:, i]), kind)
        inputs.append(h)
    return h[:, :, -1] @ w[:, -1], torch.stack([v[:, :, -1] for v in inputs], 1)


@dataclass(frozen=True)
class Receiver:
    """Native row embedding E and three native input maps [batch,3,8,8]."""

    embedding: Tensor
    maps: Tensor

    def logits(self, x: Tensor, graph: Graph) -> Tensor:
        h = project(x.unsqueeze(0), self.embedding)
        for i, kind in enumerate(graph):
            h = h + project(mix(project(h, self.maps[:, i]), kind), self.embedding)
        return h[:, :, -1] @ self.maps[:, -1]

    def chart(self, fit: Tensor) -> tuple[Tensor, Tensor]:
        """Recover the native frame from a full one-hot probe panel by positive QR.

        E^T=QAN with positive A and upper unitriangular N. Use the full
        frame, including its triangular factor, for the GL gauge action.
        """
        panel = fit.flatten(0, 1)
        if not torch.equal(
            panel, F.one_hot(panel.argmax(1), WIDTH).to(panel)
        ) or not bool((panel.sum(0) > 0).all()):
            raise ValueError("Need full token support")
        observed = panel @ self.embedding
        frame = (panel.T @ observed) / panel.sum(0)[:, None]
        q, r = torch.linalg.qr(frame.mT)
        d = r.diagonal(dim1=-2, dim2=-1)
        if not bool((d.abs() > torch.finfo(frame.dtype).eps).all()):
            raise ValueError("Singular probe frame")
        q = q * d.sign()[:, None, :]
        r = d.sign()[:, :, None] * r
        u = (q @ r).mT
        return u[:, None] @ self.maps, torch.linalg.inv(u)


class Velocity(nn.Module):
    """One shared vector field with optional residual and prefix channels."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH**2 + 3 * PROBES * WIDTH + 6, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, WIDTH**2),
        )

    def forward(
        self,
        w: Tensor,
        t: Tensor,
        z: Tensor,
        error: Tensor,
        hidden: Tensor,
        graph: Graph,
        index: slice,
    ) -> Tensor:
        n, b = w.shape[:2]
        features = w.new_tensor(
            [
                [*graph, float(i == 0), float(i == 1), float(i == 2)]
                for i in range(LAYERS)
            ]
        )[index]
        inputs = torch.cat(
            (
                w.flatten(2),
                t.reshape(-1, 1, 1).expand(n, b, 1),
                features.expand(n, b, -1),
                z.flatten(1)[:, None].expand(-1, b, -1),
                error.flatten(1)[:, None].expand(-1, b, -1),
                hidden.flatten(2),
            ),
            2,
        )
        result: Tensor = self.net(inputs).reshape_as(w)
        return result


def polish(
    w: Tensor,
    fit: Tensor,
    cov: Tensor,
    goal: Tensor,
    graph: Graph,
    ridge: float,
    damping: float,
) -> Tensor:
    if ridge <= 0 or damping < 0:
        raise ValueError("Invalid damping")
    logits, h = states(w, fit, graph)
    a = h[:, -1]
    b = states(w, cov, graph)[1][:, -1]
    gram = (
        a.mT @ a
        + damping * (b.mT @ b)
        + ridge * torch.eye(WIDTH, device=w.device, dtype=w.dtype)
    )
    out = w.clone()
    out[:, -1] += torch.linalg.solve(gram, a.mT @ (goal - logits))
    return out


@dataclass
class Trace:
    field_calls: int = 0
    probe_calls: int = 0
    scored: int = 0
    rejected: int = 0
    abstained: int = 0
    peak_bytes: int = 0


@dataclass(frozen=True)
class Panel:
    fit: Tensor
    select: Tensor
    cal: Tensor
    select_target: Tensor
    cal_labels: Tensor
    cal_base: Tensor

    def rank(self, w: Tensor, graph: Graph) -> tuple[Tensor, Tensor]:
        pred = states(w, self.select, graph)[0]
        loss = (pred - self.select_target).square().mean((1, 2))
        gen = states(w, self.cal, graph)[0]
        ratio = (nll(gen, self.cal_labels) - self.cal_base).exp()
        valid = (
            (ratio > 0)
            & (ratio <= BakeoffSplitManifest.search_ppl_cap)
            & loss.isfinite()
        )
        return loss.masked_fill(~valid, torch.inf), ratio


def nll(logits: Tensor, labels: Tensor) -> Tensor:
    return -logits.log_softmax(-1)[
        :, torch.arange(len(labels), device=labels.device), labels
    ].mean(1)


@dataclass
class Transport:
    field: Velocity
    fit: Tensor
    graph: Graph
    trace: Trace
    use_error: bool = True

    def integrate(
        self,
        start: Tensor,
        goal: Tensor,
        steps: int,
        schedule: CompilationSchedule,
        *,
        live: bool = True,
        forced: Tensor | None = None,
        scale: float = 1.0,
    ) -> Tensor:
        if schedule not in (S0, S1) or steps < 1 or (live and forced is not None):
            raise ValueError("Invalid integration")
        w = start.clone()
        for i in range(1 if schedule == S0 else LAYERS):
            index = slice(None) if schedule == S0 else slice(i, i + 1)
            for k in range(steps):
                w = self.advance(w, goal, index, k / steps, scale / steps, live, forced)
            self.guard(w)
        return w

    def advance(
        self,
        w: Tensor,
        goal: Tensor,
        index: slice,
        t: float,
        dt: float,
        live: bool = True,
        forced: Tensor | None = None,
    ) -> Tensor:
        if live:
            y, h = states(w, self.fit, self.graph)
            error = y - goal if self.use_error else torch.zeros_like(goal)
            hidden = h[:, index]
            self.trace.probe_calls += 1
        else:
            error = torch.zeros_like(goal)
            hidden = (
                forced[:, index]
                if forced is not None
                else error[:, None].expand(-1, w[:, index].size(1), -1, -1)
            )
        self.trace.field_calls += 1
        velocity = self.field(
            w[:, index], w.new_tensor(t), goal, error, hidden, self.graph, index
        )
        out = w.clone()
        out[:, index] += dt * velocity
        return out

    def guard(self, w: Tensor) -> None:
        peak = (
            torch.cuda.max_memory_allocated(w.device)
            if w.is_cuda
            else w.numel() * w.element_size()
        )
        self.trace.peak_bytes = max(self.trace.peak_bytes, peak)
        verify_vram_budget(self.trace.peak_bytes)

    def edit(
        self,
        user: Receiver,
        delta_z: Tensor,
        decode: Callable[[Tensor, Tensor], Tensor],
        cov: Tensor,
        ridge: float = 1.5,
        damping: float = 0.5,
    ) -> Receiver:
        if delta_z.shape != (len(user.maps), len(self.fit), WIDTH) or not bool(
            delta_z.isfinite().all()
        ):
            raise ValueError("Invalid delta")
        zero = (delta_z == 0).flatten(1).all(1)
        if bool(zero.all()):
            verify_zero_edit_identity(user.maps, user.maps)
            verify_zero_edit_identity(user.embedding, user.embedding)
            return user
        w, inverse = user.chart(self.fit)
        target = states(w, self.fit, self.graph)[0] + delta_z
        updated = polish(
            decode(w, target), self.fit, cov, target, self.graph, ridge, damping
        )
        native = inverse[:, None] @ updated
        native[zero] = user.maps[zero]
        if bool(zero.any()):
            verify_zero_edit_identity(user.maps[zero], native[zero])
        return Receiver(user.embedding, native)

    def compile(
        self,
        z_star: Tensor,
        prior: Tensor,
        schedule: CompilationSchedule,
        panel: Panel | None = None,
        steps: int = 8,
    ) -> Tensor:
        if not 6 <= steps <= 10:
            raise ValueError("Compilation requires 6 to 10 steps")
        if schedule == S2:
            if panel is None:
                raise ValueError("Missing independent selection banks")
            return self.search(prior, z_star, panel, steps, "tree")
        return self.integrate(prior, z_star, steps, schedule)

    def search(
        self,
        start: Tensor,
        goal: Tensor,
        panel: Panel,
        steps: int,
        arm: str,
        *,
        live: bool = True,
    ) -> Tensor:
        """Four parents split at the last step. Compare equal work per layer.

        For n=8, four 6-step trunks each produce two leaves (32 evaluations).
        For n=2 branch directly (8 evaluations). Greedy and independent arms
        audit intermediate states on the same grid without prefix selection.
        """
        if arm not in ("tree", MULTI, BEST) or steps not in (2, 8):
            raise ValueError("Invalid search arm or budget")
        if panel.fit is not self.fit:
            raise ValueError("Mismatched panel")
        batch = torch.arange(len(start), device=start.device)
        parents = [start] * 4
        for i in range(LAYERS):
            ix = slice(i, i + 1)
            candidates: list[Tensor] = []
            paths = 1 if arm == MULTI else 4
            for j in range(paths):
                w = parents[j]
                speed = 1.0 if arm == MULTI else (0.7, 0.9, 1.1, 1.3)[j]
                count = 4 * steps if arm == MULTI else steps
                trunk = steps - 2 if arm == "tree" else count
                length = steps - 1 if arm == "tree" else count
                for k in range(trunk):
                    w = self.advance(w, goal, ix, k / length, speed / length, live)
                    if arm != "tree" and (k + 1) % (steps // 2) == 0:
                        candidates.append(w)
                if arm == "tree":
                    for factor in (0.65, 1.35):
                        candidates.append(
                            self.advance(
                                w,
                                goal,
                                ix,
                                trunk / length,
                                speed * factor / length,
                                live,
                            )
                        )
            ranks, ratios = zip(*(panel.rank(c, self.graph) for c in candidates))
            scores = torch.stack(ranks)
            self.trace.scored += len(candidates)
            self.trace.rejected += int((~scores.isfinite()).sum())
            self.guard(start)
            if arm == MULTI:
                parents = [candidates[-1]]
            elif arm == BEST:
                parents = candidates[1::2]
                if i == LAYERS - 1:
                    pick = scores[1::2].argmin(0)
                    valid = scores[1::2].isfinite().any(0)
                    self.trace.abstained += int((~valid).sum())
                    parents = [
                        torch.where(
                            valid[:, None, None, None],
                            torch.stack(parents)[pick, batch],
                            start,
                        )
                    ]
            else:
                valid = scores.isfinite().any(0)
                self.trace.abstained += int((~valid).sum())
                picks = scores.argsort(dim=0, stable=True)[:4]
                picks = torch.where(
                    scores.gather(0, picks).isfinite(), picks, picks[:1]
                )
                accepted = torch.stack(ratios).gather(0, picks)
                SEARCH.verify_inputs(
                    "P_fit",
                    ("P_select", "G_cal"),
                    float(torch.where(valid, accepted, 1.0).max()),
                )
                parents = [
                    torch.where(
                        valid[:, None, None, None],
                        torch.stack(candidates)[pick, batch],
                        parents[0],
                    )
                    for pick in picks
                ]
        return parents[0]
