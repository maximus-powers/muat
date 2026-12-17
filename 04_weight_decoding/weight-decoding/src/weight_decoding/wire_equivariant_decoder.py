"""Graph-conditioned residual block generation and calibrated prefix search."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    CompilationSchedule,
    DecodingParadigm,
    TreeSearch,
    complete_probe_basis,
    verify_subspace_rank_floor,
    verify_vram_budget,
    verify_zero_edit_identity,
)


@dataclass(frozen=True)
class Student:
    graph: str
    embed: Tensor
    blocks: tuple[Tensor, ...]
    head: Tensor

    def rotate(self, u: Tensor) -> Student:
        return Student(
            self.graph,
            self.embed @ u,
            tuple(u.T @ w @ u for w in self.blocks),
            u.T @ self.head,
        )

    def section(self) -> tuple[Student, Tensor]:
        q, r = torch.linalg.qr(self.embed.T)
        if (
            not torch.isfinite(r).all()
            or r.diagonal().abs().min() <= torch.finfo(r.dtype).eps * r.norm()
        ):
            raise ValueError("Singular gauge anchor")
        u = q * r.diagonal().sign()
        return self.rotate(u), u.T

    def parameters(self) -> tuple[Tensor, ...]:
        return (self.embed, *self.blocks, self.head)

    def with_block(self, i: int, w: Tensor) -> Student:
        return replace(self, blocks=(*self.blocks[:i], w, *self.blocks[i + 1 :]))

    def signal(self, x: Tensor, i: int) -> Tensor:
        # Tied key/query and value projections. Each pair is a separate sequence.
        h = x.reshape(-1, 2, x.size(-1))
        if self.graph[i] == "a":
            attention: Tensor = h @ h.mT / h.size(-1) ** 0.5
            a = (
                attention.masked_fill(
                    torch.ones_like(attention, dtype=torch.bool).triu(1), -torch.inf
                ).softmax(-1)
                @ h
            )
            y = a @ self.embed.T
            return ((F.silu(y) * y.roll(1, -1)) @ self.embed + a).reshape_as(x)
        if self.graph[i] == "s":
            # Two steps of the linear state equation with scalar decay.
            first, second = h.unbind(1)
            return torch.stack((first, 0.6 * first + second), 1).reshape_as(x)
        raise ValueError("Unknown block")

    def trace(self, x: Tensor) -> tuple[list[Tensor], Tensor]:
        h = x @ self.embed
        signals = []
        for i, w in enumerate(self.blocks):
            signals.append(self.signal(h, i))
            h = h + signals[-1] @ w
        return signals, h

    def stream(self, x: Tensor) -> Tensor:
        h = x @ self.embed
        for i, w in enumerate(self.blocks):
            h = h + self.signal(h, i) @ w
        return h

    def __call__(self, x: Tensor) -> Tensor:
        return self.stream(x) @ self.head


def gram(h: Tensor) -> Tensor:
    return h @ h.mT / h.size(-1)


def polish(
    student: Student, x: Tensor, target: Tensor, cov: Tensor, damping: float
) -> Student:
    """Damped ridge in a complete, deterministic frame of the canonical state."""
    if damping <= 0:
        raise ValueError("Positive damping required")
    h = student.stream(x)
    basis = complete_probe_basis(h)
    fit = h @ basis
    guard = student.stream(cov) @ basis
    normal = (
        fit.T @ fit
        + guard.T @ guard
        + damping * torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    )
    update = basis @ torch.linalg.solve(normal, fit.T @ (target - h @ student.head))
    return replace(student, head=student.head + update)


class BlockGenerator(nn.Module):
    """The same edge MLP accepts pooled weights or signals on incident wires."""

    def __init__(self, width: int, classes: int, features: str) -> None:
        super().__init__()
        if features not in {
            "weight_only",
            "weight_only_qr",
            "wire",
            "wire_no_gram",
            "shape_scale",
            "shape_scale_qr",
        }:
            raise ValueError(features)
        self.features = features
        self.width = width
        self.graph_map = nn.Sequential(
            nn.Linear(6 + classes, 24), nn.SiLU(), nn.Linear(24, 16)
        )
        outputs = width**2 if features.startswith("shape") else 1
        self.emit = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, outputs))

    def messages(self, model: Student, delta: Tensor) -> Tensor:
        # Bidirectional one-hop pooling along the layer DAG.
        depth = len(model.graph)
        node = delta.new_tensor(
            [
                [float(op == "a"), self.width / 32, i / depth]
                for i, op in enumerate(model.graph)
            ]
        )
        padded = F.pad(node, (0, 0, 1, 1))
        pooled = (padded[:-2] + padded[2:]) * 0.5
        code = delta.mean(0).expand(depth, -1)
        out: Tensor = self.graph_map(torch.cat((node, pooled, code), 1))
        return out

    def forward(self, w: Tensor, h: Tensor, error: Tensor, context: Tensor) -> Tensor:
        """Batch dimension indexes layers. Edge (i,j) reads source i and sink j."""
        scale = float(self.width**-0.5)
        count = w.size(0)
        if self.features.startswith("shape"):
            shaped: Tensor = self.emit(F.pad(context, (0, 6)))
            return scale * shaped.reshape_as(w)
        expanded = context[:, None, None].expand(count, self.width, self.width, -1)
        if self.features.startswith("wire"):
            # Pool full waveforms with the backprojected behavioral error.
            corr = h.mT @ error / h.size(1)
            filtered = gram(h) @ error if self.features == "wire" else error
            cross = h.mT @ filtered / h.size(1)
            edge = torch.stack(
                (
                    w,
                    h.mean(1).unsqueeze(2).expand_as(w),
                    error.mean(1).unsqueeze(1).expand_as(w),
                    h.square().mean(1).unsqueeze(2).expand_as(w),
                    corr,
                    cross,
                ),
                -1,
            )
        else:
            edge = torch.stack(
                (
                    w,
                    w.mean(2, True).expand_as(w),
                    w.mean(1, True).expand_as(w),
                    w.square().mean(2, True).expand_as(w),
                    w.square().mean(1, True).expand_as(w),
                    w.mean((1, 2), True).expand_as(w),
                ),
                -1,
            )
        decoded: Tensor = self.emit(torch.cat((edge, expanded), -1))
        return scale * decoded.squeeze(-1)


@dataclass(frozen=True)
class Panel:
    fit: Tensor
    covariance: Tensor
    select: Tensor
    calibration: Tensor
    wanted: Tensor

    def validate(self, width: int) -> None:
        verify_subspace_rank_floor(range(self.fit.size(0)), 1, width)
        if self.select.size(0) != self.wanted.size(0):
            raise ValueError("Selection target length mismatch")
        combined = torch.cat((self.fit, self.covariance, self.select, self.calibration))
        if torch.unique(combined, dim=0).size(0) != combined.size(0):
            raise ValueError("Repeated measurements")


def kl(target: Tensor, student: Tensor) -> Tensor:
    return F.kl_div(
        student.log_softmax(-1),
        target.log_softmax(-1),
        log_target=True,
        reduction="batchmean",
    )


@dataclass(frozen=True)
class Prefix:
    student: Student
    score: float = 0.0
    ratio: float = 1.0


S0 = CompilationSchedule.ONE_SHOT.value
S1 = CompilationSchedule.CAUSAL_ERROR_STREAM.value
S2 = CompilationSchedule.PROCESS_VERIFIED_TREE.value
FORCED = "teacher_forcing"
TREE = TreeSearch()
SWEEP, BEST = TREE.controls
SCHEDULES = (S0, S1, FORCED, S2, SWEEP, BEST)


class WireDecoder:
    paradigm = DecodingParadigm.WIRE_CONDITIONED_EQUIVARIANT

    def __init__(
        self,
        generator: BlockGenerator,
        panel: Panel,
        schedule: str,
        damping: float = 2.0,
    ) -> None:
        if schedule not in SCHEDULES:
            raise ValueError(schedule)
        panel.validate(generator.width)
        self.net = generator
        self.panel = panel
        self.schedule = schedule
        self.damping = damping
        self.expansions = 0

    def edit(self, w_user: Student, delta_z: Tensor) -> Student:
        if not torch.count_nonzero(delta_z):
            for w in w_user.parameters():
                verify_zero_edit_identity(w, w)
            return w_user
        return self.generate(w_user, w_user(self.panel.fit) + delta_z)

    def compile(self, z_star: Tensor, g_custom: Student) -> Student:
        """The graph carries its fixed initialization, never donor parameters."""
        return self.generate(g_custom, z_star)

    def generate(self, base: Student, target: Tensor, *, ridge: bool = True) -> Student:
        self.expansions = 0
        canonical = self.net.features not in {"shape_scale", "weight_only"}
        model, inverse = base.section() if canonical else (base, None)
        p = self.panel
        if target.shape != model(p.fit).shape or not torch.isfinite(target).all():
            raise ValueError("Invalid fingerprint")
        initial = model.trace(p.fit)[0] if self.schedule in (S0, FORCED) else []
        delta = target - model(p.fit)
        context = self.net.messages(model, delta)
        error = delta @ model.head.T
        reference = model(p.calibration)

        def proposal(parent: Student, i: int, gain: float = 1.0) -> Tensor:
            if self.schedule == FORCED:
                h = initial[i]
            else:
                prefix = replace(parent, blocks=parent.blocks[:i])
                h = parent.signal(prefix.stream(p.fit), i)
            residual = (
                error
                if self.schedule == FORCED
                else (target - parent(p.fit)) @ parent.head.T
            )
            change: Tensor = self.net(
                parent.blocks[i][None],
                h[None],
                gain * residual[None],
                gain * context[i : i + 1],
            )
            return change[0]

        def expand(parent: Student, i: int, scales: tuple[float, ...]) -> list[Prefix]:
            output = []
            for scale in scales:
                # Each gain conditions a different hypernetwork prediction.
                w = parent.blocks[i] + scale * proposal(parent, i, scale)
                candidate = parent.with_block(i, w)
                ratio = float(kl(reference, candidate(p.calibration)).exp())
                score = float(kl(p.wanted, candidate(p.select)))
                self.expansions += 1
                if 0 < ratio <= BakeoffSplitManifest.search_ppl_cap:
                    TREE.verify_inputs("P_fit", ("P_select", "G_cal"), ratio)
                    output.append(Prefix(candidate, score, ratio))
            if not output:
                raise ValueError("No calibrated continuation")
            return sorted(output, key=lambda v: v.score)

        if self.schedule == S0:
            updates: Tensor = self.net(
                torch.stack(model.blocks),
                torch.stack(initial),
                error.expand(len(initial), -1, -1),
                context,
            )
            result = replace(
                model,
                blocks=tuple(
                    w + u for w, u in zip(model.blocks, updates.unbind(), strict=True)
                ),
            )
        elif self.schedule in (S1, FORCED):
            result = model
            for i in range(len(model.blocks)):
                result = result.with_block(i, result.blocks[i] + proposal(result, i))
        else:
            result = self.search(model, expand)
        # All fitting, including readout refinement, precedes inverse transport.
        if ridge:
            polished = polish(result, p.fit, target, p.covariance, self.damping)
            result = calibrated(model, polished, p.calibration)
        if p.fit.is_cuda:
            verify_vram_budget(torch.cuda.max_memory_allocated(p.fit.device))
        return result if inverse is None else result.rotate(inverse)

    def search(
        self,
        base: Student,
        expand: Callable[[Student, int, tuple[float, ...]], list[Prefix]],
    ) -> Student:
        scales = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
        if self.schedule == S2:
            beam = [Prefix(base)]
            for i in range(len(base.blocks)):
                children = [
                    c for parent in beam for c in expand(parent.student, i, scales)
                ]
                ranked = sorted(children, key=lambda v: v.score)
                # Maintain the compute budget even when only the no-op survived.
                beam = (ranked * TREE.beam_width)[: TREE.beam_width]
            return beam[0].student
        paths = []
        chosen = Prefix(base)
        for j in range(TREE.beam_width):
            if self.schedule == BEST:
                chosen = Prefix(base)
            for i in range(len(base.blocks)):
                rng = random.Random(4703 + 97 * j + i)
                choices = (
                    (0.0, rng.uniform(0.1, 1.5))
                    if i == 0
                    else (0.0, *(rng.uniform(0.1, 1.5) for _ in scales[1:]))
                )
                chosen = expand(chosen.student, i, choices)[0]
            paths.append(chosen)
        return (
            min(paths, key=lambda v: v.score) if self.schedule == BEST else chosen
        ).student


def calibrated(model: Student, polished: Student, calibration: Tensor) -> Student:
    """Fixed grid for every arm. Keep the largest calibrated update."""
    reference = model(calibration)
    best = model
    for gain in (0.125, 0.25, 0.5, 1.0):
        candidate = replace(
            model,
            blocks=tuple(
                w + gain * (u - w)
                for w, u in zip(model.blocks, polished.blocks, strict=True)
            ),
            head=model.head + gain * (polished.head - model.head),
        )
        ratio = float(kl(reference, candidate(calibration)).exp())
        if 0 < ratio <= BakeoffSplitManifest.search_ppl_cap:
            best = candidate
    return best
