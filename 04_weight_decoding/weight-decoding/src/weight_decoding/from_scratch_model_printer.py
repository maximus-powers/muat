"""Fingerprint-conditioned causal models, constrained transport and copy audits."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .atomic_micro_expert_factorizer import SwiGLU
from .observability import positive_qr
from .omnimodal_hypernetwork import (
    AtomBank,
    OmniModalUniversalHypernetwork,
    StreamingProbeSketchAccumulator,
)
from .vllm_ultra_circuit_plugin import UltraCircuitArchitectureSpec, UltraCircuitLayer

PRINT_MODES = (
    "pure_neural_bottleneck",
    "closed_loop_operator_circuit",
    "blank_init_floor",
    "constant_mean_fingerprint",
    "cross_species_blind_holdout",
    "open_loop_one_shot",
    "unaligned_naive_average",
)


class Attention(NamedTuple):
    """Q and O use query heads. K and V use GQA groups. O is stored transposed."""

    q: Tensor
    k: Tensor
    v: Tensor
    o: Tensor


def rotary(x: Tensor, positions: Tensor) -> Tensor:
    size = x.size(-1)
    freq = 10000.0 ** (-torch.arange(0, size, 2, device=x.device, dtype=x.dtype) / size)
    angle = positions.to(x)[:, None, None] * freq
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1
    ).flatten(-2)


def _norm(x: Tensor, scale: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, True) + 1e-6) * scale


def project_heads(
    x: Tensor, a: Attention, positions: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    q, k, v = (torch.einsum("td,hsd->ths", x, w) for w in a[:3])
    return rotary(q, positions), rotary(k, positions), v


@dataclass(frozen=True)
class Block:
    attention: Attention
    input_norm: Tensor
    post_norm: Tensor
    shared: SwiGLU
    atoms: AtomBank | None
    sinks: Tensor | None


@dataclass(frozen=True)
class PrintedModel:
    spec: UltraCircuitArchitectureSpec
    embedding: Tensor
    unembedding: Tensor
    final_norm: Tensor
    blocks: tuple[Block, ...]
    lineages: tuple[str, ...] = ()

    def wires(
        self, ids: Tensor, depth: int
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        """One sequence in causal order, without a KV cache."""
        x = self.embedding[ids]
        state = None
        positions = torch.arange(len(ids), device=x.device)
        for i, b in enumerate(self.blocks[:depth]):
            a = b.attention
            q, k, v = project_heads(_norm(x, b.input_norm), a, positions)
            repeats = len(a.q) // len(a.k)
            y = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k.transpose(0, 1).repeat_interleave(repeats, 0),
                v.transpose(0, 1).repeat_interleave(repeats, 0),
                is_causal=True,
            )
            x = x + torch.einsum("hts,hsd->td", y, a.o)
            layer = UltraCircuitLayer(self.spec, i, b.shared, b.atoms, b.sinks)
            delta, state = layer(_norm(x, b.post_norm), state)
            x = x + delta
        return x, state

    def __call__(self, ids: Tensor) -> Tensor:
        x, _ = self.wires(ids, len(self.blocks))
        return _norm(x, self.final_norm) @ self.unembedding.T

    def tensors(self) -> dict[str, Tensor]:
        result = {
            "embedding": self.embedding,
            "unembedding": self.unembedding,
            "final_norm": self.final_norm,
        }
        for i, b in enumerate(self.blocks):
            items = {
                "input_norm": b.input_norm,
                "post_norm": b.post_norm,
                **b.attention._asdict(),
                **b.shared._asdict(),
            }
            if b.atoms is not None and b.sinks is not None:
                items["sinks"] = b.sinks
                items.update(
                    {"atoms." + name: v for name, v in b.atoms._asdict().items()}
                )
            result.update({f"{i}.{name}": v for name, v in items.items()})
        return result


class RoPEOptimalTransportSynthesizer:
    """Balanced assignment of whole KV groups, preserving every rotary frequency."""

    @staticmethod
    def transport(a: Attention, order: Tensor, angles: Tensor) -> Attention:
        groups, head, d = a.k.shape
        repeats = len(a.q) // groups
        if (
            head % 2
            or len(a.q) % groups
            or angles.shape != (groups, head // 2)
            or not torch.equal(
                order.sort().values, torch.arange(groups, device=order.device)
            )
        ):
            raise ValueError("Invalid GQA transport")

        def rotate(w: Tensor, n: int) -> Tensor:
            w = w.reshape(groups, n, head, d)[order]
            c, s = angles.cos()[:, None, :, None], angles.sin()[:, None, :, None]
            x, y = w[:, :, ::2], w[:, :, 1::2]
            return torch.stack((c * x - s * y, s * x + c * y), 3).reshape(-1, head, d)

        return Attention(
            rotate(a.q, repeats),
            rotate(a.k, 1),
            a.v[order],
            a.o.reshape(groups, repeats, head, d)[order].reshape_as(a.o),
        )

    @classmethod
    def align(cls, source: Attention, target: Attention) -> Attention:
        from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

        if source.k.shape != target.k.shape or source.q.shape != target.q.shape:
            raise ValueError("Require a common GQA chart")
        # V is unchanged by planar gauge, so its distances identify KV groups.
        cost = torch.cdist(target.v.flatten(1).double(), source.v.flatten(1).double())
        _, assignment = linear_sum_assignment(cost.detach().cpu().numpy())
        order = torch.as_tensor(assignment, device=source.k.device)
        groups, h, d = source.k.shape

        def pairs(a: Attention) -> Tensor:
            return torch.cat((a.k[:, None], a.q.reshape(groups, -1, h, d)), 1)

        x, y = pairs(source)[order], pairs(target)
        dot = (x[:, :, ::2] * y[:, :, ::2] + x[:, :, 1::2] * y[:, :, 1::2]).sum((1, 3))
        cross = (x[:, :, ::2] * y[:, :, 1::2] - x[:, :, 1::2] * y[:, :, ::2]).sum(
            (1, 3)
        )
        return cls.transport(source, order, torch.atan2(cross, dot))

    @staticmethod
    def depth_index(i: int, depth: int, source_depth: int) -> int:
        if not 0 <= i < depth or source_depth < 1:
            raise ValueError("Invalid depth")
        return min(source_depth - 1, ((2 * i + 1) * source_depth) // (2 * depth))

    def canonical(
        self, source: PrintedModel, target: PrintedModel, *, align: bool = True
    ) -> PrintedModel:
        """Transport a common vocabulary and width into the target residual frame.

        Fold RMS gains before rotating. Restore the target gain coordinates
        afterwards. Orthogonal frames preserve RMS but need not commute with
        arbitrary diagonal gains.
        """
        d = target.spec.d_model
        if (
            source.embedding.shape != target.embedding.shape
            or len(source.embedding) < d
        ):
            raise ValueError("A shared lexical anchor is required")

        def frame(m: PrintedModel) -> Tensor:
            return positive_qr(m.embedding[:d].T.double())[0].to(target.embedding)

        r = (
            frame(source) @ frame(target).T
            if align
            else torch.eye(
                d, device=target.embedding.device, dtype=target.embedding.dtype
            )
        )

        def gain(old: Tensor) -> Tensor:
            if not align:
                return old
            # Preserve positive scales when the frame is a signed permutation.
            return (old.square() @ r.square()).sqrt().clamp_min(1e-6)

        def wire(w: Tensor, old: Tensor, new: Tensor) -> Tensor:
            return ((w * old) @ r) / new if align else w

        layers = []
        for i, t in enumerate(target.blocks):
            b = source.blocks[
                self.depth_index(i, len(target.blocks), len(source.blocks))
            ]
            n, p = gain(b.input_norm), gain(b.post_norm)
            a = b.attention
            w = Attention(
                wire(a.q, b.input_norm, n),
                wire(a.k, b.input_norm, n),
                wire(a.v, b.input_norm, n),
                a.o @ r,
            )
            if align:
                w = self.align(w, t.attention)
            g, u, o = b.shared
            shared = SwiGLU(wire(g, b.post_norm, p), wire(u, b.post_norm, p), r.T @ o)
            bank = b.atoms
            if bank is not None:
                bank = AtomBank(
                    wire(bank.gate, b.post_norm, p),
                    wire(bank.up, b.post_norm, p),
                    r.T @ bank.down,
                    wire(bank.left, b.post_norm, p),
                    wire(bank.right, b.post_norm, p),
                )
            sinks = None if b.sinks is None else wire(b.sinks, b.post_norm, p)
            layers.append(Block(w, n, p, shared, bank, sinks))
        scale = gain(source.final_norm)
        return PrintedModel(
            target.spec,
            source.embedding @ r,
            wire(source.unembedding, source.final_norm, scale),
            scale,
            tuple(layers),
            source.lineages,
        )


@dataclass(frozen=True)
class Donor:
    lineage: str
    model: PrintedModel
    chart: int
    operator: Tensor
    summary: Tensor


class ProbeBatch(NamedTuple):
    stratum: str
    token_ids: Tensor
    target: Tensor


ProbeStream = Callable[[int], Iterable[ProbeBatch]]


class ClosedLoopFromScratchModelPrinter(nn.Module):
    """Decode all parameter families from a target and learned row coordinates."""

    def __init__(
        self,
        spec: UltraCircuitArchitectureSpec,
        vocab: int,
        heads: int,
        groups: int,
        hidden: int,
        *,
        latent: int = 128,
    ) -> None:
        super().__init__()
        d = spec.d_model
        if min(groups, heads, hidden, vocab) < 1 or heads % groups or d % (2 * heads):
            raise ValueError("Invalid GQA or SwiGLU width")
        self.spec, self.vocab, self.heads, self.groups, self.hidden = (
            spec,
            vocab,
            heads,
            groups,
            hidden,
        )
        self.hyper = OmniModalUniversalHypernetwork(
            d, spec.r_atom, spec.side, d_latent=latent
        )
        self.depth = nn.Embedding(spec.layers, latent)
        self.family = nn.Embedding(13, latent)
        self.rows = nn.Embedding(max(vocab, hidden, d, spec.k), latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent, latent), nn.SiLU(), nn.Linear(latent, d)
        )
        self.bridge = nn.Linear(latent, latent)

    def _emit(self, z: Tensor) -> PrintedModel:
        spec = self.spec
        d, h = spec.d_model, spec.d_model // self.heads

        def emit(f: int, n: int, c: Tensor) -> Tensor:
            out: Tensor = self.decoder(
                self.rows.weight[:n] * (1 + c) + self.family.weight[f] + c
            )
            return out / math.sqrt(d)

        def norm(f: int, c: Tensor) -> Tensor:
            return 1 + 0.25 * emit(f, 1, c)[0].tanh()

        blocks = []
        for i in range(spec.layers):
            latent = z + self.depth.weight[i]
            a = Attention(
                *(
                    emit(f, n * h, latent).reshape(n, h, d)
                    for f, n in enumerate(
                        (self.heads, self.groups, self.groups, self.heads), 3
                    )
                )
            )
            shared = SwiGLU(
                emit(7, self.hidden, latent),
                emit(8, self.hidden, latent),
                emit(9, self.hidden, latent).T,
            )
            sparse = i not in spec.mlp_only_layers
            blocks.append(
                Block(
                    a,
                    norm(10, latent),
                    norm(11, latent),
                    shared,
                    self.hyper(latent) if sparse else None,
                    emit(12, spec.k, latent) if sparse else None,
                )
            )
        return PrintedModel(
            spec,
            emit(0, self.vocab, z),
            emit(1, self.vocab, z),
            norm(2, z),
            tuple(blocks),
        )

    @staticmethod
    def _mix(model: PrintedModel, donors: Sequence[Donor], naive: bool) -> PrintedModel:
        aligned = [
            RoPEOptimalTransportSynthesizer().canonical(d.model, model, align=not naive)
            for d in donors
        ]

        def mix(base: Tensor, others: Sequence[Tensor]) -> Tensor:
            avg = torch.stack(list(others)).mean(0)
            return avg if naive else base.lerp(avg, 0.5)

        layers = []
        for i, b in enumerate(model.blocks):
            src = [m.blocks[i] for m in aligned]
            atoms, sinks = b.atoms, b.sinks
            if naive and atoms is not None and sinks is not None:
                banks = [s.atoms for s in src if s.atoms is not None]
                if len(banks) != len(src) or any(
                    w.gate.shape != atoms.gate.shape for w in banks
                ):
                    raise ValueError(
                        "Unaligned circuit averaging requires matched banks"
                    )
                atoms = AtomBank(
                    *(mix(v, [bank[j] for bank in banks]) for j, v in enumerate(atoms))
                )
                sinks = mix(sinks, [s.sinks for s in src if s.sinks is not None])
            a = Attention(
                *(
                    mix(w, [s.attention[j] for s in src])
                    for j, w in enumerate(b.attention)
                )
            )
            shared = SwiGLU(
                *(mix(w, [s.shared[j] for s in src]) for j, w in enumerate(b.shared))
            )
            layers.append(
                replace(
                    b,
                    attention=a,
                    atoms=atoms,
                    sinks=sinks,
                    shared=shared,
                    input_norm=mix(b.input_norm, [s.input_norm for s in src]),
                    post_norm=mix(b.post_norm, [s.post_norm for s in src]),
                )
            )
        return PrintedModel(
            model.spec,
            mix(model.embedding, [m.embedding for m in aligned]),
            mix(model.unembedding, [m.unembedding for m in aligned]),
            mix(model.final_norm, [m.final_norm for m in aligned]),
            tuple(layers),
            tuple(sorted({d.lineage for d in donors})),
        )

    @torch.no_grad()
    def _sweep(
        self,
        model: PrintedModel,
        probes: ProbeStream,
        eos_id: int,
        damping: float,
        latent: Tensor,
        prune: Sequence[int],
    ) -> PrintedModel:
        """Refit O from live causal attention features, then fit the EOS readout.

        Probe targets are the desired residual immediately after attention,
        or the target EOS logit for the final readout. Each stream is fresh.
        """
        d = model.spec.d_model
        for i in range(len(model.blocks) + 1):
            final = i == len(model.blocks)
            sketch = StreamingProbeSketchAccumulator(d, 1, 1 if final else d)
            for stratum, ids, target in probes(i):
                x, _ = model.wires(ids, i)
                if final:
                    features = _norm(x, model.final_norm)
                    y = target.reshape(len(x), 1, 1)
                else:
                    b = model.blocks[i]
                    a = b.attention
                    q, k, v = project_heads(
                        _norm(x, b.input_norm), a, torch.arange(len(x), device=x.device)
                    )
                    rep = len(a.q) // len(a.k)
                    features = (
                        F.scaled_dot_product_attention(
                            q.transpose(0, 1),
                            k.transpose(0, 1).repeat_interleave(rep, 0),
                            v.transpose(0, 1).repeat_interleave(rep, 0),
                            is_causal=True,
                        )
                        .transpose(0, 1)
                        .reshape(len(x), d)
                    )
                    y = (target.to(x) - x)[:, None, :]
                sketch.update(stratum, features, y)
            fit = sketch.solve_layer_atoms(damping, prune=() if final else prune)[0].to(
                model.embedding
            )
            if final:
                u = model.unembedding.clone()
                u[eos_id] = fit[0]
                model = replace(model, unembedding=u)
            else:
                block = model.blocks[i]
                att = block.attention._replace(o=fit.T.reshape_as(block.attention.o))
                updated_atoms = block.atoms
                if block.atoms is not None:
                    # Re-emit this sparse layer from its own live waveform.
                    # The next layer receives the updated causal prefix.
                    waveform = sketch.summary(self.hyper.d_latent).to(latent)
                    updated_atoms = self.hyper(
                        latent + self.depth.weight[i] + self.bridge(waveform).tanh()
                    )
                model = replace(
                    model,
                    blocks=(
                        *model.blocks[:i],
                        replace(block, attention=att, atoms=updated_atoms),
                        *model.blocks[i + 1 :],
                    ),
                )
        return model

    def forward(
        self,
        z: Tensor,
        *,
        mode: str = PRINT_MODES[0],
        donors: Sequence[Donor] = (),
        target_lineage: str = "",
        species: str = "causal_text_llm",
        mean: Tensor | None = None,
        probes: ProbeStream | None = None,
        sweeps: int = 1,
        eos_id: int = 0,
        damping: float = 1e-3,
        prune: Sequence[int] = (),
    ) -> PrintedModel:
        if (
            mode not in PRINT_MODES
            or z.shape != (self.hyper.d_latent,)
            or not 0 <= eos_id < self.vocab
        ):
            raise ValueError("Invalid printer request")
        retrieval = mode in (PRINT_MODES[1], PRINT_MODES[5], PRINT_MODES[6])
        if not retrieval and donors:
            raise ValueError("Donor access forbidden")
        if mode == PRINT_MODES[4] and (
            species != "ssm_recurrent" or not target_lineage
        ):
            raise ValueError("Expected a held-out recurrent lineage")
        if mode == PRINT_MODES[2]:
            return self._blank(z)
        if mode == PRINT_MODES[3]:
            if mean is None or mean.shape != z.shape:
                raise ValueError("Missing training-set mean")
            z = mean
        if retrieval:
            if (
                not target_lineage
                or not donors
                or any(
                    not d.lineage or target_lineage in (d.lineage, *d.model.lineages)
                    for d in donors
                )
            ):
                raise ValueError("Missing or overlapping lineage")
            z = self.hyper.condition(
                z,
                torch.stack([d.operator for d in donors]),
                torch.tensor([d.chart for d in donors], device=z.device),
                torch.stack([d.summary for d in donors]),
            )
        latent = z + self.bridge(z).tanh()
        model = self._emit(latent)
        if retrieval:
            model = self._mix(model, donors, mode == PRINT_MODES[6])
        if mode == PRINT_MODES[1]:
            if probes is None or sweeps < 1:
                raise ValueError("Closed-loop synthesis needs replayable probes")
            for _ in range(sweeps):
                model = self._sweep(model, probes, eos_id, damping, latent, prune)
        return model

    @torch.no_grad()
    def _blank(self, z: Tensor) -> PrintedModel:
        # Draw weights independently of the learned decoder and fingerprint.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            fresh = ClosedLoopFromScratchModelPrinter(
                self.spec,
                self.vocab,
                self.heads,
                self.groups,
                self.hidden,
                latent=len(z),
            )
            return fresh.to(z)._emit(torch.zeros_like(z))


def _digest(tensors: Mapping[str, Tensor]) -> str:
    h = hashlib.sha256()
    for name, x in sorted(tensors.items()):
        h.update(json.dumps([name, list(x.shape), str(x.dtype)]).encode())
        h.update(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class AntiCopyLineageAuditor:
    """Bind a print to the atlas, donor tensors and leave-one-lineage-out prints."""

    def __init__(self, max_allowed_cosine: float = 0.9999) -> None:
        if not 0 < max_allowed_cosine < 1:
            raise ValueError("Cosine threshold must be strictly below one")
        self.limit = max_allowed_cosine

    def certify(
        self,
        model: PrintedModel,
        donors: Sequence[Donor],
        target_lineage: str,
        inventory: Sequence[tuple[int, int, int]],
        without: Callable[[str], PrintedModel],
    ) -> dict[str, object]:
        spec = model.spec
        config = (spec.layers, spec.d_model, spec.side**2)
        lineages = sorted({d.lineage for d in donors})
        if (
            config in inventory
            or not target_lineage
            or target_lineage in lineages
            or not set(model.lineages) <= set(lineages)
        ):
            raise ValueError("Configuration clone or lineage conflict")
        tensors = model.tensors()
        if len(model.blocks) != spec.layers or not all(
            torch.isfinite(v).all() for v in tensors.values()
        ):
            raise ValueError("Incomplete or nonfinite print")
        peaks = [0.0, 0.0]
        sources = []
        for donor in donors:
            if not donor.lineage or target_lineage in donor.model.lineages:
                raise ValueError("Indirect lineage overlap")
            raw = donor.model.tensors()
            sources.append((donor.lineage, _digest(raw)))
            aligned = (
                RoPEOptimalTransportSynthesizer()
                .canonical(donor.model, model)
                .tensors()
            )
            for i, bank in enumerate((raw, aligned)):
                for key, x in tensors.items():
                    if key in bank and x.shape == bank[key].shape:
                        a, b = x.flatten().double(), bank[key].flatten().double()
                        cosine = float(F.cosine_similarity(a, b, 0).abs().detach())
                        if (
                            not math.isfinite(cosine)
                            or cosine >= self.limit
                            or torch.equal(a, b)
                        ):
                            raise ValueError(f"Possible copied tensor: {key}")
                        peaks[i] = max(peaks[i], cosine)
        influences = {}
        ablations = {}
        for lineage in sorted(set(model.lineages)):
            removed = without(lineage)
            if (
                set(removed.lineages) != set(model.lineages) - {lineage}
                or removed.spec != spec
            ):
                raise ValueError("Invalid lineage ablation")
            alt = removed.tensors()
            ablations[lineage] = _digest(alt)
            influences[lineage] = math.sqrt(
                sum(
                    float((x - alt[k]).double().square().sum().detach())
                    for k, x in tensors.items()
                )
            )
        total = sum(influences.values())
        payload: dict[str, object] = dict(
            zero_base_trunk=True,
            contributing_lineages=sorted(set(model.lineages)),
            config=config,
            config_clones=0,
            model=_digest(tensors),
            target_lineage=target_lineage,
            source_donors=sorted(sources),
            raw_cosine=peaks[0],
            aligned_cosine=peaks[1],
            max_allowed_cosine=self.limit,
            inventory=sorted(inventory),
            ablations=ablations,
            attribution={k: v / total if total else 0.0 for k, v in influences.items()},
        )
        payload["sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return payload
