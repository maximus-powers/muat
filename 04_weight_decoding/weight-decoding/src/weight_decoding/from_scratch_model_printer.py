"""Fingerprint-conditioned causal models, constrained transport and copy audits."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .atomic_micro_expert_factorizer import SwiGLU
from .observability import positive_qr
from .omnimodal_hypernetwork import (
    AtomBank,
    AtomProvenance,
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
    inv_freq = 10000.0 ** (
        -torch.arange(0, size, 2, device=x.device, dtype=torch.float32) / size
    )
    angles = (
        positions.to(device=x.device, dtype=torch.float32)[:, None, None] * inv_freq
    )
    c, s = angles.cos(), angles.sin()
    values = x if x.dtype == torch.float64 else x.float()
    a, b = values[..., ::2], values[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).to(x.dtype)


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


def _closure(*groups: Iterable[str], checkpoints: bool = False) -> tuple[str, ...]:
    values = {name for group in groups for name in group}
    if any(not isinstance(name, str) or not name.strip() for name in values):
        raise ValueError("Empty ancestry identity")
    if checkpoints and any(
        len(name) != 64 or len(bytes.fromhex(name)) != 32 for name in values
    ):
        raise ValueError("Expected SHA-256 checkpoint identities")
    return tuple(sorted(values))


@dataclass(frozen=True)
class PrintedModel:
    spec: UltraCircuitArchitectureSpec
    embedding: Tensor
    unembedding: Tensor
    final_norm: Tensor
    blocks: tuple[Block, ...]
    # Direct contributors index the leave-one-out runs. Ancestry includes all hops.
    lineages: tuple[str, ...] = ()
    ancestral_lineages: tuple[str, ...] = ()
    ancestral_donors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        blocks = [b for layer in self.provenance for b in layer]
        object.__setattr__(
            self,
            "ancestral_lineages",
            _closure(
                self.ancestral_lineages,
                self.lineages,
                *(b.source_lineages for b in blocks),
            ),
        )
        object.__setattr__(
            self,
            "ancestral_donors",
            _closure(
                self.ancestral_donors,
                *(b.source_donors for b in blocks),
                checkpoints=True,
            ),
        )

    @property
    def provenance(self) -> tuple[tuple[AtomProvenance, ...], ...]:
        return self.spec.provenance

    def checkpoint_config(self) -> dict[str, Any]:
        """Export alongside tensors() for a single-device vLLM checkpoint."""
        first = self.blocks[0].attention
        return dict(
            **self.spec.checkpoint_config(),
            architectures=["UltraCircuitForCausalLM"],
            num_attention_heads=len(first.q),
            num_key_value_heads=len(first.k),
            vocab_size=len(self.embedding),
            lineages=list(self.lineages),
            ancestral_lineages=list(self.ancestral_lineages),
            ancestral_donors=list(self.ancestral_donors),
        )

    @classmethod
    def from_checkpoint(
        cls, config: Mapping[str, Any], tensors: Mapping[str, Tensor]
    ) -> PrintedModel:
        """Restore the layer masks and full ancestry before reusing a checkpoint."""
        spec = UltraCircuitArchitectureSpec.from_config(config)
        blocks = []
        for i in range(spec.layers):
            sparse = i not in spec.mlp_only_layers
            blocks.append(
                Block(
                    Attention(*(tensors[f"{i}.{k}"] for k in Attention._fields)),
                    tensors[f"{i}.input_norm"],
                    tensors[f"{i}.post_norm"],
                    SwiGLU(*(tensors[f"{i}.{k}"] for k in SwiGLU._fields)),
                    AtomBank(*(tensors[f"{i}.atoms.{k}"] for k in AtomBank._fields))
                    if sparse
                    else None,
                    tensors[f"{i}.sinks"] if sparse else None,
                )
            )
        return cls(
            spec,
            tensors["embedding"],
            tensors["unembedding"],
            tensors["final_norm"],
            tuple(blocks),
            tuple(config["lineages"]),
            tuple(config["ancestral_lineages"]),
            tuple(config["ancestral_donors"]),
        )

    def to_donor(
        self, lineage: str, chart: int, operator: Tensor, summary: Tensor
    ) -> Donor:
        return Donor(lineage, self, chart, operator, summary)

    def wires(
        self, ids: Tensor, depth: int, *, suite: str | None = None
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
            delta, state = layer(_norm(x, b.post_norm), state, suite=suite)
            x = x + delta
        return x, state

    def __call__(self, ids: Tensor, *, suite: str | None = None) -> Tensor:
        return self.forward(ids, suite=suite)

    def forward(self, ids: Tensor, *, suite: str | None = None) -> Tensor:
        x, _ = self.wires(ids, len(self.blocks), suite=suite)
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
        provenance = source.provenance
        if provenance:
            provenance = tuple(
                provenance[self.depth_index(i, len(target.blocks), len(source.blocks))]
                for i in range(len(target.blocks))
            )
        return PrintedModel(
            replace(
                target.spec,
                provenance=provenance,
                active_suite=source.spec.active_suite,
            ),
            source.embedding @ r,
            wire(source.unembedding, source.final_norm, scale),
            scale,
            tuple(layers),
            source.lineages,
            source.ancestral_lineages,
            source.ancestral_donors,
        )


@dataclass(frozen=True)
class Donor:
    lineage: str
    model: PrintedModel
    chart: int
    operator: Tensor
    summary: Tensor
    # Operators and sketches may inherit additional sources beyond the weights.
    ancestral_lineages: tuple[str, ...] = ()
    ancestral_donors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.lineage.strip():
            raise ValueError("Missing donor lineage")
        object.__setattr__(
            self,
            "ancestral_lineages",
            _closure(self.model.ancestral_lineages, self.ancestral_lineages),
        )
        object.__setattr__(
            self,
            "ancestral_donors",
            _closure(
                self.model.ancestral_donors, self.ancestral_donors, checkpoints=True
            ),
        )

    @property
    def checkpoint_sha256(self) -> str:
        return _digest(self.model.tensors())


class _Sources(NamedTuple):
    lineages: tuple[str, ...]
    checkpoints: tuple[str, ...]
    direct: tuple[str, ...]


def _sources(donors: Sequence[Donor]) -> _Sources:
    direct = tuple(d.checkpoint_sha256 for d in donors)
    return _Sources(
        _closure((d.lineage for d in donors), *(d.ancestral_lineages for d in donors)),
        _closure(
            direct,
            *(d.ancestral_donors for d in donors),
            checkpoints=True,
        ),
        direct,
    )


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
        sources = _sources(donors)
        if naive and len(set(sources.direct)) < 2:
            raise ValueError("Averaging requires two distinct donor checkpoints")
        # Every retrieved summary conditions the entire generated bank. An
        # explicit block screen must cover those inputs, including their parents.
        for layer in model.provenance:
            for block in layer:
                if not set(sources.checkpoints) <= set(block.source_donors) or not set(
                    sources.lineages
                ) <= set(block.source_lineages):
                    raise ValueError(
                        "Incomplete donor provenance for conditioned atoms"
                    )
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
            sources.lineages,
            sources.checkpoints,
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
        if target_lineage and (
            any(target_lineage in (d.lineage, *d.ancestral_lineages) for d in donors)
            or any(
                target_lineage in b.source_lineages
                for layer in self.spec.provenance
                for b in layer
            )
        ):
            raise ValueError("Direct or ancestral lineage overlap")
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
            if not target_lineage or not donors:
                raise ValueError("Missing target lineage or donors")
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


def _axis_order(x: Tensor, axis: int) -> Tensor:
    moved = x.movedim(axis, 0).reshape(x.size(axis), -1).abs()
    profiles = torch.sort(moved, dim=1).values.cpu().tolist()
    order = sorted(range(x.size(axis)), key=lambda idx: profiles[idx])
    return torch.tensor(order, device=x.device, dtype=torch.long)


def _linear_unit_similarity(a: Tensor, b: Tensor, signed: bool = True) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if (na <= 1e-12 and nb <= 1e-12) else 0.0
    ua = a / na
    ub = b / nb
    dist = float((ua - ub).norm())
    if signed:
        dist = min(dist, float((ua + ub).norm()))
    return max(0.0, 1.0 - dist / math.sqrt(2.0))


def _canonical_permutation_residual(x: Tensor) -> Tensor | None:
    squeezed = x.squeeze()
    if squeezed.ndim < 2 or min(squeezed.shape) < 2:
        return None
    aligned = squeezed.abs()
    for axis in range(aligned.ndim):
        aligned = aligned.index_select(axis, _axis_order(aligned, axis))
    residual = aligned
    for axis in range(aligned.ndim):
        residual = residual - residual.mean(dim=axis, keepdim=True)
    return residual.flatten()


class _TensorProfile:
    """Compare raw alignment, orthogonal subspace gauges and multi-axis permutations."""

    def __init__(self, value: Tensor) -> None:
        self.value = value.detach().double()
        self.squeezed = self.value.squeeze()
        self.norm_gram: Tensor | None = None
        self.gram_norm: float = 0.0
        self.perm_residual = _canonical_permutation_residual(self.squeezed)
        norm = float(self.value.norm())
        self.sorted_abs_unit = (
            self.value.flatten().abs().sort().values / norm
            if norm > 1e-12
            else torch.zeros_like(self.value.flatten())
        )
        if self.squeezed.ndim < 2 or not self.squeezed.numel():
            return
        matrix = self.squeezed.reshape(-1, self.squeezed.size(-1))
        if min(matrix.shape) < 2:
            return
        self.matrix = matrix if len(matrix) >= matrix.size(1) else matrix.T
        gram = self.matrix.T @ self.matrix
        gnorm = float(gram.norm())
        if gnorm > 1e-12:
            self.gram_norm = gnorm
            self.norm_gram = gram / gnorm

    def compare(self, other: _TensorProfile) -> tuple[float, float]:
        a, b = self.value.flatten(), other.value.flatten()
        if torch.equal(a, b):
            return 1.0, 1.0
        raw = float(F.cosine_similarity(a, b, 0).abs())
        perm = 0.0
        if self.perm_residual is not None and other.perm_residual is not None:
            na = float(self.perm_residual.norm())
            nb = float(other.perm_residual.norm())
            if na > 1e-12 and nb > 1e-12:
                perm = _linear_unit_similarity(
                    self.perm_residual, other.perm_residual, signed=False
                )
            elif na <= 1e-12 and nb <= 1e-12:
                perm = _linear_unit_similarity(
                    self.sorted_abs_unit, other.sorted_abs_unit, signed=False
                )
        if self.norm_gram is None or other.norm_gram is None:
            vec_perm = (
                _linear_unit_similarity(
                    self.sorted_abs_unit, other.sorted_abs_unit, signed=False
                )
                if a.numel() >= 2
                else 0.0
            )
            return raw, max(perm, vec_perm)
        # Linear L2 distance on unit-Frobenius Gram matrices catches both O(m) and O(n)
        # rotations (including 2x8 routers) while avoiding cosine squaring inflation.
        denom = self.gram_norm * other.gram_norm
        ratio = (
            float((self.matrix.T @ other.matrix).square().sum() / denom)
            if denom > 0.0
            else 0.0
        )
        ambient = max(0.0, 1.0 - math.sqrt(max(0.0, 1.0 - min(1.0, ratio))))
        short_gauge = _linear_unit_similarity(
            self.norm_gram.flatten(), other.norm_gram.flatten(), signed=False
        )
        return raw, max(perm, ambient, short_gauge)


def _orientations(bank: Mapping[str, Tensor]) -> Iterator[tuple[str, Tensor]]:
    from itertools import permutations

    for name, value in bank.items():
        yield name, value
        if value.ndim == 2:
            yield name + ".T", value.T
        elif value.ndim == 3:
            seen = {tuple(range(3))}
            for perm in permutations(range(3)):
                if perm in seen:
                    continue
                seen.add(perm)
                yield f"{name}.permute{perm}", value.permute(*perm)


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
        origins = _sources(donors)
        if (
            config in inventory
            or not target_lineage
            or target_lineage in origins.lineages
            or target_lineage in model.ancestral_lineages
            or not set(model.ancestral_lineages) <= set(origins.lineages)
            or not set(model.ancestral_donors) <= set(origins.checkpoints)
            or any(
                d.lineage in model.lineages
                and (
                    not set(d.ancestral_lineages) <= set(model.ancestral_lineages)
                    or not {digest, *d.ancestral_donors} <= set(model.ancestral_donors)
                )
                for d, digest in zip(donors, origins.direct, strict=True)
            )
            or not set(model.lineages) <= set(lineages)
        ):
            raise ValueError("Configuration clone or lineage conflict")
        tensors = model.tensors()
        if len(model.blocks) != spec.layers or not all(
            torch.isfinite(v).all() for v in tensors.values()
        ):
            raise ValueError("Incomplete or nonfinite print")
        by_shape: dict[torch.Size, list[tuple[str, _TensorProfile]]] = {}
        for name, value in tensors.items():
            by_shape.setdefault(value.shape, []).append((name, _TensorProfile(value)))
        peaks = [0.0, 0.0]
        gauge_peak = 0.0
        sources = []
        for donor, digest in zip(donors, origins.direct, strict=True):
            raw = donor.model.tensors()
            sources.append((donor.lineage, digest))
            aligned = (
                RoPEOptimalTransportSynthesizer()
                .canonical(donor.model, model)
                .tensors()
            )
            for i, bank in enumerate((raw, aligned)):
                for source, value in _orientations(bank):
                    if value.shape not in by_shape:
                        continue
                    profile = _TensorProfile(value)
                    for key, candidate in by_shape[value.shape]:
                        raw_score, gauge = candidate.compare(profile)
                        similar = raw_score >= self.limit
                        if similar and value.ndim == 1:
                            # RMS gains share a unit offset. Confirm the deviations
                            # also align before flagging a near-constant vector.
                            a, b = candidate.value, profile.value
                            similar = torch.equal(a, b) or bool(
                                F.cosine_similarity(a - a.mean(), b - b.mean(), 0).abs()
                                >= self.limit
                            )
                        if (
                            similar
                            or gauge >= self.limit
                            or not math.isfinite(raw_score + gauge)
                        ):
                            raise ValueError(
                                f"Possible copied tensor: {source} -> {key}"
                            )
                        peaks[i] = max(peaks[i], raw_score)
                        gauge_peak = max(gauge_peak, gauge)
        influences = {}
        ablations = {}

        def _layout(s: UltraCircuitArchitectureSpec) -> tuple[object, ...]:
            return (
                s.layers,
                s.d_model,
                s.side,
                s.r_atom,
                s.k,
                s.gamma,
                s.mlp_only_layers,
                s.active_suite,
                bool(s.provenance),
            )

        expected_layout = _layout(spec)
        direct_by_lineage = {
            lin: {
                digest
                for d, digest in zip(donors, origins.direct, strict=True)
                if d.lineage == lin
            }
            for lin in set(model.lineages)
        }
        for lineage in sorted(set(model.lineages)):
            kept_origins = _sources([d for d in donors if d.lineage != lineage])
            removed = without(lineage)
            if (
                set(removed.lineages) != set(model.lineages) - {lineage}
                or target_lineage in removed.ancestral_lineages
                or lineage in removed.ancestral_lineages
                or not direct_by_lineage[lineage].isdisjoint(removed.ancestral_donors)
                or not set(removed.ancestral_donors) <= set(kept_origins.checkpoints)
                or not set(removed.ancestral_lineages) <= set(kept_origins.lineages)
                or _layout(removed.spec) != expected_layout
            ):
                raise ValueError("Invalid lineage ablation")
            alt = removed.tensors()
            if set(alt) != set(tensors) or not all(
                alt[k].shape == x.shape and bool(torch.isfinite(alt[k]).all())
                for k, x in tensors.items()
            ):
                raise ValueError("Invalid lineage ablation")
            ablations[lineage] = _digest(alt)
            influence = math.sqrt(
                sum(
                    float((x - alt[k]).double().square().sum().detach())
                    for k, x in tensors.items()
                )
            )
            if not math.isfinite(influence) or (
                len(set(model.lineages)) >= 2 and influence <= 0.0
            ):
                raise ValueError("Invalid lineage ablation")
            influences[lineage] = influence
        total = sum(influences.values())
        payload: dict[str, object] = dict(
            zero_base_trunk=True,
            contributing_lineages=sorted(set(model.lineages)),
            ancestral_lineages=model.ancestral_lineages,
            ancestral_donors=model.ancestral_donors,
            provenance=spec.checkpoint_config()["provenance"],
            config=config,
            config_clones=0,
            model=_digest(tensors),
            target_lineage=target_lineage,
            source_donors=sorted(sources),
            raw_cosine=peaks[0],
            aligned_cosine=peaks[1],
            gauge_cosine=gauge_peak,
            max_allowed_cosine=self.limit,
            inventory=sorted(inventory),
            ablations=ablations,
            attribution={k: v / total if total else 0.0 for k, v in influences.items()},
        )
        payload["sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return payload
