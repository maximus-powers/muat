"""Development banks and synthetic heterogeneous causal teachers."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import canonical_banks, certificate_json
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    CompilationSchedule,
    DecodingParadigm,
    SplitRecord,
    TreeSearch,
    verify_subspace_rank_floor,
)
from weight_decoding.functional_meta_kl_compiler import SHAPE, VOCAB, D, Dense, gram

ROOT = Path(__file__).resolve().parent
CONFIG = (
    Path("/root/configs")
    if ROOT == Path("/root/experiment")
    else ROOT.parents[1] / "weight-decoding/configs"
)
Banks = dict[str, tuple[str, ...]]


def protocol() -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads(
        (CONFIG / "functional_meta_kl_compiler_ablation.json").read_text()
    )
    if (
        cfg["weight_loss"] != 0
        or cfg["quantiles"] != [0.25, 0.5, 0.75, 1.0]
        or cfg["paradigm"] != DecodingParadigm.FUNCTIONAL_META_KL_ORACLE.value
        or cfg["schedules"] != [s.value for s in CompilationSchedule]
        or TreeSearch(cfg["beam"], cfg["candidates_per_layer"]) != TreeSearch()
        or cfg["search_ppl_cap"] != BakeoffSplitManifest.search_ppl_cap
        or cfg["retention_ppl_cap"] != BakeoffSplitManifest.retention_ppl_cap
        or set(cfg["train_seeds"]) & set(cfg["validation_seeds"])
    ):
        raise ValueError("Invalid comparison protocol")
    return cfg


def manifest(banks: Banks) -> BakeoffSplitManifest:
    records = {
        k: tuple(SplitRecord.from_text(f"{k}-{i}", s) for i, s in enumerate(v))
        for k, v in banks.items()
    }
    # Opaque sentinels exercise open-bank disjointness without generating confirmation data.
    for k in ("G_heldout", "X_heldout"):
        if k not in records:
            records[k] = (SplitRecord.from_text(k, k[0] * 32),)
    return BakeoffSplitManifest(**records)


def development() -> Banks:
    certificate = (CONFIG / "decontamination_certificate.json").read_text()
    if certificate_json() != certificate or not json.loads(certificate)["passed"]:
        raise ValueError("Certificate drift")
    banks = canonical_banks()
    manifest(banks)
    verify_subspace_rank_floor(banks["P_fit"], 1, 20)
    return banks


def tokens(texts: tuple[str, ...], device: str) -> Tensor:
    # Hash disjoint variable-length chunks, keeping the final three characters literal.
    rows = []
    for s in texts:
        n = len(s) - 3
        row = [
            byte % VOCAB
            for j in range(6)
            for byte in sha256(s[j * n // 6 : (j + 1) * n // 6].encode()).digest()[:2]
        ] + [ord(s[-4]) % VOCAB]
        rows.append(row + [ord(c) % VOCAB for c in s[-3:]])
    if len(set(map(tuple, rows))) != len(rows):
        raise ValueError("Token collision")
    return torch.tensor(rows, device=device)


def dense(kv: int, device: str, seed: int) -> Dense:
    g = torch.Generator(device=device).manual_seed(seed)
    return Dense(
        torch.randn(VOCAB, D, device=device, generator=g),
        torch.randn(D, VOCAB, device=device, generator=g) * 0.18,
        torch.randn(1, *SHAPE, device=device, generator=g) * 0.115,
        kv,
    )


class Teacher:
    """Frozen random functions. No dense attention or trained checkpoint is assumed."""

    def __init__(self, species: str, seed: int, device: str):
        g = torch.Generator(device=device).manual_seed(
            seed + (1000 if species == "sparse_moe" else 0)
        )
        self.species = species
        self.emb = torch.randn(VOCAB, 20, device=device, generator=g)
        self.w = (
            torch.randn(
                6 if species == "selective_ssm" else 5,
                6,
                20,
                20,
                device=device,
                generator=g,
            )
            * 0.17
        )
        self.head = torch.randn(20, VOCAB, device=device, generator=g) * 0.22

    def __call__(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        h = self.emb[ids]
        hints = []
        depths = {math.ceil(len(self.w) * j / 4) for j in range(1, 5)}
        for depth, (a, b, c, d, e, f) in enumerate(self.w.unbind(), 1):
            x = F.layer_norm(h, (20,))
            if self.species == "selective_ssm":
                # Input-dependent scalar decay and rank-one state updates.
                dt = F.softplus(x @ a[:, :1])
                state = x.new_zeros(len(x), 20, 4)
                path = []
                for decay, u, v, r in zip(
                    (-dt).exp().unbind(1),
                    (x @ b).unbind(1),
                    (x @ c[:, :4]).unbind(1),
                    (x @ d[:, :4]).unbind(1),
                    strict=True,
                ):
                    state = (
                        decay[..., None] * state
                        + (1 - decay[..., None]) * u[..., None] * v[:, None, :]
                    )
                    path.append((state * r[:, None, :]).sum(-1))
                h = h + (torch.stack(path, 1) * F.silu(x @ e)) @ f
            elif self.species == "sparse_moe":
                x = (
                    x
                    + x.cumsum(1)
                    / torch.arange(1, x.size(1) + 1, device=x.device)[None, :, None]
                ) / 2
                route = (x @ a[:, :2]).argmax(-1)
                out = torch.empty_like(x)
                for i, (up, down) in enumerate(((b, c), (d, e))):
                    chosen = route == i
                    out[chosen] = F.silu(x[chosen] @ up) @ down
                h = h + out @ f
            else:
                raise ValueError(self.species)
            if depth in depths:
                hints.append(gram(h))
        return (F.layer_norm(h[:, -3:-1], (20,)) @ self.head).softmax(-1).unsqueeze(
            0
        ), torch.stack(hints)[None]

    def project(self) -> Tensor:
        """Deliberately naive nearest-depth coordinate truncation control."""
        panels = [
            self.w[math.ceil(j * len(self.w) / 4) - 1, torch.arange(7) % 6, :D, :D]
            for j in range(1, 5)
        ]
        return torch.stack(panels)[None] * 0.025
