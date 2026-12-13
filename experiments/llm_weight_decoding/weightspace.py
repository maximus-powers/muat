"""Streaming weight-space assembly: covariances, atoms, Gram banks, arms.

Everything iterates tensor by tensor. For one tensor the atoms of all
training checkpoints and the true deltas of all checkpoints are held at once
(at most a few GiB for the largest MLP matrix), reduced to inner products and
released.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from .baselines import apply_baseline
from .decoder import GramBank
from .operators import (
    INPUT_GROUP,
    Reader,
    apply_protected,
    gram_block,
    protected_factor,
    trunk_entries,
)


class CovarianceStore:
    """Per-(domain, layer, input group) second moments saved as FP32 files."""

    def __init__(
        self, root: Path, domains: Sequence[str], weights: Mapping[str, float]
    ) -> None:
        self.root = Path(root)
        self.domains = list(domains)
        total = sum(weights[d] for d in self.domains)
        self.weights = {d: weights[d] / total for d in self.domains}
        self._cache: dict[tuple[str, int, str], torch.Tensor] = {}

    def path(self, domain: str, layer: int, group: str) -> Path:
        return self.root / domain / f"L{layer:02d}_{group}.pt"

    def save(self, domain: str, layer: int, group: str, sigma: torch.Tensor) -> None:
        p = self.path(domain, layer, group)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sigma.to(torch.float32).cpu(), p)

    def get(
        self, domain: str, layer: int, group: str, device: str = "cuda"
    ) -> torch.Tensor:
        key = (domain, layer, group)
        if key not in self._cache:
            if len(self._cache) > 16:
                self._cache.clear()
            sigma = torch.load(self.path(*key), weights_only=True)
            self._cache[key] = sigma.to(device, torch.float64)
        return self._cache[key]

    def pooled(self, layer: int, group: str, device: str = "cuda") -> torch.Tensor:
        """Domain-weighted mixture (stratified, never a concatenated slice)."""
        return sum(
            w * self.get(d, layer, group, device) for d, w in self.weights.items()
        )

    def complement(self, domain: str, layer: int, group: str, device: str = "cuda"):
        others = {d: w for d, w in self.weights.items() if d != domain}
        z = sum(others.values())
        return sum(w / z * self.get(d, layer, group, device) for d, w in others.items())


class AtomSource:
    """Dictionary atoms for one tensor: raw deltas or protected operators.

    Vectors (RMSNorm scales, biases) always use raw signed deltas.
    """

    def __init__(
        self,
        anchor: Reader,
        train_readers: Sequence[Reader],
        train_domains: Sequence[str],
        *,
        covariances: CovarianceStore | None = None,
        tau: float | None = None,
        device: str = "cuda",
    ) -> None:
        if (tau is None) != (covariances is None):
            raise ValueError("protected atoms need both tau and covariances")
        self.anchor = anchor
        self.readers = list(train_readers)
        self.domains = list(train_domains)
        self.cov = covariances
        self.tau = tau
        self.fallbacks: list[dict] = []
        self.device = device
        self.kind = "dense" if tau is None else f"protected_tau{float(tau)}"

    def deltas(self, name: str, readers: Sequence[Reader]) -> list[torch.Tensor]:
        w0 = self.anchor(name).to(self.device, torch.float32)
        return [r(name).to(self.device, torch.float32) - w0 for r in readers]

    def __call__(self, name: str, layer: int, role: str, kind: str) -> torch.Tensor:
        raw = self.deltas(name, self.readers)
        if self.tau is None or kind != "linear":
            return torch.stack(raw)
        group = INPUT_GROUP[role]
        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        out = []
        for delta, dom in zip(raw, self.domains, strict=True):
            if dom not in factors:
                factors[dom] = protected_factor(
                    self.cov.get(dom, layer, group, self.device),
                    self.cov.complement(dom, layer, group, self.device),
                    tau=self.tau, allow_fallback=True,
                    on_fallback=lambda event, d=dom: self.fallbacks.append({
                        **event, "layer": layer, "tensor": name, "domain": d,
                    }),
                )
            out.append(apply_protected(delta, *factors[dom]).to(torch.float32))
        return torch.stack(out)


def build_gram_bank(
    source: AtomSource,
    target_readers: Sequence[Reader],
    covariances: CovarianceStore,
    *,
    entries: Sequence[tuple[str, int, str, str]] | None = None,
) -> GramBank:
    """Stream every trunk tensor into `G`, `H`, `T` under `Sigma_pool`."""
    entries = list(entries or trunk_entries())
    gs, hs, ts = [], [], []
    for name, layer, role, kind in entries:
        atoms = list(source(name, layer, role, kind))
        targets = source.deltas(name, target_readers)
        sigma = (
            covariances.pooled(layer, INPUT_GROUP[role], source.device)
            if kind == "linear"
            else None
        )
        gs.append(gram_block(atoms, atoms, sigma))
        hs.append(gram_block(atoms, targets, sigma))
        ts.append(gram_block(targets, targets, sigma))
        del atoms, targets
    return GramBank(
        names=[e[0] for e in entries],
        G=torch.stack(gs),
        H=torch.stack(hs),
        T=torch.stack(ts),
    )


def coefficient_delta_fn(
    source: AtomSource,
    coefficients: torch.Tensor,
    *,
    entries: Sequence[tuple[str, int, str, str]] | None = None,
) -> Callable[[str], torch.Tensor | None]:
    """`name -> sum_k c[g, k] * atom_k` (FP32, CPU) for decoded and hull arms."""
    entries = list(entries or trunk_entries())
    index = {e[0]: (g, e) for g, e in enumerate(entries)}

    def delta_for(name: str) -> torch.Tensor | None:
        if name not in index:
            return None
        g, (_, layer, role, kind) = index[name]
        atoms = source(name, layer, role, kind)
        c = coefficients[g].to(device=atoms.device, dtype=torch.float32)
        return torch.einsum("k,k...->...", c, atoms).cpu()

    return delta_for


def baseline_delta_fn(
    method: str,
    hp: dict[str, float],
    anchor: Reader,
    constituents: Sequence[Reader],
    *,
    grams: Callable[[int, str], list[torch.Tensor]] | None = None,
    device: str = "cuda",
    seed: int = 0,
) -> Callable[[str], torch.Tensor | None]:
    """Per-tensor merged delta of the constituent specialists."""
    index = {e[0]: e for e in trunk_entries()}

    def delta_for(name: str) -> torch.Tensor | None:
        if name not in index:
            return None
        _, layer, role, kind = index[name]
        w0 = anchor(name).to(device, torch.float32)
        deltas = [r(name).to(device, torch.float32) - w0 for r in constituents]
        g = grams(layer, INPUT_GROUP[role]) if grams and kind == "linear" else None
        out = apply_baseline(method, hp, anchor=w0, deltas=deltas, grams=g, seed=seed)
        return out.to(torch.float32).cpu()

    return delta_for
