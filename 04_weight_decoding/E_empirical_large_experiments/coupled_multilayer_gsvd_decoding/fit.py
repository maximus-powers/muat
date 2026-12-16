"""Joint regression on dense CLR responses with local adjoint readouts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from weight_decoding.coupled_varpro import coupled_fit, varpro_basis
from weight_decoding.gated_routing import Centroids, routed_delta
from weight_decoding.gsvd_subspaces import gsvd, second_moment, select_layers
from weight_decoding.inducing_attention import OnlineInducingCrossAttention

from bank import candidates
from protocol import DONORS, STATE, models

Factors = dict[str, Tensor]


def rows(t: Tensor, n: int) -> Tensor:
    return t.flatten(0, 1)[:n].cuda().float()


def rms(t: Tensor) -> Tensor:
    return t.square().mean().sqrt().clamp_min(1e-8)


def teacher() -> Tensor:
    sources = {
        d: load_file(STATE / f"{d}_bank.safetensors")["clr"] for d in set(DONORS)
    }
    return torch.stack([sources[DONORS[i % 4]][:, i] for i in range(256)], 1)


def sites_for(bank: Factors, n: int, random_control: bool) -> dict[str, Tensor]:
    spaces = {}
    for key in bank:
        if not key.startswith("col."):
            continue
        k = key[4:]
        x = rows(bank["x." + k], n)
        a = bank["anchor." + k].cuda().float()

        def sensitivity(x: Tensor = x, k: str = k) -> Any:
            for j in range(0, n, 1024):
                g = (
                    bank["gradient." + k]
                    .flatten(0, 1)[j : min(n, j + 1024)]
                    .cuda()
                    .float()
                )
                yield x[j : j + len(g)] * g.norm(dim=1, keepdim=True)

        fisher = second_moment(sensitivity())
        anchor = second_moment([a])
        spaces[k] = gsvd(fisher, anchor, 96, 0.05 * float(anchor.diag().mean()) + 1e-9)
    selected = select_layers(spaces, 4)
    result = {}
    for k in selected:
        basis = spaces[k].directions.float()
        if random_control:
            basis = torch.linalg.qr(torch.randn_like(basis)).Q
        result[k] = basis
    return result


def balanced_indices(size: int, limit: int, domains: int = 4) -> Tensor:
    """Spread complete domain groups across the stream without stride aliasing."""
    if size % domains or limit % domains or size <= 0 or limit <= 0:
        raise ValueError("Incomplete domain blocks")
    count = min(size, limit) // domains
    # Use a fixed permutation of prefix groups to cover branch and topic variation.
    groups = torch.randperm(
        size // domains, generator=torch.Generator().manual_seed(701)
    )[:count]
    return (groups[:, None] * domains + torch.arange(domains)).flatten()


def correction(keys: Tensor, y: Tensor, domains: int = 4) -> Tensor:
    memory = OnlineInducingCrossAttention(keys.size(1)).cuda()
    memory.query.copy_(keys[balanced_indices(len(keys), 64, domains)])
    values: Tensor = memory(
        (keys[j : j + 512], y[j : j + 512]) for j in range(0, len(y), 512)
    )
    weights = (keys @ memory.query.T / math.sqrt(keys.size(1))).softmax(-1)
    # One gradient step on a zero-initialized scalar readout of the residual.
    predicted = weights @ values
    gain = y.new_zeros(())
    gain.add_((y * predicted).mean() / (predicted.square().mean() + 0.001), alpha=0.1)
    return gain * predicted


@dataclass
class Site:
    name: str
    right: Tensor
    decoder: Tensor
    design: Tensor
    cols: Tensor
    anchors: Tensor
    centers: Tensor


def make_site(
    k: str,
    basis: Tensor,
    bank: Factors,
    y: Tensor,
    n: int,
    rank: int,
    mask: Tensor,
    ids: Tensor,
) -> Site:
    if k == "lm_head":
        x = rows(bank["hidden"], n)
        cols = torch.arange(x.size(1), device="cuda")
        anchor = x[:1]
        decoder = ids
    else:
        x = rows(bank["x." + k], n)
        cols = bank["col." + k].cuda()
        anchor = bank["anchor." + k].cuda().float()
        # Fit a stationary map from CLR errors to local negative gradients.
        sample = mask[balanced_indices(len(mask), 512, 4 if len(mask) == n else 1)]
        residual = y[sample]
        g = bank["gradient." + k].flatten(0, 1)[sample.cpu()].cuda().float()
        kernel = residual @ residual.T
        kernel.diagonal().add_(0.05 * kernel.diag().mean())
        transform = torch.linalg.solve(kernel, g)
        scale = residual.square().sum() / g.square().sum().clamp_min(1e-8)
        decoder = residual.T @ transform * scale
    centers = torch.stack([x[i::4].mean(0) for i in range(4)])
    projected = x[mask] @ basis
    basis = basis / rms(projected)
    selected = varpro_basis(x[mask] @ basis, y[mask], rank, 0.01)
    right = basis @ selected
    right = right / rms(x[mask] @ right)
    return Site(k, right, decoder, x[mask] @ right, cols, anchor, centers)


def factors(sites: list[Site], coef: Tensor) -> Factors:
    result = {}
    j = 0
    for site in sites:
        k = site.name
        part = coef[j : j + site.right.size(1)]
        j += len(part)
        if k == "lm_head":
            result["ids"] = site.decoder
            left = part.T
        else:
            left = (part @ site.decoder).T
        result["left." + k] = left.contiguous()
        result["right." + k] = site.right.contiguous()
        result["col." + k] = site.cols
    return result


def merge(net: Any, base: Factors, edits: Factors) -> None:
    for k, w in base.items():
        if "left." + k not in edits:
            continue
        weight = net.get_submodule(k).weight
        weight.copy_(w)
        delta = edits["left." + k] @ edits["right." + k].transpose(-2, -1)
        if delta.ndim == 3:
            delta = delta.sum(0)
        if k == "lm_head":
            idx = edits["ids"]
            weight[idx] = (w[idx].float() + delta).to(w.dtype)
        else:
            idx = edits["col." + k]
            weight[:, idx] = (w[:, idx].float() + delta).to(w.dtype)


def route(net: Any, edits: Factors) -> list[Any]:
    def hook(k: str) -> Callable[..., Tensor]:
        gate = Centroids(edits["centers." + k], edits["anchors." + k])

        def apply(layer: nn.Module, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            x = args[0][..., edits["col." + k]].float()
            delta = routed_delta(x, edits["left." + k], edits["right." + k], gate)
            return (out.float() + delta).to(out.dtype)

        return apply

    return [
        net.get_submodule(key[5:]).register_forward_hook(hook(key[5:]))
        for key in edits
        if key.startswith("left.")
    ]


class Study:
    def __init__(self, name: str, target: Tensor, shuffled: bool = False) -> None:
        self.tok, self.net = models.load(name)
        models.blocks(self.net)
        self.base = {
            k: layer.weight.clone() for k, layer in candidates(self.net).items()
        }
        self.base["lm_head"] = self.net.lm_head.weight.clone()
        self.anchor = models.batches(self.tok, None)
        self.original = models.anchor_nll(self.net, self.anchor)
        self.ids = load_file(STATE / "indices.safetensors")[name].cuda()
        suffix = "shuffled" if shuffled else "bank"
        self.bank = load_file(STATE / f"{name}_{suffix}.safetensors")
        self.target = target.roll(-73, 1) if shuffled else target

    def reset(self) -> None:
        for k, w in self.base.items():
            self.net.get_submodule(k).weight.copy_(w)

    def ratio(self) -> float:
        return math.exp(models.anchor_nll(self.net, self.anchor) - self.original)

    def solve(self, n: int, r: int, arm: int) -> tuple[Factors, list[float]]:
        self.reset()
        torch.manual_seed(317)
        bank = self.bank
        y = rows(self.target, n) - rows(bank["clr"], n)
        if arm == 1:
            names = [k for k in self.base if k.endswith("down_proj")][-2:]
            bases = {k: torch.eye(192, device="cuda") for k in names}
            bases["lm_head"] = torch.eye(bank["hidden"].size(-1), device="cuda")[
                :, :192
            ]
        else:
            bases = sites_for(bank, n, arm == 7)
        routed = arm == 4
        sets = []
        trace: list[float] = []
        for d in range(4 if routed else 1):
            mask = torch.arange(d, n, 4 if routed else 1, device="cuda")
            capacity = r // (4 if routed else 1)
            sites = [
                make_site(
                    k,
                    b,
                    bank,
                    y,
                    n,
                    capacity // len(bases) + int(j < capacity % len(bases)),
                    mask,
                    self.ids,
                )
                for j, (k, b) in enumerate(bases.items())
            ]
            design = [s.design for s in sites]
            adjust = (
                correction(torch.cat(design, 1), y[mask], 1 if routed else 4)
                if arm >= 3
                else None
            )

            def test(coef: Tensor, sites: list[Site] = sites) -> float:
                merge(self.net, self.base, factors(sites, coef))
                return self.ratio()

            fit = coupled_fit(
                design,
                y[mask],
                test,
                passes=2 if arm >= 3 else 0,
                correction=adjust,
                ridge=0.02,
            )
            trace.extend(fit.steps)
            sets.append(factors(sites, fit.coefficients))
        edits = sets[0]
        if routed:
            for s in sites:
                for field in ("left.", "right."):
                    key = field + s.name
                    edits[key] = torch.stack([z[key] for z in sets])
                edits["centers." + s.name] = s.centers
                edits["anchors." + s.name] = s.anchors
            # Common scale for the static and routed versions of identical factors.
            for _ in range(26):
                merge(self.net, self.base, edits)
                static = self.ratio()
                self.reset()
                hooks = route(self.net, edits)
                try:
                    gated = self.ratio()
                finally:
                    for hook in hooks:
                        hook.remove()
                if static <= 1.01 and gated <= 1.005:
                    break
                for s in sites:
                    edits["left." + s.name].mul_(0.5)
            else:
                raise RuntimeError("No common feasible scale")
        self.reset()
        return edits, trace
