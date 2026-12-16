"""Reduced-rank joint solve in the receiver's late residual stream."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from behavioral_fingerprinting import StreamingProbeAccumulator
from safetensors.torch import load_file, save_file
from torch import Tensor
from weight_decoding.coupled_varpro import varpro_basis  # type: ignore[import-untyped]
from weight_decoding.gsvd_subspaces import gsvd  # type: ignore[import-untyped]

from . import anchors
from . import content as c
from . import observables as obs
from .decisions import FIT, Data, Report, accuracy, labels, score
from .panel import Item

SITES = [f"model.layers.{i}.mlp.down_proj" for i in (21, 22, 23)]
COLS = 384
BRANCHES = 40


def prose(net: Any, tok: Any, passages: list[str]) -> float:
    seqs = [tok.encode(p, add_special_tokens=False).ids for p in passages]
    total = 0.0
    for idx in obs.batches(seqs, 1024):
        logits = obs.forward(net, seqs, idx, True)
        targets = torch.tensor([v for j in idx for v in seqs[j][1:]], device="cuda")
        total += float(
            torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        )
    return total / sum(len(s) - 1 for s in seqs)


def branch_targets(w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # Rotate a common lexicon sample across 1,500 parents, with no replacement within a parent.
    g = torch.Generator().manual_seed(537)
    branches = torch.stack(
        [torch.randperm(4096, generator=g)[:BRANCHES] for _ in range(1500)]
    )
    pooled = torch.zeros(1500, BRANCHES)
    for j, n in enumerate(c.NAMES):
        d = load_file(c.cache(n))
        dense = torch.cat([d["clr"][FIT, None], d["tails"][FIT]], 1).flatten(0, 1)
        sample = dense.gather(1, branches)
        if n == c.SMOL:
            base = sample
        pooled += sample * w[:, j, None].repeat_interleave(5, 0)
    return branches, pooled, base


def banks(
    net: Any, tok: Any, fit: list[Item], columns: Tensor
) -> tuple[list[Tensor], list[Tensor], Tensor]:
    # Gather only shared parents and option endpoints. No training labels enter.
    if len(fit) != 300 or any(i.answer is not None or i.split != "fit" for i in fit):
        raise ValueError("Expected unlabeled fit")
    trees = [c.tree(tok, i) for i in fit]
    captured: Data = {}

    def hook(name: str) -> Callable[..., None]:
        def record(layer: Any, args: tuple[Tensor, ...]) -> None:
            captured[name] = args[0] if name == "norm" else args[0][..., columns]

        return record

    handles = [net.get_submodule(k).register_forward_pre_hook(hook(k)) for k in SITES]
    handles.append(net.model.norm.register_forward_pre_hook(hook("norm")))
    a = [[] for _ in SITES]  # type: list[list[Tensor]]
    x = [torch.empty(300, 5, COLS) for _ in SITES]
    residual = torch.empty(300, 5, 2048)
    try:
        for idx in obs.batches([b.root + sum(b.paths, []) for b in trees], 4096):
            batch = [trees[i] for i in idx]
            c.contexts(net, batch)
            row = torch.arange(len(idx), device="cuda")[:, None]
            col = (
                torch.tensor(
                    [[len(b.root), *map(len, b.paths)] for b in batch], device="cuda"
                ).cumsum(1)
                - 1
            )
            for j, k in enumerate(SITES):
                x[j][idx] = captured[k][row, col].float().cpu()
            residual[idx] = captured["norm"][row, col].float().cpu()
        for p in anchors.CALIBRATION:
            seq = tok.encode(p, add_special_tokens=False).ids
            net.base_model(
                input_ids=torch.tensor([seq], device="cuda"), use_cache=False
            )
            for j, k in enumerate(SITES):
                a[j].append(captured[k][0].float().cpu())
    finally:
        for h in handles:
            h.remove()
    return (
        [v.flatten(0, 1) for v in x],
        [torch.cat(t) for t in a],
        residual.flatten(0, 1),
    )


def project(
    net: Any,
    ids: list[int],
    w: Tensor,
    residual: Tensor,
    x: list[Tensor],
    a: list[Tensor],
) -> tuple[Tensor, list[Tensor]]:
    # Local RMSNorm Jacobian. Factor the categorical Fisher trace by prefix.
    branches, teacher, base = branch_targets(w)
    readout = net.lm_head.weight[ids].float() * net.model.norm.weight.float()
    moments = [StreamingProbeAccumulator(COLS) for _ in SITES]
    target = []
    for start in range(0, 1500, 32):
        s = slice(start, start + 32)
        r = residual[s].cuda()
        scale = (r.square().mean(1, keepdim=True) + 1e-5).sqrt()
        u = r / scale
        jac = readout[branches[s].cuda()]
        jac = (jac - (jac * u[:, None]).mean(2, keepdim=True) * u[:, None]) / scale[
            :, :, None
        ]
        p = base[s].cuda().softmax(-1)
        fisher = (jac - (p[:, :, None] * jac).sum(1, keepdim=True)).square().sum(-1) * p
        for m, v in zip(moments, x, strict=True):
            m.update((v[s][:, None] * fisher.cpu().sqrt()[:, :, None]).flatten(0, 1))
        jac -= jac.mean(1, keepdim=True)
        diff = (teacher[s] - base[s]).cuda()
        diff -= diff.mean(1, keepdim=True)
        gram = jac @ jac.mT
        gram.diagonal(dim1=1, dim2=2).add_(
            0.05 * gram.diagonal(dim1=1, dim2=2).mean(1, keepdim=True)
        )
        target.append(
            (jac.mT @ torch.linalg.solve(gram, diff.unsqueeze(-1))).squeeze(-1).cpu()
        )
    spaces = []
    for m, anchor in zip(moments, a, strict=True):
        m.update_anchor(anchor)
        if m.count != 60000 or m.gram is None or m.anchor is None:
            raise ValueError("Incomplete Fisher")
        spaces.append(
            gsvd(
                m.gram / m.count,
                m.anchor,
                320,
                0.05 * float(m.anchor.diag().mean()) + 1e-9,
            ).directions.float()
        )
    return torch.cat(target), spaces


def solve(
    x: list[Tensor], y: Tensor, spaces: list[Tensor], rank: int, mode: str
) -> list[Tensor]:
    if mode == "shuffled":
        y = y[torch.randperm(len(y))]
    if mode == "random":
        spaces = [torch.linalg.qr(torch.randn_like(b)).Q for b in spaces]
    right = []
    blocks = []
    for v, b in zip(x, spaces, strict=True):
        b = b / (v @ b).square().mean().sqrt()
        q = b @ varpro_basis(v @ b, y, rank, 0.01)
        q = q / (v @ q).square().mean().sqrt()
        right.append(q)
        blocks.append(v @ q)

    def ridge(z: Tensor, t: Tensor) -> Tensor:
        gram = z.T @ z
        gram.diagonal().add_(0.02 * len(t))
        solution: Tensor = torch.linalg.solve(gram, z.T @ t)
        return solution

    if mode == "cyclic":
        parts = [torch.zeros(rank, y.size(1)) for _ in blocks]
        error = y.clone()
        for _ in range(2):
            for j, b in enumerate(blocks):
                error += b @ parts[j]
                parts[j] = ridge(b, error)
                error -= b @ parts[j]
    else:
        parts = list(torch.split(ridge(torch.cat(blocks, 1), y), rank))
    return [(q @ p).T for q, p in zip(right, parts, strict=True)]


def merge(tasks: list[list[Tensor]], ties: bool) -> list[Tensor]:
    result = []
    for group in zip(*tasks, strict=True):
        stack = torch.stack(group)
        if ties:
            cutoff = torch.quantile(stack.abs().flatten(1), 0.8, dim=1)
            stack = stack * (stack.abs() >= cutoff[:, None, None])
            agree = stack.sign() == stack.sum(0).sign()
            result.append((stack * agree).sum(0) / agree.sum(0).clamp_min(1))
        else:
            result.append(stack.mean(0))
    return result


@torch.no_grad()
def compile_model(
    fit: list[Item], val: list[Item], weights: Tensor, alpha: float
) -> Report:
    torch.manual_seed(209)
    path = c.source(c.SMOL)
    tok = c.tokenizer(path)
    ids = c.lex_ids(tok)
    net = c.load(path)
    cols = torch.randperm(8192)[:COLS].cuda()
    layers = [net.get_submodule(k).weight for k in SITES]
    original = [layer[:, cols].float().clone() for layer in layers]
    groups = [anchors.CALIBRATION, anchors.UNSEEN_GENERAL, anchors.UNSEEN_TECHNICAL]
    baseline = [prose(net, tok, g) for g in groups]
    x, a, res = banks(net, tok, fit, cols)
    y, spaces = project(net, ids, weights, res, x, a)
    print("fit", y.shape, baseline, flush=True)

    def install(delta: list[Tensor], scale: float) -> None:
        for layer, base, d in zip(layers, original, delta, strict=True):
            layer[:, cols] = (base + scale * d.cuda()).to(layer.dtype)

    def test(delta: list[Tensor], name: str) -> Report:
        for j in range(16):
            scale = 2.0 ** (-j)
            install(delta, scale)
            ratio = math.exp(prose(net, tok, groups[0]) - baseline[0])
            if (
                ratio <= 1.01
                and math.exp(prose(net, tok, groups[1]) - baseline[1]) <= 1.01
            ):
                break
        else:
            raise RuntimeError("Infeasible edit")
        data = c.collect(net, tok, ids, val)
        save_file(data, c.STATE / f"validation-{name}.safetensors")
        row = dict(
            scale=scale,
            calibration=ratio,
            accuracy=accuracy(score(data, alpha), labels(val)),
        )
        print(name, row, flush=True)
        return row

    trials = {}
    deltas = {}
    for rank in (32, 64, 128, 256):
        deltas[rank] = solve(x, y, spaces, rank, "joint")
        trials[rank] = test(deltas[rank], str(rank))

    def audit(row: Report, delta: list[Tensor]) -> None:
        install(delta, row["scale"])
        row["general"] = math.exp(prose(net, tok, groups[1]) - baseline[1])
        row["technical"] = math.exp(prose(net, tok, groups[2]) - baseline[2])

    for r, delta in deltas.items():
        audit(trials[r], delta)
    print("prose checks", trials, flush=True)
    eligible = [
        r
        for r, row in trials.items()
        if max(row["calibration"], row["general"]) <= 1.01
    ]
    if not eligible:
        raise RuntimeError("No eligible rank")
    best = max(eligible, key=lambda r: trials[r]["accuracy"])
    install(deltas[best], trials[best]["scale"])
    net.save_pretrained(c.STATE / "merged", safe_serialization=True)
    tok.save(str(c.STATE / "merged/tokenizer.json"))
    print("saved", best, trials[best], flush=True)
    controls = {}
    specialists = [
        solve(
            [v[j * 300 : (j + 1) * 300] for v in x],
            y[j * 300 : (j + 1) * 300],
            spaces,
            best,
            "joint",
        )
        for j in range(5)
    ]
    for name in ("cyclic", "shuffled", "random", "Linear", "TIES"):
        d = (
            merge(specialists, name == "TIES")
            if name in ("Linear", "TIES")
            else solve(x, y, spaces, 8 if name == "cyclic" else best, name)
        )
        controls[name] = test(d, name)
        audit(controls[name], d)
    return dict(
        rank=best,
        trials=trials,
        controls=controls,
        baseline_nll=baseline,
        branches=60000,
    )
