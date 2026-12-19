"""Dense whole-model transfers of pinned graph and diffusion learners."""

from __future__ import annotations

import json
import sys
import math
from typing import Any
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import save_file
from weight_decoding.from_scratch_model_printer import (
    PrintedModel,
    RoPEOptimalTransportSynthesizer,
)

from anchors import ANCHORS
from charts import D, restore, spec
from train import ROOT
from metrics import Row, check
from corpus import digest

from upstream import PINS


def optimise(mod: Any, loss: Any, steps: int) -> list[float]:
    opt = torch.optim.AdamW(mod.parameters(), lr=0.001, fused=True)
    history = []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        error = loss()
        error.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 64 == 0 or i == steps - 1:
            history.append(float(error.detach()))
    mod.eval()
    return history


def archive(name: str, mod: Any) -> str:
    path = ROOT / "fits" / (name + ".safetensors")
    save_file(
        {k: v.detach().clone().contiguous() for k, v in mod.state_dict().items()},
        str(path),
    )
    return digest(path)


def diffusion(x: Any, meta: Row) -> Any:
    from model.pdiff import OneDimVAE, PDiff
    from model.diffusion import DDPMSampler

    meta["revision"] = "0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36"
    data = F.pad(x.flatten(1), (0, (-x[0].numel()) % 512)).reshape(-1, 512)
    ae = OneDimVAE([8, 16, 32, 32], 64, 512).cuda()

    def batch() -> Any:
        return data[torch.randint(len(data), (256,), device="cuda")]

    meta["autoencoder"] = optimise(ae, lambda: ae(batch()), 384)
    ae.requires_grad_(False)
    PDiff.config = dict(
        layer_channels=[1, 16, 32, 64, 64, 64, 32, 16, 1],
        model_dim=64,
        kernel_size=5,
        beta=(0.0001, 0.1),
        T=100,
        sample_mode=DDPMSampler,
    )
    net = PDiff(64).cuda()
    meta["diffusion"] = optimise(net, lambda: net(ae.encode(batch())[0]), 384)
    meta["trained"] = archive("pdiff", nn.ModuleList([ae, net]))
    with torch.no_grad():
        noise = torch.randn(math.ceil(x[0].numel() / 512), 64, device="cuda")
        result = torch.cat([ae.decode(net.sample(t)) for t in noise.split(2048)])
        return result.flatten()[: x[0].numel()].view(-1, D)


def graph(x: Any, keys: list[str], starts: list[int], meta: Row) -> Any:
    from graphormer import create_transformer

    meta["revision"] = "b3289ac20dc151da49913d638b56656002cab213"
    block = create_transformer(
        nn.Module,
        nn.Linear,
        nn.GELU,
        nn.ReLU,
        nn.LayerNorm,
        nn.Dropout,
        nn.Identity,
        nn.Sequential,
    )["TransformerLayer"]
    first = block(64, edge_dim=2, return_edges=True)
    first.centrality_embed_in = nn.Embedding(101, 64)
    first.centrality_embed_out = nn.Embedding(101, 64)
    first.input_dist_embed = nn.Embedding(1001, 64)
    parts = nn.ModuleDict(
        dict(
            first=first,
            second=block(64),
            nodes=nn.Embedding(len(keys), 64),
            head=nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D)),
        )
    ).cuda()
    edges = torch.full((len(keys), len(keys)), 10000)

    def link(a: str, b: str) -> None:
        edges[keys.index(a), keys.index(b)] = 1

    prev = "embedding"
    for i in range(16):
        p = str(i) + "."
        link(prev, p + "input_norm")
        for family in "qkv":
            link(p + "input_norm", p + family)
            link(p + family, p + "o")
        link(p + "o", p + "post_norm")
        for family in ("gate", "up"):
            link(p + "post_norm", p + family)
            link(p + family, p + "down")
        prev = p + "down"
    link(prev, "final_norm")
    link("final_norm", "unembedding")
    for i in range(len(keys)):
        edges = torch.minimum(edges, edges[:, i, None] + edges[i, None, :])
    edges = edges.masked_fill(edges == 10000, 0)[None].long().cuda()
    offsets = torch.tensor(starts, device="cuda")
    freq = 10000.0 ** (-torch.arange(32, device="cuda") / 32)

    def nodes() -> Any:
        y, e, m = parts["first"](parts["nodes"].weight.clone()[None], edges)
        return parts["second"](y, e, m)[0]

    def rows(y: Any, idx: Any) -> Any:
        layer = torch.searchsorted(offsets, idx, right=True) - 1
        a = (idx - offsets[layer])[:, None] * freq
        return parts["head"](torch.cat((y[layer], a.cos(), a.sin()), 1))

    def loss() -> Any:
        idx = torch.randint(x.size(1), (8192,), device="cuda")
        return F.mse_loss(
            rows(nodes(), idx), x[torch.randint(len(x), (1,), device="cuda")[0], idx]
        )

    meta["graph"] = optimise(parts, loss, 768)
    meta["trained"] = archive("ghn3", parts)
    with torch.no_grad():
        y = nodes()
        return torch.cat(
            [rows(y, i) for i in torch.arange(x.size(1), device="cuda").split(16384)]
        )


def baseline(name: str) -> tuple[Any, Row]:
    torch.manual_seed(51)
    upstream = ROOT / "upstream"
    for key, pin in PINS.items():
        check(digest(upstream / key) == pin, "Upstream drift")
    sys.path.insert(0, str(upstream))
    sources = json.loads((ROOT / "charts/sources.json").read_bytes())
    teachers = []
    for i, j in zip(ANCHORS, sources, strict=True):
        folder = ROOT / "charts" / str(i) / "raw"
        check(
            digest(folder / "model.safetensors") == j["raw"] and j["split"] == "fit",
            "Fit chart",
        )
        teachers.append(restore(folder, "cuda"))
    target = replace(teachers[0], spec=spec(16, True), blocks=teachers[0].blocks[:16])
    aligner = RoPEOptimalTransportSynthesizer()
    states = [
        aligner.canonical(t, target, align=name != "naive-average").tensors()
        for t in teachers
    ]
    meta: Row = dict(sources=[j["raw"] for j in sources], seed=51)
    if name == "naive-average":
        state = {k: torch.stack([r[k] for r in states]).mean(0) for k in states[0]}
    else:
        keys = list(states[0])
        counts = [states[0][k].numel() // D for k in keys]
        starts = [sum(counts[:i]) for i in range(len(keys))]
        pool = torch.stack(
            [torch.cat([s[k].reshape(-1, D) for k in keys]) for s in states]
        )
        mean = torch.cat(
            [p.mean().expand(len(p[0]), 1) for p in pool.split(counts, dim=1)]
        )
        std = torch.cat(
            [
                p.std().clamp_min(1e-6).expand(len(p[0]), 1)
                for p in pool.split(counts, dim=1)
            ]
        )
        x = (pool - mean) / std
        pred = graph(x, keys, starts, meta) if name == "ghn3" else diffusion(x, meta)
        state = {
            k: v.view_as(states[0][k])
            for k, v in zip(keys, (pred * std + mean).split(counts), strict=True)
        }
    return PrintedModel.from_checkpoint(target.checkpoint_config(), state), meta
