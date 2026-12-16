"""Receiver interventions. Training uses the same masked graph in every arm."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding.generation import ContrastiveRouter, ResidualExpansion, widen

from capture import batch
from panel import generate, prose

D = 2048
WINDOW = 12
ARMS = ("repack", "wide", "deep", "contrastive", "cosine")
WIDTH = [1540] + [1536] * 23


def key_inputs(model: Any, ids: Tensor) -> Tensor:
    return model.model.embed_tokens(ids[:, :WINDOW])[..., :2046].float()  # type: ignore[no-any-return]


def routers(model: Any, tok: Any) -> tuple[ContrastiveRouter, ContrastiveRouter]:
    rows = generate("fit")
    positives = []
    for i in range(6):
        texts = [q.prompt for q in rows if (q.domain if q.branch < 0 else 5) == i][:40]
        positives.append(key_inputs(model, batch(tok, texts)[0]))
    pos = torch.stack(positives)
    bg = key_inputs(model, batch(tok, prose("fit", True) + prose("fit", False))[0])
    contrast = ContrastiveRouter(pos, bg, hard_negatives=32)
    cosine = ContrastiveRouter(pos, bg, hard_negatives=32)
    with torch.no_grad():
        p = F.normalize(pos, dim=-1).mean(2)
        cosine.keys.copy_(F.normalize(p.mean(1), dim=-1))
        # A new prompt stem can shift every positive score. Calibrate
        # separation with an independent open stem and fit-only negatives.
        calibration = key_inputs(
            model, batch(tok, [q.prompt for q in generate("probe")])[0]
        )
        for router in (contrast, cosine):
            keys = F.normalize(router.keys, dim=-1)
            low = (
                (F.normalize(calibration, dim=-1).mean(1) @ keys.T)
                .amax(1)
                .quantile(0.05)
            )
            high = (F.normalize(bg, dim=-1).mean(1) @ keys.T).amax(1).quantile(0.99)
            if high >= low:
                raise ValueError("No separation on calibration")
            router.threshold.fill_(float((low + high) / 2))
    return contrast.requires_grad_(False), cosine.requires_grad_(False)


class Depth(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        nn.init.zeros_(self.out.weight)
        self.mlp = ResidualExpansion(D, width)

    def forward(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(F.layer_norm(x, (D,)))
            .view(b, t, 3, 32, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        result: Tensor = self.mlp(x + self.out(a.transpose(1, 2).reshape_as(x)))
        return result


def side(mlp: Any, width: int, edit: bool) -> nn.Module:
    layer = ResidualExpansion(D, width).to("cuda", torch.bfloat16)
    with torch.no_grad():
        gate = mlp.gate_proj.weight
        up = mlp.up_proj.weight
        down = mlp.down_proj.weight
        if edit:
            layer.read.weight.copy_(torch.cat([gate[:width], up[:width]]))
            layer.write.weight.copy_(down[:, :width])
        else:
            for i, matrix in enumerate((gate, up)):
                expanded, _ = widen(matrix, down, len(gate) + width)
                layer.read.weight[i * width : (i + 1) * width].copy_(expanded[-width:])
    return layer


def parallel(layer: Any, x: Tensor) -> Tensor:
    gate, up = layer.read(x).chunk(2, -1)
    out: Tensor = layer.write(F.silu(gate) * up)
    return out


class Graph:
    def __init__(self, model: Any, tok: Any, arm: str, training: bool):
        self.model = model
        self.arm = arm
        self.hooks: list[Any] = []
        self.gates: Tensor
        self.record: list[Tensor] = []
        self.parts: dict[str, nn.Module] = {}
        self.training = training
        self.mask = [1.0, 1.0, 1.0]
        layers = model.model.layers
        torch.manual_seed(439)
        for name in ARMS:
            if not training and name != arm:
                continue
            if name in ("wide", "repack"):
                self.parts[name] = nn.ModuleList(
                    [
                        side(layer.mlp, w, name == "repack")
                        for layer, w in zip(layers, WIDTH, strict=True)
                    ]
                )
            elif name == "deep":
                self.parts[name] = nn.ModuleList(
                    [Depth(w) for w in (9558, 9558, 9560)]
                ).to("cuda", torch.bfloat16)
            else:
                router = routers(model, tok)[int(name == "cosine")]
                self.parts[name] = nn.ModuleDict(
                    {
                        "block": ResidualExpansion(D, 6144, experts=6).to(
                            "cuda", torch.bfloat16
                        ),
                        "router": router,
                    }
                )
        if training:
            source: Any = self.parts["contrastive"]
            control: Any = self.parts["cosine"]
            control["block"].load_state_dict(source["block"].state_dict())
        self.handles(layers)

    def handles(self, layers: Any) -> None:
        self.hooks.append(
            self.model.model.embed_tokens.register_forward_pre_hook(self.prepare_tokens)
        )
        for i, layer in enumerate(layers):
            self.hooks.append(layer.mlp.register_forward_hook(self.mlp_hook(i)))
            if i % 8 == 7:
                self.hooks.append(layer.register_forward_hook(self.depth_hook(i // 8)))

    def prepare_tokens(self, module: Any, args: tuple[Tensor, ...]) -> None:
        self.features = F.embedding(args[0][:, :WINDOW], module.weight)[
            ..., :2046
        ].float()

    def mlp_hook(self, i: int) -> Any:
        def hook(mlp: Any, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            x = args[0]
            for name in ("repack", "wide"):
                if name not in self.parts:
                    continue
                modules: Any = self.parts[name]
                delta = parallel(modules[i], x)
                if name == "repack":
                    w = WIDTH[i]
                    gate, up = modules[i].read.weight.chunk(2)
                    a = F.linear(x, torch.cat([gate, mlp.gate_proj.weight[w:]]))
                    b = F.linear(x, torch.cat([up, mlp.up_proj.weight[w:]]))
                    new = F.linear(
                        F.silu(a) * b,
                        torch.cat(
                            [modules[i].write.weight, mlp.down_proj.weight[:, w:]], 1
                        ),
                    )
                    delta = new - out
                out = out + delta * (float(name == self.arm) * self.mask[i // 8])
            return out

        return hook

    def depth_hook(self, i: int) -> Any:
        def hook(layer: Any, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            if "deep" in self.parts:
                modules: Any = self.parts["deep"]
                out = out + (modules[i](out) - out) * (
                    float(self.arm == "deep") * self.mask[i]
                )
            if i == 2:
                for name in ("contrastive", "cosine"):
                    if name not in self.parts:
                        continue
                    routed: Any = self.parts[name]
                    gates = routed["router"](self.features)
                    if self.arm == name:
                        self.gates = gates
                    scale = gates.new_tensor(self.mask).repeat_interleave(2)
                    delta = routed["block"](out, (gates * scale).to(out)) - out
                    out = out + delta * float(self.arm == name)
            return out

        return hook

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def ledger(self) -> dict[str, int]:
        state = self.parts[self.arm].state_dict()
        return (
            {k: v.numel() * v.element_size() for k, v in state.items()}
            if self.arm != "repack"
            else {}
        )
