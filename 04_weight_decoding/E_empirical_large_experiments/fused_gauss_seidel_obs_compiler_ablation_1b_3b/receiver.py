"""Teacher-forced reasoning trajectories and symmetric SwiGLU read expansion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding.fused_gauss_seidel_obs_compiler import Trace, split_reads

from upstream.banks import Row, records

HERE = Path(__file__).resolve().parent
WIDTH = 32


def rows(split: str) -> list[Row]:
    if split not in {"fit", "calibration", "covariance", "selection"}:
        raise ValueError("Expected a development split")
    ids = json.loads((HERE / "splits.json").read_bytes())[split]["indices"]["train"]
    return [records("train")[i] for i in ids]


def anchors(tok: Any) -> list[int]:
    result = []
    for symbol in ("\n", ".", "=", "+", "-", " "):
        values = tok.encode(symbol, add_special_tokens=False)
        if len(values) != 1:
            raise ValueError("Ambiguous common anchor")
        result.append(values[0])
    return result + [int(tok.eos_token_id)]


def sequence(tok: Any, row: Row, chat: bool) -> tuple[list[int], list[int]]:
    text = row["question"]
    if chat:
        if not tok.chat_template:
            raise ValueError("Instruct template required")
        text = format_probe_for_tokenizer(tok, text)
    tokens = tok.encode(text, add_special_tokens=False)
    positions = []
    for i, step in enumerate(row["answer"].splitlines()):
        tokens.extend(tok.encode(("\n" if i else "") + step, add_special_tokens=False))
        if i < 2:
            positions.append(len(tokens) - 1)
    if len(positions) != 2 or positions[-1] == len(tokens) - 1:
        raise ValueError("Incomplete reasoning trace")
    return tokens, positions + [len(tokens) - 1]


def batches(
    tok: Any, items: list[Row], chat: bool = True
) -> list[tuple[Tensor, Tensor, Tensor]]:
    data = [sequence(tok, item, chat) for item in items]
    result = []
    for start in range(0, len(data), 8):
        group = data[start : start + 8]
        x = nn.utils.rnn.pad_sequence(
            [torch.tensor(v) for v, _ in group],
            batch_first=True,
            padding_value=tok.eos_token_id,
        )
        p = torch.tensor([ix for _, ix in group])
        b = torch.arange(len(p))[:, None].expand_as(p)
        result.append((x.cuda(), b.cuda(), p.cuda()))
    return result


def observations(model: Any, tok: Any, items: list[Row], chat: bool) -> Tensor:
    head = model.lm_head.weight[anchors(tok)].float()
    outputs = []
    for x, b, p in batches(tok, items, chat):
        hidden = model.base_model(input_ids=x, use_cache=False).last_hidden_state[b, p]
        outputs.append(hidden.float() @ head.T)
    return torch.cat(outputs)


def expand(mlp: Any, indices: Tensor, positive: Tensor, update: Tensor) -> None:
    """Append the negative twin and put the learned delta on the positive twin."""
    up, gate, down = (
        getattr(mlp, k + "_proj").weight.detach().clone()
        for k in ("up", "gate", "down")
    )
    minus = 2 * up[indices] - positive
    up[indices] = positive
    half = down[:, indices] * 0.5
    down[:, indices] = half + update.T.to(down)
    for layer, weight in [
        (mlp.up_proj, torch.cat((up, minus))),
        (mlp.gate_proj, torch.cat((gate, gate[indices]))),
        (mlp.down_proj, torch.cat((down, half), dim=1)),
    ]:
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.out_features, layer.in_features = weight.shape


class Receiver:
    def __init__(self, model: Any, tok: Any, cold: bool):
        self.model = model.cuda()
        self.layers = model.model.layers
        self.head = model.lm_head.weight[anchors(tok)].float()
        self.fit = rows("fit")
        self.select = rows("selection")
        if not 256 <= len(self.fit) <= 512:
            raise ValueError("Wrong trajectory count")
        self.data = batches(tok, self.fit + rows("covariance") + self.select)
        self.empty = torch.zeros(
            len(self.layers), WIDTH, self.head.shape[-1], device="cuda"
        )
        self.state = self.empty
        self.indices: list[Tensor] = []
        self.positive: list[Tensor] = []
        self.features: list[list[Tensor]] = []
        self.hooks: list[Any] = []
        self.current: tuple[Tensor, Tensor]
        energy = [
            torch.zeros(layer.mlp.down_proj.in_features, device="cuda")
            for layer in self.layers
        ]

        def collect(i: int) -> Any:
            def capture(module: Any, args: tuple[Tensor, ...]) -> None:
                x = args[0][self.current].flatten(0, 1).float()
                energy[i].add_(
                    ((x.T @ (x @ x.T)) * x.T).sum(1) - x.square().sum(0).square()
                )

            return capture

        handles = [
            layer.mlp.down_proj.register_forward_pre_hook(collect(i))
            for i, layer in enumerate(self.layers)
        ]
        for x, b, p in self.data[: len(self.fit) // 8]:
            self.current = (b, p)
            model.model(input_ids=x, use_cache=False)
        for handle in handles:
            handle.remove()
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            ix = energy[i].topk(WIDTH).indices
            up = mlp.up_proj.weight
            plus, _ = split_reads(up[ix], up[(ix + 1) % len(up)])
            if cold:
                rng = torch.Generator(device="cuda").manual_seed(39179 + i)
                plus = (
                    up[ix]
                    + torch.randn(plus.shape, generator=rng, device="cuda").to(up)
                    * 0.02
                    * up.std()
                )
            self.indices.append(ix)
            self.positive.append(plus)
            self.hooks.append(
                mlp.register_forward_hook(
                    self.hook(i, torch.cat([mlp.gate_proj.weight[ix], plus]))
                )
            )

    def hook(self, i: int, reads: Tensor) -> Any:
        def apply(module: Any, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            gate, up = F.linear(args[0], reads).chunk(2, dim=-1)
            value = (F.silu(gate) * up).float()
            self.features[i].append(value[self.current].flatten(0, 1))
            return out + (value @ self.state[i]).to(out)

        return apply

    def trace(self, state: Tensor) -> Trace:
        self.state = state
        self.features = [[] for _ in self.layers]
        predictions = []
        losses = []
        for x, b, p in self.data:
            self.current = (b, p)
            h = (
                self.model.model(input_ids=x, use_cache=False)
                .last_hidden_state[b, p]
                .flatten(0, 1)
            )
            predictions.append(h.float() @ self.head.T)
            if len(predictions) > len(self.data) - len(self.select) // 8:
                target = x[b[:, :2], p[:, :2] + 1].flatten()
                logits = self.model.lm_head(h.view(len(x), 3, -1)[:, :2]).float()
                losses.append(F.cross_entropy(logits.flatten(0, 1), target))
        n = 3 * len(self.fit)
        wires = torch.stack([torch.cat(parts)[: n + 24] for parts in self.features])
        return Trace(
            torch.cat(predictions)[:n], wires, -float(torch.stack(losses).mean())
        )

    def materialize(self, state: Tensor) -> None:
        for handle in self.hooks:
            handle.remove()
        for i, layer in enumerate(self.layers):
            expand(layer.mlp, self.indices[i], self.positive[i], state[i])
        self.model.config.intermediate_size += WIDTH
