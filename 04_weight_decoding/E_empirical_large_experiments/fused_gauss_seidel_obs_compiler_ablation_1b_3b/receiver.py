"""SmolLM2 residual stream and folded symmetric SwiGLU split reads."""

from __future__ import annotations

from typing import Any

import torch
from panel import opened, questions
from runtime import CONFIG, Record, digits, load, read
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.fused_gauss_seidel_obs_compiler import Trace, split_reads


class Receiver:
    def __init__(self) -> None:
        self.model, self.tok = load("receiver")
        self.model.cuda()
        self.layers = self.model.model.layers
        self.ids = digits(self.tok) + [self.tok.eos_token_id]
        self.head = self.model.lm_head.weight[self.ids].float()
        self.width = read(CONFIG)["width"]
        self.fit, self.gold = questions(0, 24)
        self.select, labels = questions(30, 16)
        self.labels = torch.tensor(labels, device="cuda")
        self.cov = opened()["G_cov"]
        self.prompts = (
            self.fit
            + [p + str(d) for p, d in zip(self.fit, self.gold, strict=True)]
            + self.cov
            + self.select
        )
        self.batch = self.tokens(self.prompts)
        self.record = False
        self.hooks: list[Any] = []
        self.empty = torch.zeros(
            (len(self.layers), self.width, self.head.size(1)), device="cuda"
        )
        self.state = self.empty
        self.peak = 0
        self.resident = torch.cuda.memory_allocated()
        self.block_bytes = max(
            sum(p.numel() * p.element_size() for p in layer.parameters())
            for layer in self.layers
        )
        self.calls = 0

    def tokens(self, text: list[str]) -> Any:
        return self.tok(
            text, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")

    def choose(self) -> Tensor:
        indices = []

        def capture(module: Any, args: tuple[Tensor, ...]) -> None:
            x = args[0][: len(self.fit), -1].float()
            # Load from coactivation with other channels, excluding self.
            energy = x.square().sum(0)
            load = ((x.T @ (x @ x.T)) * x.T).sum(1) - energy.square()
            indices.append(load.topk(self.width).indices)

        hooks = [
            layer.mlp.down_proj.register_forward_pre_hook(capture)
            for layer in self.layers
        ]
        self.model.model(**self.batch, use_cache=False)
        for h in hooks:
            h.remove()
        return torch.stack(indices)

    def attach(self, indices: Tensor, cold: bool = False) -> None:
        self.detach()
        self.features: list[Tensor] = []
        self.state = self.empty
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            ix = indices[i]
            gate, up = mlp.gate_proj.weight[ix], mlp.up_proj.weight[ix]
            neighbor = mlp.up_proj.weight[(ix + 1) % mlp.up_proj.weight.size(0)]
            plus, _ = split_reads(up, neighbor)
            if cold:
                rng = torch.Generator(device="cuda").manual_seed(843 + i)
                plus = (
                    up
                    + torch.randn(up.shape, generator=rng, device="cuda").to(up)
                    * 0.02
                    * up.std()
                )
            self.hooks.append(
                mlp.register_forward_hook(self.hook(i, torch.cat([gate, plus])))
            )

    def detach(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def hook(self, i: int, reads: Tensor) -> Any:
        def apply(module: Any, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            gate, up = F.linear(args[0], reads).chunk(2, dim=-1)
            x = (F.silu(gate) * up).float()
            if self.record:
                self.features.append(x[: -len(self.select), -1].clone())
            # With half the old output on each symmetric read, the sum
            # recovers the original down projection. Only the new term remains.
            return out + (x @ self.state[i]).to(out)

        return apply

    def trace(self, state: Tensor) -> Trace:
        self.calls += 1
        self.state = state
        self.features = []
        self.record = True
        hidden = (
            self.model.model(**self.batch, use_cache=False)
            .last_hidden_state[:, -1]
            .float()
        )
        self.record = False
        z = hidden @ self.head.T
        score = -float(F.cross_entropy(z[-len(self.select) :, :10], self.labels))
        self.peak = max(
            self.peak,
            torch.cuda.max_memory_allocated() - self.resident + self.block_bytes,
        )
        if self.peak >= 2_000_000_000:
            raise ValueError("Active block allocation")
        return Trace(z[: 2 * len(self.fit)], torch.stack(self.features), score)

    def measure(
        self, questions: list[str], answers: list[int], general: list[str]
    ) -> Record:
        text = self.tokens(questions)
        hidden = (
            self.model.model(**text, use_cache=False).last_hidden_state[:, -1].float()
        )
        logits = hidden @ self.head[:10].T
        prose = self.tokens(general)
        labels = prose.input_ids.clone()
        labels[prose.attention_mask == 0] = -100
        labels[prose.attention_mask.cumsum(1) == 1] = -100
        loss = float(self.model(**prose, labels=labels, use_cache=False).loss)
        starts = self.tokens(questions[::4])
        stop: list[Tensor] = []
        eos = self.model.generation_config.eos_token_id
        ids = [eos] if isinstance(eos, int) else list(eos)

        def suppress(input_ids: Tensor, scores: Tensor) -> Tensor:
            stop.append(torch.isin(scores.argmax(1), torch.tensor(ids, device="cuda")))
            scores[:, ids] = -torch.inf
            return scores

        output = self.model.generate(
            **starts,
            do_sample=False,
            max_new_tokens=256,
            pad_token_id=self.tok.pad_token_id,
            logits_processor=[suppress],
        )
        generated = output[:, starts.input_ids.size(1) :].tolist()
        natural = [
            next((i for i, v in enumerate(row) if v), 256)
            for row in torch.stack(stop, 1).tolist()
        ]
        return {
            "predictions": logits.argmax(1).tolist(),
            "answers": answers,
            "nll": loss,
            "forced": generated,
            "natural_lengths": natural,
        }
