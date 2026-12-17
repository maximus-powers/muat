"""Observe the last two attention outputs and solve against their live inputs."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from weight_decoding.unmodified_harness_track_a_compiler import (
    Observation,
    Weights,
    compile_blocks,
)

from panel import banks, items


class Receiver:
    def __init__(self, model: Any, tokenizer: Any, settings: dict[str, Any]):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.settings = settings
        self.layers = [block.self_attn.o_proj for block in model.model.layers[-2:]]
        self.names = [
            f"model.layers.{i}.self_attn.o_proj.weight"
            for i in range(len(model.model.layers) - 2, len(model.model.layers))
        ]
        self.base = tuple(layer.weight.detach().clone() for layer in self.layers)
        self.device = model.device
        self.labels = torch.tensor(
            [tokenizer.encode(t, add_special_tokens=False)[0] for t in (" A", " B")],
            device=self.device,
        )
        self.head = model.lm_head.weight[self.labels].float()
        self.eos = model.lm_head.weight[tokenizer.eos_token_id].float()
        self.groups = banks()
        self.fit = self.groups["P_fit"]
        self.selection = self.groups["P_select"]
        self.fit_y = torch.tensor([y for _, y in items(10, 6)], device=self.device)
        self.select_y = torch.tensor([y for _, y in items(20, 4)], device=self.device)
        self.cache: dict[tuple[str, ...], Any] = {}
        self.scores: dict[str, list[float]] = {}

    @torch.no_grad()
    def load(self, w: Weights) -> None:
        for layer, a in zip(self.layers, w, strict=True):
            layer.weight.copy_(a)

    def encode(self, prompts: list[str]) -> tuple[Any, Tensor, Tensor]:
        key = tuple(prompts)
        if key not in self.cache:
            tokens = self.tokenizer(
                prompts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(self.device)
            self.cache[key] = (
                tokens,
                torch.arange(len(prompts), device=self.device),
                tokens.attention_mask.sum(1) - 1,
            )
        tokens, rows, pos = self.cache[key]
        return tokens, rows, pos

    def hidden(self, prompts: list[str]) -> Tensor:
        tokens, rows, pos = self.encode(prompts)
        h: Tensor = self.model.model(**tokens, use_cache=False).last_hidden_state[
            rows, pos
        ]
        return h

    def binary(self, prompts: list[str]) -> Tensor:
        result: Tensor = self.hidden(prompts).float() @ self.head.T
        return result

    @torch.no_grad()
    def observe(self, w: Weights) -> Observation:
        self.load(w)
        prompts = self.fit + self.groups["G_cov"]
        n = len(self.fit)
        _, rows, pos = self.encode(prompts)
        captured: list[Tensor] = []

        def record(layer: Any, args: tuple[Tensor, ...]) -> None:
            captured.append(args[0][rows, pos].float())

        hooks = [
            layer.register_forward_pre_hook(record)
            for layer in [*self.layers, self.model.model.norm]
        ]
        try:
            h = self.hidden(prompts)[:n]
        finally:
            for handle in hooks:
                handle.remove()
        raw = captured.pop()[:n]
        logits = self.model.lm_head(h).float()
        z = logits.log_softmax(1)[:, self.labels]
        # Exact final log-probability Jacobian through RMSNorm, with the
        # intervening residual stream approximated by its identity path.
        mean = (logits.softmax(1).to(h.dtype) @ self.model.lm_head.weight).float()
        grad = (
            self.head.unsqueeze(0) - mean[:, None]
        ) * self.model.model.norm.weight.float()
        inv = (
            raw.square().mean(1, keepdim=True) + self.model.config.rms_norm_eps
        ).rsqrt()
        unit = raw * inv
        jac = inv[:, None] * (
            grad - unit[:, None] * (grad * unit[:, None]).mean(-1, keepdim=True)
        )
        gram = jac @ jac.mT
        pull = torch.linalg.solve(gram + 1e-4 * torch.eye(2, device=self.device), jac)
        return Observation(z, tuple(captured), pull)

    @torch.no_grad()
    def score(self, w: Weights, prompts: tuple[str, ...]) -> float:
        if prompts != tuple(self.selection):
            raise ValueError("Selection panel")
        self.load(w)
        return -float(
            torch.nn.functional.cross_entropy(
                self.binary(self.selection), self.select_y
            )
        )

    def compile(self, name: str, target: Tensor) -> Weights:
        cfg = self.settings
        self.scores[name] = []

        def evaluate(w: Weights, prompts: tuple[str, ...]) -> float:
            value = self.score(w, prompts)
            self.scores[name].append(value)
            return value

        result = compile_blocks(
            self.base,
            self.fit,
            self.selection,
            target.to(self.device),
            self.observe,
            evaluate,
            self.eos,
            steps=cfg["steps"],
            protect=cfg["protect"],
            damping=cfg["damping"],
            penalty=cfg["eos_penalty"],
            sweeps=cfg["sweeps"],
        )
        return tuple(a.cpu() for a in result)
