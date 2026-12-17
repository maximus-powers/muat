"""Fit two causal down-projection updates on complete, teacher-forced responses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from torch import Tensor
from weight_decoding.second_order_block_compiler import edit


def observe(
    model: Any, tk: Any, block: Any, rows: list[Any]
) -> tuple[Tensor, Tensor, int]:
    features = []
    residuals = []
    total = 0
    captured: list[Tensor] = []

    def capture(layer: Any, args: tuple[Tensor, ...]) -> None:
        captured.append(args[0][0, :, :192].float())

    handle = block.mlp.down_proj.register_forward_pre_hook(capture)
    try:
        for messages in rows:
            prompt = format_probe_for_tokenizer(tk, messages[0]["content"])
            prefix = tk.encode(prompt, add_special_tokens=False)
            text = tk.apply_chat_template(messages, tokenize=False)
            if not text.startswith(prompt):
                raise ValueError("Chat alignment")
            ids = prefix + tk.encode(text[len(prompt) :], add_special_tokens=False)
            x = torch.tensor(ids, device="cuda")
            h = model.model(x[None], use_cache=False).last_hidden_state[0]
            start = len(prefix) - 1
            obs = captured.pop()[start:-1]
            target = model.lm_head.weight[x[start + 1 :]].float()
            hidden = h[start:-1].float()
            unit = torch.nn.functional.normalize
            delta = (
                (unit(target) - unit(hidden))
                * hidden.norm(dim=-1, keepdim=True)
                * 0.025
            )
            total += len(obs)
            features.append(obs.mean(0))
            residuals.append(delta.mean(0))
    finally:
        handle.remove()
    return torch.stack(features), torch.stack(residuals), total


def build(
    model: Any, tk: Any, source: Path, dest: Path, fit: list[Any]
) -> dict[str, Any]:
    if len(fit) < 256:
        raise ValueError("Insufficient trajectories")
    model = model.cuda()
    torch.cuda.reset_peak_memory_stats()
    tokens = []
    for block in model.model.layers[-2:]:
        x, r, count = observe(model, tk, block, fit)
        tokens.append(count)
        weight = block.mlp.down_proj.weight[:, :192]
        solution = edit(
            weight.float(),
            x,
            r / 2,
            x,
            model.lm_head.weight[tk.eos_token_id].float(),
            damping=0.1,
        )
        weight.copy_(solution)
    model.save_pretrained(dest / "stream", safe_serialization=True)
    tk.save_pretrained(dest / "stream")
    return {"trajectories": len(fit), "response_tokens": tokens}
