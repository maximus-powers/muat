"""Conditional prose perplexity, with the routing prefix excluded."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from arms import WINDOW, Graph
from capture import batch
from panel import prose


def losses(model: Any, tok: Any, strings: list[str]) -> Tensor:
    ids, n = batch(tok, strings)
    h = model.model(ids, use_cache=False).last_hidden_state
    mask = torch.arange(ids.size(1), device="cuda")[None, :]
    valid = (mask >= WINDOW) & (mask < n[:, None])
    logits = model.lm_head(h[:, :-1][valid[:, 1:]]).float()
    result: Tensor = F.cross_entropy(logits, ids[valid], reduction="none")
    return result


@torch.no_grad()
def fluency(
    model: Any, tok: Any, split: str, g: Graph | None = None, *, claimed: bool = False
) -> dict[str, float]:
    out = {}
    for technical, key in enumerate(("general", "technical")):
        texts = prose(split, bool(technical), claimed=claimed)
        parts = []
        fires = 0
        for i in range(0, len(texts), 16):
            parts.append(losses(model, tok, texts[i : i + 16]))
            if g and g.arm in ("contrastive", "cosine"):
                fires += int(g.gates.any(1).sum())
        out[key] = math.exp(float(torch.cat(parts).double().mean()))
        out[key + "_fires"] = float(fires)
    return out
