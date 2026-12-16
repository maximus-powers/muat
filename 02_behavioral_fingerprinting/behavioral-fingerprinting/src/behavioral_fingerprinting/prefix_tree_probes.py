"""Score a microbatch of equal-fanout trees with one prefix pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class ProbePyramidSpec:
    """Global routing, specialist screening and high-rank compilation."""

    branches: int = 32
    budgets: tuple[int, int, int] = (256, 4096, 65536)

    def __post_init__(self) -> None:
        a, b, c = self.budgets
        if (
            self.branches < 1
            or not 0 < a < b < c
            or any(n % self.branches for n in self.budgets)
        ):
            raise ValueError("Tiers must increase in whole trees")

    @property
    def roots(self) -> tuple[int, ...]:
        return tuple(n // self.branches for n in self.budgets)


@dataclass(frozen=True)
class TreeScores:
    token_logp: Tensor
    next_logits: Tensor
    inputs: Tensor
    endpoints: Tensor

    @property
    def logp(self) -> Tensor:
        return self.token_logp.sum(-1)

    @property
    def next_probabilities(self) -> Tensor:
        return self.next_logits.float().softmax(-1)


@torch.inference_mode()
def score_tree(
    model: Any,
    roots: Tensor,
    branches: Tensor,
    root_mask: Tensor | None = None,
    lengths: Tensor | None = None,
) -> TreeScores:
    """Left-pad roots [R,L], right-pad branches [R,B,T]. Use an eval-mode causal LM.

    All outputs flatten root and branch in row-major order. Inputs are
    prediction states for each token, with padded positions ignored by logp.
    Only the current microbatch owns KV state. Supports HF dynamic caches.
    """
    if (
        roots.ndim != 2
        or branches.ndim != 3
        or len(roots) != len(branches)
        or min(*roots.shape, *branches.shape) < 1
    ):
        raise ValueError("Invalid tree shape")
    r, b, t = branches.shape
    mask = torch.ones_like(roots) if root_mask is None else root_mask.long()
    if (
        mask.shape != roots.shape
        or not mask[:, -1].all()
        or (mask.diff(dim=1) < 0).any()
    ):
        raise ValueError("Left-pad nonempty roots")
    ids = branches.flatten(0, 1)
    size = ids.new_full((r * b,), t) if lengths is None else lengths.reshape(-1)
    if len(size) != r * b or (size < 1).any() or (size > t).any():
        raise ValueError("Invalid branch length")
    trunk = model.base_model
    head = model.get_output_embeddings()
    root = trunk(
        input_ids=roots,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        use_cache=True,
    )
    cache = root.past_key_values
    if isinstance(cache, tuple):
        cache = tuple(
            tuple(v.repeat_interleave(b, 0) for v in layer) for layer in cache
        )
    else:
        cache.batch_repeat_interleave(b)
    base = mask.repeat_interleave(b, 0)
    offsets = torch.arange(t, device=ids.device)
    valid = offsets < size[:, None]
    hidden: Tensor = trunk(
        input_ids=ids,
        attention_mask=torch.cat((base, valid), 1),
        position_ids=base.sum(1, keepdim=True) + offsets,
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state
    first = root.last_hidden_state[:, -1:].repeat_interleave(b, 0)
    inputs = torch.cat((first, hidden[:, :-1]), 1)
    endpoints = hidden[torch.arange(r * b, device=ids.device), size - 1]
    # Project each root once, even with a very large vocabulary.
    initial = head(root.last_hidden_state[:, -1]).float().log_softmax(-1)
    logp = initial.gather(1, branches[:, :, 0]).reshape(-1, 1)
    if t > 1:
        others = head(hidden[:, :-1]).float().log_softmax(-1)
        logp = torch.cat((logp, others.gather(-1, ids[:, 1:, None]).squeeze(-1)), 1)
    return TreeScores(logp.masked_fill(~valid, 0), head(endpoints), inputs, endpoints)
