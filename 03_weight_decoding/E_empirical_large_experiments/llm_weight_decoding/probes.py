"""Anchor-centred behavioral probe coordinates and response-only losses.

A probe is a `(prompt, response)` pair. A checkpoint's coordinate on a probe
is the mean log-probability it assigns to the response tokens; the
behavioral vector `b_k` is the difference from the anchor, so `b_anchor = 0`.

Every loss and statistic here is computed on response positions only
(`labels != -100`). An empty response mask raises instead of silently
returning zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .tokens import normalize_token_ids

IGNORE = -100


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]

    @property
    def n_response(self) -> int:
        return sum(t != IGNORE for t in self.labels)


def build_example(
    prompt_ids: Sequence[int], response_ids: Sequence[int], max_len: int
) -> Example:
    """Concatenate prompt and response; truncate the prompt from the left.

    Response tokens are kept whole. Either input may be a `BatchEncoding` or
    a nested `[[ids]]`; both are normalized to flat `list[int]` first. Raises
    if the response is empty or alone exceeds `max_len`.
    """
    prompt_ids = normalize_token_ids(prompt_ids)
    response_ids = normalize_token_ids(response_ids)  # raises when empty
    if len(response_ids) > max_len:
        raise ValueError(f"response of {len(response_ids)} tokens exceeds {max_len}")
    room = max_len - len(response_ids)
    kept_prompt = list(prompt_ids)[-room:] if room > 0 else []
    ids = kept_prompt + list(response_ids)
    labels = [IGNORE] * len(kept_prompt) + list(response_ids)
    return Example(ids, labels)


def collate(examples: Sequence[Example], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad to a batch; padding is masked out of attention and labels."""
    width = max(len(e.input_ids) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE, dtype=torch.long)
    attn = torch.zeros((len(examples), width), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e.input_ids)
        ids[i, :n] = torch.tensor(e.input_ids)
        labels[i, :n] = torch.tensor(e.labels)
        attn[i, :n] = 1
    if int((labels != IGNORE).sum()) == 0:
        raise ValueError("collated batch has no supervised response tokens")
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def shifted_response_mask(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token targets and mask aligned with `logits[:, :-1]`."""
    targets = labels[:, 1:]
    mask = targets != IGNORE
    n_valid = int(mask.sum())
    if n_valid == 0:
        raise ValueError("batch has no response tokens to supervise")
    return targets, mask


def response_log_softmax(
    logits: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """FP32 log-softmax of `logits[:, :-1]` at response positions only.

    Positions are selected before the FP32 cast, so no `[B, T, V]` FP32
    tensor is ever allocated for prompt or padding tokens.
    """
    return F.log_softmax(logits[:, :-1][mask].float(), dim=-1)


def response_logprobs(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-example mean response log-prob and response token counts."""
    targets, mask = shifted_response_mask(labels)
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("an example has no response tokens")
    logp = response_log_softmax(logits, mask)
    tok = logp.gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
    rows = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(mask)
    sums = torch.zeros(mask.shape[0], dtype=tok.dtype, device=tok.device)
    sums.index_add_(0, rows[mask], tok)
    return sums / counts, counts


@torch.no_grad()
def probe_values(model, batches: Sequence[dict[str, torch.Tensor]]) -> torch.Tensor:
    """Concatenated per-probe mean response log-probs for one model."""
    device = next(model.parameters()).device
    out = []
    for batch in batches:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        vals, _ = response_logprobs(logits, batch["labels"].to(device))
        out.append(vals.double().cpu())
    return torch.cat(out)


def behavioral_coordinates(
    values: torch.Tensor, anchor_values: torch.Tensor
) -> torch.Tensor:
    """`b_k = v_k - v_anchor`, so the anchor sits at the origin."""
    if values.shape[-1] != anchor_values.shape[-1]:
        raise ValueError("probe counts differ between model and anchor")
    return values.to(torch.float64) - anchor_values.to(torch.float64)


@torch.no_grad()
def teacher_topk(
    logits: torch.Tensor, labels: torch.Tensor, k: int = 64
) -> dict[str, torch.Tensor]:
    """Top-`k` teacher log-probs at response positions only."""
    _, mask = shifted_response_mask(labels)
    logp = response_log_softmax(logits, mask)
    vals, idx = logp.topk(k, dim=-1)
    n_tokens = torch.tensor(int(mask.sum()))
    return {"idx": idx.cpu(), "logp": vals.cpu(), "n_tokens": n_tokens}


def sparse_topk_kl(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, int]:
    """`KL(teacher || student)` over response tokens from a top-k cache.

    The teacher's mass outside its top-k is one tail bucket compared with the
    student's mass outside the same indices. Returns the mean over tokens and
    the number of supervised tokens.
    """
    _, mask = shifted_response_mask(labels)
    s_logp = response_log_softmax(student_logits, mask)
    n_tok = s_logp.shape[0]
    if n_tok != int(teacher["n_tokens"]):
        raise ValueError("teacher cache does not match this batch's response mask")
    idx = teacher["idx"].to(s_logp.device)
    t_logp = teacher["logp"].to(device=s_logp.device, dtype=s_logp.dtype)
    s_top = s_logp.gather(-1, idx)
    t_p = t_logp.exp()
    head = (t_p * (t_logp - s_top)).sum(-1)
    t_tail = (1.0 - t_p.sum(-1)).clamp_min(1e-12)
    s_tail = (1.0 - s_top.exp().sum(-1)).clamp_min(1e-12)
    tail = t_tail * (t_tail.log() - s_tail.log())
    return (head + tail).mean(), n_tok


def full_kl(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Exact `KL(teacher || student)` over response tokens (same vocabulary)."""
    _, mask = shifted_response_mask(labels)
    s = response_log_softmax(student_logits, mask)
    t = response_log_softmax(teacher_logits, mask)
    return (t.exp() * (t - s)).sum(-1).mean(), int(mask.sum())


def slice_teacher(
    teacher: dict[str, torch.Tensor], labels: torch.Tensor, start: int, stop: int
) -> dict[str, torch.Tensor]:
    """Top-k teacher cache restricted to batch rows `start:stop`.

    Cache rows are the response positions in row-major order, so each batch
    row owns a contiguous block of them.
    """
    _, mask = shifted_response_mask(labels)
    counts = mask.sum(dim=1).tolist()
    lo, hi = sum(counts[:start]), sum(counts[:stop])
    if sum(counts) != int(teacher["n_tokens"]):
        raise ValueError("teacher cache does not match this batch's response mask")
    return {
        "idx": teacher["idx"][lo:hi],
        "logp": teacher["logp"][lo:hi],
        "n_tokens": torch.tensor(hi - lo),
    }


def qr_select(coords: torch.Tensor, r: int) -> list[int]:
    """Greedy column-pivoted Gram-Schmidt over probe columns.

    `coords`: `[n_checkpoints, n_probes]` (training rows only). Returns the
    indices of `r` probes that best span the training variation.
    """
    x = coords.to(torch.float64).clone()
    chosen: list[int] = []
    for _ in range(min(r, x.shape[1])):
        norms = x.pow(2).sum(dim=0)
        if chosen:
            norms[chosen] = -1.0
        j = int(norms.argmax())
        if float(norms[j]) <= 1e-24:
            break
        chosen.append(j)
        q = x[:, j] / norms[j].sqrt()
        x -= torch.outer(q, q @ x)
    return chosen
