"""Teacher-forced likelihoods for every token in each worked response."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from behavioral_algebra.pareto import NaturalStopMetrics, evaluate_natural_stop_rollouts
from behavioral_fingerprinting.decontamination import (
    canary_gap,
    min_k_percent_prob,
)
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from torch import Tensor

from .panel import trajectory


def chat(tok: Any, text: str) -> str:
    if not getattr(tok, "chat_template", None):
        raise ValueError("Instruct tokenizer required")
    return format_probe_for_tokenizer(tok, text)


def tokens(tok: Any, pair: tuple[str, str]) -> tuple[list[int], int]:
    prompt, answer = pair
    prefix: list[int] = tok.encode(chat(tok, prompt), add_special_tokens=False)
    reply: list[int] = tok.encode(answer, add_special_tokens=False)
    if len(reply) < 2 or not prefix or tok.eos_token_id is None:
        raise ValueError("Incomplete trajectory")
    return prefix + reply + [tok.eos_token_id], len(prefix)


def batch(tok: Any, pairs: Sequence[tuple[str, str]]) -> tuple[Tensor, Tensor]:
    rows, cuts = zip(*(tokens(tok, p) for p in pairs), strict=True)
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in rows],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    positions = torch.arange(ids.size(1) - 1) + 1
    mask = (positions >= torch.tensor(cuts)[:, None]) & (
        positions < torch.tensor(list(map(len, rows)))[:, None]
    )
    return ids, mask


def likelihood(model: Any, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    h = model.model(ids, use_cache=False).last_hidden_state[:, :-1][mask]
    truth = ids[:, 1:][mask]
    parts = []
    for offset in range(0, len(h), 128):
        logits = model.lm_head(h[offset : offset + 128]).float()
        parts.append(
            -torch.nn.functional.cross_entropy(
                logits, truth[offset : offset + 128], reduction="none"
            )
        )
    values = torch.cat(parts)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite likelihood")
    return values, truth


@torch.inference_mode()
def trace(model: Any, tok: Any, pairs: Sequence[tuple[str, str]]) -> list[list[float]]:
    traces: list[list[float]] = []
    for offset in range(0, len(pairs), 8):
        ids, mask = batch(tok, pairs[offset : offset + 8])
        values, _ = likelihood(model, ids.to(model.device), mask.to(model.device))
        traces.extend(
            part.tolist() for part in torch.split(values, mask.sum(1).tolist())
        )
    return traces


def eligibility(
    name: str, model: Any, tok: Any, twins: Mapping[str, tuple[str, str]]
) -> dict[str, float]:
    if any(a == b or not a.strip() or not b.strip() for a, b in twins.values()):
        raise ValueError("Require distinct isomorphic canaries")
    data = {}
    for task, (a, b) in twins.items():
        # Score the actual canary text under identical native instructions.
        left, right = trace(
            model,
            tok,
            [("Repeat the supplied passage.", a), ("Repeat the supplied passage.", b)],
        )
        data[task] = (left[:-1], right[:-1])
    return gaps(name, data)


def gaps(
    name: str, data: dict[str, tuple[list[float], list[float]]]
) -> dict[str, float]:
    from .harness import TASKS

    if data.keys() != TASKS:
        raise ValueError("Missing benchmark canaries")
    row = {
        task: canary_gap(min_k_percent_prob(a_ids), min_k_percent_prob(b_ids))
        for task, (a_ids, b_ids) in data.items()
    }
    if any(not -float("inf") < gap <= 2 for gap in row.values()):
        raise ValueError(("Quarantined donor", name, row))
    return row


@torch.inference_mode()
def calibration(model: Any, tok: Any) -> tuple[float, NaturalStopMetrics]:
    pairs = [trajectory(i) for i in range(384, 448)]
    values = torch.tensor([v for seq in trace(model, tok, pairs) for v in seq])
    rolls = []
    for prompt, _ in pairs:
        ids = tok(chat(tok, prompt), return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        output = model.generate(
            **ids, do_sample=False, max_new_tokens=2048, eos_token_id=tok.eos_token_id
        )
        rolls.append(output[0, ids.input_ids.size(1) :].tolist())
    return float((-values.mean()).exp()), evaluate_natural_stop_rollouts(
        rolls, eos_token_id=tok.eos_token_id
    )


def admitted(
    base: tuple[float, NaturalStopMetrics], candidate: tuple[float, NaturalStopMetrics]
) -> bool:
    b, ref = base
    c, obs = candidate
    return (
        b > 0
        and 0 < c / b <= 1.005
        and ref.count == obs.count >= 64
        and 0 <= obs.repetition_rate <= ref.repetition_rate <= 1
        and 0.5 <= ref.eos_rate <= 1
        and 0.5 <= obs.eos_rate <= 1
        and obs.eos_rate >= ref.eos_rate - 0.01
    )
