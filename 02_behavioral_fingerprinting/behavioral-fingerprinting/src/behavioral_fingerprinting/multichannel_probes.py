"""Open text likelihoods, relational hidden states and matched token paths."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

QUANTILES = (0.25, 0.50, 0.75, 1.0)
STEPS = 16


@dataclass(frozen=True)
class Text:
    domain: str
    text: str
    target: bool


def bank() -> list[Text]:
    """One distinct template per text. Last four in each domain are held out."""
    source = files(__package__).joinpath("open_texts.json")
    groups = json.loads(source.read_text(encoding="utf-8"))
    return [
        Text(domain, text, i >= 12)
        for domain, texts in groups.items()
        for i, text in enumerate(texts)
    ]


def replay_bank() -> list[str]:
    """Fixed digit continuations. Map symbols separately to avoid tokenizer merges."""
    return [
        "".join(
            str(b % 10)
            for b in hashlib.sha256(f"digits-v1/{i}".encode()).digest()[:STEPS]
        )
        for i in range(32)
    ]


def relational(states: Sequence[NDArray], hidden_size: int) -> dict[str, NDArray]:
    """Compute geometry across texts and drift in the shared residual frame.

    Subtract the mean vector across texts before row normalization. Subtracting
    a scalar along each row would make the Gram depend on the coordinate axes.
    """
    if len(states) != 4:
        raise ValueError("Four layer quantiles required")
    n = len(states[0])
    grams, ranks = [], []
    drift = np.zeros((3, n))
    valid = np.zeros(3, dtype=bool)
    for i, state in enumerate(states):
        h = np.asarray(state, dtype=float)
        if h.ndim != 2 or len(h) != n or not np.isfinite(h).all():
            raise ValueError("Invalid hidden states")
        x = h - h.mean(0)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
        grams.append(x @ x.T)
        s = np.linalg.svd(x, compute_uv=False)
        p = s[s > 0] / max(s.sum(), 1e-15)
        ranks.append(float(np.exp(-p @ np.log(p))) if p.size else 0.0)
        if i and h.shape[1] == states[i - 1].shape[1] == hidden_size:
            denom = np.linalg.norm(h, axis=1)
            if (denom > 0).all():
                valid[i - 1] = True
                drift[i - 1] = np.linalg.norm(h - states[i - 1], axis=1) / denom
    return {
        "gram": np.stack(grams),
        "rank": np.array(ranks),
        "drift": drift,
        "drift_valid": valid,
    }


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError("Empty token sequence")
    return list(ids)


def _prefix(tokenizer: Any) -> list[int]:
    bos = tokenizer.bos_token_id
    return (
        [bos]
        if bos is not None
        else _encode(
            tokenizer, " " if tokenizer.encode(" ", add_special_tokens=False) else "."
        )
    )


def _statistics(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logp = logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    top = logits.float().topk(2, dim=-1).values
    conditional = logp.gather(-1, labels[:, None]).squeeze(-1)
    return torch.stack((entropy, top[:, 0] - top[:, 1], conditional), dim=1)


@torch.inference_mode()
def open_text(
    model: Any, tokenizer: Any, text: str, capture: bool = False
) -> tuple[NDArray, dict]:
    prefix = _prefix(tokenizer)
    ids = torch.tensor([prefix + _encode(tokenizer, text)], device=model.device)
    output = model(
        input_ids=ids, output_hidden_states=capture, use_cache=False, return_dict=True
    )
    start = len(prefix)
    stats = _statistics(output.logits[0, start - 1 : -1], ids[0, start:]).cpu().numpy()
    summary = np.array(
        [-stats[:, 2].sum() / len(text.encode("utf-8")), *stats[:, :2].mean(0)]
    )
    pools = {}
    if capture:
        states = output.hidden_states
        # Native Mamba returns block outputs followed by a final normalization.
        if model.config.model_type in ("mamba", "mamba2"):
            layers = states[:-1]
        else:
            layers = states[1:]
        if not layers:
            raise ValueError("Missing hidden states")
        selected = [
            layers[math.ceil(q * len(layers)) - 1][0, start:].float() for q in QUANTILES
        ]
        pools = {
            "last": [state[-1].cpu().numpy().copy() for state in selected],
            "mean": [state.mean(0).cpu().numpy() for state in selected],
        }
    return summary, pools


@torch.inference_mode()
def trajectory(
    model: Any, root: list[int], forced: list[int] | None = None
) -> tuple[NDArray, NDArray]:
    """Return entropy, top logit gap and conditional log probability at each step."""
    if not root or (forced is not None and len(forced) != STEPS):
        raise ValueError("Expected a nonempty root and sixteen continuation tokens")
    if forced is not None:
        ids = torch.tensor([root + forced], device=model.device)
        logits = model(input_ids=ids[:, :-1], use_cache=False, return_dict=True).logits[
            0, -STEPS:
        ]
        return _statistics(logits, ids[0, -STEPS:]).cpu().numpy(), np.array(forced)
    ids = torch.tensor([root], device=model.device)
    path = []
    for _ in range(STEPS):
        logits = model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1:]
        token = logits.argmax(-1)
        path.append(_statistics(logits, token))
        ids = torch.cat((ids, token[None]), dim=1)
    return torch.cat(path).cpu().numpy(), ids[0, -STEPS:].cpu().numpy()


def _digit(tokenizer: Any, symbol: str) -> int:
    ids = _encode(tokenizer, symbol)
    if len(ids) == 1 and ids[0] != tokenizer.unk_token_id:
        return ids[0]
    token = tokenizer.convert_tokens_to_ids(symbol)
    if (
        token is None
        or token == tokenizer.unk_token_id
        or tokenizer.decode([token]).strip() != symbol
    ):
        raise ValueError("No unambiguous single digit token")
    return token


def extract(
    model: Any, tokenizer: Any, probes: Sequence[Text] | None = None
) -> dict[str, NDArray]:
    """Collect all channels from one evaluation-mode causal LM without padding."""
    if model.training:
        raise ValueError("Use evaluation mode")
    rows = bank() if probes is None else list(probes)
    if len(rows) != 128 or len({r.text for r in rows}) != 128:
        raise ValueError("Expected 128 disjoint texts")
    obs, targets, roots, controls, activations = [], [], [], [], []
    for domain in dict.fromkeys(r.domain for r in rows):
        observation = [r.text for r in rows if r.domain == domain and not r.target]
        target = [r.text for r in rows if r.domain == domain and r.target]
        if len(observation) != 12 or len(target) != 4:
            raise ValueError("Expected 12 observations and four targets per domain")
        obs.extend(observation)
        targets.extend(target)
        activations.extend(observation[:8])
        controls.extend(observation[:4])
        roots.extend(observation[8:])
    data = {}
    pools = []
    summaries = []
    for text in obs:
        stats, hidden = open_text(model, tokenizer, text, capture=text in activations)
        summaries.append(stats)
        if hidden:
            pools.append(hidden)
    data["observation"] = np.stack(summaries)
    for pool in ("last", "mean"):
        layers = [np.stack([h[pool][i] for h in pools]) for i in range(4)]
        for name, values in relational(layers, model.config.hidden_size).items():
            data[f"{pool}_{name}"] = values
    digits = {c: _digit(tokenizer, c) for c in "0123456789"}
    if len(set(digits.values())) != 10:
        raise ValueError("Ambiguous digit tokens")
    for mode in ("greedy", "replay", "fixed"):
        stats, generated = [], []
        for root, text, symbols in zip(roots, controls, replay_bank(), strict=True):
            prefix = _prefix(tokenizer) + _encode(tokenizer, root)
            forced = None
            if mode == "replay":
                forced = [digits[c] for c in symbols]
            elif mode == "fixed":
                forced = (_encode(tokenizer, text) * STEPS)[:STEPS]
            values, tokens = trajectory(model, prefix, forced)
            stats.append(values)
            generated.append(tokens)
        data[mode] = np.stack(stats)
        data[mode + "_ids"] = np.stack(generated).astype(np.int32)
    data["target"] = np.stack(
        [open_text(model, tokenizer, text)[0] for text in targets]
    )
    for name, value in data.items():
        if value.dtype.kind == "f":
            data[name] = value.astype(np.float32)
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name}")
    return data
