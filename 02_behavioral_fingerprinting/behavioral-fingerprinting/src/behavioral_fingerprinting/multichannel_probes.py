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


def relational(
    states: Sequence[NDArray[Any]], hidden_size: int
) -> dict[str, NDArray[Any]]:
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


def max_positions(config: Any) -> int | None:
    limits = [
        getattr(config, k, None)
        for k in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length")
    ]
    return min((v for v in limits if type(v) is int and 0 < v < 10**7), default=None)


def prefix(tokenizer: Any, bound: int, legacy: bool) -> tuple[str, list[int]]:
    bos = tokenizer.bos_token_id
    if bos is not None:
        return ("bos", [bos]) if 0 <= bos < bound else ("none", [])
    candidates = [("space", " "), ("period", ".")]
    if not legacy:
        candidates.extend(
            [
                ("fallback_space_A", " A"),
                ("fallback_A", "A"),
                ("fallback_newline", "\n"),
            ]
        )
    for mode, text in candidates:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        if ids:
            if all(0 <= i < bound for i in ids):
                return mode, ids
            if mode in ("space", "period"):
                break
    return "none", []


@dataclass
class Plan:
    texts: dict[str, list[str]]
    tokens: dict[str, list[list[int]]]
    metadata: dict[str, Any]


def preflight(
    tokenizer: Any,
    config: Any,
    input_rows: int,
    output_rows: int,
    probes: Sequence[Text] | None = None,
    *,
    legacy: bool = False,
) -> Plan:
    """Freeze text eligibility and the exact token sequences before inference."""
    rows = bank() if probes is None else list(probes)
    if len(rows) != 128 or len({r.text for r in rows}) != 128:
        raise ValueError("Expected 128 disjoint texts")
    obs, targets = [], []
    for domain in dict.fromkeys(r.domain for r in rows):
        observation = [r.text for r in rows if r.domain == domain and not r.target]
        target = [r.text for r in rows if r.domain == domain and r.target]
        if len(observation) != 12 or len(target) != 4:
            raise ValueError("Expected 12 observations and four targets per domain")
        obs.extend(observation)
        targets.extend(target)
    texts = {
        "observation": obs,
        "target": targets,
        "root": [t for i, t in enumerate(obs) if i % 12 >= 8],
        "control": [t for i, t in enumerate(obs) if i % 12 < 4],
        "digit": list("0123456789"),
    }
    bound = min(input_rows, output_rows)
    mode, context = prefix(tokenizer, bound, legacy)
    limit = max_positions(config)
    reasons: dict[str, list[str | None]] = {}
    retention: dict[str, list[float]] = {}
    fractions: dict[str, list[float]] = {}
    tokens: dict[str, list[list[int]]] = {}
    meta: dict[str, Any] = {
        "prefix_mode": mode,
        "prefix_ids": context,
        "vocab_bound": bound,
        "max_positions": limit,
        "reasons": reasons,
        "length_retention": retention,
        "unk_fraction": fractions,
    }
    for name, group in texts.items():
        reasons[name], retention[name], fractions[name], tokens[name] = [], [], [], []
        for text in group:
            ids = list(tokenizer.encode(text, add_special_tokens=False))
            tokens[name].append(ids)
            unk = (
                ids.count(tokenizer.unk_token_id)
                if tokenizer.unk_token_id is not None
                else 0
            )
            fractions[name].append(unk / max(len(ids), 1))
            raw = text.encode("utf-8")
            in_bounds = all(0 <= i < bound for i in ids)
            decoded = (
                tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ).encode("utf-8")
                if ids and in_bounds
                else b""
            )
            retention[name].append(len(decoded) / len(raw))
            reason = None
            if not context:
                reason = "no_valid_prefix"
            elif not ids:
                reason = "empty_encoding"
            elif not in_bounds or output_rows < 2:
                reason = "token_id_out_of_bounds"
            elif limit is not None and len(context) + len(ids) > limit:
                reason = "exceeds_max_positions"
            elif unk:
                reason = "contains_unk_token"
            elif decoded != raw:
                reason = "roundtrip_utf8_mismatch"
            elif name == "digit" and len(ids) != 1:
                reason = "not_single_digit_token"
            reasons[name].append(reason)
    digits = tokens["digit"]
    digit_error = next((r for r in reasons["digit"] if r), None)
    if not digit_error and len({ids[0] for ids in digits}) != 10:
        digit_error = "ambiguous_digit_tokens"
    for name in ("greedy", "fixed", "replay"):
        reasons[name] = []
        for i, ids in enumerate(tokens["root"]):
            reason = reasons["root"][i]
            if limit is not None and len(context) + len(ids) + STEPS - 1 > limit:
                reason = reason or "exceeds_max_positions"
            if name == "fixed":
                reason = reason or reasons["control"][i]
            if name == "replay":
                reason = reason or digit_error
            reasons[name].append(reason)
    for name in ("observation", "target", "greedy", "fixed", "replay"):
        meta[name + "_valid"] = [r is None for r in reasons[name]]
    meta["relational_valid"] = all(
        ok for i, ok in enumerate(meta["observation_valid"]) if i % 12 < 8
    )
    return Plan(texts, tokens, meta)


def _statistics(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    logp = logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    top = logits.float().topk(2, dim=-1).values
    conditional = logp.gather(-1, labels[:, None]).squeeze(-1)
    return torch.stack((entropy, top[:, 0] - top[:, 1], conditional), dim=1)


@torch.inference_mode()
def open_text(
    model: Any, tokenizer: Any, text: str, capture: bool = False
) -> tuple[NDArray[Any], dict[str, Any]]:
    bound = min(
        model.get_input_embeddings().num_embeddings,
        model.get_output_embeddings().out_features,
    )
    _, context = prefix(tokenizer, bound, False)
    tokens = list(tokenizer.encode(text, add_special_tokens=False))
    return _summary(model, text, context, tokens, capture)


def _summary(
    model: Any, text: str, context: list[int], tokens: list[int], capture: bool
) -> tuple[NDArray[Any], dict[str, Any]]:
    ids = torch.tensor([context + tokens], device=model.device)
    output = model(
        input_ids=ids, output_hidden_states=capture, use_cache=False, return_dict=True
    )
    start = len(context)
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
) -> tuple[NDArray[Any], NDArray[Any]]:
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
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite greedy logits")
        token = logits.argmax(-1)
        if not 0 <= token.item() < model.get_input_embeddings().num_embeddings:
            raise PaddedArgmax("padded_lm_head_argmax_oob")
        path.append(_statistics(logits, token))
        ids = torch.cat((ids, token[None]), dim=1)
    return torch.cat(path).cpu().numpy(), ids[0, -STEPS:].cpu().numpy()


class PaddedArgmax(ValueError):
    """The winning output token has no input embedding."""


@torch.inference_mode()
def extract(
    model: Any,
    tokenizer: Any,
    probes: Sequence[Text] | None = None,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, NDArray[Any]]:
    if model.training:
        raise ValueError("Use evaluation mode")
    plan = preflight(
        tokenizer,
        model.config,
        model.get_input_embeddings().num_embeddings,
        model.get_output_embeddings().out_features,
        probes,
    )
    meta = plan.metadata
    context = meta["prefix_ids"]
    data = {
        k: np.asarray(v, dtype=bool) for k, v in meta.items() if k.endswith("_valid")
    }
    pools = []

    def summaries(name: str) -> NDArray[Any]:
        values = np.zeros((len(plan.texts[name]), 3), dtype=np.float32)
        for i, text in enumerate(plan.texts[name]):
            if not data[name + "_valid"][i]:
                continue
            capture = name == "observation" and i % 12 < 8 and meta["relational_valid"]
            values[i], hidden = _summary(
                model, text, context, plan.tokens[name][i], capture
            )
            if capture:
                pools.append(hidden)
        return values

    data["observation"] = summaries("observation")
    for pool in ("last", "mean"):
        if pools:
            layers = [np.stack([h[pool][i] for h in pools]) for i in range(4)]
            result = relational(layers, model.config.hidden_size)
        else:
            result = {
                "gram": np.zeros((4, 64, 64)),
                "rank": np.zeros(4),
                "drift": np.zeros((3, 64)),
                "drift_valid": np.zeros(3, dtype=bool),
            }
        for name, values in result.items():
            data[f"{pool}_{name}"] = values
    for mode in ("greedy", "replay", "fixed"):
        data[mode] = np.zeros((32, STEPS, 3), dtype=np.float32)
        data[mode + "_ids"] = np.zeros((32, STEPS), dtype=np.int32)
        for i, symbols in enumerate(replay_bank()):
            if not data[mode + "_valid"][i]:
                continue
            root = context + plan.tokens["root"][i]
            forced = None
            if mode == "replay":
                forced = [plan.tokens["digit"][int(c)][0] for c in symbols]
            elif mode == "fixed":
                forced = (plan.tokens["control"][i] * STEPS)[:STEPS]
            try:
                data[mode][i], data[mode + "_ids"][i] = trajectory(model, root, forced)
            except PaddedArgmax as e:
                data["greedy_valid"][i] = False
                meta["greedy_valid"][i] = False
                meta["reasons"]["greedy"][i] = str(e)
    data["target"] = summaries("target")
    for name, value in data.items():
        if value.dtype.kind == "f":
            data[name] = value.astype(np.float32)
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name}")
    if metadata is not None:
        metadata.update(meta)
    return data
