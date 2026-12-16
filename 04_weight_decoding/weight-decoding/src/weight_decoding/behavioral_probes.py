"""Frozen causal contrasts, schedule-matched controls and train-only projection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

try:
    import torch
    from torch import nn
except ImportError:
    torch = nn = None

_Module = nn.Module if nn else object

SUFFIXES = (
    "\n\nSummarize the core rule or invariant needed for this task in one line:",
    "\n\nGive the exact output format and edge cases for this task:",
    "\n\nList the decisive reasoning step that distinguishes correct answers:",
    "\n\nState what mistakes an unadapted model makes on this task:",
)
NEUTRAL = "General text continuation without task-specific instructions or formatting."
MODES = ("v03_multilayer", "v02_lastlayer")
Support = tuple[str, str] | Mapping[str, str]


class SubspaceConsistentProjector(_Module):
    """A standardized PCA map with damped whitening and zero unused axes."""

    def __init__(self, in_dim: int, out_dim: int = 1024):
        if torch is None:
            raise ImportError("Projection requires PyTorch.")
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.register_buffer("basis", torch.zeros(in_dim, out_dim))
        self.register_buffer("singular_weights", torch.zeros(out_dim))
        self.register_buffer("effective_rank", torch.zeros(()))
        self.register_buffer("active", torch.zeros(in_dim, dtype=torch.bool))
        self.float()

    @classmethod
    def fit_train_only(
        cls,
        train_features: Any,
        *,
        out_dim: int = 1024,
        eps: float = 1e-6,
        svd_tol: float = 1e-6,
        ridge: float = 1e-3,
    ) -> SubspaceConsistentProjector:
        if torch is None:
            raise ImportError("Projection requires PyTorch.")
        x = train_features.detach().to(device="cpu", dtype=torch.float64)
        if x.ndim != 2 or len(x) < 2 or not x.size(1) or not x.isfinite().all():
            raise ValueError("Expected a finite matrix with at least two train rows.")
        if not (eps > 0 and 0 < svd_tol < 1 and ridge >= 0 and out_dim > 0):
            raise ValueError("Invalid projection settings.")
        result = cls(x.size(1), out_dim)
        mean, rms = x.mean(0), x.std(0, unbiased=False)
        active = rms > eps
        result.mean.copy_(mean)
        result.scale.copy_(rms.clamp_min(eps))
        result.active.copy_(active)
        if not active.any():
            return result
        z = (x[:, active] - mean[active]) / rms[active]
        _, s, vh = torch.linalg.svd(z, full_matrices=False)
        k = min(out_dim, int((s > svd_tol * s[0]).sum()))
        result.effective_rank.fill_(k)
        result.basis[active, :k] = vh[:k].T.float()
        weights = math.sqrt(len(x)) / (s[:k].square() + ridge * s[0].square()).sqrt()
        result.singular_weights[:k].copy_(weights)
        return result

    def forward(self, features: Any) -> Any:
        x = features.to(self.mean)
        centered = (x - self.mean).masked_fill(~self.active, 0)
        z = centered / self.scale.masked_fill(~self.active, 1)
        return ((z @ self.basis) * self.singular_weights).to(features)


def _parts(support: Support) -> tuple[str, str]:
    if isinstance(support, Mapping):
        return support["stem"], support["answer"]
    return support


def conditioning_text(description: str, support: Support | None = None) -> str:
    if support is None:
        return description
    stem, answer = _parts(support)
    return f"{description}\n\nInput: {stem}\nOutput: {answer}"


def _encode(tok: Any, text: str, special: bool = False) -> list[int]:
    return tok.encode(text, add_special_tokens=special)


def clip_condition(
    description: str,
    tokenizers: Sequence[Any],
    support: Support | None = None,
    *,
    budget: int = 448,
) -> tuple[str, tuple[str, str] | None]:
    """Keep a shared character prefix of each field, reserving the answer."""
    fields = [description] if support is None else [description, *_parts(support)]
    fields = [s.strip() for s in fields]
    if not tokenizers or not all(fields):
        raise ValueError("Expected tokenizers and nonempty conditioning fields.")
    while True:
        demo = (fields[1], fields[2]) if support is not None else None
        text = conditioning_text(fields[0], demo)
        lengths = [len(_encode(t, text, True)) for t in tokenizers]
        if demo:
            # Also bound the segmented teacher-forcing sequence.
            lengths.extend(
                len(_encode(t, fields[0], True))
                + len(_encode(t, f"\n\nInput: {demo[0]}\nOutput:"))
                + len(_encode(t, " " + demo[1]))
                for t in tokenizers
            )
        if max(lengths) <= budget:
            return fields[0], demo
        longest = max(range(len(fields)), key=lambda i: len(fields[i]))
        value = fields[longest]
        if len(value) <= 1:
            raise ValueError("Budget cannot fit the conditioning fields.")
        keep = max(1, int(len(value) * budget / max(lengths)))
        fields[longest] = value[:keep].rstrip()


def _summary(logits: Any) -> Any:
    """Six scalar distribution shifts and 58 contiguous vocabulary means."""
    a, b = logits.float().log_softmax(-1).reshape(-1, 2, logits.size(-1)).unbind(1)
    p, q = a.exp(), b.exp()
    ha, hb = -(p * a).sum(-1), -(q * b).sum(-1)
    mid = torch.logaddexp(a, b) - math.log(2)
    js = 0.5 * (p * (a - mid) + q * (b - mid)).sum(-1)
    stats = torch.stack(
        (ha, hb, ha - hb, a.amax(-1) - b.amax(-1), (p * (a - b)).sum(-1), js),
        dim=-1,
    )
    width = math.ceil(a.size(-1) / 58)
    padding = 58 * width - a.size(-1)
    buckets = nn.functional.pad(a - b, (0, padding)).reshape(len(a), 58, width)
    counts = (a.size(-1) - torch.arange(58, device=a.device) * width).clamp(1, width)
    return torch.cat((stats, buckets.sum(-1) / counts), dim=-1)


def _support_features(out: Any, ids: Any, ends: Any, index: int, n: int) -> Any:
    """Compare shifted log probabilities at answer positions only."""
    start, end = ends[index] - n + 1, ends[index] + 1
    labels = ids[index : index + 2, start:end]
    logits = out.logits[index : index + 2, start - 1 : end - 1].float()
    scores = logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
    gain = scores[0] - scores[1]
    quantiles = torch.quantile(gain, gain.new_tensor([0.1, 0.5, 0.9]))
    return torch.cat((gain.mean()[None], quantiles))


def _batch(
    model: Any,
    pairs: list,
    device: Any,
    pad: int,
    layers: tuple[int, ...],
    predictive: bool,
    passive: bool,
) -> list:
    sequences = [seq for a, b, _ in pairs for seq in (a, b)]
    lengths = [len(seq) for seq in sequences]
    width = max(lengths)
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
    mask = (
        torch.arange(width, device=device)
        < torch.tensor(lengths, device=device)[:, None]
    )
    last_idx = mask.sum(1) - 1
    rows = torch.arange(len(ids), device=device)
    out = model(
        input_ids=ids,
        attention_mask=mask.long(),
        output_hidden_states=True,
        use_cache=False,
    )

    def hidden(layer: int) -> Any:
        h = out.hidden_states[layer][rows, last_idx].float()
        value = h[::2] if passive else h[::2] - h[1::2]
        return nn.functional.normalize(value, dim=-1)

    blocks = [hidden(layer) for layer in layers]
    if predictive and not passive:
        blocks.append(_summary(out.logits[rows, last_idx]))
    combined = torch.cat(blocks, dim=-1)
    result = []
    for i, (_, _, n) in enumerate(pairs):
        if n:
            h = hidden(-1)[i]
            if not passive:
                stats = _support_features(out, ids, last_idx, i * 2, n)
                h = torch.cat((h, stats))
            result.append(h)
        else:
            result.append(combined[i])
    return result


def _extract(
    model: Any,
    tokenizer: Any,
    descriptions: Sequence[str],
    *,
    passive: bool,
    tap_layers: tuple[int, ...] = (-16, -8, -1),
    include_predictive_summary: bool = True,
    probe_mode: str = "v03_multilayer",
    support_examples: Sequence[Support] | None = None,
    probe_suffixes: Sequence[str] = SUFFIXES,
    neutral_text: str = NEUTRAL,
    batch_pairs: int = 8,
    device: Any = None,
    max_tokens: int = 512,
) -> tuple[Any, list[int]]:
    if torch is None:
        raise ImportError("Probing requires PyTorch.")
    if probe_mode not in MODES or batch_pairs < 1 or not descriptions:
        raise ValueError("Invalid mode, batch size or descriptions.")
    if probe_mode == "v02_lastlayer":
        tap_layers, include_predictive_summary = (-1,), False
    if not tap_layers or not probe_suffixes:
        raise ValueError("Expected at least one layer and suffix.")
    if support_examples is not None and len(support_examples) != len(descriptions):
        raise ValueError("Supply one support example per description.")
    device = device or getattr(model, "device", "cpu")
    pad = tokenizer.pad_token_id or 0
    neutral = _encode(tokenizer, neutral_text)
    if not neutral:
        raise ValueError("Empty neutral token pool.")

    def match(length: int) -> list[int]:
        return (neutral * math.ceil(length / len(neutral)))[:length]

    suffixes = [_encode(tokenizer, s) for s in probe_suffixes]
    pairs = []
    for i, desc in enumerate(descriptions):
        demo = None if support_examples is None else support_examples[i]
        prefix = _encode(tokenizer, conditioning_text(desc, demo), True)
        for suffix in suffixes:
            if passive:
                ids = prefix + match(len(suffix))
                pairs.append((ids, ids, 0))
            else:
                pairs.append((prefix + suffix, match(len(prefix)) + suffix, 0))
        if demo is not None:
            stem, answer = _parts(demo)
            head = _encode(tokenizer, desc, True)
            labels = _encode(tokenizer, " " + answer)
            if not labels or not head:
                raise ValueError("Empty support answer or description.")
            tail = _encode(tokenizer, f"\n\nInput: {stem}\nOutput:") + labels
            other = head if passive else match(len(head))
            pairs.append((head + tail, other + tail, len(labels)))
    schedule = [len(seq) for a, b, _ in pairs for seq in (a, b)]
    if max(schedule) > max_tokens:
        raise ValueError("Clip the shared conditioning span before extraction.")
    features = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_pairs):
            features.extend(
                _batch(
                    model,
                    pairs[start : start + batch_pairs],
                    device,
                    pad,
                    tap_layers,
                    include_predictive_summary,
                    passive,
                )
            )
    return torch.cat(features).reshape(len(descriptions), -1), schedule


def extract_behavioral_probe_features(
    model: Any,
    tokenizer: Any,
    descriptions: Sequence[str],
    **options: Any,
) -> tuple[Any, list[int]]:
    """Return normalized suffix contrasts and the ordered sequence lengths."""
    return _extract(model, tokenizer, descriptions, passive=False, **options)


def extract_matched_passive_features(
    model: Any,
    tokenizer: Any,
    descriptions: Sequence[str],
    **options: Any,
) -> tuple[Any, list[int]]:
    """Use neutral suffixes and duplicate active inputs at identical lengths."""
    return _extract(model, tokenizer, descriptions, passive=True, **options)
