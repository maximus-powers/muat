"""Pinned, teacher-forced emissions. Each continuation uses a fixed prompt prefix."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import ANCHORS, Query

PINS: dict[str, list[str]] = {
    "coder": ["Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b"],
    "math": ["Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"],
    "broad": ["HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"],
    "tiny": [
        "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "59f6f375b26bde864a6ca194a9a3044570490064",
    ],
    "base": ["Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"],
    "small": ["HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"],
    "compact": ["Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"],
    "low": ["EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"],
    "middle": ["EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"],
    "high": ["EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"],
    "billion": ["EleutherAI/pythia-1b", "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"],
    "large": ["EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"],
}
SEALED = ("billion", "large")
OPEN = tuple(k for k in PINS if k not in SEALED)
STATE = Path("/vol/refinement_state/cross_family_llm_synthesis")
LOCK = STATE.parent / "unseal_claims/cross_family_llm_synthesis.lock"


def load(name: str, *, claimed: bool = False) -> tuple[Any, Any]:
    if name in SEALED and not (claimed and LOCK.is_file()):
        raise PermissionError("Sealed scale")
    repo, revision = PINS[name]
    tok = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        repo,
        revision=revision,
        trust_remote_code=False,
        local_files_only=name not in SEALED,
    )
    net = (
        AutoModelForCausalLM.from_pretrained(
            repo,
            revision=revision,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            local_files_only=name not in SEALED,
        )
        .to("cuda")  # type: ignore[arg-type]
        .eval()
    )
    net.requires_grad_(False)
    return tok, net


def blocks(net: Any) -> list[nn.Linear]:
    if net.config.model_type == "gpt_neox":
        return [layer.mlp.dense_4h_to_h for layer in net.gpt_neox.layers[-2:]] + [
            net.embed_out
        ]
    if net.lm_head.weight is net.model.embed_tokens.weight:
        net.config.tie_word_embeddings = False
        net.lm_head.weight = nn.Parameter(
            net.lm_head.weight.detach().clone(), requires_grad=False
        )
    return [layer.mlp.down_proj for layer in net.model.layers[-2:]] + [net.lm_head]


class Batch(NamedTuple):
    ids: Tensor
    row: Tensor
    pos: Tensor
    labels: Tensor
    lengths: Tensor
    order: Tensor


def batches(tok: Any, queries: list[Query] | None, size: int = 32) -> list[Batch]:
    pairs = (
        [(q.prompt, c) for q in queries for c in q.choices]
        if queries is not None
        else [tuple(s.split(" ", 1)) for s in ANCHORS]
    )
    data = []
    for idx, (p, c) in enumerate(pairs):
        if queries is None:
            c = " " + c
        prefix = tok.encode(p, add_special_tokens=False)
        suffix = tok.encode(c, add_special_tokens=False)
        if tok.__class__.__name__.startswith("Llama"):
            # SentencePiece adds a space at the start of an independent sequence.
            suffix = tok.encode("X" + c, add_special_tokens=False)[
                len(tok.encode("X", add_special_tokens=False)) :
            ]
        if tok.decode(prefix + suffix, clean_up_tokenization_spaces=False) != p + c:
            raise ValueError(("token boundary", p, c, tok.decode(prefix + suffix)))
        data.append((prefix + suffix, len(prefix), len(c.encode()), idx))
    data.sort(key=lambda x: len(x[0]))
    result = []

    def tensor(xs: list[int]) -> Tensor:
        return torch.tensor(xs, device="cuda")

    for start in range(0, len(data), size):
        group = data[start : start + size]
        width = max(len(x[0]) for x in group) - 1
        ids = torch.tensor(
            [x[:-1] + [0] * (width - len(x) + 1) for x, _, _, _ in group], device="cuda"
        )
        rows = [i for i, (x, k, _, _) in enumerate(group) for _ in x[k:]]
        result.append(
            Batch(
                ids,
                tensor(rows),
                tensor([j - 1 for x, k, _, _ in group for j in range(k, len(x))]),
                tensor([v for x, k, _, _ in group for v in x[k:]]),
                tensor([l for _, _, l, _ in group]),
                tensor([i for _, _, _, i in group]),
            )
        )
    return result


def totals(net: Any, h: Tensor, b: Batch) -> Tensor:
    logits = net.get_output_embeddings()(h[b.row, b.pos])
    values = -nn.functional.cross_entropy(logits.float(), b.labels, reduction="none")
    if torch.is_inference_mode_enabled():
        # Each token occupies a distinct position. Reduce rows in fixed order
        # during single-use scoring, avoiding concurrent additions to one cell.
        matrix = values.new_zeros(b.ids.shape)
        matrix[b.row, b.pos] = values
        return matrix.sum(1)
    return values.new_zeros(len(b.ids)).scatter_add_(0, b.row, values)


def hidden(net: Any, b: Batch) -> Tensor:
    return net.base_model(b.ids, use_cache=False).last_hidden_state  # type: ignore[no-any-return]


@torch.no_grad()
def emit(net: Any, panel: list[Batch]) -> Tensor:
    scores = [totals(net, hidden(net, b), b) for b in panel]
    order = torch.cat([b.order for b in panel]).argsort()
    total = torch.cat(scores)[order].double()
    lengths = torch.cat([b.lengths for b in panel])[order]
    return torch.stack([total, total / lengths]).reshape(2, -1, 4).cpu()


@torch.no_grad()
def anchor_nll(net: Any, panel: list[Batch]) -> float:
    return -sum(float(totals(net, hidden(net, b), b).sum()) for b in panel) / sum(
        len(b.labels) for b in panel
    )


@torch.no_grad()
def merge(net: Any, coder: Any, math: Any, ties: bool) -> None:
    for p, left, right in zip(
        net.parameters(), coder.parameters(), math.parameters(), strict=True
    ):
        if p.shape != left.shape or p.shape != right.shape:
            raise ValueError("incompatible backbone")
        ref = p.float()
        if not ties:
            p.copy_((ref + left.float() + right.float()) / 3)
            continue
        deltas = torch.stack([left.float() - ref, right.float() - ref])
        for d in deltas:
            flat = d.abs().flatten()
            cutoff = flat.kthvalue(max(1, int(0.8 * flat.numel()))).values
            d.masked_fill_(d.abs() < cutoff, 0)
        agrees = deltas.sign() == deltas.sum(0).sign()
        p.copy_(ref + (deltas * agrees).sum(0) / agrees.sum(0).clamp_min(1))
