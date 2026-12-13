"""Model-side machinery for the generalist: update hooks, LoRA fits, scoring.

Updates are applied with forward hooks on the frozen base model's
`q_proj` / `k_proj` / `v_proj` linears (`y += coef * x @ dW^T`), so adapters,
protected operators, and dense merges share one code path and the base
weights are never edited until the frozen candidate is materialized.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .eval import encode_pair_preserving_response

TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj")
IGNORE_INDEX = -100


@dataclass(frozen=True)
class Term:
    """One additive update term: dense `W` (a is None) or low-rank `B @ A`."""

    b: Any
    a: Any = None
    coef: Any = 1.0


Deltas = Mapping[str, Sequence[Term]]


def target_paths(model: Any, modules: Sequence[str] = TARGET_MODULES) -> list[str]:
    n_layers = int(model.config.num_hidden_layers)
    return [
        f"model.layers.{layer}.self_attn.{m}"
        for layer in range(n_layers)
        for m in modules
    ]


class DeltaHooks:
    """Context manager adding `sum_terms coef * x @ dW^T` to target outputs."""

    def __init__(self, model: Any, deltas: Deltas | None) -> None:
        self.model = model
        self.deltas = deltas or {}
        self._handles: list[Any] = []

    @staticmethod
    def _hook(terms: Sequence[Term]) -> Any:
        def _fn(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
            x = inputs[0].float()
            add = None
            for term in terms:
                h = x if term.a is None else x @ term.a.T
                piece = term.coef * (h @ term.b.T)
                add = piece if add is None else add + piece
            return output if add is None else output + add.to(output.dtype)

        return _fn

    def __enter__(self) -> DeltaHooks:
        for path, terms in self.deltas.items():
            module = self.model.get_submodule(path)
            self._handles.append(module.register_forward_hook(self._hook(terms)))
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def lowrank_deltas(factors: Mapping[str, tuple[Any, Any]], scale: float) -> Deltas:
    """`{path: (A, B)}` LoRA factors -> hook terms with coefficient `scale`."""
    return {p: [Term(b=b, a=a, coef=float(scale))] for p, (a, b) in factors.items()}


def dense_deltas(dense: Mapping[str, Any]) -> Deltas:
    return {p: [Term(b=w)] for p, w in dense.items()}


def render_chat(tokenizer: Any, prompt: str) -> str:
    """User turn via the tokenizer's chat template, else a plain prompt line."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{prompt}\n"


def encode_examples(
    tokenizer: Any, examples: Sequence[Mapping[str, str]], *, max_seq_len: int
) -> list[dict[str, Any]]:
    """Answer-only encodings; every example keeps `> 0` supervised tokens."""
    out = []
    for ex in examples:
        enc = encode_pair_preserving_response(
            render_chat(tokenizer, ex["prompt"]),
            ex["response"],
            tokenizer,
            max_seq_len=max_seq_len,
        )
        if sum(1 for t in enc["labels"] if t != IGNORE_INDEX) <= 0:
            raise ValueError("Example lost every response token.")
        out.append(enc)
    return out


def collate(batch: Sequence[Mapping[str, Any]], pad_id: int, device: Any) -> tuple:
    import torch

    width = max(len(ex["input_ids"]) for ex in batch)
    ids = torch.full((len(batch), width), int(pad_id), dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, ex in enumerate(batch):
        n = len(ex["input_ids"])
        ids[row, :n] = torch.tensor(ex["input_ids"])
        labels[row, :n] = torch.tensor(ex["labels"])
        mask[row, :n] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def make_batches(
    encoded: Sequence[Mapping[str, Any]], *, steps: int, batch_size: int, seed: int
) -> list[list[Mapping[str, Any]]]:
    """Deterministic epoch-shuffled batches covering `steps` optimizer steps."""
    rng = random.Random(seed)
    order: list[int] = []
    batches = []
    for _ in range(steps):
        if len(order) < batch_size:
            fresh = list(range(len(encoded)))
            rng.shuffle(fresh)
            order.extend(fresh)
        batches.append([encoded[i] for i in order[:batch_size]])
        del order[:batch_size]
    return batches


def interleave_batches(per_member: Sequence[Sequence[Any]]) -> list[Any]:
    """Round-robin merge of several batch schedules (multi-task exposure)."""
    out = []
    n_steps = max(len(b) for b in per_member)
    for step in range(n_steps):
        for member in per_member:
            if step < len(member):
                out.append(member[step])
    return out


def _causal_lm_loss(logits: Any, labels: Any) -> tuple[Any, int]:
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    n_valid = int((shift_labels != IGNORE_INDEX).sum().item())
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    return loss, n_valid


def fit_lora(
    model: Any,
    batches: Sequence[Sequence[Mapping[str, Any]]],
    *,
    pad_id: int,
    rank: int,
    alpha: float,
    lr: float,
    seed: int,
    run_id: str,
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    """Train fresh LoRA factors on fixed batches; returns factors and a ledger."""
    import torch

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    factors: dict[str, tuple[Any, Any]] = {}
    params = []
    for path in target_paths(model):
        lin = model.get_submodule(path)
        a = torch.empty(rank, lin.in_features, device=device)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        a.requires_grad_(True)
        b = torch.zeros(lin.out_features, rank, device=device, requires_grad=True)
        factors[path] = (a, b)
        params.extend([a, b])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    deltas = lowrank_deltas(factors, alpha / rank)
    tokens = 0
    with DeltaHooks(model, deltas):
        for batch in batches:
            ids, labels, mask = collate(batch, pad_id, device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            loss, n_valid = _causal_lm_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            tokens += n_valid
    ledger = {
        "run_id": run_id,
        "supervised_tokens": tokens,
        "optimizer_steps": len(batches),
    }
    frozen = {p: (a.detach(), b.detach()) for p, (a, b) in factors.items()}
    return frozen, ledger


def per_example_nll(
    model: Any,
    encoded: Sequence[Mapping[str, Any]],
    deltas: Deltas | None,
    *,
    pad_id: int,
    batch_size: int = 8,
) -> list[float]:
    """Mean answer-token NLL per example under `deltas` (base when `None`)."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    out: list[float] = []
    with torch.no_grad(), DeltaHooks(model, deltas):
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            ids, labels, mask = collate(chunk, pad_id, device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = labels[:, 1:]
            valid = tgt != IGNORE_INDEX
            tok_nll = -logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            sums = (tok_nll * valid).sum(dim=1)
            counts = valid.sum(dim=1).clamp_min(1)
            out.extend((sums / counts).tolist())
    return out


def nll_scores(nlls: Sequence[float]) -> list[float]:
    """Per-item dev score `exp(-mean NLL)` in `(0, 1]`."""
    return [math.exp(-float(x)) for x in nlls]


def _kl_on_answers(student: Any, teacher: Any, labels: Any) -> Any:
    import torch.nn.functional as F

    s_logp = F.log_softmax(student[:, :-1, :].float(), dim=-1)
    t_logp = F.log_softmax(teacher[:, :-1, :].float(), dim=-1)
    valid = labels[:, 1:] != IGNORE_INDEX
    token_kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
    return token_kl[valid].mean()


def refine_combination(
    model: Any,
    *,
    members: Sequence[Mapping[str, tuple[Any, Any]]],
    init: Sequence[float],
    scale: float,
    teachers: Mapping[str, Deltas],
    examples: Mapping[str, Sequence[Mapping[str, Any]]],
    pad_id: int,
    steps: int,
    lr: float,
    seed: int,
) -> list[float]:
    """Refine the decoded bank code `c` by answer-only teacher KL on `D_fit`.

    `members[i][path] = (B_eff, A_eff)` are the protected bank operators and
    `init` is the code decoded from the behavioral target. One coefficient per
    member is shared by every path, so the result stays a single bank code.
    """
    import torch

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    paths = sorted(members[0])
    code = torch.tensor([float(c) for c in init], device=device, requires_grad=True)
    optimizer = torch.optim.Adam([code], lr=lr)
    pillars = sorted(examples)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for pillar in pillars:
            pool = examples[pillar]
            ex = pool[(step + seed) % len(pool)]
            ids, labels, mask = collate([ex], pad_id, device)
            with torch.no_grad(), DeltaHooks(model, teachers[pillar]):
                t_logits = model(input_ids=ids, attention_mask=mask).logits
            student: dict[str, list[Term]] = {p: [] for p in paths}
            for i, ops in enumerate(members):
                for path in paths:
                    b_eff, a_eff = ops[path]
                    student[path].append(
                        Term(b=b_eff, a=a_eff, coef=float(scale) * code[i])
                    )
            with DeltaHooks(model, student):
                s_logits = model(input_ids=ids, attention_mask=mask).logits
            loss = _kl_on_answers(s_logits, t_logits, labels) / len(pillars)
            loss.backward()
        optimizer.step()
    return [float(x) for x in code.detach().cpu().tolist()]


def combination_dense(
    members: Sequence[Mapping[str, tuple[Any, Any]]],
    coefs: Sequence[float],
    scale: float = 1.0,
) -> dict[str, Any]:
    """Dense `scale * sum_i c_i B_i A_i` per path for one bank code."""
    if len(members) != len(coefs) or not members:
        raise ValueError("members and coefs must match and be non-empty.")
    out: dict[str, Any] = {}
    for path in sorted(members[0]):
        acc = None
        for c, ops in zip(coefs, members, strict=True):
            if float(c) == 0.0:
                continue
            b_eff, a_eff = ops[path]
            piece = float(c) * (b_eff.float() @ a_eff.float())
            acc = piece if acc is None else acc + piece
        if acc is None:
            b_eff, a_eff = members[0][path]
            acc = (b_eff.float() @ a_eff.float()) * 0.0
        out[path] = float(scale) * acc
    return out
