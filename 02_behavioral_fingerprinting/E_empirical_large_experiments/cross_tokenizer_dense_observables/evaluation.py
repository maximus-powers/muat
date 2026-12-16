"""Full-sequence scoring for native language models."""

from __future__ import annotations

import copy
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from bank import Item, anchors, oracle
from runtime import BASE, DEVICE, RECEIVER, STATE, encode, model, tokenizer


def receiver() -> Any:
    m = model(RECEIVER).float()
    if (
        m.get_output_embeddings().weight.data_ptr()
        == m.get_input_embeddings().weight.data_ptr()
    ):
        m.set_output_embeddings(copy.deepcopy(m.get_output_embeddings()))
        m.config.tie_word_embeddings = False
    return m


def direction(arm: str) -> Tensor:
    factors = load_file(str(STATE / f"{arm}.safetensors"), device=DEVICE)
    l, r = factors["left"], factors["right"]
    if (
        l.size(1) != 8
        or r.size(0) != 8
        or int(torch.linalg.matrix_rank(l)) != 8
        or int(torch.linalg.matrix_rank(r)) != 8
    ):
        raise ValueError("Invalid update rank")
    return l @ r


def merge(m: Any, base: Tensor, arm: str, scale: float) -> None:
    w = m.get_output_embeddings().weight
    w.copy_(base)
    if arm != BASE:
        w.add_(direction(arm), alpha=scale)


def score(m: Any, tok: Any, items: list[Item]) -> Tensor:
    results = []
    for j in range(0, len(items), 16):
        q = encode(tok, items[j : j + 16], 4)
        x = q.ids.flatten(0, 1)
        t = x.size(1)
        active = torch.arange(t, device=DEVICE) < q.size[:, None]
        mask = torch.cat((q.mask.repeat_interleave(4, 0), active), 1)
        ids = torch.cat((q.roots.repeat_interleave(4, 0), x), 1)
        h = m.base_model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            use_cache=False,
        ).last_hidden_state
        logp = m.get_output_embeddings()(h[:, -t - 1 : -1]).float().log_softmax(-1)
        total = (
            logp.gather(-1, x.unsqueeze(-1)).squeeze(-1).masked_fill(~active, 0).sum(1)
        )
        results.append((total / q.widths.sum(1)).view(-1, 4))
    return torch.cat(results).double()


def anchor_ppl(m: Any) -> float:
    tok = tokenizer(RECEIVER)
    rows = tok(anchors(), add_special_tokens=False)["input_ids"]
    width = max(map(len, rows))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in rows], device=DEVICE)
    mask = (
        torch.arange(width, device=DEVICE)
        < torch.tensor(list(map(len, rows)), device=DEVICE)[:, None]
    )
    logits = m(input_ids=ids, attention_mask=mask, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1][mask[:, 1:]].float(), ids[:, 1:][mask[:, 1:]]
    )
    return float(loss.exp())


def kl(a: Tensor, b: Tensor) -> Tensor:
    return (a.softmax(1) * (a.log_softmax(1) - b.log_softmax(1))).sum(1)


def components(
    items: list[Item], teacher: Tensor, student: Tensor
) -> list[dict[str, Any]]:
    if (
        len(items) != len(student)
        or student.shape != teacher.shape
        or not student.isfinite().all()
    ):
        raise ValueError("Invalid scores")
    gaps = kl(teacher, student).tolist()
    rows = []
    for item, a, b, gap in zip(
        items, teacher.tolist(), student.tolist(), gaps, strict=True
    ):
        y = oracle(item)
        rows.append(
            {
                "uid": item.uid,
                "domain": item.domain,
                "answer": y,
                "teacher": a,
                "receiver": b,
                "correct": int(b.index(max(b)) == y),
                "byte_nll": -b[y],
                "forward_kl": gap,
            }
        )
    return rows


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("correct", "forward_kl", "byte_nll")
    }
