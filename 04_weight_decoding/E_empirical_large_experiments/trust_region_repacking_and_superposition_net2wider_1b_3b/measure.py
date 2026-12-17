"""Training likelihoods and calibration perplexity."""

from __future__ import annotations

import math
from typing import Any

import torch
from panel import Pair, pairs, prose
from storage import PINS, ROOT, load
from torch import Tensor
from torch.nn import functional as F


def chat(tok: Any, text: str) -> str:
    return str(
        tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def likelihood(
    model: Any, tok: Any, examples: list[tuple[str, str]]
) -> tuple[Tensor, Tensor, int]:
    prefixes = [tok.encode(a, add_special_tokens=False) for a, b in examples]
    targets = [tok.encode(b, add_special_tokens=False) for a, b in examples]
    joined = [a + b for a, b in zip(prefixes, targets, strict=True)]
    n = max(map(len, joined))
    ids = torch.tensor(
        [a + [tok.pad_token_id] * (n - len(a)) for a in joined], device="cuda"
    )
    rows = [i for i, b in enumerate(targets) for _ in b]
    cols = [
        j for a, b in zip(prefixes, joined, strict=True) for j in range(len(a), len(b))
    ]
    irow = torch.tensor(rows, device="cuda")
    icol = torch.tensor(cols, device="cuda")
    hidden = model.model(ids, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[irow, icol - 1]).float()
    losses = F.cross_entropy(logits, ids[irow, icol], reduction="none")
    nll = torch.zeros(len(joined), device="cuda").scatter_add(0, irow, losses)
    size = torch.tensor([len(b.encode()) for a, b in examples], device="cuda")
    return (
        -nll / size,
        nll / torch.tensor(list(map(len, targets)), device="cuda"),
        ids.numel(),
    )


def training_rows(tok: Any, rows: list[Pair]) -> list[tuple[str, str]]:
    return [(chat(tok, q.problem()), q.reasoning(y)) for q in rows for y in q.finals]


@torch.no_grad()
def consensus() -> Tensor:
    teachers = []
    for repo in list(PINS)[1:]:
        model, tok = load(repo)
        rows = pairs("fit")
        scores = torch.cat(
            [
                likelihood(model, tok, training_rows(tok, rows[i : i + 4]))[0]
                for i in range(0, len(rows), 4)
            ]
        ).view(-1, 4)
        teachers.append((scores * 80).softmax(1))
        print(
            repo,
            "fit top1",
            sum(
                q.finals[i] == q.final
                for q, i in zip(rows, scores.argmax(1).tolist(), strict=True)
            ),
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    bank = torch.stack(teachers)
    torch.save(bank.cpu(), ROOT / "fits/consensus.pt")
    return bank.mean(0)


@torch.no_grad()
def ppl(model: Any, tok: Any, split: str, technical: bool = False) -> float:
    texts = prose(split, technical)
    batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        "cuda"
    )
    labels = batch.input_ids[:, 1:].masked_fill(batch.attention_mask[:, 1:] == 0, -100)
    logits = model(**batch, use_cache=False).logits[:, :-1]
    return math.exp(
        float(F.cross_entropy(logits.float().flatten(0, 1), labels.flatten()))
    )
