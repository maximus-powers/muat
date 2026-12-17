"""Causal suffix likelihoods and fixed horizon greedy decoding."""

from __future__ import annotations

import math
import re
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from panel import Pair, pairs, prose
from storage import PINS, ROOT, load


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


def distinct(ids: list[int], n: int) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)


def solve(text: str, gold: int) -> int:
    match = re.search(r"(?i)\banswer\s*:\s*([+-]?\d+)\b(?![.,]\d)", text)
    return int(match is not None and int(match[1]) == gold)


@torch.no_grad()
def evaluate(model: Any, tok: Any, split: str) -> dict[str, Any]:
    rows = pairs(split)

    def score(inputs: list[tuple[str, tuple[int, ...]]]) -> list[int]:
        result: list[int] = []
        for j in range(0, len(inputs), 16):
            block = inputs[j : j + 16]
            ex = [
                (chat(tok, prompt), str(x) + " units.")
                for prompt, opts in block
                for x in opts
            ]
            idx = likelihood(model, tok, ex)[0].view(-1, 4).argmax(1).tolist()
            result.extend(opts[k] for (_, opts), k in zip(block, idx, strict=True))
        return result

    mid = score([(q.question, q.choices) for q in rows])
    final = score([(q.branch(x), q.finals) for q, x in zip(rows, mid, strict=True)])
    families: list[dict[str, Any]] = [
        {"first": [], "second": [], "solve": 0} for _ in range(48)
    ]
    for q, x, y in zip(rows, mid, final, strict=True):
        families[q.family]["first"].append(int(x == q.intermediate))
        families[q.family]["second"].append(int(y == q.final))
    subset = rows[:: len(rows) // 48]
    seeds = (
        [
            "When the last train left the rural station that evening,",
            "The museum had acquired a new collection of landscape paintings from",
            "A wind from the valley carried the smell of fresh bread through",
            "Across the lake, a narrow footpath led to an abandoned",
            "Each week the small library hosted a conversation about",
            "The first signs of spring appeared in the city when",
        ]
        if split == "validation"
        else [" ".join(t.split()[:12]) for t in prose(split)]
    )
    prompts = [chat(tok, q.problem()) for q in subset] + seeds
    tok.padding_side = "left"
    batch = tok(
        prompts, add_special_tokens=False, padding=True, return_tensors="pt"
    ).to("cuda")
    tokens = model.generate(
        **batch,
        do_sample=False,
        min_new_tokens=256,
        max_new_tokens=256,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
    )[:, -256:].tolist()
    tok.padding_side = "right"
    for i, q in enumerate(subset):
        families[i]["solve"] = solve(
            tok.decode(tokens[i], skip_special_tokens=True), q.final
        )
    return {
        "families": families,
        "repeated": [1 - distinct(t, 4) for t in tokens],
        "distinct": [distinct(t, 3) for t in tokens],
        "general": ppl(model, tok, "cal" if split == "validation" else split),
        "technical": ppl(model, tok, "cal" if split == "validation" else split, True),
    }
