"""Pinned local model loading and UTF-8 aligned observations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import transformers as hf
from behavioral_fingerprinting import TreeScores, score_tree
from torch import Tensor

from bank import Item, digest

ROOT = Path(__file__).resolve().parent
STATE = Path("/vol/refinement_state/cross_tokenizer_dense_observables")
ROSTER: dict[str, str] = json.loads((ROOT / "roster.json").read_text())
TEACHER, *OTHERS, RECEIVER = ROSTER
CHOICE = "four_choice_byte_nll"
LEX = "shared_utf8_lexicon_clr"
TREE = "prefix_shared_continuation_tree"
SPAN = "utf8_span_boundary_trajectory"
COMBO = "combined_65536"
SMALL = "combined_4096"
SHUFFLE = "shuffled_donor_observables"
BASE = "unmodified_receiver"
ARMS = (CHOICE, LEX, TREE, SPAN, SMALL, COMBO, SHUFFLE, BASE)
DEVICE = "cuda"


def tokenizer(name: str) -> Any:
    auto: Any = hf.AutoTokenizer
    return auto.from_pretrained(
        name, revision=ROSTER[name], trust_remote_code=False, local_files_only=True
    )


def model(name: str) -> Any:
    auto: Any = hf.AutoModelForCausalLM
    return auto.from_pretrained(
        name,
        revision=ROSTER[name],
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map=DEVICE,
    ).eval()


def lexicon() -> None:
    if (ROOT / "dev_freeze_manifest.json").exists():
        raise FileExistsError("Development is frozen")
    maps = {}
    for name in ROSTER:
        tok = tokenizer(name)
        ids = tok.encode("Answer:", add_special_tokens=False)
        table = {}
        for i in sorted(set(tok.get_vocab().values()) - set(tok.all_special_ids)):
            s = tok.decode(ids + [i], clean_up_tokenization_spaces=False)
            if (
                s.startswith("Answer:")
                and len(s) > 7
                and "\ufffd" not in s
                and tok.encode(s, add_special_tokens=False) == ids + [i]
            ):
                table[s[7:]] = i
        maps[name] = table
    common = set.intersection(*(set(m) for m in maps.values()))
    words = sorted(
        (s for s in common if not any(ord(c) in (8211, 8212, 8722) for c in s)),
        key=digest,
    )[:4096]
    if len(words) != 4096:
        raise ValueError("Insufficient exact shared tokens")
    data = {
        "total": len(common),
        "strings": words,
        "ids": {n: [m[w] for w in words] for n, m in maps.items()},
    }
    (ROOT / "lexicon.json").write_text(json.dumps(data, ensure_ascii=True) + "\n")


def panel(name: str) -> Tensor:
    return torch.tensor(
        json.loads((ROOT / "lexicon.json").read_text())["ids"][name], device=DEVICE
    )


@dataclass
class Batch:
    roots: Tensor
    mask: Tensor
    ids: Tensor
    size: Tensor
    cuts: Tensor
    widths: Tensor


def encode(tok: Any, items: list[Item], b: int) -> Batch:
    prompts = [i.prompt for i in items]
    pairs = [(i.prompt, c) for i in items for c in i.choices[:b]]
    parts = [s.rsplit(" ", 1)[0] for _, s in pairs]
    texts = (
        prompts
        + [p + s for p, s in pairs]
        + [p + c for (p, _), c in zip(pairs, parts, strict=True)]
    )
    rows = tok(texts, add_special_tokens=False)["input_ids"]
    roots = rows[: len(items)]
    leaves = []
    cuts = []
    widths = []
    for j, ((_, s), part) in enumerate(zip(pairs, parts, strict=True)):
        prefix = roots[j // b]
        full = rows[len(items) + j]
        mid = rows[len(items) + len(pairs) + j]
        if not (
            full[: len(prefix)] == prefix
            and full[: len(mid)] == mid
            and len(prefix) < len(mid) < len(full)
        ):
            raise ValueError(f"Unstable UTF-8 boundary for {s!r}")
        leaves.append(full[len(prefix) :])
        cuts.append(len(mid) - len(prefix))
        widths.append([len(part.encode()), len(s.encode()) - len(part.encode())])
    if tok.bos_token_id is not None:
        roots = [[tok.bos_token_id, *p] for p in roots]
    length = max(map(len, roots))
    width = max(map(len, leaves))

    def ten(x: Any) -> Tensor:
        return torch.tensor(x, device=DEVICE, dtype=torch.long)

    return Batch(
        ten([[0] * (length - len(p)) + p for p in roots]),
        ten([[0] * (length - len(p)) + [1] * len(p) for p in roots]),
        ten([p + [0] * (width - len(p)) for p in leaves]).view(len(items), b, width),
        ten(list(map(len, leaves))),
        ten(cuts),
        ten(widths),
    )


def center(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def observe(batch: Batch, lex: Tensor, s: TreeScores) -> dict[str, Tensor]:
    r, b, t = batch.ids.shape
    first = torch.arange(t, device=DEVICE) < batch.cuts[:, None]
    total = s.logp
    partial = (s.token_logp * first).sum(1)
    trajectory = torch.stack((partial, total - partial), 1) / batch.widths
    scores = (total / batch.widths.sum(1)).view(r, b)
    return {
        CHOICE: scores[:, :4],
        LEX: center(s.next_logits[:, lex].float()),
        TREE: scores,
        SPAN: trajectory.view(r, -1),
    }


def forward(m: Any, batch: Batch) -> TreeScores:
    return score_tree(m, batch.roots, batch.ids, batch.mask, batch.size)


if __name__ == "__main__":
    lexicon()
