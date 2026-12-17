"""Causal scoring, without answer letters or tokenizer-dependent averaging."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from panel import OPEN, Question, generate
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = Path("/vol/refinement_state/elastic_dense_expansion_and_repacking_1b_8b")
os.environ["HF_HOME"] = str(ROOT / "hf")
PINS: dict[str, str] = json.loads((HERE / "pins.json").read_text())
BASE = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
NAMES = list(PINS)


def load(name: str) -> tuple[Any, Any]:
    rev = PINS[name]
    if not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(
        name,
        revision=rev,
        trust_remote_code=False,
        local_files_only=True,
        cache_dir=ROOT / "hf/hub",
    )
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=rev,
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
        cache_dir=ROOT / "hf/hub",
    )
    for sample in (" 023 units", " 111 units"):
        prefix = tok.encode("Answer:", add_special_tokens=False)
        suffix = tok.encode(
            sample.removeprefix(" ") if name.startswith("TinyLlama/") else sample,
            add_special_tokens=False,
        )
        if tok.decode(prefix + suffix) != tok.decode(prefix) + sample:
            raise ValueError("Continuation boundary")
    return model.eval().requires_grad_(False), tok


def batch(tok: Any, strings: list[str]) -> tuple[Tensor, Tensor]:
    ids = tok(strings, add_special_tokens=False)["input_ids"]
    lengths = torch.tensor(list(map(len, ids)), device="cuda")
    width = max(map(len, ids))
    return torch.tensor(
        [row + [0] * (width - len(row)) for row in ids], device="cuda"
    ), lengths


def continuation(
    model: Any, tok: Any, rows: list[Question], orbit: bool = False
) -> Tensor:
    prefixes = [("Work carefully. " if orbit else "") + r.prompt for r in rows]
    ids, n = batch(
        tok,
        [
            format_probe_for_tokenizer(tok, p) if "Instruct" in tok.name_or_path else p
            for p in prefixes
        ],
    )
    suffixes = [a for r in rows for a in r.options]
    # SentencePiece may insert its own leading space. Verify the boundary
    # on decoded token sequences before accepting any scores.
    ans, m = batch(
        tok,
        [a.removeprefix(" ") for a in suffixes]
        if tok.name_or_path.startswith("TinyLlama/")
        else suffixes,
    )
    ids = ids.repeat_interleave(4, 0)
    n = n.repeat_interleave(4)
    index = n[:, None] + torch.arange(ans.size(1), device="cuda")
    x = torch.nn.functional.pad(ids, (0, ans.size(1))).scatter_(1, index, ans)
    h = model.model(x, use_cache=False).last_hidden_state
    points = h[torch.arange(len(h), device="cuda")[:, None], index - 1]
    logits = model.lm_head(points).float()
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), ans.flatten(), reduction="none"
    ).reshape_as(ans)
    scale = torch.tensor([len(a.encode()) for a in suffixes], device="cuda")
    return (-(loss * (index - n[:, None] < m[:, None])).sum(1) / scale).reshape(-1, 4)


@torch.no_grad()
def score(model: Any, tok: Any, rows: list[Question], orbit: bool = False) -> Tensor:
    return torch.cat(
        [
            continuation(model, tok, rows[i : i + 24], orbit).cpu()
            for i in range(0, len(rows), 24)
        ]
    )


def capture(j: int) -> None:
    model, tok = load(NAMES[j])
    for split in OPEN:
        rows = generate(split)
        raw = score(model, tok, rows)
        orbit = score(model, tok, rows, True)
        torch.save(torch.stack((raw, orbit)), ROOT / f"{j}.{split}.pt")
        print(
            NAMES[j],
            split,
            float(
                (raw.argmax(1) == torch.tensor([r.gold for r in rows])).float().mean()
            ),
            flush=True,
        )


if __name__ == "__main__":
    import sys

    for j in sys.argv[1:]:
        capture(int(j))
