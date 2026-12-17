"""Compare complete token windows and mean-pooled sentence embeddings on CPU."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from .replay import read

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache
def encoders() -> tuple[Any, Any, list[Any]]:
    models = read(Path(__file__).with_name("models.json"))
    tokenizers = read(Path(__file__).with_name("tokenizers.json"))
    distinct = {
        row["tokenizer_sha256"]: models[name] for name, row in tokenizers.items()
    }
    return (
        AutoTokenizer.from_pretrained(ENCODER, revision=REVISION),
        AutoModel.from_pretrained(ENCODER, revision=REVISION).eval(),
        [
            AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
            for m in distinct.values()
        ],
    )


@torch.inference_mode()
def vectors(texts: list[str]) -> torch.Tensor:
    tok, model, _ = encoders()
    blocks = []
    for start in range(0, len(texts), 32):
        batch = tok(
            texts[start : start + 32],
            padding=True,
            truncation=True,
            max_length=256,
            stride=32,
            return_overflowing_tokens=True,
            return_tensors="pt",
        )
        batch.pop("overflow_to_sample_mapping")
        mask = batch["attention_mask"].unsqueeze(-1)
        hidden = model(**batch).last_hidden_state
        blocks.append(
            torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
        )
    return torch.cat(blocks)


def windows(tok: Any, texts: list[str]) -> set[tuple[int, ...]]:
    # Every shared 11-13 token span also contains a shared 10-token span.
    return {
        tuple(ids[i : i + 10])
        for ids in tok(texts, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - 9)
    }


def audit(left: list[str], right: list[str]) -> dict[str, Any]:
    _, _, tokenizers = encoders()
    hits = 0
    for tok in tokenizers:
        bank = windows(tok, left)
        for i in range(0, len(right), 128):
            hits += len(bank & windows(tok, right[i : i + 128]))
    a = vectors(left)
    maximum = float((a @ vectors(sorted(right, key=len)).T).max())
    if not -1 <= maximum <= 1.00001:
        raise ValueError("Invalid semantic cosine")
    return {
        "encoder": ENCODER,
        "revision": REVISION,
        "dense_max_sim": maximum,
        "token_overlap_count": hits,
        "tokenizers": len(tokenizers),
    }
