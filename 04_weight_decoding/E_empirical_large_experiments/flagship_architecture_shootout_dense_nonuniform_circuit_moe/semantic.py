"""Max cosine over all overlapping, attention-mask pooled MiniLM windows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import normalize

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def vectors(texts: list[str], model: Any, tok: Any) -> tuple[Tensor, Tensor]:
    parts, indices = [], []
    for offset in range(0, len(texts), 64):
        batch = tok(
            texts[offset : offset + 64],
            padding=True,
            truncation=True,
            max_length=256,
            stride=32,
            return_overflowing_tokens=True,
            return_tensors="pt",
        )
        indices.append(offset + batch.pop("overflow_to_sample_mapping"))
        batch = batch.to(model.device)
        mask = batch.attention_mask.unsqueeze(-1)
        parts.append(
            normalize((model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1))
        )
    return torch.cat(parts), torch.cat(indices).to(model.device)


@torch.inference_mode()
def encode(root: Path) -> None:
    from transformers import AutoModel, AutoTokenizer

    model = (
        AutoModel.from_pretrained(ENCODER, revision=REVISION, trust_remote_code=False)
        .eval()
        .cuda()
    )
    tok = AutoTokenizer.from_pretrained(
        ENCODER, revision=REVISION, trust_remote_code=False
    )  # type: ignore[no-untyped-call]
    raw = (root / "texts.json").read_bytes()
    data = json.loads(raw)
    benchmark, _ = vectors(data["benchmark"], model, tok)
    candidates, mapping = vectors(data["candidates"], model, tok)
    scores = torch.full((len(data["candidates"]),), -1.0, device="cuda")
    for chunk in benchmark.split(2048):  # type: ignore[no-untyped-call]
        scores.scatter_reduce_(0, mapping, (candidates @ chunk.T).amax(1), "amax")
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite similarity")
    normalized, indices = vectors(data["instances"], model, tok)
    torch.save(
        (
            normalized.cpu(),
            indices.cpu(),
            scores.cpu(),
            hashlib.sha256(raw).hexdigest(),
        ),
        root / "encoded.pt",
    )
    print(benchmark.shape, normalized.shape, scores.shape, float(scores.max()))


if __name__ == "__main__":
    encode(Path("/cache/stage1"))
