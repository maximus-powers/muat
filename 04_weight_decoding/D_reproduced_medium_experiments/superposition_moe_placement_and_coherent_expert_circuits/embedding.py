"""Maximum cosine over all overlapping 256-token windows."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoModel, AutoTokenizer

from assets import CACHE, checkpoint
from pools import digest, encode


@torch.inference_mode()
def embed(texts: list[str]) -> tuple[NDArray[Any], NDArray[Any]]:
    key = digest(encode(texts))
    cache = CACHE / f"embeddings-{key}.npz"
    if cache.exists():
        arrays = np.load(cache)
        return arrays["features"], arrays["offsets"]
    root = checkpoint("encoder")
    tok = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
    model = AutoModel.from_pretrained(root, trust_remote_code=False).eval()
    tokens = tok(
        texts, add_special_tokens=False, return_attention_mask=False, verbose=False
    )["input_ids"]
    chunks: list[list[int]] = []
    offsets = []
    for row in tokens:
        offsets.append(len(chunks))
        for start in range(0, len(row), 222):
            chunks.append(
                tok.build_inputs_with_special_tokens(row[start : start + 254])
            )
            if start + 254 >= len(row):
                break
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    result = np.empty((len(chunks), 384), dtype=np.float32)
    for i in range(0, len(order), 32):
        ids = order[i : i + 32]
        batch = tok.pad({"input_ids": [chunks[j] for j in ids]}, return_tensors="pt")
        mask = batch.attention_mask.unsqueeze(-1)
        vectors = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
        result[ids] = torch.nn.functional.normalize(vectors).numpy()
    np.savez(cache, features=result, offsets=offsets)
    return result, np.asarray(offsets)


if __name__ == "__main__":
    import json

    pools = json.loads((CACHE / "pools.json").read_bytes())
    print(embed([row for bank in pools.values() for row in bank])[0].shape)
