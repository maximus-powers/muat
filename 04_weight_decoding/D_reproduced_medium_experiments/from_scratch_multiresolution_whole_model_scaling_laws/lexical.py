"""Measure the lexical sketch of a fixed print across nested token budgets."""

from __future__ import annotations

import hashlib
import json
import resource
from pathlib import Path

import torch
from safetensors import safe_open
from weight_decoding.omnimodal_hypernetwork import StreamingProbeSketchAccumulator

ROOT = Path("/out")
BUDGETS = (256, 4096, 65536, 262144, 1048576)


def audit() -> None:
    # A lexical observation is one isolated token ID. There are no benchmark strings.
    file = ROOT / "models/dense-16/model.safetensors"
    with file.open("rb") as f:
        checkpoint = hashlib.file_digest(f, "sha256").hexdigest()
    with safe_open(file, framework="pt", device="cpu") as src:
        embedding = src.get_tensor("model.embed_tokens.weight")
        readout = src.get_tensor("lm_head.weight")
    n, d = embedding.shape
    if (n, d) != (152064, 1024):
        raise ValueError("Expected fixed vocabulary and width")
    sketch = StreamingProbeSketchAccumulator(d, 1, 1)
    seen = torch.zeros(n, dtype=torch.bool)
    g = torch.Generator().manual_seed(51)
    rows = []
    progress = 0
    for limit in BUDGETS:
        while progress < limit:
            size = min(limit - progress, 2048)
            ids = torch.randint(0, n, (size,), generator=g)
            x = embedding[ids].float()
            aligned = (x * readout[ids].float()).sum(1)
            sketch.update("full_vocab_lexical", x, aligned.view(-1, 1, 1))
            seen[ids] = True
            progress += size
        gram = sketch.gram
        rows.append(
            dict(
                tokens=progress,
                distinct=int(seen.sum()),
                participation_ratio=float(gram.trace().square() / gram.square().sum()),
                sketch_bytes=sum(
                    t.numel() * t.element_size() for t in (sketch.gram, sketch.cross)
                ),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    print(rows)
    (ROOT / "lexical.json").write_text(
        json.dumps(
            dict(checkpoint=checkpoint, rows=rows), sort_keys=True, allow_nan=False
        )
    )


if __name__ == "__main__":
    audit()
