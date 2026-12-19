"""Check the native decoder before spending the giant budget."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from catalog import ROOT
from live import collect, snapshot
from streaming import streamed


@torch.inference_mode()
def main() -> None:
    row = json.loads((ROOT / "pins/Qwen__Qwen2.5-0.5B.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        snapshot(row, path)
        original, a = collect(row, path)
        candidate, b = streamed(path, row)
        x, y = (m["causal_text_llm"] for m in (original, candidate))
        cosine = (x * y).sum(1) / (
            np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        )
        gap = max(
            abs(p - q)
            for s in a
            for u, v in zip(a[s], b[s], strict=True)
            for p, q in zip(u, v, strict=True)
        )
        record = dict(
            revision=row["revision"],
            items=len(x),
            minimum_cosine=float(cosine.min()),
            max_token_error=gap,
        )
        print(record)
        if record["minimum_cosine"] < 0.995 or gap > 0.5:
            raise ValueError("stream parity")
        (ROOT / "parity.json").write_text(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
