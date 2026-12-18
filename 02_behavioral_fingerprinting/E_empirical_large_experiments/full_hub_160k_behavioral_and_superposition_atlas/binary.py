"""For legacy releases without safetensors, validate the complete OID set on transient storage."""

from __future__ import annotations

import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import torch

from catalog import ROOT, Row
from headers import digest
from live import snapshot


def inspect(row: Row) -> Row:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        snapshot(row, root)
        shapes: list[tuple[str, str, list[int]]] = []
        nbytes = 0
        for name in row["files"]:
            nbytes += (root / name).stat().st_size
            params = torch.load(root / name, map_location="meta", weights_only=True)
            shapes.extend((k, str(v.dtype), list(v.shape)) for k, v in params.items())
        dims = [s for _, _, s in shapes]
        return dict(
            geometry_sha256=digest(sorted(shapes)),
            tensor_count=len(shapes),
            elements=sum(math.prod(s) for s in dims),
            max_dim=max(max(s, default=1) for s in dims),
            matrix_count=sum(len(s) == 2 for s in dims),
            matrix_elements=sum(math.prod(s) for s in dims if len(s) == 2),
            ndim_max=max(map(len, dims)),
            dtypes=dict(Counter(d for _, d, _ in shapes)),
            bytes=nbytes,
            format="pytorch_weights_only",
        )


def main() -> None:
    out = ROOT / "binary_headers"
    out.mkdir(exist_ok=True)
    for path in sorted((ROOT / "pins").glob("*.json")):
        row = json.loads(path.read_text())
        if (
            row["files"][0].endswith(".bin")
            and not row["repo"].startswith(("state-spaces/mamba2", "facebook/"))
            and not (out / path.name).exists()
        ):
            print(row["repo"], flush=True)
            record = {"revision": row["revision"], "header": inspect(row)}
            (out / path.name).write_text(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
