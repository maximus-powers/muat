"""Produce predeclared conditioning contrasts from fit-only behavioral coordinates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("/out")


def condition() -> None:
    report = json.loads((ROOT / "atlas.json").read_bytes())
    zfile = Path("/atlas/donor_coordinates.npz")
    digest = hashlib.sha256(zfile.read_bytes()).hexdigest()
    if digest != "62aa6d4e80cdfa8bfda3d3a965257090630754a1f57d2445e3070306ad446b3e":
        raise ValueError("Unexpected fit vectors")
    targets = {k: f"qwen/qwen2.5-{k}-7b-instruct" for k in ["coder", "math"]}
    rows = {}
    with np.load(zfile, allow_pickle=False) as vectors:
        for key in sorted(report["candidates"]):
            if report["candidates"][key]["chart"] == "causal_text_llm":
                vector = vectors[key + "|causal_text_llm"]
                if vector.shape != (33408,):
                    raise ValueError("Unexpected chart width")
                rows[key] = np.array(
                    [part.mean() for part in np.array_split(vector, 128)]
                )
    x = np.stack(list(rows.values()))
    scale = np.sqrt((x * x).mean(axis=0)).clip(1e-8)
    code = rows[targets["coder"]] / scale
    math = rows[targets["math"]] / scale
    data = {
        "code": code,
        "math": math,
        "pareto": (code + math) / 2,
        "mean": x.mean(axis=0) / scale,
    }
    record = dict(
        source=digest,
        targets=targets,
        fit=sorted(rows),
        vectors={k: v.tolist() for k, v in data.items()},
    )
    (ROOT / "conditioning.json").write_text(
        json.dumps(record, sort_keys=True, allow_nan=False)
    )
    print(len(rows), [(k, float(np.linalg.norm(v))) for k, v in data.items()])


if __name__ == "__main__":
    condition()
