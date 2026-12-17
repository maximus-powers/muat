"""Extract the fit panel once. Only the selected anchor union reaches new encoders."""

from __future__ import annotations

from typing import Any

import numpy as np
from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    Matrix,
    MultiChartRosettaFingerprinter,
)
from models import CONFIG, encode
from scenes import Pair, pairs, render


def deltas(matrix: Matrix) -> Matrix:
    return matrix[1::2] - matrix[::2]


def collect(split: str, bank: list[Pair]) -> dict[str, Any]:
    scenes = [render(c) for pair in bank for c in pair]
    if (
        len({s.text for s in scenes}) != len(scenes)
        or len({len(s.text) for s in scenes}) != 1
    ):
        raise ValueError("text collision or length drift")
    if any(
        np.max(abs(s.image.mean((0, 1)) - 128))
        or abs(float(np.mean(s.audio**2)) - 0.01) > 1e-7
        for s in scenes
    ):
        raise ValueError("surface drift")
    rows = [r for r in CONFIG["roster"] if r["split"] == split]
    representations = {}
    surface = {}
    receipts = {}
    for row in rows:
        view = row["view"]
        representations[view], receipts[view] = encode(row, scenes)
        surface[view] = np.asarray([s.surface(view) for s in scenes])
    return {
        "representations": representations,
        "surface": surface,
        "receipts": receipts,
    }


def open_data() -> dict[str, Any]:
    n = CONFIG["pairs"]["fit"]
    bank = pairs(n + CONFIG["pairs"]["validation"], CONFIG["seed"])
    fit = collect("fit", bank[:n])
    k = CONFIG["anchors"]
    active = MultiChartRosettaFingerprinter(k).select(
        [deltas(x) for x in fit["representations"].values()]
    )
    passive = np.random.default_rng(CONFIG["seed"]).choice(n, k, replace=False).tolist()
    panel = {
        "active": active,
        "passive": passive,
        "union": sorted(set(active + passive)),
    }
    validation = collect("validation", [bank[i] for i in panel["union"]] + bank[n:])
    return {"panel": panel, "fit": fit, "validation": validation}
