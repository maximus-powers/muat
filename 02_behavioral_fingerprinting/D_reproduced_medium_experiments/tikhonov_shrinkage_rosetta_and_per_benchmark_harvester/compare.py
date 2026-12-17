"""Paired identification with a fixed 128-row alignment prefix."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from behavioral_fingerprinting.tikhonov_rosetta import LowRankTikhonovRosettaChart
from behavioral_fingerprinting.wild_10k_atlas_cartographer import benchmark, identify

Row = dict[str, Any]
BRIDGE = 128
RANK = 16
TAU = 0.001


def compare(data: Row) -> Row:
    results = benchmark(data)
    views = data["views"]
    panel = data["panel"]["active"]
    pairs = {}
    for left, right in combinations(sorted(views), 2):
        x, y = [
            np.asarray(views[name]["contrast"], dtype=float)[:, panel]
            for name in (left, right)
        ]
        chart = LowRankTikhonovRosettaChart.fit(
            x[:BRIDGE], y[:BRIDGE], rank=RANK, tau=TAU
        )
        scores = chart.similarity(x[BRIDGE:], y[BRIDGE:])
        pairs[left + "-" + right] = identify(scores)
    results["tikhonov"] = {
        "pairs": pairs,
        "recall": float(np.mean([v["hits"] for v in pairs.values()])),
    }
    return results


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    source = json.loads(Path(sys.argv[1]).read_bytes())
    result = compare(source)
    print({k: round(v["recall"] * 384) for k, v in result.items()})
