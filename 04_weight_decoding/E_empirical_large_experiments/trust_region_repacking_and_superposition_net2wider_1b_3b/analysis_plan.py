"""Fixed evaluation and paired family resampling."""

import random
from math import isfinite
from statistics import fmean
from typing import Any

ARMS = (
    "Base",
    "Untrusted-Repack-24L",
    "TrustRegion-Repack-24L",
    "Superposition-Net2Wider",
    "Uniform-Net2Wider",
    "LowestLoad-Net2Wider",
    "ColdZero-Widening",
)

Record = dict[str, Any]


def summary(data: Record, selected: str | None = None) -> Record:
    n = 10 if selected else 6
    if set(data) != set(ARMS):
        raise ValueError("Arms")
    metrics = {}
    vectors: dict[str, dict[str, list[float]]] = {}
    for name in ARMS:
        row = data[name]
        fam = row["families"]
        if len(fam) != 48 or any(
            len(f["first"]) != n
            or len(f["second"]) != n
            or any(
                type(v) is not int or v not in (0, 1)
                for v in [*f["first"], *f["second"], f["solve"]]
            )
            for f in fam
        ):
            raise ValueError("Families")
        for key in ("repeated", "distinct"):
            if len(row[key]) != 54 or not all(0 <= x <= 1 for x in row[key]):
                raise ValueError(key)
        for key in ("general", "technical"):
            if not isfinite(row[key]) or row[key] < 1:
                raise ValueError(key)
        vec = {
            "accuracy": [fmean(f["first"] + f["second"]) for f in fam],
            "final": [fmean(f["second"]) for f in fam],
            "solve": [f["solve"] for f in fam],
        }
        vectors[name] = vec
        ratio = row["general"] / data[ARMS[0]]["general"]
        repeat = fmean(row["repeated"])
        drift = repeat - fmean(data[ARMS[0]]["repeated"])
        if not selected and name in ARMS[2:] and ratio > 1.007:
            raise ValueError("Projection")
        metrics[name] = {k: fmean(v) for k, v in vec.items()} | {
            "single": fmean(x for f in fam for x in f["first"]),
            "both": sum(
                a * b for f in fam for a, b in zip(f["first"], f["second"], strict=True)
            ),
            "general_ratio": ratio,
            "technical_ratio": row["technical"] / data[ARMS[0]]["technical"],
            "repeat": repeat,
            "repeat_drift": drift,
            "distinct_trigram": fmean(row["distinct"]),
            "gate": ratio <= 1.01 and drift <= 0.010,
        }
    chosen = selected or max(
        ARMS[2:], key=lambda k: (metrics[k]["accuracy"], metrics[k]["solve"])
    )
    if chosen not in ARMS[2:]:
        raise ValueError("Selection")
    comparisons = {}
    for label, a, b, key in [
        ("A", 2, 0, "accuracy"),
        ("B.cold", 3, 6, "accuracy"),
        ("B.low", 3, 5, "accuracy"),
        ("C.solve", ARMS.index(chosen), 0, "solve"),
        ("C.final", ARMS.index(chosen), 0, "final"),
    ]:
        effect = [
            x - y
            for x, y in zip(vectors[ARMS[a]][key], vectors[ARMS[b]][key], strict=True)
        ]
        rng = random.Random(34881)
        draws = sorted(sum(rng.choices(effect, k=48)) / 48 for _ in range(10000))
        comparisons[label] = {
            "difference": fmean(effect),
            "interval95": [draws[249], draws[9749]],
            "lower99": draws[99],
            "passes": draws[99] > 0 and metrics[ARMS[a]]["gate"],
        }
    return {
        "selected": chosen,
        "arms": metrics,
        "paired": comparisons,
        "pairs": 48 * n,
        "items": 96 * n,
        "split": "heldout" if selected else "validation",
    }
