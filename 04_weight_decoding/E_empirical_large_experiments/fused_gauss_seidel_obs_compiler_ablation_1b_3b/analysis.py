"""Paired family resampling and generation diagnostics, standard library only."""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction
from statistics import mean

from runtime import CONFIG, Record, read

CONTROLS = ("base", "shallow", "cold", "global")


def lower(paired: list[int], draws: int = 10000, seed: int = 39179) -> int:
    if not paired or draws < 100 or any(type(x) is not int for x in paired):
        raise ValueError("Integer paired counts required")
    rng = random.Random(seed)
    sums = sorted(sum(rng.choices(paired, k=len(paired))) for _ in range(draws))
    return sums[(draws - 1) // 100]


def repetition(tokens: list[int]) -> Fraction:
    n = len(tokens) - 3
    if n <= 0:
        return Fraction(0)
    return Fraction(n - len({tuple(tokens[j : j + 4]) for j in range(n)}), n)


def checks(record: Record) -> bool:
    return bool(
        set(record["zero"]) == {"parallel", "single", "greedy", "four", "fused"}
        and all(x == 0 for x in record["zero"].values())
        and 0 <= record["twin"]["torch.float32"] < 1e-6
        and 0 <= record["twin"]["torch.float64"] < 1e-14
        and 0 < record["peak"] < 2_000_000_000
    )


def report(arms: Record, validation: Record, *, sealed: bool) -> Record:
    cfg = read(CONFIG)
    if set(arms) != set(cfg["arms"]):
        raise ValueError("Arm roster")
    count = 128 if sealed else 16
    base = arms["base"]
    rows: Record = {}
    correct: dict[str, list[int]] = {}
    rates: dict[str, tuple[Fraction, Fraction]] = {}
    for key, row in arms.items():
        preds, gold, forced, stops = (
            row[k] for k in ("predictions", "answers", "forced", "natural_lengths")
        )
        if (
            len(gold) != count
            or gold != base["answers"]
            or len(preds) != count
            or any(type(v) is not int or not 0 <= v < 10 for v in gold + preds)
            or len(forced) != count // 4
            or len(stops) != len(forced)
            or any(type(v) is not int or not 0 <= v <= 256 for v in stops)
            or any(
                len(seq) != 256 or any(type(v) is not int or v < 0 for v in seq)
                for seq in forced
            )
            or not 0 <= row["nll"] < math.inf
        ):
            raise ValueError("Malformed paired panel")
        correct[key] = [int(x == y) for x, y in zip(preds, gold, strict=True)]
        rates[key] = (
            mean(repetition(t) for t in forced),
            mean(repetition(t[:n]) for t, n in zip(forced, stops, strict=True)),
        )
        rows[key] = {
            "correct": sum(correct[key]),
            "predictions": {str(k): v for k, v in Counter(preds).items()},
            "ppl_ratio": math.exp(row["nll"] - base["nll"]),
            "stops": sum(n < 256 for n in stops),
        }
    for key, pair in rates.items():
        for i, name in enumerate(("forced", "natural")):
            rows[key][name + "_pp"] = float(100 * (pair[i] - rates["base"][i]))
    bounds = {}
    for ref in CONTROLS:
        diffs = [a - b for a, b in zip(correct["fused"], correct[ref], strict=True)]
        bounds[ref] = lower(
            [sum(diffs[i : i + 4]) for i in range(0, count, 4)],
            cfg["bootstrap"],
            cfg["seed"],
        )
    passed = (
        all(x > 0 for x in bounds.values())
        and all(
            a - b <= Fraction(1, 100)
            for a, b in zip(rates["fused"], rates["base"], strict=True)
        )
        and rows["fused"]["ppl_ratio"] <= 1.010
        and checks(validation)
    )
    return {
        "rows": rows,
        "lower_counts": bounds,
        "joint_gate": passed if sealed else None,
        "count": count,
    }
