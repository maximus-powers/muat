"""Paired item inference with a two-sided exact sign test."""

from __future__ import annotations

import math
import random
from typing import Any


def paired(stock: dict[str, float], edited: dict[str, float]) -> dict[str, Any]:
    if not stock or stock.keys() != edited.keys():
        raise ValueError("Unpaired item identifiers")
    if any(
        type(value) not in (int, float) or not 0 <= value <= 1
        for row in (stock, edited)
        for value in row.values()
    ):
        raise ValueError("Invalid item score")
    delta = [edited[k] - stock[k] for k in sorted(stock)]
    wins = sum(x > 0 for x in delta)
    losses = sum(x < 0 for x in delta)
    n = wins + losses
    term = total = 1
    for k in range(1, min(wins, losses) + 1):
        term = term * (n - k + 1) // k
        total += term
    rng = random.Random(41017)
    draws = sorted(
        math.fsum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(2000)
    )
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(delta) - n,
        "sign_p": min(1.0, 2 * total / (1 << n)),
        "delta": math.fsum(delta) / len(delta),
        "bootstrap_95": [draws[49], draws[1949]],
    }


def sample_items(task: str, logs: dict[str, Any]) -> dict[str, float]:
    """Use upstream item metrics and stable document identities across model arms."""
    import re

    metric = {
        "leaderboard_bbh": "acc_norm",
        "leaderboard_musr": "acc_norm",
        "mmlu_pro": "exact_match",
        "minerva_math": "exact_match",
        "ifeval": "prompt_level_strict_acc",
    }[task]
    items: dict[str, float] = {}
    for rows in logs.values():
        if not isinstance(rows, list) or not rows:
            raise ValueError("Missing sample log")
        for row in rows:
            key = row["doc_hash"]
            value = row[metric]
            if (
                not re.fullmatch("[a-f0-9]{64}", key)
                or key in items
                or type(value) not in (bool, int, float)
                or not 0 <= value <= 1
            ):
                raise ValueError("Invalid or duplicate sample")
            items[key] = float(value)
    if not items:
        raise ValueError("Empty sample vector")
    return items
