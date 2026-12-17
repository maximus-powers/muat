"""Only open panels are constructed here."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from itertools import combinations
from typing import Any

Banks = dict[str, list[str]]


def questions(start: int, n: int) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for i in range(start, start + n):
        a, b = 11 + i, 2 + (7 * i + 3) % 19
        op, value = ("+", a + b) if (i // 2) % 2 == 0 else ("*", a * b)
        texts.append(f"Last digit of {a} {op} {b} =")
        labels.append(value % 10)
    return texts, labels


def opened() -> Banks:
    return {
        "P_fit": questions(0, 24)[0],
        "P_select": questions(30, 16)[0],
        "G_cov": [
            "Clear skies allow heat to escape quickly after sunset.",
            "During spring the baker planted herbs outside the kitchen door.",
            "An old bridge spans the river below the town.",
            "Clay vessels cool slowly on shelves lined with straw.",
            "The musicians kept time by listening to a single drum.",
            "Small silver fish move together in the shallows.",
        ],
        "G_cal": [
            "A library card gives readers access to books in every branch.",
            "The thick wool blanket dried in the afternoon breeze.",
            "When the station opened, passengers formed a queue beside the window.",
            "Some seeds remain dormant until conditions favor growth.",
            "Several families share the cost of maintaining the road.",
            "A careful map records the changing course of a stream.",
        ],
    }


def audit(banks: Banks) -> dict[str, Any]:
    from behavioral_fingerprinting.decontamination import (
        BENCHMARK_FORMATS,
        scan_overlap,
    )

    groups = [{s.strip().casefold() for s in rows} for rows in banks.values()]
    if any(a & b for a, b in combinations(groups, 2)) or any(
        len(g) != len(v) for g, v in zip(groups, banks.values(), strict=True)
    ):
        raise ValueError("Duplicate prompt")
    check = scan_overlap(banks, BENCHMARK_FORMATS)
    if not check.passed:
        raise ValueError(check)
    return {
        "overlap": asdict(check),
        "ids": {
            k: [hashlib.sha256(s.encode()).hexdigest() for s in rows]
            for k, rows in banks.items()
        },
    }
