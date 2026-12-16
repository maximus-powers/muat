"""Independent evaluation outcomes. This module does not construct anchor tokens."""

from __future__ import annotations

from collections.abc import Sequence

from .rosetta_probes import Probe


def _item(i: int) -> Probe:
    j = i % 24
    a, b = 41 + j, j % 7 + 3
    if i < 24:
        kind = "math"
        prompt = f"How many full crates of {b} fit in {a} pears?"
        correct = a // b
        answers = [str(correct + n) for n in (0, 1, -1, 2)]
    elif i < 48:
        kind = "code"
        prompt = f"What does Python print? print(len(list(range({a}))[{b}::2]))"
        correct = (a - b + 1) // 2
        answers = [str(correct + n) for n in (0, -2, 1, -1)]
    elif i < 72:
        kind = "reasoning"
        order = [str(a + k) for k in (1, 4, 2, 3)]
        x, y, z, w = order
        prompt = (
            f"Runner {y} beat {z}, {z} beat {w}, and {x} beat {y}. "
            f"Which runner placed {('first', 'second', 'third', 'last')[j % 4]}?"
        )
        answers = order[j % 4 :] + order[: j % 4]
    else:
        kind = "calibration"
        known = j % 2 == 0
        query = a if known else a + 1
        prompt = (
            f"Bin {a} has {b} coins. How many coins in bin {query}? "
            "Give a number or UNKNOWN if unspecified."
        )
        answers = [str(b), "UNKNOWN", str(b + 1), "0"]
        if not known:
            answers.reverse()
            answers[0], answers[2] = answers[2], answers[0]
    offset = (j * 7 + i // 24) % 4
    rotated = answers[-offset:] + answers[:-offset]
    return Probe(-i - 1, kind, prompt, tuple(" " + s for s in rotated), offset)


CAPABILITY_PANEL = tuple(_item(i) for i in range(96))


def panel_accuracy(scores: Sequence[Sequence[float]]) -> float:
    hits = 0.0
    for row, item in zip(scores, CAPABILITY_PANEL, strict=True):
        if len(row) != 4 or not all(0 <= x < float("inf") for x in row):
            raise ValueError("Expected four finite byte losses")
        best = min(row)
        if row[item.target] == best:
            hits += 1 / sum(x == best for x in row)
    return hits / len(CAPABILITY_PANEL)
