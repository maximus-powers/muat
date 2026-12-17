"""Open arithmetic forms with one planted intermediate error per trace."""

from dataclasses import dataclass
from random import Random
from typing import Any


@dataclass(frozen=True)
class Probe:
    family: int
    prefix: str
    reasoning: str
    suffix: str
    correct: int


def forms(first: int, count: int, *, clean: bool = False) -> list[Probe]:
    out = []
    for family in range(first, first + count):
        rng = Random(3407 + family)
        for item in range(4):
            a = rng.randrange(10, 30)
            b = family + 2
            c = rng.randrange(2, 8)
            d = rng.randrange(1, 10)
            sign = 1 if family % 2 else -1
            u = a + sign * b
            v = u * c
            w = v + d
            error = 1 if item % 2 else -1
            shown = v if clean else v + error
            problem = f"Compute ({a}{'+' if sign == 1 else '-'}{b})*{c}+{d}. "
            steps = [
                ("", "First operation?", "parentheses", "multiply"),
                (f"First get {u}. ", "Product?", str(v), str(v + error)),
                (
                    f"First get {u}. Product is {shown}. ",
                    "Next action?",
                    "redo product",
                    "accept product",
                ),
                (
                    f"First get {u}. Product is {v + error}. Recheck it. ",
                    "Final answer?",
                    str(w),
                    str(w + error),
                ),
            ]
            for chain, q, good, bad in steps:
                y = rng.randrange(2)
                left, right = (good, bad) if y == 0 else (bad, good)
                out.append(
                    Probe(
                        family,
                        problem + "<think>",
                        chain,
                        f"</think> {q} A: {left} B: {right}. Answer:",
                        1 - y if clean and q == "Next action?" else y,
                    )
                )
    return out


def prose(split: str) -> list[str]:
    if split == "fit":
        return [
            "The gardener carried a folded map through the gate and followed a narrow path past the orchard. The leaves were still wet from the rain.",
            "A stack of blue envelopes sat beside the clock. By the time the bell rang, the clerk had sorted every letter into a separate drawer.",
            "The conductor lifted her hand. A single note rose from the orchestra and slowly faded into the quiet hall.",
            "By dawn the river had fallen, leaving a fine line of sand across the steps of the old stone bridge.",
        ]
    if split == "validation":
        return [
            "A visitor left a scarf in the empty carriage. The driver hung it near the window where anyone passing could see it.",
            "We watched the clouds from the porch until the light began to fade. Then we went inside to finish our supper.",
            "The baker set the trays on a wooden rack to cool. A small crowd gathered outside the shop before it opened.",
            "Each summer the children returned to the same cottage and looked for the marks they had made on the door.",
        ]
    raise ValueError("unknown open split")


def encode(tok: Any, probes: list[Probe], filler: bool = False) -> list[list[int]]:
    def tokens(s: str) -> list[int]:
        return list(tok.encode(s, add_special_tokens=False))

    dot = tokens(".")
    assert len(dot) == 1
    out = []
    for p in probes:
        chain = tokens(p.reasoning)
        ids = (
            tokens(p.prefix)
            + (dot * len(chain) if filler else chain)
            + tokens(p.suffix)
        )
        if not filler and tok.decode(ids) != p.prefix + p.reasoning + p.suffix:
            raise ValueError("prompt mismatch")
        out.append(ids)
    return out
