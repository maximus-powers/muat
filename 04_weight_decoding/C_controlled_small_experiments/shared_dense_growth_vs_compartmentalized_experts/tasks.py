"""Eight operations of a five-bit register."""

from dataclasses import dataclass
import torch
from torch import Tensor

OPS = "rotate invert reverse increment decrement toggle swap double".split()
UNITS = "node host server process device thread module client".split()
NAMES = "alpha beta gamma delta sigma rho pi tau".split()
FIELDS = "input output address status data index flag mode".split()
WORDS = OPS + UNITS + NAMES + FIELDS + "must then register keep logs on".split()
VOCAB = WORDS + list(map(str, range(32)))


def apply(op: int, x: int) -> int:
    return (
        (2 * x + (x >> 4)) % 32,
        x ^ 31,
        int(f"{x:05b}"[::-1], 2),
        (x + 1) % 32,
        (x - 1) % 32,
        x ^ 1,
        (x & ~3) | ((x & 1) << 1) | ((x & 2) >> 1),
        2 * x % 32,
    )[op]


def edges(split: int) -> list[tuple[int, int]]:
    """(outer, inner), balanced by cyclic difference."""
    return [
        ((b + delta) % 8, b)
        for delta in ((0, 1, 3, 6), (2, 7), (4, 5))[split]
        for b in range(8)
    ]


@dataclass
class Panel:
    x: Tensor
    y: Tensor
    groups: list[str]


def panel(
    pairs: list[tuple[int, int]],
    singles: range,
    contexts: range,
    fields: range,
    *,
    probe: bool = False,
) -> Panel:
    rows: list[list[int]] = []
    labels: list[int] = []
    groups: list[str] = []

    def add(context: int, phrase: str, value: int, answer: int, group: str) -> None:
        sentence = f"{UNITS[context % 8]} {NAMES[context // 8]} {phrase} {value}"
        rows.append([VOCAB.index(w) for w in sentence.split()])
        labels.append(answer)
        groups.append(group)

    for op, word in enumerate(OPS):
        for i in singles:
            x = (13 * i + op) % 32
            for j in contexts:
                add(
                    j,
                    f"must {word} then keep register",
                    x,
                    apply(op, x),
                    f"primitive/{op}",
                )
        for h in fields:
            for x in range(32):
                add(
                    (x + op * 3 + h) % 64,
                    f"logs {word} on {FIELDS[(h + op) % 8]} register",
                    x,
                    x,
                    f"background/{h}",
                )
    if not probe:
        for a, b in pairs:
            for x in range(32):
                add(
                    (x + 3 * a + 7 * b) % 64,
                    f"must {OPS[b]} then {OPS[a]} register",
                    x,
                    apply(a, apply(b, x)),
                    f"composition/{a}/{b}",
                )
    return Panel(torch.tensor(rows), torch.tensor(labels), groups)


def development() -> tuple[Panel, Panel, Panel]:
    return (
        panel(edges(0), range(24), range(8), range(4)),
        panel([], range(24), range(8, 10), range(4, 5), probe=True),
        panel(edges(1), range(24, 28), range(8), range(5, 6)),
    )
