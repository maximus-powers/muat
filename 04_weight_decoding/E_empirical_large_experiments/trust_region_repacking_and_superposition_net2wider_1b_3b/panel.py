"""Paired numerical tasks and disjoint prose sources."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

_active: Callable[[], bool] | None = None


def authorized() -> bool:
    return _active is not None and _active()


def guard(split: str) -> None:
    if split == "heldout" and not authorized():
        raise PermissionError("Sealed")


@dataclass(frozen=True)
class Pair:
    family: int
    question: str
    intermediate: int
    second: str
    final: int
    expression: str
    choices: tuple[int, ...]
    finals: tuple[int, ...]

    def branch(self, n: int) -> str:
        return f"{self.question} Use {n} as the starting count for this step. {self.second}"

    def problem(self) -> str:
        return f"{self.question} Then use that result. {self.second} Show the calculation and finish with Answer: followed by the final integer."

    def reasoning(self, n: int) -> str:
        return f"First, {self.expression} = {self.intermediate}. Next, {self.second.split('.')[0].lower()} to get {n}. Answer: {n}"


def options(rng: random.Random, x: int) -> tuple[int, ...]:
    values = [x, x + 1, x - 1, x + rng.choice([-5, 5, 10])]
    rng.shuffle(values)
    return tuple(values)


def pairs(split: str) -> list[Pair]:
    guard(split)
    slots = {
        "probe": range(2),
        "fit": range(2, 6),
        "validation": range(6, 12),
        "heldout": range(12, 22),
    }[split]
    out = []
    for family in range(48):
        op, j = divmod(family, 6)
        noun = ["maps", "tickets", "prints", "tiles", "cards", "books"][j]
        for slot in slots:
            rng = random.Random(8791 * family + slot)
            a = 150 + (slot * 13 % 22) * 3 + rng.randrange(3)
            b = rng.randint(11, 22)
            text, x = [
                (f"Add {b} to {a}", a + b),
                (f"Subtract {b} from {a}", a - b),
                (f"Double {a} and add {b}", 2 * a + b),
                (f"Take {b} away from twice {a}", 2 * a - b),
                (f"Halve {2 * a} and add {b}", a + b),
                (f"Add three lots of {b} to {a}", a + 3 * b),
                (f"Add {b} to {a} and double the sum", 2 * (a + b)),
                (f"Double the difference of {a} and {b}", 2 * (a - b)),
            ][op]
            c = rng.randint(3, 9)
            second, y = [
                (f"Add {c} more.", x + c),
                (f"Remove {c}.", x - c),
                ("Double the count.", 2 * x),
                (f"Add two groups of {c}.", x + 2 * c),
                (f"Double the count and remove {c}.", 2 * x - c),
                (f"Remove two groups of {c}.", x - 2 * c),
            ][j]
            out.append(
                Pair(
                    family,
                    f"Find the number of {noun}. {text}.",
                    x,
                    second + " How many remain?",
                    y,
                    [
                        f"{a} + {b}",
                        f"{a} - {b}",
                        f"2 * {a} + {b}",
                        f"2 * {a} - {b}",
                        f"{2 * a} / 2 + {b}",
                        f"{a} + 3 * {b}",
                        f"2 * ({a} + {b})",
                        f"2 * ({a} - {b})",
                    ][op],
                    options(rng, x),
                    options(rng, y),
                )
            )
    return out


# Each text is a rotation of sentences from one authored passage. Compare
# circular word windows on source fragments without constructing reserved rows.
SOURCES = {
    "cov": (
        "The gardener watched a robin crossing the lawn. Sunlight filtered through the leaves of an old apple tree. A neighbor stopped at the low wall to talk about rain. By noon the soil was warm enough for planting. Two children brought their empty baskets down the lane. Everyone stayed outside until the bells rang for supper.",
        "The processor fills a buffer before starting each transfer. A separate counter tracks the remaining bytes. Sampling the clock at regular intervals limits timing noise. The driver publishes a completion record after each batch. A checksum identifies damaged records during transport. The reader reports any gap in sequence numbers.",
    ),
    "cal": (
        "We took the ferry from the south shore just after dawn. My aunt had packed bread and oranges for the crossing. Gulls followed us past a row of fishing boats. Beyond the harbor the sea turned a deep shade of green. An hour later we could see the houses on the island. Several passengers stood up to look for familiar faces.",
        "A glass lens focuses incoming light onto the sensor. The aperture controls how much radiation reaches each pixel. Cooling the detector lowers the background current. Calibration frames reveal small differences in sensitivity. The software subtracts a dark frame from every image. Spatial averaging reduces noise at the expense of fine detail.",
    ),
}

# Join only after reservation. Every fragment has a source-specific word.
# Its longest common-vocabulary prefix plus the longest suffix is below 8.
FRAGMENTS = (
    (
        "Beneath the balcony",
        "we spotted a lantern",
        "beside the kitchen window.",
        "Later that afternoon",
        "my brother returned",
        "with our missing suitcase.",
        "The innkeeper chuckled",
        "as we thanked him",
        "for his generous welcome.",
        "We wandered upstairs",
        "and unpacked quietly",
        "before heading downtown.",
    ),
    (
        "The voltage regulator",
        "stabilizes the power supply",
        "under variable loads.",
        "An internal comparator",
        "detects changes in output",
        "relative to a reference.",
        "Negative feedback then",
        "adjusts the conduction",
        "of a series transistor.",
        "This arrangement limits",
        "unwanted fluctuations",
        "during normal operation.",
    ),
)


def windows(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple((words * 2)[i : i + 8]) for i in range(len(words))}


def prose(split: str, technical: bool = False) -> list[str]:
    guard(split)
    if split == "heldout":
        parts = FRAGMENTS[int(technical)]
        sentences = [" ".join(parts[i : i + 3]) for i in range(0, 12, 3)]
        return [
            " ".join(sentences[i] for i in order)
            for order in (
                (0, 1, 2, 3),
                (1, 2, 3, 0),
                (2, 3, 0, 1),
                (3, 0, 1, 2),
                (0, 2, 1, 3),
                (1, 3, 0, 2),
            )
        ]
    sentences = SOURCES[split][int(technical)].removesuffix(".").split(". ")
    return [
        ". ".join(sentences[i:] + sentences[:i]) + "." for i in range(len(sentences))
    ]


def project(ratio: Callable[[float], float]) -> float:
    if ratio(1.0) <= 1.007:
        return 1.0
    lo, hi = 0.0, 1.0
    if ratio(lo) > 1.007:
        raise ValueError("No safe origin")
    for _ in range(10):
        mid = (lo + hi) / 2
        if ratio(mid) <= 1.007:
            lo = mid
        else:
            hi = mid
    return lo
