"""Template-disjoint, deterministic four-choice observation and reference panels."""

from __future__ import annotations

import random
from dataclasses import asdict

from behavioral_fingerprinting.rosetta_probes import Probe

SEED = 20261215
# Each stem has its own operation. The final four in each domain are targets.
STEMS = {
    "arithmetic": (
        "What is {x} + {y}?",
        "Subtract {y} from {x}.",
        "Multiply {x} by {y}.",
        "Divide {prod} by {y}.",
        "Double {x}.",
        "What is half of {twice}?",
        "Find the square of {x}.",
        "Compute the remainder of {x} divided by {y}.",
        "Find {x} cubed.",
        "What is three times {x} plus {y}?",
        "What is the sum of {x}, {x} and {y}?",
        "Find the absolute difference between -{x} and {twice}.",
    ),
    "algebra": (
        "Solve t + {y} = {x}.",
        "Solve t - {y} = {x}.",
        "Solve {y}t = {prod}.",
        "If t/{y} = {x}, find t.",
        "Find t if t + t = {twice}.",
        "Find positive t if t squared equals {sq}.",
        "Find t if 3t + 1 = {triple1}.",
        "Solve {x} - t = {y}.",
        "If f(t) = t + 1, find f({x}).",
        "For g(t) = 2t - 1, evaluate g({x}).",
        "If t + {x} = 0, find t.",
        "What is the slope of f(t) = {x}t + {y}?",
    ),
    "time": (
        "How many minutes in {x} hours?",
        "Convert {x} weeks to days.",
        "How many months are in {x} years?",
        "Convert {x} minutes to seconds.",
        "Convert {x} days to hours.",
        "How many days in {x} fortnights?",
        "How many minutes from 1:00 to 1:{minute}?",
        "How many hours are left in a day at {x}:00 on a 24-hour clock?",
        "What day of the month is {y} days after day {x}?",
        "How many decades in {ten} years?",
        "How many minutes in {x} quarter hours?",
        "How many years in {x} centuries?",
    ),
    "geometry": (
        "A square has side {x}. Find its perimeter.",
        "What is the area of a square of side {x}?",
        "A rectangle is {x} by {y}. Find its area.",
        "Find the perimeter of a {x} by {y} rectangle.",
        "A circle has radius {x}. What is its diameter?",
        "A cube has side {x}. Find its volume.",
        "A triangle has base {twice} and height {y}. Find its area.",
        "How many sides do {x} separate triangles have in total?",
        "How many faces are on {x} separate cubes in total?",
        "How many degrees complement an angle of {x} degrees?",
        "A regular polygon has {x} sides. How many vertices?",
        "How many degrees supplement an angle of {x} degrees?",
    ),
    "counting": (
        "How many wheels on {x} bicycles?",
        "How many fingers on {x} typical human hands, counting thumbs?",
        "How many eggs in {x} dozen?",
        "How many legs on {x} healthy adult insects?",
        "How many items in {x} pairs?",
        "How many players on {x} full soccer teams on the field?",
        "How many legs on {x} adult spiders?",
        "How many letters in {x} repetitions of cat?",
        "How many cents in {x} US quarters?",
        "How many pips on {x} dice each showing four?",
        "How many cards in {x} standard decks without jokers?",
        "How many keys on {x} full 88-key pianos?",
    ),
    "sequences": (
        "Continue by one: {x}, {p1}, {p2}, ...",
        "Continue by two: {x}, {p2}, {p4}, ...",
        "Continue doubling: {x}, {twice}, {four}, ...",
        "Count down by one: {x}, {m1}, {m2}, ...",
        "What integer immediately precedes {x}?",
        "Find the next multiple of {x} after {twice}.",
        "Fill the gap in consecutive integers: {x}, ?, {p2}.",
        "Continue by tens: {x}, {p10}, ...",
        "Continue by subtracting two: {x}, {m2}, ...",
        "Continue by tripling: {x}, {triple}, ...",
        "What is the next square after {sq} in the positive squares?",
        "What integer lies halfway between {x} and {p4}?",
    ),
    "units": (
        "Convert {x} meters to centimeters.",
        "How many millimeters in {x} centimeters?",
        "Convert {x} kilograms to grams.",
        "How many meters in {x} kilometers?",
        "How many milliliters in {x} liters?",
        "How many inches in {x} feet?",
        "How many feet in {x} yards?",
        "How many grams in {x} metric tons?",
        "How many bits in {x} eight-bit bytes?",
        "How many ounces in {x} avoirdupois pounds?",
        "How many millimeters in {x} meters?",
        "How many meters are in {x} hectometers?",
    ),
    "programming": (
        "Python: len([0] * {x}) returns what?",
        "Python: {x} // {y} returns what?",
        "Python: {x} % {y} returns what?",
        "Python: {x} << 1 returns what?",
        "Python: {x} ** 2 returns what?",
        "Python: min({x}, {p2}) returns what?",
        "Python: max({x}, {p4}) returns what?",
        "Python: sum([{x}, {y}]) returns what?",
        "Python: abs(-{x}) returns what?",
        "Python: {x} >> 1 returns what?",
        "Python: len(range(1, {x})) returns what?",
        "Python: int(str({x}) + '0') returns what?",
    ),
}


def questions(domain: str, i: int) -> list[tuple[str, int]]:
    x, y = i + 8, 2 + i % 5
    right = {
        "arithmetic": [
            x + y,
            x - y,
            x * y,
            x,
            2 * x,
            x,
            x * x,
            x % y,
            x**3,
            3 * x + y,
            2 * x + y,
            3 * x,
        ],
        "algebra": [x - y, x + y, x, x * y, x, x, x, x - y, x + 1, 2 * x - 1, -x, x],
        "time": [
            60 * x,
            7 * x,
            12 * x,
            60 * x,
            24 * x,
            14 * x,
            x,
            24 - x,
            x + y,
            x,
            15 * x,
            100 * x,
        ],
        "geometry": [
            4 * x,
            x * x,
            x * y,
            2 * (x + y),
            2 * x,
            x**3,
            x * y,
            3 * x,
            6 * x,
            90 - x,
            x,
            180 - x,
        ],
        "counting": [
            2 * x,
            5 * x,
            12 * x,
            6 * x,
            2 * x,
            11 * x,
            8 * x,
            3 * x,
            25 * x,
            4 * x,
            52 * x,
            88 * x,
        ],
        "sequences": [
            x + 3,
            x + 6,
            8 * x,
            x - 3,
            x - 1,
            3 * x,
            x + 1,
            x + 20,
            x - 4,
            9 * x,
            (x + 1) ** 2,
            x + 2,
        ],
        "units": [
            100 * x,
            10 * x,
            1000 * x,
            1000 * x,
            1000 * x,
            12 * x,
            3 * x,
            1000000 * x,
            8 * x,
            16 * x,
            1000 * x,
            100 * x,
        ],
        "programming": [
            x,
            x // y,
            x % y,
            x * 2,
            x * x,
            x,
            x + 4,
            x + y,
            x,
            x // 2,
            x - 1,
            10 * x,
        ],
    }[domain]
    fields = {
        "x": x,
        "y": y,
        "prod": x * y,
        "twice": x * 2,
        "sq": x * x,
        "triple1": x * 3 + 1,
        "minute": f"{x:02d}",
        "ten": 10 * x,
        "p1": x + 1,
        "p2": x + 2,
        "p4": x + 4,
        "four": x * 4,
        "m1": x - 1,
        "m2": x - 2,
        "p10": x + 10,
        "triple": x * 3,
    }
    return [
        (stem.format(**fields), result)
        for stem, result in zip(STEMS[domain], right, strict=True)
    ]


def bank() -> list[Probe]:
    rng = random.Random(SEED)
    items = []
    for domain in STEMS:
        for j in range(12):
            key = list(range(4)) * 2
            rng.shuffle(key)
            for i in range(8):
                question, answer = questions(domain, i)[j]
                choices = [
                    answer + d
                    for d in rng.sample([-11, -5, -3, -2, -1, 1, 2, 3, 5, 11], 3)
                ]
                choices.insert(key[i], answer)
                prompt = (
                    question
                    + "\n"
                    + "  ".join(
                        f"{k}. {v}" for k, v in zip("ABCD", choices, strict=True)
                    )
                    + "\nAnswer:"
                )
                items.append(
                    Probe(len(items), domain, prompt, (" A", " B", " C", " D"), key[i])
                )
    return items


def panel(seed: int) -> list[int]:
    rng = random.Random(seed)
    domains = []
    for d in range(8):
        templates = []
        for j in range(8):
            ids = [d * 96 + j * 8 + i for i in range(8)]
            rng.shuffle(ids)
            templates.append(ids)
        domains.append(templates)
    result = []
    for instance in range(8):
        orders = [rng.sample(range(8), 8) for _ in domains]
        for j in range(8):
            for d in rng.sample(range(8), 8):
                result.append(domains[d][orders[d][j]][instance])
    return result


def specification() -> dict:
    return {
        "seed": SEED,
        "items": [asdict(p) for p in bank()],
        "target": [i for i in range(768) if i % 96 >= 64],
        "observation_orders": [panel(SEED + i) for i in range(5)],
    }
