"""Executable first tasks and injective, branch-dependent follow-ups."""

from __future__ import annotations

import itertools
import random
import sqlite3
from dataclasses import dataclass

DOMAINS = ("Python", "SQL", "Math", "Clinical", "Logic")
PIPES = ((4, 0), (1, 2), (0, 2), (3, 4), (2, 1))
OPEN = {"probe": 2, "fit": 6, "validation": 6}
SIZE = dict(OPEN, heldout=15)
STEMS = (
    "Compute this example",
    "Solve this case",
    "Find the result",
    "Determine the answer",
)
ENDINGS = ("Value:", "The result is", "Answer:", "Final value:")
RULES = (
    (
        "x+y",
        "x-y",
        "x*2+y",
        "x+2*y",
        "max(x,y)+y",
        "x//2+y",
        "sum(range(x,x+2))+y",
        "x+(y%3)",
    ),
    (
        "SELECT x+y",
        "SELECT x-y",
        "SELECT MAX(x,y)",
        "SELECT 2*x-y",
        "SELECT x+ABS(y-5)",
        "SELECT (x+y)/2",
        "SELECT x%20+y+10",
        "SELECT x+y*y",
    ),
    (
        "x plus y",
        "x minus y",
        "twice x minus y",
        "x plus the square of y",
        "the average of x and x+2*y",
        "the remainder of x divided by 13 plus 20",
        "the next odd integer strictly above x",
        "three times x less y",
    ),
    (
        "Ward census x. Admissions y. Ending census",
        "Total beds x. Empty beds y. Occupied beds",
        "Morning visits x. Twice y afternoon visits. Total visits",
        "Clinic has x appointment slots. Two groups of y cancel. Remaining bookings",
        "There are x pairs of specimens plus y single specimens. Total samples",
        "Each of two units has x beds and y occupied beds. Total free beds",
        "Screened x people. Of these y were recalled and one was lost separately. Cleared count",
        "There are x day cases, y night cases and y+1 late cases. Total cases",
    ),
    (
        "A=x. B is y above A. Find B",
        "A=x. B trails A by y. Find B",
        "A=x. B is twice A. C is y below B. Find C",
        "A=x. B is y above A. C is y above B. Find C",
        "A=x. B is y below A. C is one below B. Find C",
        "A=x. B is twice A. C is y above B. Find C",
        "A=x. B is A plus one. C is B plus y. Find C",
        "A=x. B is y below A. C is twice B. Find C",
    ),
)


def execute(d: int, k: int, x: int, y: int) -> tuple[str, int]:
    rule = RULES[d][k]
    if d == 0:
        # Expressions are fixed module literals, never generated model text.
        return f"Python: x={x}; y={y}; print({rule})", int(eval(rule, {"x": x, "y": y}))
    if d == 1:
        query = rule.replace("x", str(x)).replace("y", str(y))
        db = sqlite3.connect(":memory:")
        try:
            return "SQLite: " + query, int(db.execute(query).fetchone()[0])
        finally:
            db.close()
    answers = (
        (
            x + y,
            x - y,
            2 * x - y,
            x + y * y,
            x + y,
            x % 13 + 20,
            x + 1 + x % 2,
            3 * x - y,
        ),
        (
            x + y,
            x - y,
            x + 2 * y,
            x - 2 * y,
            2 * x + y,
            2 * (x - y),
            x - y - 1,
            x + 2 * y + 1,
        ),
        (
            x + y,
            x - y,
            2 * x - y,
            x + 2 * y,
            x - y - 1,
            2 * x + y,
            x + y + 1,
            2 * (x - y),
        ),
    )
    return f"{DOMAINS[d]}: x={x}, y={y}. {rule}", answers[d - 2][k]


@dataclass(frozen=True)
class Question:
    prompt: str
    options: tuple[str, ...]
    gold: int
    family: int
    item: int
    branch: int
    domain: int


def authorized() -> bool:
    import os
    from pathlib import Path

    task = os.environ.get("MODAL_TASK_ID")
    lock = Path(
        "/vol/refinement_state/unseal_claims/elastic_dense_expansion_and_repacking_1b_8b.lock"
    )
    return bool(task and lock.is_file() and lock.read_text() == task)


def generate(split: str, *, claimed: bool = False) -> list[Question]:
    if split not in OPEN and not (claimed and split == "heldout" and authorized()):
        raise PermissionError("Sealed split")
    s = list(SIZE).index(split)
    rows = []
    for f in range(80):
        d, k = divmod(f % 40, 8)
        first, second = PIPES[d] if f >= 40 else (d, -1)
        rng = random.Random(9101 + f)
        # Allocate each input pair to just one split for this family.
        pool = list(itertools.product(range(21, 39), range(2, 10)))
        random.Random(733).shuffle(pool)
        index = sum(list(SIZE.values())[:s])
        for i in range(SIZE[split]):
            x, y = pool[index + i]
            prompt, z = execute(first, k, x, y)
            salt = 10000 * s + 100 * f + i
            context = f"{STEMS[s]} #{salt}. "

            def choices(values: list[int]) -> tuple[str, ...]:
                return tuple(f" {v:03d} units" for v in values)

            states = [
                z,
                *rng.sample([n for n in range(z - 7, z + 8) if n != z and n > 0], 3),
            ]
            rng.shuffle(states)
            rows.append(
                Question(
                    context + prompt + ". " + ENDINGS[s],
                    choices(states),
                    states.index(z),
                    f,
                    i,
                    -1,
                    first,
                )
            )
            if second < 0:
                continue
            # Vary the second operator by family. Reject non-injective cases.
            op = (0, 1, 2, 3, 4, 6, 7, 5)[k]
            if second == 2 and op in (5, 6):
                op = k % 4
            if second == 1 and op in (2, 5, 6):
                op = (0, 1, 3)[(op - 2) % 3]
            if second == 0 and op in (4, 5):
                op = 2
            args = [execute(second, op, n, y) for n in states]
            values = [ans for _, ans in args]
            if len(set(values)) != 4 or min(values) < 0:
                args = [execute(second, 0, n, y) for n in states]
                values = [ans for _, ans in args]
            rng.shuffle(values)
            for b, (task, answer) in enumerate(args):
                rows.append(
                    Question(
                        context
                        + f"Previous value {states[b]:03d}. "
                        + task
                        + ". "
                        + ENDINGS[s],
                        choices(values),
                        values.index(answer),
                        f,
                        i,
                        b,
                        second,
                    )
                )
    assert all(
        len(set(q.options)) == 4 and len({len(a.encode()) for a in q.options}) == 1
        for q in rows
    )
    assert len({q.prompt for q in rows}) == len(rows)
    return rows


def prose(split: str, technical: bool, *, claimed: bool = False) -> list[str]:
    if split not in OPEN and not (claimed and split == "heldout" and authorized()):
        raise PermissionError
    s = list(SIZE).index(split)
    locations = [
        "meadow",
        "river",
        "harbor",
        "market",
        "cafe",
        "bridge",
        "forest",
        "station",
        "farm",
        "bakery",
        "garden",
        "square",
        "library",
        "kitchen",
        "trail",
        "orchard",
    ]
    subjects = [
        "friends",
        "neighbors",
        "children",
        "travelers",
        "musicians",
        "teachers",
        "visitors",
        "families",
        "students",
        "cousins",
        "guests",
        "painters",
        "singers",
        "workers",
        "hikers",
        "gardeners",
    ]
    templates = (
        "The {people} stopped by the {place} before lunch. They stayed for a while and talked about the weather.",
        "Near the {place}, the {people} were walking home when the rain finally stopped. The sky was clear again.",
        "After a quiet morning at the {place}, the {people} packed their bags and took the long way home.",
        "On Saturday the {people} met beside the {place} to plan a trip. By evening everyone had agreed on a date.",
    )
    negative = (
        '"""Return the sorted {place} records for {people}. Preserve the original order for matching timestamps."""',
        "-- The {place} table stores a row for each visit. Join on the primary key of the {people} relation.",
        "Clinical record from the {place} clinic. The {people} reported no new symptoms during the follow-up visit.",
        "In the {place} survey, the sample mean for {people} converges in probability as the number of observations grows.",
    )
    return (
        [
            (negative[(i + j) % 4] if technical else templates[s]).format(
                place=p, people=g
            )
            for i, p in enumerate(locations)
            for j, g in enumerate(subjects)
            if (i + 2 * j) % 4 in (s, (s + 1) % 4)
        ]
        if not technical
        else [
            negative[(i + j + s) % 4].format(place=p, people=g)
            for i, p in enumerate(locations)
            for j, g in enumerate(subjects)
            if j < 8
        ]
    )
