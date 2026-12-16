"""Assign opaque keys before generating any prompt or running an oracle."""

from __future__ import annotations

import hashlib
import itertools
import sqlite3
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import torch
from behavioral_algebra import build_hashed_split_spec

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parents[2] / ".local_agent_state"
STATE = LOCAL / "refinement_state" / ROOT.name
CLAIM = STATE.parent / "unseal_claims" / (ROOT.name + ".lock")
DOMAINS = ("python", "sqlite", "math", "logic")
COUNTS = {"screen": 16, "probe": 32, "val": 48, "heldout": 64}
Key = tuple[str, int]
ANCHORS = [
    a + " " + b
    for a in (
        "The library lends books and maps.",
        "The garden opens at sunrise.",
        "Rain fell across the valley.",
        "The museum displays local pottery.",
        "The ferry serves three islands.",
        "A new path follows the stream.",
        "The town keeps a public archive.",
        "A volunteer checks the weather station.",
    )
    for b in (
        "A sign describes the area.",
        "The newspaper ran a short report.",
        "Visitors often take photographs.",
        "A guide explains the history.",
        "The staff keep daily notes.",
        "Local families visit each spring.",
        "An old map shows the location.",
        "The council meets on Friday.",
    )
]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def keys(name: str) -> list[Key]:
    if name == "fit":
        return [(d, i) for d in DOMAINS for i in range(200, 328)]
    start = sum(list(COUNTS.values())[: list(COUNTS).index(name)])
    return [
        (d, i)
        for d in DOMAINS
        for i in sorted(range(160), key=lambda j: digest(f"circuits/{d}/{j}"))[
            start : start + COUNTS[name]
        ]
    ]


def commitments() -> dict[str, list[str]]:
    groups = {s: [digest(f"{d}/{i}") for d, i in keys(s)] for s in (*COUNTS, "fit")}

    def rows(s: str) -> torch.Tensor:
        return torch.tensor(
            [list(bytes.fromhex(x)) for x in groups[s]], dtype=torch.uint8
        )

    build_hashed_split_spec(
        groups["probe"],
        groups["fit"],
        groups["val"],
        groups["heldout"],
        rows("probe"),
        rows("fit"),
        rows("val"),
        rows("heldout"),
    )
    all_ids: list[str] = list(itertools.chain.from_iterable(groups.values()))
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("split collision")
    return groups


def terms(i: int) -> tuple[int, int, int]:
    return i + 3, (i * 13 + 7) % 29 + 1, (i * 17 + 5) % 19 + 1


@cache
def public_keys() -> frozenset[Key]:
    return frozenset(
        key for split in ("screen", "probe", "val", "fit") for key in keys(split)
    )


def require_access(key: Key) -> None:
    if key not in public_keys() and not CLAIM.is_file():
        raise PermissionError("Stage 2 remains sealed")


def prompt(key: Key) -> str:
    require_access(key)
    d, i = key
    a, b, c = terms(i)
    lines = {
        "python": f"Python output: print(sum(range({a}, {a + b}, {c})) % 4)",
        "sqlite": f"SQLite result: SELECT ({a} * {b} + {c}) % 4;",
        "math": f"For f(x) = {a}x^2 + {b}x + {c}, find f'(3) modulo 4.",
        "logic": f"Count satisfying Boolean assignments modulo 4: ({a}x + {b}y + {c}z) mod 5 = 0.",
    }
    return lines[d] + "\nAnswer with one digit (0, 1, 2, 3): "


def oracle(key: Key) -> int:
    require_access(key)
    if key in keys("fit"):
        raise PermissionError("Unlabeled fit pool")
    d, i = key
    a, b, c = terms(i)
    if d == "python":
        return sum(range(a, a + b, c)) % 4
    if d == "sqlite":
        with sqlite3.connect(":memory:") as db:
            return int(db.execute("SELECT (? * ? + ?) % 4", (a, b, c)).fetchone()[0])
    if d == "math":
        return (6 * a + b) % 4
    if d == "logic":
        return (
            sum(
                (a * x + b * y + c * z) % 5 == 0
                for x, y, z in itertools.product(range(2), repeat=3)
            )
            % 4
        )
    raise ValueError(d)


def stream(name: str) -> Iterator[str]:
    if name not in ("fit", "screen", "probe", "val"):
        raise PermissionError(name)
    for key in keys(name):
        yield prompt(key)


def development() -> list[str]:
    if CLAIM.exists():
        raise PermissionError("Already claimed")
    rows = [p for name in ("fit", "screen", "probe", "val") for p in stream(name)]
    if len(set(rows + ANCHORS)) != len(rows) + 64:
        raise ValueError("duplicate prompt")
    return rows


# Original passages fixed independently of all model outputs. Only ANCHORS
# enters design() and router(). Each technical subject contributes eight texts.
GENERAL = [
    "At low tide the fishing boats leaned against the stone quay. Crabs moved in the shallow water beneath their hulls.",
    "A thin crust formed on the loaf as it cooled. By supper the smell of rye had spread through the house.",
    "The tailor pinned a ribbon along the hem. She left enough cloth for the child to grow another inch.",
    "Snow settles first on the shaded side of the ridge. The south slope can stay bare well into winter.",
    "The last train brought the evening papers from the capital. Porters carried the bundles straight to the waiting carts.",
    "A robin nested in the rafters of the shed. The children watched from the doorway until the young birds flew.",
    "In the dry season the herd moves toward the coast. There the sea mist supplies enough moisture for grass to grow.",
    "A bassoon introduced the melody in a low register. The strings repeated it quietly as the curtain rose.",
    "The roof was thatched with reeds cut in late autumn. Thick layers of stems carried rain away from the walls.",
    "By noon the peaches were soft enough to bruise. The pickers lined their baskets with folded cloth.",
    "The old mill stood empty for a generation. A family of weavers eventually rented the upper floor.",
    "Warm water loosened the label on the jar. A patch of glue remained where the paper had been.",
    "Most of the island's seabirds breed on steep cliffs. The narrow ledges offer some protection from foxes.",
    "Coffee arrived in sacks marked with the name of the estate. The roaster opened each one to inspect the beans.",
    "A ceiling of low cloud hid the peaks. Now and then a shaft of light reached the pasture below.",
    "The actor spent the afternoon rehearsing a brief entrance. On opening night the audience greeted her with a cheer.",
    "Fresh clay takes the imprint of a leaf in fine detail. Firing the tile preserves even the small veins.",
    "In early summer the pond is alive with dragonflies. Their empty larval skins cling to the rushes.",
    "The narrow lanes were once too crowded for carriages. Merchants used handcarts to bring in flour and salt.",
    "Strong winds carried dust as far as the harbor. Sailors found a fine red film on the decks at dawn.",
    "The shepherd recognized each ewe by the pattern on its face. Visitors could hardly tell them apart.",
    "The bride wore her grandmother's lace veil. Its edges had turned the color of tea with age.",
    "A loose board rattled whenever a wagon crossed the bridge. The sound could be heard from the inn.",
    "New shoots appeared on the vine after the frost. By August they had covered the wooden fence again.",
    "The scent of wood smoke lingered in the empty cabin. Someone had stacked fresh logs beside the hearth.",
    "The first divers wore heavy copper helmets. Air reached them through a hose from the surface.",
    "The portrait hung above the fireplace for decades. Cleaning revealed a small dog asleep beside the sitter.",
    "On market days the square filled with striped awnings. A fruit seller kept the same corner every week.",
    "The calf stayed close to its mother in the tall grass. At dusk they joined the rest of the herd.",
    "The envelope bore a faded stamp and no return address. Inside lay a photograph of two sisters on a beach.",
    "Several generations shared the long brick house. Each household had a separate kitchen facing the courtyard.",
    "The dunes shift inland during winter storms. Marram grass slows their advance by trapping sand around its roots.",
]
TECHNICAL = [
    "Modular arithmetic groups integers by their remainders. On a clock, hours separated by a full turn occupy the same position.",
    "A quadratic polynomial has a graph shaped like a parabola. Its derivative is a linear function that describes the slope at each point.",
    "The sum of a finite arithmetic progression depends on its length and its endpoints. Pairing opposite ends gives equal totals.",
    "A prime number has exactly two positive divisors. This convention excludes one and makes prime factorization unique up to order.",
    "A continuous function on a closed bounded interval attains its maximum. Removing an endpoint can leave the same upper bound without a point that reaches it.",
    "The range of a function consists of the values it actually takes. A larger set of possible outputs is often specified when the function is defined.",
    "A matrix can represent a rotation of the plane. Multiplying its columns by the coordinates of a vector and adding the results gives the rotated vector.",
    "The notation f(x) names the value of a function at a particular input. Different inputs may have the same image under the function.",
    "Binary search maintains a range of possible positions in a sorted sequence. Each comparison discards roughly half of the remaining positions.",
    "Python represents an integer range by its start, stop and step. Iterating over the range produces values without first storing the entire sequence.",
    "A stable sorting algorithm preserves the relative order of records with equal keys. This property matters when an earlier sort established a secondary order.",
    "In breadth first search a queue holds vertices waiting to be explored. The algorithm visits nearer vertices before it reaches more distant ones.",
    "A running sum stores the total of the values seen so far. A streaming algorithm can update that total as each new observation arrives.",
    "The output of a hash function has a fixed range. Distinct inputs can therefore produce the same result even when the function is deterministic.",
    "Merge sort divides a list into smaller lists and sorts them recursively. The merge step compares the first remaining element of each sorted list.",
    "Dynamic programming stores solutions to overlapping subproblems. Later steps reuse these values in place of repeating the same computation.",
    "A relational database organizes records into tables. A primary key distinguishes each row even when several rows share the same descriptive fields.",
    "In SQL the SELECT clause describes the columns of a query result. The order of the rows is unspecified unless a sorting rule is supplied.",
    "SQLite stores an ordinary database in a single file. A separate journal can preserve information needed to recover from an interrupted transaction.",
    "An index lets the database locate a small range of keys without scanning every row. Maintaining it adds work to insertions and updates.",
    "A foreign key links a value in one table to a record in another. The constraint can prevent an order from referring to a missing customer.",
    "The SQL aggregate function COUNT treats missing values differently depending on its argument. Counting rows includes records whose individual fields are null.",
    "A join combines records according to a condition on their fields. Repeated matches can make the result larger than either input table.",
    "A database transaction groups related changes into a single unit. A rollback discards changes that have yet to be committed.",
    "A Boolean variable can take either of two truth values. An assignment gives one such value to each variable in a formula.",
    "A satisfying assignment makes the entire formula true. Several assignments may satisfy the same constraint even when they disagree on individual variables.",
    "A truth table lists the output of a logical expression for every possible input. Adding one independent Boolean variable doubles the number of rows.",
    "A conjunction is true only when both of its parts are true. A disjunction in classical logic also allows just one part to be true.",
    "A logical implication rules out the case in which its premise is true and its conclusion is false. A false premise leaves the conclusion unrestricted.",
    "Negating a universal statement produces an existential claim. A single counterexample is sufficient to establish that the original statement is false.",
    "A parity constraint restricts the sum of binary variables modulo two. Changing one bit reverses the parity of the assignment.",
    "Two formulas are logically equivalent when they agree under every assignment. Their written forms can differ substantially even when their truth tables coincide.",
]


def prose_panels() -> dict[str, list[str]]:
    panels = {
        "calibration_anchors": ANCHORS,
        "unseen_general_prose": GENERAL,
        "near_domain_prose": TECHNICAL,
    }
    unique = {
        " ".join(s.casefold().split()) for texts in panels.values() for s in texts
    }
    if list(map(len, panels.values())) != [64, 32, 32] or len(unique) != 128:
        raise ValueError("Prose panel size or overlap")
    return panels
