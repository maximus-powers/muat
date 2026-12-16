"""Reserve raw generator keys before rendering any prompt."""

import hashlib
import random
import sqlite3

from behavioral_algebra import build_hashed_split_spec

from runtime import CLAIM, torch

DOMAINS = (
    "python_code",
    "sql_query",
    "state_tracking_dyck_automata",
    "symbolic_math_logic",
)
RANGES = ((0, 16), (16, 48), (48, 96), (96, 160))


def allocation() -> list[list[int]]:
    groups = [[160 * d + i for d in range(4) for i in range(a, b)] for a, b in RANGES]
    build_hashed_split_spec(
        groups[1],
        groups[0],
        groups[2],
        groups[3],
        *[
            torch.tensor(g)[:, None]
            for g in (groups[1], groups[0], groups[2], groups[3])
        ],
    )
    return groups


def commitment() -> str:
    return hashlib.sha256(str(allocation()).encode()).hexdigest()


def _generate(key: int) -> tuple[str, int]:
    if key % 160 >= 96 and not CLAIM.is_file():
        raise PermissionError("Stage 2 is sealed")
    d, i = divmod(key, 160)
    rng = random.Random(40000 + key)
    a, b, c = i + 103, rng.randrange(2, 20), rng.randrange(1, 10)
    if d == 0:
        expr = f"({a} * {b} + {c}) % 10"
        return f"Python: print({expr})\nOutput:", (a * b + c) % 10
    if d == 1:
        query = f"SELECT ({a} + {b} * {c}) % 10;"
        with sqlite3.connect(":memory:") as db:
            result = db.execute(query).fetchone()[0]
        assert result == (a + b * c) % 10
        return f"SQLite: {query}\nResult:", int(result)
    if d == 2:
        if i % 3 == 0:
            bits = "".join(rng.choices("01", k=72))
            state = 0
            for bit in bits:
                state ^= int(bit)
            assert state == bits.count("1") % 2
            return f"Parity of ones (0 even, 1 odd): {bits}\nAnswer:", state
        if i % 3 == 1:
            steps = "".join(rng.choices("ab", k=64))
            state = 0
            perm = {"a": [1, 2, 3, 4, 0], "b": [4, 3, 2, 1, 0]}
            for s in steps:
                state = perm[s][state]
            check = state
            for s in reversed(steps):
                check = perm[s].index(check)
            assert check == 0
            return (
                f"Start 0. a: add 1 mod 5. b: replace x by 4-x. {steps}\nFinal state:",
                state,
            )
        stack: list[str] = []
        seq = ""
        for _ in range(64):
            if not stack or (len(stack) < 9 and rng.random() < 0.5):
                stack.append("(")
                seq += "("
            else:
                stack.pop()
                seq += ")"
        assert len(stack) == seq.count("(") - seq.count(")")
        return f"How many closing brackets complete {seq} ?\nAnswer:", len(stack)
    return f"If x + {b} = {a}, what is ({c} * x) mod 10?\nAnswer:", (c * (a - b)) % 10


def render_development(key: int) -> tuple[str, int]:
    if not 0 <= key < 640 or key % 160 >= 96:
        raise ValueError("sealed or invalid key")
    return _generate(key)


def development() -> list[tuple[str, int]]:
    return [render_development(k) for g in allocation()[:3] for k in g]


def anchors() -> list[str]:
    subjects = [
        "the river valley",
        "a busy city",
        "the mountain trail",
        "a coastal village",
        "the school garden",
        "an old library",
        "the market square",
        "a small island",
    ]
    texts = [
        "The guide described {} and explained how it had changed over the years.",
        "A photograph of {} appeared in the newspaper on Monday morning.",
        "After the storm, people returned to {} to see what had happened.",
        "The children drew maps of {} during their geography lesson.",
        "At first light, a thin mist settled over {} and slowly disappeared.",
        "Several books about {} are available at the local museum.",
        "On our way home we stopped near {} for a short break.",
        "Visitors to {} can learn about the history of the region.",
    ]
    return [t.format(s) for t in texts for s in subjects]
