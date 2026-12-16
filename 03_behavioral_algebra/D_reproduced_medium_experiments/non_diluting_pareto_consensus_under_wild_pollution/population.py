"""Synthetic four-choice black boxes. Only the generator sees latent skills."""

import math
from dataclasses import dataclass
from random import Random

from quarantine import Panel, Row

DOMAINS = ("Python", "SQL", "Math", "Register", "Logic", "Compositional")
FAMILIES = 120
OPEN = 27463


@dataclass
class Split:
    prompts: list[str]
    families: list[int]
    labels: list[int]
    panel: Panel
    strings: list[list[str]]


def problem(d: int, r: Random, key: int) -> tuple[str, list[str], int]:
    a, b, c = r.sample(range(10, 98), 3)
    a, b, c = key, b + key - a, c + key - a
    form = r.randrange(4)
    queries = [
        (
            f"Evaluate def f(x): return (x + {a}) % 4. What does print(f({b})) display?",
            (a + b) % 4,
        ),
        (
            f"SELECT count(*) FROM entries WHERE val > {a} given rows ({b}),({c}),({a})",
            int(b > a) + int(c > a),
        ),
        (
            f"Find the remainder of the product {a} times {b} divided by four.",
            a * b % 4,
        ),
        (
            f"Start register R at {a}. XOR R with {b}. Read the low two bits of R.",
            (a ^ b) % 4,
        ),
        (
            f"How many predicates are true among {a} < {b}, {b} < {c}, and {c} < {a}?",
            int(a < b) + int(b < c) + int(c < a),
        ),
        (
            f"Compose double then increment by {b} then subtract {c} on input {a}. Give residue mod four.",
            (2 * a + b - c) % 4,
        ),
    ]
    prompt, value = queries[d]
    choices = ["0", "one", "two", "three"]
    answer = choices[value]
    r.shuffle(choices)
    return (
        ("", "Consider this. ", "Solve. ", "Compute. ")[form] + prompt,
        choices,
        choices.index(answer),
    )


def normalize(x: Row) -> Row:
    v = [math.exp(t - max(x)) for t in x]
    return tuple(t / sum(v) for t in v)


def merge(a: Row, b: Row, t: float) -> Row:
    angle = math.acos(
        min(1.0, sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b)))
    )
    if angle < 1e-7:
        return a
    return tuple(
        (math.sin((1 - t) * angle) * x + math.sin(t * angle) * y) / math.sin(angle)
        for x, y in zip(a, b)
    )


def generate(seed: int, regime: str, split: str) -> Split:
    donor = Random(f"roster/{seed}/{regime}")
    skills = [donor.uniform(-0.025, 0.025) for _ in range(100)]
    blends = [donor.uniform(0.003, 0.016) for _ in range(20)]
    data = Split([], [], [], [], [[] for _ in skills])
    for f in range(FAMILIES):
        r = Random(f"items/{seed}/{split}/{f}")
        difficulty = r.uniform(-0.10, 0.10)
        for d in range(6):
            text, choices, y = problem(
                d,
                r,
                1000
                + {"probe": 0, "fit": 200, "validation": 400}[split]
                + f
                + 600 * (seed % 1000000),
            )
            data.prompts.append(text)
            data.families.append(f)
            data.labels.append(y)
            g = Random(f"pred/{seed}/{regime}/{split}/{f}/{d}")
            wrong = (y + g.randrange(1, 4)) % 4

            def predict(
                i: int,
                skill: float,
                scale: float,
                *,
                y: int = y,
                g: Random = g,
                difficulty: float = difficulty,
                wrong: int = wrong,
            ) -> Row:
                target = (
                    y
                    if g.random() < skill + skills[i] + difficulty
                    else (wrong if g.random() < 0.65 else (y + g.randrange(1, 4)) % 4)
                )
                strength = scale * g.uniform(0.45, 1.55)
                return tuple(
                    strength * (float(j == target) + g.uniform(-0.16, 0.16))
                    for j in range(4)
                )

            raw = []
            for i in range(10):
                skill = (
                    (0.70 - skills[i] if i == 0 else 0.35 + 0.08 * (i == d + 1))
                    if regime == "A"
                    else (0.82 if i == d else 0.32)
                )
                raw.append(predict(i, skill, 2.4))
            base = predict(10, 0.46, 1.15)
            raw.append(base)
            raw.extend(merge(base, raw[j % 10], t) for j, t in enumerate(blends))
            raw.extend(
                tuple(round(x, 3) * g.uniform(0.989, 1.011) for x in p)
                for p in raw[:10]
            )
            raw.extend(predict(i, 0.33, 0.32) for i in range(41, 77))
            raw.extend(predict(i, 0.25, 2) for i in range(77, 82))
            raw.extend(
                tuple(3.0 * (j == i % 4) for j in range(4)) for i in range(82, 87)
            )
            raw.extend(tuple(g.uniform(0, 0.001) for _ in range(4)) for _ in range(5))
            for _ in range(8):
                distractor = (y + g.randrange(1, 4)) % 4
                raw.append(tuple(13.0 * (j == distractor) for j in range(4)))
            panel = []
            for i, logits in enumerate(raw):
                # Total log likelihood of each string, then nats per UTF-8 byte.
                lengths = [len(s.encode()) for s in choices]
                totals = [(v - 25) * n for v, n in zip(logits, lengths)]
                panel.append(normalize(tuple(t / n for t, n in zip(totals, lengths))))
                data.strings[i].append(
                    "abcd" * 12 if 77 <= i < 82 else f"output {g.randrange(10000000)}"
                )
            data.panel.append(panel)
    return data


def assignments(parts: list[Split]) -> list[list[int]]:
    from behavioral_algebra import fit_prompt_clusters

    model = fit_prompt_clusters(parts[0].prompts, 6, width=1024)
    return [list(map(int, model.assign(part.prompts).tolist())) for part in parts]
