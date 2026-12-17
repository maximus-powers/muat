"""A controlled English corpus and eight finite byte transduction tasks."""

import torch
from torch import Tensor

DOMAINS = (
    "modular",
    "algebra",
    "lookup",
    "stack",
    "induction",
    "logic",
    "units",
    "register",
)
OPEN = 544
LADDER = (16, 64, 256, 512)
ROOT = "/vol/refinement_state/procrustes_gauge_pinning_and_teacher_scaling_law"
STARTS = (
    "By the river",
    "After lunch",
    "Before sunset",
    "At first light",
    "During the storm",
    "One morning",
    "From the shore",
    "Late that evening",
)
ACTORS = (
    "my sister",
    "the gardener",
    "our teacher",
    "a young man",
    "the captain",
    "an old friend",
    "the artist",
    "a quiet child",
)
ACTIONS = (
    "found a letter",
    "opened a book",
    "sketched the hills",
    "watched the birds",
    "told a story",
    "wrote a poem",
    "shared some bread",
    "packed a bag",
)
ENDS = (
    "A bell rang across the water.",
    "The wind stirred the tall grass.",
    "Clouds gathered over the town.",
    "Light fell on the garden wall.",
    "We could hear a train in the distance.",
    "Rain began to fall on the roof.",
    "The sun came out at last.",
    "Two dogs ran down the road.",
)


def prose(i: int) -> str:
    # Disjoint complete opening sentences by checksum, with shared vocabulary.
    group = i // 100000
    j = i % 100000
    a, b, c = j % 8, j // 8 % 8, j // 64 % 8
    while (a + 3 * b + c) % 8 != group:
        c = (c + 1) % 8
    return f"{STARTS[a]}, {ACTORS[b]} {ACTIONS[c]}. " + " ".join(
        [ENDS[(j + k) % 8] for k in range(4)]
    )


def task(domain: int, i: int) -> tuple[str, str]:
    a, b = i % 4, i // 4 % 4
    s = "".join("(["[i >> j & 1] for j in range(4))
    word = ("red", "blue", "gold", "gray")[a]
    key = 4 * b + a
    return (
        (f"({a}+{b}) mod 4", f"{(a + b) % 4:02}"),
        (f"{a}x+{b}x", f"{a + b}x"),
        (f"select v where k={key:02}", f"v{(key * 7 + 1) % 17:02}"),
        (f"close {s}", s[::-1].translate(str.maketrans("([", ")]"))),
        (f"{word} {b} {word} {b}", word),
        (f"{a:02b} xor {b:02b}", f"{a ^ b:02b}"),
        (f"{key:02} m to cm", f"{100 * key:04}"),
        (f"set A={a} B={b} read BA", f"{b}{a}"),
    )[domain]


def question(domain: int, i: int, group: int) -> tuple[str, str]:
    problem, answer = task(domain, i)
    return f"{group * 10 + i // 16:02} {problem} =", answer + "\n"


def encoded(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def bank(group: int, count: int, length: int, device: str) -> Tensor:
    return torch.tensor(
        [encoded(prose(group * 100000 + i))[:length] for i in range(count)],
        device=device,
    )


def training(device: str) -> tuple[Tensor, Tensor, Tensor]:
    rows = []
    masks = []
    for domain in range(8):
        texts = []
        weights = []
        for i in range(160):
            prompt, answer = question(domain, i, 0)
            texts.append(encoded(prompt + answer + prose((i % 4) * 100000 + i))[:97])
            weights.append(
                [
                    1.0 if j < len(prompt) else 8.0 if j < len(prompt + answer) else 0.0
                    for j in range(1, 97)
                ]
            )
        rows.append(texts)
        masks.append(weights)
    weights_t = torch.tensor(masks, device=device)
    return (
        torch.tensor(rows, device=device),
        weights_t / weights_t.sum(-1, keepdim=True),
        torch.cat([bank(g, 512, 97, device) for g in range(4)]),
    )


def panel(group: int, device: str) -> tuple[Tensor, Tensor]:
    # Space padding is stripped before generation. Prefixes end at '='.
    rows = []
    answers = []
    for domain in range(8):
        for i in range(16):
            p, a = question(domain, i, group)
            rows.append(encoded(p.ljust(32)))
            answers.append(encoded(a.ljust(6)))
    return torch.tensor(rows, device=device), torch.tensor(answers, device=device)
