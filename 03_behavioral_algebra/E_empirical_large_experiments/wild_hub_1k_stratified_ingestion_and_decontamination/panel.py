"""Distinct probe, calibration, selection, evaluation and audit texts."""

from __future__ import annotations

import random


def panel(seed: int) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    prompts = []
    answers = []
    for i in range(576):
        a, b = rng.sample(range(10, 99), 2)
        q, answer = [
            (f"{a} + {b}", a + b),
            (f"{a} - {b}", a - b),
            (f"larger of {a} and {b}", max(a, b)),
            (f"smaller of {a} and {b}", min(a, b)),
        ][i % 4]
        choices = [answer] + rng.sample(
            [v for v in range(answer - 9, answer + 10) if v != answer], 3
        )
        rng.shuffle(choices)
        prompts.append(
            q
            + "? "
            + " ".join(f"{letter}) {n}" for letter, n in zip("ABCD", choices))
            + "\nAnswer: "
        )
        answers.append(choices.index(answer))
    if len(set(prompts)) != len(prompts):
        raise ValueError("overlap")
    return prompts, answers


def vault(seed: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    rng = random.Random(seed + 902)
    numbers = rng.sample(range(100, 999), 5)
    return tuple(f"{k}={n}" for k, n in zip("vhxjk", numbers)), tuple(
        f"{k}={n}" for k, n in zip("wrzqp", numbers)
    )
