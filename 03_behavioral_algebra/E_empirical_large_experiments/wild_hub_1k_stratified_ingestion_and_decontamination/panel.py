"""Distinct probe, calibration, selection, evaluation and audit texts."""

from __future__ import annotations

import hashlib
import random


def panel(seed: int) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    prompts: list[str] = []
    answers = []
    partition = {928741: 0, 928743: 1}.get(seed)
    used: set[str] = set()
    if partition is not None:
        for prior in (43491, 771341, 771343):
            used.update(p.split("?")[0] for p in panel(prior)[0])
    while len(prompts) < 576:
        i = len(prompts)
        a, b = rng.sample(range(10, 99), 2)
        q, answer = [
            (f"{a} + {b}", a + b),
            (f"{a} - {b}", a - b),
            (f"larger of {a} and {b}", max(a, b)),
            (f"smaller of {a} and {b}", min(a, b)),
        ][i % 4]
        if partition is not None:
            if q in used or hashlib.sha256(q.encode()).digest()[0] % 2 != partition:
                continue
            used.add(q)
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
