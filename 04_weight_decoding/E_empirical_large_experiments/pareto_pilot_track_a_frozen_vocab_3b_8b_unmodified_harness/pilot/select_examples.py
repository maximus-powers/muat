"""Reproduce the rejected arithmetic and Python pool count before model work."""

from __future__ import annotations

import json

import torch

from .panel import SOURCES, original_example, questions
from .similarity import vectors


def survivors() -> list[int]:
    pool = ["\n".join(original_example(i)) for i in range(2048)]
    embedded = vectors(pool)
    maxima = torch.full((len(pool),), -1.0)
    for task, source in json.loads(SOURCES.read_text()).items():
        prompts = list(questions(task, source))
        if not prompts:
            raise ValueError("Empty benchmark")
        for i in range(0, len(prompts), 256):
            scores = embedded @ vectors(prompts[i : i + 256]).T
            maxima = torch.maximum(maxima, scores.amax(1))
    selected: list[int] = torch.where(maxima < 0.5)[0].tolist()
    return selected


if __name__ == "__main__":
    print(json.dumps({"original_survivors": len(survivors())}))
