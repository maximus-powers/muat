"""Fixed answer keys, kept outside inference and independent of fit feedback."""

import json
from pathlib import Path

import torch
from torch import Tensor

from problems import Item, partition
from resources import CLAIM

# Hand-transcribed answers in the frozen within-split orbit order, by domain.
KEYS = {
    "screen": ("2222", "1333", "1001", "2203"),
    "probe": ("21233203", "20211133", "02332333", "21321111"),
    "val": ("213303010211", "222211130212", "210103320211", "103113232133"),
}


def references(items: list[Item]) -> Tensor:
    groups = partition()
    answers = {
        i: int(k)
        for split, blocks in KEYS.items()
        for i, k in zip(groups[split], "".join(blocks), strict=True)
    }
    return torch.tensor([answers[p.orbit] for p in items])


def release_labels(key: Path) -> Tensor:
    if not CLAIM.is_file():
        raise PermissionError("Stage 2 remains sealed.")
    ids = partition()["heldout"]
    answers = json.loads(key.read_text())
    if set(answers) != {str(i) for i in ids} or any(
        type(v) is not int or v not in range(4) for v in answers.values()
    ):
        raise ValueError("Invalid independent answer key")
    return torch.tensor([answers[str(i)] for i in ids]).repeat_interleave(4)
