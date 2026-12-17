"""Replay blinded split selection on CPU, using tokenizer files only."""

from __future__ import annotations

import json
from pathlib import Path

import requests
from tokenizers import Tokenizer

from .banks import blind
from .custody import HERE, read, require


def screen(study: Path, claims: int) -> None:
    require(claims == 0, "Spent evaluation")
    models = json.loads((study / "models.json").read_bytes())
    ids = [2, 3, 9, 11] if study != HERE else [1, 2, 0, 3]
    encoders = []
    for index in ids:
        model = models[index]
        r = requests.get(
            f"https://huggingface.co/{model['model']}/resolve/{model['revision']}/tokenizer.json",
            timeout=60,
        )
        r.raise_for_status()
        encoders.append(Encoder(Tokenizer.from_str(r.content.decode("utf-8"))))
    plan = blind(study != HERE, claims, encoders)
    expected = read(study / "splits.json")
    for name, row in plan.items():
        require(
            row["indices"] == expected[name]["indices"]
            and row["prompts_sha256"] == expected[name]["prompts_sha256"],
            "Changed split",
        )
        if row["screen"]:
            require(
                abs(row["screen"]["max_sim"] - expected[name]["screen"]["max_sim"])
                < 1e-9,
                "Changed similarity",
            )


class Encoder:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        return list(
            self.tokenizer.encode(value, add_special_tokens=add_special_tokens).ids
        )
