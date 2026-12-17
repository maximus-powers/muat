"""Replay blinded split selection on CPU, using tokenizer files only."""

from __future__ import annotations

import json
from pathlib import Path

import requests
from tokenizers import Tokenizer

from .banks import blind
from .custody import read, require


def screen(study: Path, claims: int) -> None:
    require(claims == 0, "Spent evaluation")
    models = json.loads((study / "models.json").read_bytes())
    ids = [0, 1, 2, 3]
    encoders = []
    for index in ids:
        model = models[index]
        r = requests.get(
            f"https://huggingface.co/{model['model']}/resolve/{model['revision']}/tokenizer.json",
            timeout=60,
        )
        r.raise_for_status()
        encoders.append(Encoder(Tokenizer.from_str(r.content.decode("utf-8"))))
    plan = blind(claims, encoders)
    require(
        audit(study, claims, encoders) == read(study / "results/overlap.json"),
        "Changed panel audit",
    )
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


def audit(study: Path, claims: int, encoders: list[Encoder]) -> dict[str, object]:
    """Recompute cross-panel overlap on the exact selected documents and prose."""
    from dataclasses import asdict

    from behavioral_fingerprinting.decontamination import (
        blinded_preclaim_cpu_decontamination_check,
    )

    from .banks import digest, prompt, records, semantic

    require(claims == 0 and len(encoders) == 4, "Invalid custody or missing tokenizers")
    panel = read(study / "splits.json")
    banks: dict[str, list[str]] = {}
    occupied: list[set[tuple[int, ...]]] = [set() for _ in encoders]
    audit_rows: dict[str, object] = {}
    for split in (
        "open",
        "reserved",
        "selection",
        "covariance",
        "calibration",
        "fit",
        "prose",
    ):
        docs = []
        if split == "prose":
            docs = (study / "prose.txt").read_text().splitlines()
        else:
            from .banks import SOURCES

            for task in SOURCES:
                for i in panel[split]["indices"].get(task, []):
                    row = records(task)[i]
                    text = prompt(row)
                    if split in {"fit", "selection"}:
                        text += "\n" + row["answer"]
                    docs.append(text)
            require(
                digest(json.dumps(docs)) == panel[split]["prompts_sha256"],
                "Unbound prompts",
            )
        hits = []
        for tok, seen in zip(encoders, occupied, strict=True):
            grams: set[tuple[int, ...]] = set()
            for text in docs:
                tokens = tok.encode(text, add_special_tokens=False)
                grams.update(tuple(tokens[j : j + 10]) for j in range(len(tokens) - 9))
            hits.append(len(grams & seen))
            seen.update(grams)
        require(not any(hits), "Tokenizer overlap")
        if banks:
            report = blinded_preclaim_cpu_decontamination_check(
                {split: docs}, banks, claims=claims, embed=semantic
            )
            require(report.passed, "Overlap detected")
            audit_rows[split] = dict(
                asdict(report), token_overlap_counts=hits, count=len(docs)
            )
        banks[split] = docs
    return audit_rows
