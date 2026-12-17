"""Blinded, prompt-only delimiter audit. Never run a code generator or a scorer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any


def unwrap(text: str) -> str:
    stripped = text.strip()
    if not (
        stripped.startswith('"""\n')
        and stripped.endswith('\n"""')
        and "assert " in stripped
    ):
        raise ValueError("Unexpected release wrapper")
    return stripped[4:-4]


def overlap(rows: list[str], split: dict[str, list[int]], tok: Any) -> list[list[int]]:
    def windows(text: str) -> set[tuple[int, ...]]:
        ids = tok.encode(text, add_special_tokens=False)
        return {tuple(ids[i : i + 8]) for i in range(len(ids) - 7)}

    opened = {i: windows(rows[i]) for i in split["open"]}
    reserved = {i: windows(rows[i]) for i in split["reserved"]}
    return [
        [i, j, len(a & b)]
        for i, a in opened.items()
        for j, b in reserved.items()
        if a & b
    ]


def audit(study: Path) -> dict[str, Any]:
    from behavioral_fingerprinting.decontamination import (
        blinded_preclaim_cpu_decontamination_check,
    )
    from pilot.panel import SOURCES, banks, questions
    from pilot.replay import read
    from pilot.similarity import audit as screen
    from pilot.similarity import encoders

    from evalplus_open import RELEASES, release_subset

    report = read(study / "results/prompt_screen.json")["mbpp"]
    descriptions = list(questions("mbpp", read(SOURCES)["mbpp"]))
    if (
        hashlib.sha256(json.dumps(descriptions).encode()).hexdigest()
        != report["input_sha256"]
    ):
        raise ValueError("HF question drift")
    raw = release_subset("mbpp", list(range(report["count"])))
    prompts = [json.loads(line)["prompt"] for line in raw.splitlines()]
    clean = list(map(unwrap, prompts))
    split = read(study / "split.json")["mbpp"]["mbpp"]
    bank = banks()
    lexical = blinded_preclaim_cpu_decontamination_check(
        bank, {"mbpp": prompts}, claims=0
    )
    return dict(
        release_sha256=RELEASES["mbpp"][2],
        count=len(prompts),
        description_sha256=report["input_sha256"],
        release=[overlap(prompts, split, tok) for tok in encoders()[2]],
        unwrapped=[overlap(clean, split, tok) for tok in encoders()[2]],
        descriptions=[overlap(descriptions, split, tok) for tok in encoders()[2]],
        lexical=asdict(lexical),
        **screen([t for group in bank.values() for t in group], prompts),
    )


if __name__ == "__main__":
    import sys

    study = Path(__file__).resolve().parent
    sys.path.insert(
        1,
        str(
            study.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
        ),
    )
    from pilot.custody import B, preflight

    if any(preflight(B).values()):
        raise PermissionError("Screening requires empty custody")
    print(json.dumps(audit(study), sort_keys=True, indent=2))
