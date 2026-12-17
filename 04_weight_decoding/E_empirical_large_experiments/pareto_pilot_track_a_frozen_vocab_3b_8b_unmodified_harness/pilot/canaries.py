"""Predeclare public prompt indices used only for donor screening."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .panel import SOURCES, questions

# Zero-based indices follow the pinned file order and the contest date filter.
# Each replacement renames one bound variable, argument or fictional person.
RENAMES = {
    "aime24": (0, "Aya", "Mira"),
    "aime25": (0, "b", "k"),
    "bigcodebench": (40, "file_list", "file_paths"),
    "humaneval": (0, "threshold", "tolerance"),
    "ifeval": (502, "Camilla", "Daniela"),
    "leaderboard_bbh": (4761, "Alice", "Nora"),
    "leaderboard_musr": (628, "Atara", "Kira"),
    "livecodebench": (43, "S", "T"),
    "math_500": (0, "r", "u"),
    "mbpp": (42, "n", "k"),
    "minerva_math": (0, "x", "z"),
    "mmlu_pro": (8826, "x", "t"),
}


def rename(task: str, prompt: str) -> tuple[str, str]:
    _, before, after = RENAMES[task]
    source = rf"\b{before}\b"
    target = rf"\b{after}\b"
    twin = re.sub(source, after, prompt)
    if (
        prompt == twin
        or re.search(target, prompt)
        or re.sub(target, before, twin) != prompt
    ):
        raise ValueError("Invalid canary rename for " + task)
    return prompt, twin


def prepare(report: dict[str, Any]) -> dict[str, tuple[str, str]]:
    sources = json.loads(SOURCES.read_text())
    if sources.keys() != RENAMES.keys() or report.keys() != RENAMES.keys():
        raise ValueError("Incomplete task inventory")
    pairs = {}
    for task, (index, _, _) in RENAMES.items():
        prompts = list(questions(task, sources[task]))
        if (
            hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
            != report[task]["input_sha256"]
        ):
            raise ValueError("Prompt inventory drift")
        pairs[task] = rename(task, prompts[index])
    return pairs


def verify(pairs: dict[str, Any]) -> None:
    from .replay import read

    expected = read(Path(__file__).with_name("canary_hashes.json"))
    if pairs.keys() != RENAMES.keys() or expected.keys() != pairs.keys():
        raise ValueError("Missing canary")
    for task, pair in pairs.items():
        if (
            tuple(pair) != rename(task, pair[0])
            or hashlib.sha256(pair[0].encode()).hexdigest() != expected[task]
        ):
            raise ValueError("Canary identity drift")


if __name__ == "__main__":
    from .replay import read, screen_complete

    report = read(Path(__file__).parents[1] / "results" / "prompt_screen.json")
    screen_complete(report)
    pairs = prepare(report)
    verify(pairs)
    print(json.dumps(pairs, sort_keys=True))
