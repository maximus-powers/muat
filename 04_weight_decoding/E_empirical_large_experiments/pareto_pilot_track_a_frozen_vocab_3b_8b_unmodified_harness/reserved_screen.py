"""Question-only audit of the extra retention bank and the complete MBPP+ release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pilot.custody import sha
from pilot.replay import read
from reserved_data import PILOT, release
from reserved_guard import PROSE, prompts

EXPECTED = "bab5072621b7925dc50498192cd1f9fde59694580a754ae44afac0e47fb5970b"


def audit(study: Path) -> dict[str, Any]:
    from dataclasses import asdict

    from behavioral_fingerprinting.decontamination import (
        blinded_preclaim_cpu_decontamination_check,
    )

    from pilot.custody import A, preflight
    from pilot.panel import banks, questions
    from pilot.similarity import audit as similarity

    if any(preflight(A).values()):
        raise PermissionError("Expected empty confirmation custody")
    sources = read(PILOT / "sources.json")
    report = read(study / "results/prompt_screen.json")
    records = {}
    for task in ("mbpp_release", *report):
        bank = list(PROSE) + prompts()
        if task == "mbpp_release":
            bank.extend(s for group in banks().values() for s in group)
            texts = [json.loads(line)["prompt"] for line in release("mbpp")]
        else:
            texts = list(questions(task, sources[task]))
            if (
                hashlib.sha256(json.dumps(texts).encode()).hexdigest()
                != report[task]["input_sha256"]
            ):
                raise ValueError("Screened prompts changed")
        checks = [
            asdict(
                blinded_preclaim_cpu_decontamination_check(
                    {"retention": bank}, {task: texts[i : i + 500]}, claims=0
                )
            )
            for i in range(0, len(texts), 500)
        ]
        records[task] = dict(
            count=len(texts),
            lexical=max(r["max_sim"] for r in checks),
            overlap=sum(
                v for r in checks for k, v in r.items() if k.endswith("_count")
            ),
            **similarity(bank, texts),
        )
    validate(records, report)
    return records


def validate(records: dict[str, Any], report: dict[str, Any]) -> None:
    if records.keys() != set(report) | {"mbpp_release"}:
        raise ValueError("Incomplete secondary screen")
    for task, r in records.items():
        if (
            r["count"] != (report[task]["count"] if task in report else 378)
            or r["tokenizers"] != 3
            or r["overlap"]
            or r["token_overlap_count"]
            or not -1 <= r["lexical"] < 0.50
            or not -1 <= r["dense_max_sim"] < 0.50
        ):
            raise ValueError("Retention overlap on " + task)


def verify_screen(study: Path) -> None:
    path = study / "results/retention_screen.json"
    if sha(path) != EXPECTED:
        raise ValueError("Retention screen drift")
    validate(read(path), read(study / "results/prompt_screen.json"))


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent), sort_keys=True, indent=2))
