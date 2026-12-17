"""Deterministic worked examples and a question-only screen over pinned sources."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from behavioral_fingerprinting.decontamination import (
    blinded_preclaim_cpu_decontamination_check,
)

SOURCES = Path(__file__).with_name("sources.json")
START, END = "2025-02-01", "2025-05-31"
FIELDS = {
    "leaderboard_bbh": ("input",),
    "leaderboard_musr": ("narrative", "question", "choices"),
    "mmlu_pro": ("question", "options"),
    "ifeval": ("prompt",),
    "humaneval": ("prompt",),
    "mbpp": ("prompt",),
    "bigcodebench": ("instruct_prompt",),
    "livecodebench": ("question_content", "starter_code", "contest_date"),
}


def original_example(i: int) -> tuple[str, str]:
    a, b, c = 217 + i * 13, 19 + i % 27, 6 + (i * 7) % 29
    if i % 2:
        return (
            f"Trace this Python calculation by hand. x = {a} % {b}; y = x * {c}; print(y + {b})",
            f"The remainder is {a % b}. Multiplication gives {(a % b) * c}. Adding {b} prints {(a % b) * c + b}.",
        )
    return (
        f"A depot receives {b} trays of {c} samples, already holds {a}, and ships {c}. Show the remaining count.",
        f"The delivery adds {b * c}. The subtotal is {a + b * c}. Removing {c} leaves {a + b * c - c}.",
    )


def trajectory(i: int) -> tuple[str, str]:
    # The first unused even example replaces the rejected sensor trace.
    return routing_example(448 if i == 64 else i)


def banks() -> dict[str, list[str]]:
    return {
        key: ["\n".join(trajectory(i)) for i in span]
        for key, span in {
            "fit": range(256),
            "select": range(256, 320),
            "covariance": range(320, 384),
            "calibration": range(384, 448),
        }.items()
    }


def questions(task: str, source: dict[str, Any]) -> Iterator[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    fields = FIELDS.get(task, ("problem",))
    for filename in source["files"]:
        path = Path(
            hf_hub_download(
                source["dataset"],
                filename,
                revision=source["revision"],
                repo_type="dataset",
            )
        )
        with path.open("rb") as stream:
            if filename.endswith(".parquet"):
                rows = iter(pq.read_table(stream, columns=list(fields)).to_pylist())
            elif filename.endswith(".csv"):
                rows = iter(csv.DictReader(line.decode("utf-8-sig") for line in stream))
            else:
                rows = (json.loads(line) for line in stream)
            for row in rows:
                if (
                    task == "livecodebench"
                    and not START <= row["contest_date"][:10] <= END
                ):
                    continue
                yield "\n".join(
                    str(row[k]) for k in fields if k != "contest_date" and row[k]
                )


def screen(task: str, claims: int) -> dict[str, Any]:
    if type(claims) is not int or claims:
        raise RuntimeError("Screening requires an empty claim key")
    data = json.loads(SOURCES.read_text())[task]
    prompts = list(questions(task, data))
    if not prompts or any(not text.strip() for text in prompts):
        raise ValueError("Missing prompt")
    reports = []
    for offset in range(0, len(prompts), 500):
        reports.append(
            asdict(
                blinded_preclaim_cpu_decontamination_check(
                    banks(), {task: prompts[offset : offset + 500]}, claims=claims
                )
            )
        )
    from .similarity import audit

    return {
        "bank_sha256": hashlib.sha256(
            json.dumps(banks(), sort_keys=True).encode()
        ).hexdigest(),
        **audit([text for group in banks().values() for text in group], prompts),
        "count": len(prompts),
        "input_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "max_sim": max(r["max_sim"] for r in reports),
        "claims": claims,
        "overlaps": {
            k: sum(r[k] for r in reports) for k in reports[0] if k.endswith("_count")
        },
    }


def routing_example(i: int) -> tuple[str, str]:
    """Work through a ring buffer or a batch of interleaved sensor readings."""
    a, b, c = 5003 + 17 * i, 37 + i % 31, 3 + i % 11
    if i % 2:
        return (
            f"Trace the telemetry ring buffer. cursor = {a}; stride = {c}; capacity = {b}; slot = (cursor + stride) % capacity. Which slot receives the next packet?",
            f"The cursor advances to {a + c}. It crosses {(a + c) // b} complete buffer lengths. The next packet lands in slot {(a + c) % b}.",
        )
    return (
        f"A logger interleaves {b} channels in each frame. Frame numbering and channel numbering start at zero. Locate channel {c} of frame {a} in the raw stream.",
        f"The preceding frames occupy {a * b} readings. The channel offset adds {c} readings. The stream index is {a * b + c}.",
    )
