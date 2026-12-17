"""Construct independent worked examples and load public question fields only."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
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
TARGETS = {
    "aime24": 20,
    "aime25": 20,
    "math_500": 96,
    "minerva_math": 98,
    "humaneval": 112,
    "mbpp": 112,
    "livecodebench": 64,
    "bigcodebench": 64,
    "leaderboard_bbh": 120,
    "leaderboard_musr": 66,
    "mmlu_pro": 126,
    "ifeval": 96,
}
PILLARS = (
    "math_proofs",
    "algorithmic_code",
    "logical_deduction",
    "verifiable_constraints",
)
SIZES = {
    "X_fit": 64,
    "P_select": 16,
    "P_guard": 16,
    "P_cal": 16,
    "G_cal": 128,
    "G_heldout": 64,
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(name: str) -> Any:
    return json.loads((HERE / name).read_text())


def rows(task: str, spec: dict[str, Any]) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    fields = FIELDS.get(task, ("problem",))
    for file in spec["files"]:
        path = hf_hub_download(
            spec["dataset"], file, revision=spec["revision"], repo_type="dataset"
        )
        with open(path, "rb") as stream:
            data: Iterator[dict[str, Any]]
            if file.endswith(".parquet"):
                data = iter(pq.read_table(stream, columns=list(fields)).to_pylist())
            elif file.endswith(".csv"):
                data = iter(csv.DictReader(line.decode("utf-8-sig") for line in stream))
            else:
                data = (json.loads(line) for line in stream)
            for row in data:
                if (
                    task == "livecodebench"
                    and not "2025-02-01" <= row["contest_date"][:10] <= "2025-05-31"
                ):
                    continue
                group = (
                    file.split("/")[0].split(".")[0]
                    if task in {"leaderboard_bbh", "leaderboard_musr", "minerva_math"}
                    else task
                )
                yield (
                    group,
                    "\n".join(
                        str(row[f]) for f in fields if f != "contest_date" and row[f]
                    ),
                )


def pools() -> dict[str, list[tuple[str, str]]]:
    result = {key: list(rows(key, spec)) for key, spec in read("sources.json").items()}
    if set(result) != set(TARGETS) or any(
        len(result[t]) != 30 for t in ("aime24", "aime25")
    ):
        raise ValueError("Incomplete benchmark inventory")
    return result


def twins(data: dict[str, list[tuple[str, str]]]) -> dict[str, tuple[str, str]]:
    pairs = {}
    for task, (index, a, b) in read("renames.json").items():
        text = data[task][index][1]
        twin = re.sub(rf"\b{a}\b", b, text)
        if (
            sha(text) != read("canary_hashes.json")[task]
            or twin == text
            or re.sub(rf"\b{b}\b", a, twin) != text
        ):
            raise ValueError(f"Invalid canary {task}")
        pairs[task] = (text, twin)
    return pairs


def worked(pillar: str, i: int) -> tuple[str, str]:
    x, y, z = 571 + 19 * i, 29 + i % 23, 7 + i % 19
    if pillar == PILLARS[0]:
        return (
            f"Verify by cancellation that a spool cut into {x} ribbons of {y} mm and shortened by {z} mm per ribbon still measures a multiple of {x}. Give the length.",
            f"Each ribbon retains {y - z} mm. Factoring out the count gives {x} times {y - z}, hence {x * (y - z)} mm with zero remainder.",
        )
    if pillar == PILLARS[1]:
        return (
            f"Dry run the packet checksum fragment at tick {x}. acc = ({x} ^ {y}) & 255\nout = acc + {z}\nTrace out.",
            f"The XOR yields {x ^ y}. Masking keeps {(x ^ y) & 255}. Incrementing the masked byte gives {((x ^ y) & 255) + z}.",
        )
    if pillar == PILLARS[2]:
        return (
            f"Decode telemetry log K{x}. Buffer A{i} precedes commit C{x} by {y} cycles. Commit C{x} trails flush F{i} by {z} cycles. Infer precedence and lag for the two precursors.",
            f"In commit coordinates A{i} occupies offset -{y}, versus -{z} for F{i}. Thus A{i} leads F{i} by {y - z} cycles.",
        )
    return (
        f"Prepare a kiln tag from batch {x}, glaze {y} and cone {z}. Explain the encoding then close with cone, glaze and batch joined by slashes in brackets.",
        f"The cone field is {z}. Glaze {y} goes in the middle and batch {x} comes last. [{z}/{y}/{x}]",
    )


def prose(i: int) -> tuple[str, str]:
    places = [
        "boathouse",
        "observatory",
        "orchard",
        "bindery",
        "kiln",
        "conservatory",
        "wharf",
        "bakery",
        "lighthouse",
        "workshop",
        "aviary",
        "foundry",
        "library",
        "greenhouse",
        "studio",
        "tannery",
    ]
    objects = [
        "telescope",
        "map",
        "spindle",
        "lantern",
        "compass",
        "chisel",
        "loom",
        "wheelbarrow",
        "bellows",
        "bench",
        "ledger",
        "kettle",
        "sextant",
        "easel",
        "harmonica",
        "basket",
    ]
    sounds = [
        "rain",
        "footsteps",
        "laughter",
        "birdsong",
        "thunder",
        "wind",
        "music",
        "traffic",
    ]
    colors = [
        "ochre",
        "amber",
        "indigo",
        "russet",
        "silver",
        "copper",
        "olive",
        "violet",
    ]
    j = (i * 157 + 19) % 16384
    p, o, s, c = (
        places[j % 16],
        objects[j // 16 % 16],
        sounds[j // 256 % 8],
        colors[j // 2048],
    )
    article = "an" if c[0] in "aeiou" else "a"
    return (
        f"Sketch a quiet moment at a {p}. Weave in {article} {c} {o} and the sound of {s}.",
        f"Late light spilled across the {p}. {article.title()} {c} {o} rested by the door. For a minute I stood there listening to {s}.",
    )


def candidates() -> Iterator[tuple[str, str, int, str, str]]:
    for offset, (bank, size) in enumerate(SIZES.items()):
        for pillar in ("prose",) if bank.startswith("G") else PILLARS:
            for i in range(size * 2):
                index = offset * 500 + i
                prompt, response = (
                    prose(index) if pillar == "prose" else worked(pillar, index)
                )
                yield bank, pillar, index, prompt, response


if __name__ == "__main__":
    records = pools()
    print({k: len(v) for k, v in records.items()})
    Path("/cache/stage1/canaries.json").write_text(json.dumps(twins(records)))
