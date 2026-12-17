"""Verify offline with the Python standard library. No evaluation entry point."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from uuid import UUID

from audit import audit
from common import (
    BIND,
    HERE,
    KEY,
    REPO,
    RESULTS,
    Record,
    canonical,
    check,
    digest,
    read,
)

MANIFEST = RESULTS / "dev_freeze_manifest.json"
STAGE = BIND.parent


def authorization(value: str) -> None:
    check(
        value.startswith("human:")
        and str(UUID(value[6:])) == value[6:]
        and UUID(value[6:]).int != 0,
        "Human authorization required",
    )


def identity(record: Record) -> None:
    for name, pattern in [
        ("input", r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?"),
        ("task", r"ta-[A-Za-z0-9]+"),
        ("call", r"fc-[A-Za-z0-9]+"),
    ]:
        check(re.fullmatch(pattern, record[name]) is not None, "Invalid Modal identity")


def sums(files: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(HERE)}\n" for p in sorted(files))


def development() -> list[Path]:
    return [
        *HERE.glob("*.py"),
        HERE / "mypy.ini",
        RESULTS / "validation.json",
        RESULTS / "durability.json",
        RESULTS / "summary.json",
    ]


def binding() -> Record:
    return {
        "key": KEY,
        "manifest": digest(MANIFEST),
        "scorer": {p.name: digest(p) for p in sorted(STAGE.glob("*.py"))},
    }


def verify() -> Record:
    manifest = read(MANIFEST)
    check(
        manifest["files"]
        == {str(p.relative_to(HERE)): digest(p) for p in development()},
        "Development drift",
    )
    check(read(BIND) == binding(), "Binding mismatch")
    check(
        (STAGE / "SHA256SUMS_STAGE2").read_text() == sums([BIND, *STAGE.glob("*.py")]),
        "Scoring drift",
    )
    files = [
        *development(),
        MANIFEST,
        RESULTS / "compute_cost_receipt.json",
        STAGE / "SHA256SUMS_STAGE2",
    ]
    if (RESULTS / "preflight.json").exists():
        files.append(RESULTS / "preflight.json")
        info = read(RESULTS / "preflight.json")
        check(
            info["binding"] == digest(BIND)
            and all(info[k] == 0 for k in ("claims", "locks", "outputs", "gpu")),
            "Preflight mismatch",
        )
    check((HERE / "SHA256SUMS").read_text() == sums(files), "Checksum mismatch")
    if (REPO / "04_weight_decoding/weight-decoding").is_dir():
        for rel, sha in manifest["sources"].items():
            check(digest(REPO / rel) == sha, "Package drift")
    check(
        digest(RESULTS / "validation.json")
        == manifest["volume"][manifest["validation_path"]],
        "Volume receipt",
    )
    return manifest


def hashed(value: Record) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def exported(data: Record, summary: Record, record: Record) -> Record:
    return {
        "raw": data,
        "summary": summary,
        "reservation": record,
        "digest": hashed({"raw": data, "summary": summary, "reservation": record}),
    }


def eligible(mode: str) -> set[str]:
    return {
        a
        for a, row in read(RESULTS / "summary.json")[mode].items()
        if 0 < row["ppl_ratio"] <= 1.007
    }


def replay(path: Path, human: str) -> Record:
    authorization(human)
    blob = read(path)
    record: Record = blob["reservation"]
    identity(record)
    check(
        record["human"] == human
        and record["binding"] == digest(BIND)
        and record["key"] == KEY,
        "Wrong reservation",
    )
    data = blob["raw"]
    result = blob["summary"]
    check(blob == exported(data, result, record), "Corrupt export")
    check(set(data["modes"]) == set(result) == {"A", "B"}, "Missing mode")
    for mode, arms in data["modes"].items():
        check(
            set(arms) == set(result[mode]) == eligible(mode),
            "Arm mismatch",
        )
        for arm, row in arms.items():
            stats = result[mode][arm]
            base = data["base"]
            for item in (base, row):
                check(
                    len(item["correct"]) == 32
                    and all(type(v) is int and v in (0, 1) for v in item["correct"]),
                    "Invalid counts",
                )
                check(
                    len(item["unique_fourgrams"]) == 8
                    and all(
                        type(v) is int and 0 < v <= 253
                        for v in item["unique_fourgrams"]
                    ),
                    "Invalid rollout",
                )
                check(
                    item["labels"] == base["labels"]
                    and len(item["choice_logits"]) == 32,
                    "Invalid choices",
                )
                check(
                    item["correct"]
                    == [
                        int(max(range(4), key=s.__getitem__) == y)
                        for s, y in zip(
                            item["choice_logits"], item["labels"], strict=True
                        )
                    ],
                    "Wrong prediction",
                )
            check(
                stats["correct"] == sum(row["correct"])
                and stats["ppl_ratio"] == row["ppl"] / base["ppl"]
                and stats["repeat_delta"]
                == (sum(base["unique_fourgrams"]) - sum(row["unique_fourgrams"]))
                / (8 * 253),
                "Invalid summary",
            )
            audit(row, base, stats)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--human-authorization")
    args = parser.parse_args()
    verify()
    if args.replay:
        check(bool(args.human_authorization), "Missing authorization")
        replay(args.replay, args.human_authorization)
        print("Held-out replay verified.")
    else:
        check(not args.human_authorization, "Authorization only for replay")
        print("Development freeze verified. Stage 2 remains sealed.")
