"""Verify the paired confirmation register independently of the frozen open selector."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pilot
from pilot.custody import canonical, sha
from pilot.replay import package_hashes, read

Record = dict[str, Any]
PRIOR = Path(pilot.__file__).with_name("split.json")
SPLIT = Path(__file__).with_name("split.json")
AUDIT = "results/confirmation_audit.json"
REFERENCES = "results/hard_references.json"
# Both runners must replay the same draw, even if one study is rebound separately.
AUDIT_SHA256 = "c4f4e5de67230341eabe2134303a1c831a128607499a4b983e32654a9f3e0184"
REFERENCES_SHA256 = "d7c7a9370eec2be8dddf9a7c5150db020063e2a8c25cae1ffe61f972b5f27cb4"


def package_commitment(root: Path) -> Record:
    """Bind every relative path and file hash in the locked workspace inventory."""
    files = package_hashes(root)
    value = hashlib.sha256(canonical(files)).hexdigest()
    if (
        len(files) != 102
        or value != "dbd0d7d8d32f44f24ffcc424b152efa11fe9f73f19580ee20b52192b0c8b2675"
    ):
        raise ValueError("Workspace package drift")
    return {"count": len(files), "sha256": value}


def sizes(split: Record) -> dict[str, int]:
    return {
        task: sum(len(row["reserved"]) for row in groups.values())
        for task, groups in split.items()
    }


def validate_screen(row: Record, count: int) -> None:
    if (
        row["count"] != count
        or row["overlaps"] != 0
        or not -1 <= row["lexical"] < 0.50
        or not -1 <= row["dense"] < 0.50
    ):
        raise ValueError("Confirmation bank overlap")


def verify_panel(study: Path) -> Record:
    prior = read(PRIOR)
    path = study / "split.json"
    split = read(path)
    audit = read(study / AUDIT)
    refs = read(study / REFERENCES)
    if (
        sha(path) != audit["split_sha256"]
        or sha(PRIOR) != audit["prior_sha256"]
        or audit["screened"] != 25471
        or audit["tokenizers"] != 3
        or split.keys() != prior.keys()
        or split.keys() != audit["counts"].keys()
    ):
        raise ValueError("Unbound confirmation split")
    for task, groups in split.items():
        if (
            groups.keys() != prior[task].keys()
            or groups.keys() != audit["counts"][task].keys()
        ):
            raise ValueError("Unexpected subtask inventory")
        for name, row in groups.items():
            old = prior[task][name]
            ids = row["reserved"]
            if (
                set(row) != {"open", "reserved"}
                or row["open"] != old["open"]
                or len(ids) != len(set(ids))
                or len(ids) > len(row["open"])
                or any(type(i) is not int or i < 0 for i in ids)
                or set(ids).intersection(old["open"] + old["reserved"])
                or {k: len(v) for k, v in row.items()} != audit["counts"][task][name]
            ):
                raise ValueError("Reused or changed selection")
    counts = sizes(split)
    n = sum(counts.values())
    for side, left, right in [
        ("cross_split", 336, n),
        ("cross_version", 584, n),
        ("spent", 330, n),
        ("mbpp_release", 16, counts["mbpp"]),
    ]:
        row = audit[side]
        if (
            (row["left"], row["right"]) != (left, right)
            or not -1 <= row["max_cosine"] < 0.85
            or any(
                row[k] != 0 for k in ("exact", "word8", "token8", "verbatim50", "ast")
            )
        ):
            raise ValueError("Cross-panel overlap")
    for bank, length in [
        ("worked", 448),
        ("development_prose", 4),
        ("spent_retention", 68),
        ("frozen_vocabulary_retention", 68),
        ("blueprint_retention", 68),
    ]:
        check = audit["screens"][bank]
        if check["size"] != length or check["open"]["count"] != 336:
            raise ValueError("Incomplete bank screen")
        validate_screen(check["open"], 336)
        validate_screen(check["reserved"], n)
    validate_screen(audit["fresh_retention"], 68)
    ids = sorted(split["bigcodebench"]["bigcodebench"]["reserved"])
    selected = refs["selected"]
    pool = refs["pool"]
    if (
        not ids
        or len(pool["failed_tasks"]) != len(refs["excluded_indices"])
        or pool["gt_pass_rate"] != (148 - len(pool["failed_tasks"])) / 148
        or selected["image_id"] != pool["image_id"]
        or len(set(selected["task_ids"])) != len(ids)
        or set(selected["task_ids"]) & set(pool["failed_tasks"])
        or selected["indices"] != ids
        or set(ids) & set(refs["excluded_indices"])
        or selected["gt_pass_rate"] != 1
        or selected["failed_tasks"]
        or refs["version"] != "0.2.5"
        or refs["count"] != 148
        or refs["block_network"] is not True
        or refs["gpu"] is not None
    ):
        raise ValueError("Unverified offline reference")
    if (
        sha(study / AUDIT) != AUDIT_SHA256
        or sha(study / REFERENCES) != REFERENCES_SHA256
    ):
        raise ValueError("Confirmation differs from the shared panel")
    return split
