"""Run one authorized upstream evaluator against a committed, disjoint panel."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import evaluate
from confirmation import validate_live
from installation import verify_installation
from metrics import INSTALLATIONS, canonical, check, sha
from evaluate import read, digest


def run(name: str, task: str) -> None:
    check(name == "closed", "Unexpected confirmation arm")
    panel = read(Path("/audit/panel.json"))
    check(sha(canonical(panel)) == os.environ["PANEL_COMMITMENT"], "Panel commitment")
    check(
        task in set(panel["ids"]) | {"retention"}
        and task not in ("gsm8k", "induction"),
        "Unexpected confirmation task",
    )
    root = Path("/audit/selection")
    names = {
        "open_ids.json",
        "row_map.json",
        "code_ids.json",
        "humaneval-open.jsonl",
        "mbpp-open.jsonl",
        "sources.json",
        "light_filter.py",
        "language.zip",
        "prose.json",
    }
    check(
        set(panel["files"]) == names
        and all(digest(root / k) == panel["files"][k] for k in names),
        "Sealed projections",
    )
    check(
        panel["files"]["light_filter.py"]
        == "80f57fb20897d392f223056dbf428c71dbfe1e9a1138e5550b6512ef63b3c6e0",
        "Unexpected question filter",
    )
    pkg = (
        "evalplus"
        if task in ("humaneval", "mbpp")
        else "lighteval"
        if task == "math_500"
        else "lm_eval"
    )
    dist = verify_installation(pkg)
    check(
        (dist["verified_files"], dist["installed_sha256"]) == INSTALLATIONS[pkg],
        "Evaluator drift",
    )
    evaluate.PANEL = root
    evaluate.PROSE = root / "prose.json"
    evaluate.run(name, task)
    receipt = Path("receipt.json")
    r = read(receipt)
    r["installation"] = dist
    r["panel_sha256"] = os.environ["PANEL_COMMITMENT"]
    if task == "retention":
        for row in r["witnesses"]:
            validate_live(row)
    receipt.write_bytes(canonical(r))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
