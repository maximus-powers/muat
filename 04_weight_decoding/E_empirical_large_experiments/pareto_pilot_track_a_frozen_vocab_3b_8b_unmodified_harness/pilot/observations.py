"""Verify partial stock and donor observations without a freeze or Modal access."""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any

from .custody import A, B, sha
from .replay import read, screen_complete


def verify_runs(study: Path) -> dict[str, Any]:
    path = study / "results" / "prompt_screen.json"
    report = read(path)
    screen_complete(report)
    data = read(study / "results" / "development_runs.json")
    if data["screen_sha256"] != sha(path):
        raise ValueError("Prompt screen drift")
    runs: dict[str, Any] = data["runs"]
    for name, row in runs.items():
        if not re.fullmatch("fc-[A-Za-z0-9]+", row["call_id"]):
            raise ValueError("Missing call identity")
        if "metrics" in row:
            task = row["task"]
            ids = list(range(report[task]["count"]))
            random.Random(42).shuffle(ids)
            if (
                task not in {"aime24", "aime25", "math_500"}
                or row["indices"] != ids[:8]
                or 0 in ids[:8]
                or len(row["metrics"]) != 8
                or row["version"] != "0.13.0"
                or any(
                    not re.fullmatch("[a-f0-9]{64}", row[key])
                    for key in (
                        "details_sha256",
                        "raw_output_sha256",
                        "checkpoint_sha256",
                    )
                )
            ):
                raise ValueError("Invalid LightEval receipt")
            scores = []
            for metric in row["metrics"]:
                values = [v for k, v in metric.items() if k.startswith("pass@k:k=1")]
                if (
                    len(values) != 1
                    or values[0] not in (0, 1)
                    or any(v != values[0] for v in metric.values())
                ):
                    raise ValueError("Invalid single-generation item metrics")
                scores.append(values[0])
            print(task, {row["arm"]: sum(scores)})
        if "mink" in row:
            gaps = row["mink"]
            if (
                gaps.keys() != report.keys()
                or not all(math.isfinite(v) for v in gaps.values())
                or row["eligible"] is not (max(gaps.values()) <= 2)
            ):
                raise ValueError("Invalid donor screen")
        if "files" in row:
            files = row["files"]
            if not any(k.endswith(".safetensors") for k in files) or any(
                not re.fullmatch("[a-f0-9]{64}", v) for v in files.values()
            ):
                raise ValueError("Unbound weights")
        if "rollouts" in row:
            stats = row["rollouts"]
            if (
                stats["count"] < 64
                or not 0 < row["ppl"] < math.inf
                or not 0 <= stats["eos_rate"] <= 1
                or not 0 <= stats["repetition_rate"] <= 1
            ):
                raise ValueError("Invalid calibration")
        if "guard_pass" in row:
            stats = row["rollouts"]
            base = runs[name.split("-")[0]]
            ref = base["rollouts"]
            passed = (
                stats["count"] == ref["count"]
                and 0 < row["ppl"] / base["ppl"] <= 1.005
                and stats["repetition_rate"] <= ref["repetition_rate"]
                and ref["eos_rate"] >= 0.5
                and stats["eos_rate"] >= max(0.5, ref["eos_rate"] - 0.01)
            )
            if row["guard_pass"] is not passed:
                raise ValueError("Inconsistent control guard")
        if "items" in row:
            size = {"leaderboard_bbh": 192, "leaderboard_musr": 24, "ifeval": 8}[
                row["task"]
            ]
            items = row["items"]
            if (
                len(items) != size
                or len(row["logs"]) != size // 8
                or not all(
                    re.fullmatch("[a-f0-9]{64}", k) and v in (0, 1)
                    for k, v in items.items()
                )
                or row["score"] != sum(items.values()) / size
            ):
                raise ValueError("Invalid stock vector for " + name)
    return runs


def check_both() -> None:
    parent = Path(__file__).resolve().parents[2]
    left, right = (verify_runs(parent / study) for study in (A, B))
    for arm in ("1.5B", "3B", "7B"):
        for field in ("rollouts", "revision", "ppl", "parameters"):
            if left[arm][field] != right[arm][field]:
                raise ValueError("Stock capture disagreement")
    groups: dict[str, dict[str, Any]] = {}
    for row in [*left.values(), *right.values()]:
        if "items" in row:
            group = groups.setdefault(row["task"], {})
            if row["arm"] in group:
                raise ValueError("Duplicate stock result")
            group[row["arm"]] = row["items"]
    for task, group in groups.items():
        if len({frozenset(v) for v in group.values()}) != 1:
            raise ValueError("Unmatched open IDs")
        print(task, {arm: sum(items.values()) for arm, items in group.items()})
    print("Partial observations verified. No development freeze asserted.")


if __name__ == "__main__":
    check_both()
