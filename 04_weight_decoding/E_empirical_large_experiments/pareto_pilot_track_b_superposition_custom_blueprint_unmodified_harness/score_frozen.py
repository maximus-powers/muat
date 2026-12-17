"""Replay the emitted JSON bundle with the Python standard library alone."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(payload: Any) -> Any:
    return json.loads(json.dumps(payload, allow_nan=False))


def write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(canonical(payload), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def paired(groups: list[list[int]], seed: int) -> int:
    """Lower 5% empirical quantile on integer paired sums, stratified by task."""
    if not groups or any(
        not g or any(type(i) is not int or abs(i) > 1 for i in g) for g in groups
    ):
        raise ValueError("Invalid paired differences")
    rng = random.Random(seed)
    draws = [sum(sum(rng.choices(g, k=len(g))) for g in groups) for _ in range(10000)]
    return sorted(draws)[499]


def summarize(
    records: dict[str, Any], cfg: dict[str, Any], count: int
) -> dict[str, Any]:
    if (
        set(records) != set(cfg["arms"])
        or len({r["panel"] for r in records.values()}) != 1
    ):
        raise ValueError("Mismatched arms or evaluation panels")
    summary: dict[str, Any] = {}
    baseline = records["1.5B"]
    for arm, r in records.items():
        scores = r["scores"]
        if (
            set(scores) != set(cfg["tasks"])
            or any(
                len(g) != count or any(type(x) is not int or x not in (0, 1) for x in g)
                for g in scores.values()
            )
            or len(r["repeated"]) != 4
            or any(type(x) is not int or not 0 <= x <= 252 for x in r["repeated"])
            or not 0 < r["ppl"] < math.inf
            or type(r["params"]) is not int
            or r["params"] < 1
            or not re.fullmatch("[a-f0-9]{64}", r["panel"])
        ):
            raise ValueError("Invalid measurements")
        total = sum(map(sum, scores.values()))
        drift = sum(r["repeated"]) - sum(baseline["repeated"])
        ratio = r["ppl"] / baseline["ppl"]
        summary[arm] = {
            "params": r["params"],
            "correct": total,
            "score": total / (count * len(scores)),
            "ppl_ratio": ratio,
            "drift_pp": 100 * drift / 1012,
            "guards": ratio <= 1.010 and 100 * drift <= 1012,
        }
    candidate = records["sequence"]
    ref = records["3B"]
    differences = [
        [
            a - b
            for a, b in zip(candidate["scores"][name], ref["scores"][name], strict=True)
        ]
        for name in sorted(cfg["tasks"])
    ]
    lower = paired(differences, cfg["seed"])
    displacement = (
        lower > 0
        and summary["sequence"]["guards"]
        and 3 * candidate["params"] <= 2 * ref["params"] <= 5 * candidate["params"]
    )
    return {"table": summary, "lower_sum": lower, "displacement": displacement}


def replay(root: Path) -> dict[str, Any]:
    binding = json.loads((root / "scorer_binding.json").read_text())
    if sha(root / "dev_freeze_manifest.json") != binding["manifest"]:
        raise ValueError("Manifest mismatch")
    manifest = json.loads((root / "dev_freeze_manifest.json").read_text())
    if (
        sha(root / "validation.json") != manifest["validation"]
        or sha(root / "score_frozen.py") != binding["study"]["score_frozen.py"]
    ):
        raise ValueError("Replay inputs changed")
    records = json.loads((root / "validation.json").read_text())
    cfg = manifest["config"]
    if any(row["panel"] != manifest["open_digest"] for row in records.values()):
        raise ValueError("Panel drift")
    result = summarize(records, cfg, cfg["open_count"])
    if result != manifest["summary"]:
        raise ValueError("Score drift")
    return result


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).resolve().parent), sort_keys=True))
