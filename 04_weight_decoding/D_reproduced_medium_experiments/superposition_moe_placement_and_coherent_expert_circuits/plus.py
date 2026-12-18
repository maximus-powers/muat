"""Produce an isolated EvalPlus invocation and reduce its exact task outcomes."""

import json
from pathlib import Path
from typing import Any

from assets import CACHE
from pools import PLUS, digest, encode


def inputs(arm: str, suite: str) -> tuple[bytes, bytes]:
    row = json.loads(
        (
            CACHE
            / ("open" if arm in ("1.5B", "3B") else "comparisons")
            / arm
            / f"{suite}.json"
        ).read_bytes()
    )
    if (
        row["indices"]
        != json.loads((CACHE / "screen.json").read_bytes())["open_indices"][suite]
    ):
        raise ValueError("Wrong code panel")
    filename, expected = PLUS[suite]
    full = (CACHE / "public" / filename).read_bytes()
    if digest(full) != expected:
        raise ValueError("EvalPlus input drift")
    lines = full.splitlines()
    subset = [lines[i] for i in row["indices"]]
    ids = [json.loads(s)["task_id"] for s in subset]
    if [s["task_id"] for s in row["samples"]] != ids:
        raise ValueError("Unexpected codegen order")
    return b"\n".join(subset) + b"\n", b"".join(map(encode, row["samples"]))


def reduce_tasks(report: dict[str, Any], ids: list[str]) -> list[int]:
    if not ids or set(report["eval"]) != set(ids) or len(ids) != len(set(ids)):
        raise ValueError("Incomplete or duplicate code outcomes")
    scores = []
    for task in ids:
        (row,) = report["eval"][task]
        statuses = [row[k] for k in ("base_status", "plus_status")]
        if any(x not in ("pass", "fail", "timeout") for x in statuses):
            raise ValueError("Unknown outcome")
        scores.append(int(statuses == ["pass", "pass"]))
    return scores


if __name__ == "__main__":
    import sys

    arm, name = sys.argv[1:]
    problems, samples = inputs(arm, name)
    Path("problems.jsonl").write_bytes(problems)
    Path("samples.jsonl").write_bytes(samples)
