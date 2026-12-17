"""Run only in a separate network-disabled worker without study volume access."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def score(
    suite: str, rows: list[dict[str, Any]], batch: dict[str, Any]
) -> dict[str, Any]:
    if suite not in {"humaneval", "mbpp"} or [r["task_id"] for r in rows] != [
        r["task_id"] for r in batch["samples"]
    ]:
        raise ValueError("Mismatched program panel")
    with TemporaryDirectory() as root:
        directory = Path(root)
        for name, records in [("data", rows), ("samples", batch["samples"])]:
            (directory / (name + ".jsonl")).write_text(
                "".join(json.dumps(x) + "\n" for x in records)
            )
        env = {
            **os.environ,
            suite.upper() + "_OVERRIDE_PATH": str(directory / "data.jsonl"),
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evalplus.evaluate",
                "--dataset",
                suite,
                "--samples",
                "samples.jsonl",
                "--parallel",
                "4",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        results = json.loads((directory / "samples_eval_results.json").read_text())[
            "eval"
        ]
        if len(results) != len(rows) or any(len(x) != 1 for x in results.values()):
            raise ValueError("Expected one outcome per instance")
        details = [results[x["task_id"]][0] for x in rows]
        return dict(
            indices=batch["indices"],
            scores=[
                int(item["base_status"] == "pass" and item["plus_status"] == "pass")
                for item in details
            ],
            base=[item["base_status"] for item in details],
            plus=[item["plus_status"] for item in details],
        )
