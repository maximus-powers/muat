"""Repeat the offline, CPU-only BigCodeBench reference checks. Never load a checkpoint."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import modal

import bigcode_open
from pilot.custody import canonical
from pilot.replay import read
from reserved_panel import REFERENCES, SPLIT

HERE = Path(__file__).parent


def parse(log: str, names: list[str]) -> dict[str, Any]:
    rates = re.findall(r"Groundtruth pass rate: ([0-9.]+)", log)
    rejected = re.findall(r"Failed tasks: (\[.*?\])", log)
    if (
        len(rates) != 1
        or len(rejected) > 1
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError("Incomplete reference report")
    failed = sorted(ast.literal_eval(rejected[0])) if rejected else []
    rate = (len(names) - len(failed)) / len(names)
    if (
        not set(failed) <= set(names)
        or len(set(failed)) != len(failed)
        or rates[0] != f"{rate:.3f}"
        or f"{len(names)}/{len(names)}" not in log
    ):
        raise ValueError("Invalid reference report")
    return {"gt_pass_rate": rate, "failed_tasks": failed}


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = read(bigcode_open.SOURCES)["bigcodebench"]
    path = hf_hub_download(
        spec["dataset"],
        spec["files"][0],
        revision=spec["revision"],
        repo_type="dataset",
    )
    rows = pq.read_table(path).to_pylist()
    expected = read(HERE / REFERENCES)
    selected = sorted(read(SPLIT)["bigcodebench"]["bigcodebench"]["reserved"])
    app = modal.App("muat-offline-hard-references")
    check = app.function(
        image=bigcode_open.image(),
        gpu=None,
        cpu=8,
        memory=65536,
        timeout=1800,
        block_network=True,
        restrict_modal_access=True,
        serialized=True,
        include_source=False,
        retries=0,
    )(bigcode_open.check)
    with app.run():
        for key, indices in (("pool", list(range(len(rows)))), ("selected", selected)):
            data = b"".join(canonical(rows[i]) for i in indices)
            if hashlib.sha256(data).hexdigest() != expected[key]["input_sha256"]:
                raise ValueError("Hard reference input drift")
            names = [rows[i]["task_id"] for i in indices]
            report = parse(check.remote(data), names)
            print(key, json.dumps(report, sort_keys=True))
            if any(report[k] != expected[key][k] for k in report):
                raise ValueError("Offline references changed")


if __name__ == "__main__":
    main()
