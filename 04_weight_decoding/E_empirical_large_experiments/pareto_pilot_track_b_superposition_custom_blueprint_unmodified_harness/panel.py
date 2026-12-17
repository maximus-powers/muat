"""Request only the designated row ranges, with pinned dataset revisions."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import asdict
from typing import Any

from behavioral_fingerprinting.decontamination import canonical_banks, scan_overlap

REVISIONS = {
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "arc_challenge": "210d026faf9955653af8916fad021475a3f00453",
    "ifeval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "hendrycks_math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "mmlu_pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
}


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def rows(config: dict[str, Any], *, confirmation: bool = False) -> dict[str, Any]:
    n = config["confirmation_count" if confirmation else "open_count"]
    offset = config["confirmation_start"] if confirmation else 0
    if not 0 < config["open_count"] <= config["confirmation_start"] or n < 1:
        raise ValueError("Invalid ranges")
    panel = {}
    for name, (repo, subset, split, *_) in config["tasks"].items():
        query = urllib.parse.urlencode(
            {
                "dataset": repo,
                "config": subset,
                "split": split,
                "offset": offset,
                "length": n,
            }
        )
        with urllib.request.urlopen(
            "https://datasets-server.huggingface.co/rows?" + query, timeout=60
        ) as response:
            if response.headers["x-revision"] != REVISIONS[name]:
                raise ValueError("Dataset revision changed")
            entries = json.load(response)["rows"]
        if [e["row_idx"] for e in entries] != list(range(offset, offset + n)) or any(
            e["truncated_cells"] for e in entries
        ):
            raise ValueError("Incomplete slice")
        panel[name] = [e["row"] for e in entries]
    return panel


def strings(item: Any) -> list[str]:
    if isinstance(item, dict):
        return strings(list(item.values()))
    if isinstance(item, list):
        return [s for part in item for s in strings(part)]
    return [item] if isinstance(item, str) and item.strip() else []


def check(banks: dict[str, list[str]], panel: dict[str, Any]) -> dict[str, Any]:
    reports = {}
    for task, items in panel.items():
        report = scan_overlap(banks, {task: strings(items)})
        if not report.passed:
            raise ValueError((task, report))
        reports[task] = asdict(report)
    return reports


def probes(panel: dict[str, Any]) -> dict[str, list[str]]:
    banks = canonical_banks()
    candidates = {
        "P_fit": [f"Compute {i} times {i + 3} = " for i in range(11, 19)]
        + [f">>> hex({i})\n" for i in range(11, 19)],
        "P_select": [f"Evaluate {i} squared = " for i in range(23, 27)]
        + [f">>> bin({i})\n" for i in range(23, 27)],
        "G_cov": list(banks["G_cov"]),
        "G_cal": list(banks["G_cal"]),
    }
    right = {name: strings(items) for name, items in panel.items()}
    result = {
        k: [p for p in group if scan_overlap({k: [p]}, right).passed]
        for k, group in candidates.items()
    }
    print({k: len(v) for k, v in result.items()})
    check(result, panel)
    return result
