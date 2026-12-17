"""Account for open collection and pilot runs, separating metered time from budgets."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).parent / "results"


def load(name: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads((ROOT / (name + ".json")).read_text())
    return value


def timing(rows: list[dict[str, Any]], key: str, target: float) -> dict[str, Any]:
    samples = [r[key] for r in rows if key in r]
    return {
        "n": len(samples),
        "median_s": median(samples),
        "max_s": max(samples),
        "limit_s": target,
        "misses": sum(x >= target for x in samples),
    }


def costs() -> dict[str, Any]:
    headers = load("headers")
    pilot = load("pilot")
    run = load("open")
    rows = run["rows"]
    mirrors = [
        r for r in headers["rows"] if r["status"] == "mirror" and r["stage"] == 1
    ]
    interrupted = 150
    gpu_budget = interrupted + pilot["dispatch_seconds"] + run["dispatch_seconds"]
    driver = int(Path("/sys/fs/cgroup/cpuacct/cpuacct.usage").read_text()) / 1e9
    worker = pilot["cpu_seconds"] + run["cpu_seconds"]
    return {
        "gpu": "L4",
        "usd_per_gpu_hour": 0.8,
        "cpu_rate_assumed_usd": 0,
        "cpu_seconds": driver + worker,
        "driver_cpu_seconds_at_freeze": driver,
        "completed_worker_cpu_seconds": worker,
        "gpu_seconds": gpu_budget,
        "completed_worker_gpu_seconds": run["gpu_seconds"] + pilot["gpu_seconds"],
        "interrupted_dispatch_upper_seconds": interrupted,
        "estimated_usd": round(gpu_budget * 0.80 / 3600, 6),
        "scope": "Dispatch time includes cold start. The interrupted attempt ran from 00:33:06 to 00:35:35 UTC. Its CPU time is unavailable. CPU accounting includes the driver cgroup up to this snapshot, including tests, plus completed L4 processes. Excludes image builds and separate preflight containers. This is a budget estimate, not an invoice.",
        "retained_weight_blobs": run["retained_blobs"] + pilot["retained_blobs"],
        "bytes_saved_by_range_dedup": sum(r["size"] - r["read"] for r in mirrors),
        "open_mirror_bytes": sum(r["size"] for r in mirrors),
        "open_mirrors": len(mirrors),
        "scan_bytes": sum(r["read"] for r in headers["rows"]),
        "scan_cpu_seconds": headers["cpu_seconds"],
        "initial_scan_bytes": run["initial_survey"]["read"],
        "initial_scan_cpu_seconds": run["initial_survey"]["cpu_seconds"],
        "gate": timing(rows, "gate_s", 0.1),
        "swap": timing(rows, "swap_s", 0.5),
    }


if __name__ == "__main__":
    (ROOT / "compute_cost_receipt.json").write_text(
        json.dumps(costs(), indent=2, sort_keys=True) + "\n"
    )
