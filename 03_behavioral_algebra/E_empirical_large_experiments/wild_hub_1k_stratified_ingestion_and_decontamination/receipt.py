"""Function execution at the stated L4 rate. Startup and CPU charges are excluded."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

Row = dict[str, Any]


def timing(rows: list[Row], key: str, target: float) -> Row:
    samples = [r[key] for r in rows if key in r]
    return {
        "n": len(samples),
        "median_s": median(samples),
        "max_s": max(samples),
        "limit_s": target,
        "misses": sum(x >= target for x in samples),
    }


def receipt(jobs: dict[str, Row], rows: list[Row]) -> Row:
    elapsed = sum(job["worker_seconds"] for job in jobs.values())
    return {
        "gpu": "L4",
        "usd_per_gpu_hour": 0.8,
        "gpu_seconds": elapsed,
        "estimated_usd": elapsed * 0.8 / 3600,
        "calls": {
            k: {field: v[field] for field in ("fc_id", "worker_seconds")}
            for k, v in jobs.items()
        },
        "gate": timing(rows, "gate_s", 0.08),
        "swap": timing(rows, "swap_s", 0.5),
        "scope": "Completed worker execution only. Excludes startup, CPU, storage and transfer.",
    }


def reconcile(rows: list[Row], supplement: Row) -> list[Row]:
    """Replace exactly the failed template attempts, without choosing between scores."""
    updates = {r["repo"]: r for r in supplement["rows"]}
    if len(updates) != len(supplement["rows"]) or set(updates) != {
        r["repo"] for r in rows if r.get("reason") == "broken_chat"
    }:
        raise ValueError("template cohort mismatch")
    return [
        dict(updates[r["repo"]], template_recheck=True) if r["repo"] in updates else r
        for r in rows
    ]


if __name__ == "__main__":
    import sys

    folder = Path(__file__).resolve().parent / "results"
    job = json.loads((folder / "open.json").read_bytes())
    jobs = {"collection": job}
    if len(sys.argv) == 2:
        source = Path(sys.argv[1])
        job = json.loads((source / "small.json").read_bytes())
        jobs = {
            "collection": job,
            "templates": json.loads((source / "small-templates.json").read_bytes()),
        }
        job["rows"] = reconcile(job["rows"], jobs["templates"])
        (folder / "open.json").write_text(
            json.dumps(job, allow_nan=False, separators=(",", ":")) + "\n"
        )
    (folder / "compute_cost_receipt.json").write_text(
        json.dumps(receipt(jobs, job["rows"]), sort_keys=True, indent=2) + "\n"
    )
