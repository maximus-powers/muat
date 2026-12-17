"""Assemble every open disposition and the predeclared diagnostics."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from analyze import analyze, check_panel, paired_charts
from behavioral_fingerprinting.wild_10k_atlas_cartographer import benchmark
from diagnostics import screen, study
from score_frozen import config, emit, read

Row = dict[str, Any]


def dispositions(headers: list[Row], records: list[Row]) -> list[Row]:
    by_name = {r["repo"]: r for r in records}
    if len(by_name) != len(records) or set(by_name) != {
        r["repo"] for r in headers if r["status"] in ("eligible", "stream")
    }:
        raise ValueError("attempt mismatch")
    rows = []
    for h in headers:
        name = h["repo"]
        entry = by_name.get(name, {})
        if "fingerprint" in entry:
            status = "measured"
        elif entry:
            status = str(entry.get("error", entry.get("gate", "infrastructure")))
        elif h["status"] == "mirror":
            status = "mirror"
        elif h["status"].startswith(
            (
                "range_http_5",
                "range_http_429",
                "metadata_error",
                "ReadTimeout",
                "ConnectionError",
            )
        ):
            status = "infrastructure"
        else:
            status = "excluded"
        rows.append(
            dict(
                entry,
                repo=name,
                revision=h["revision"],
                status=status,
                attempted=bool(entry),
            )
        )
    return rows


def develop(root: Path, folder: Path) -> None:
    roster = read(root / "manifest.json")
    headers = read(root / "headers.json")
    check_panel(roster, headers)
    cfg = config(root)
    records = [r for i in range(6) for r in read(folder / f"batch{i}.json")["rows"]]
    if any("initial_status" in r and r["status"] == "eligible" for r in headers):
        records.extend(
            dict(r, extended=True) for r in read(folder / "extended.json")["rows"]
        )
    records.extend(read(folder / f"giant{n}.json") for n in (32, 72))
    measured = [r for r in records if "fingerprint" in r]
    controls = screen(measured)
    rows = dispositions(headers, records)
    coverage = analyze(roster, rows, cfg, reserved=False)
    swaps = [r["swap_s"] for r in records if "swap_s" in r]
    charts = benchmark(read(root / "results/charts.json"))
    summary = {
        "charts": charts,
        "paired": paired_charts(charts),
        "controls": controls,
        "coverage": coverage,
        "swap": {
            "count": len(swaps),
            "median_ms": 1000 * statistics.median(swaps),
            "max_ms": 1000 * max(swaps),
            "over_limit": sum(s >= 0.5 for s in swaps),
        },
        "atlas": study(measured, headers, cfg["cosine_distance"]),
    }
    emit(root / "results/open.json", {"rows": rows})
    emit(root / "results/development.json", summary)
    print(coverage, controls, summary["swap"])


if __name__ == "__main__":
    import sys

    develop(Path(__file__).resolve().parent, Path(sys.argv[1]))
