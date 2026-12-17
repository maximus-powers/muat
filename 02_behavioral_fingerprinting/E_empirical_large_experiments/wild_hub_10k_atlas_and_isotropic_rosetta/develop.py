"""Assemble every open disposition and the predeclared diagnostics."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from analyze import analyze, check_panel, infrastructure, paired_charts
from behavioral_fingerprinting.wild_10k_atlas_cartographer import benchmark
from diagnostics import screen, study
from score_frozen import config, emit, read

Row = dict[str, Any]


def measured_donors(records: list[Row], headers: list[Row]) -> list[Row]:
    """Keep failed attempts for coverage, never as inputs to Min-K."""
    donors = []
    for row in records:
        if ("fingerprint" in row) != ("canaries" in row):
            raise ValueError(
                "incomplete donor: fingerprint and canaries required together"
            )
        if "fingerprint" in row:
            donors.append(row)
    if not donors:
        failures = records or headers
        fields = ("reason", "gate", "error", "status")
        reasons = {
            next((str(r[k]) for k in fields if r.get(k)), "unknown") for r in failures
        }
        cause = (
            "infrastructure"
            if any(map(infrastructure, failures))
            else "no eligible measurements"
        )
        raise ValueError(f"no measured donors ({cause}): {', '.join(sorted(reasons))}")
    return donors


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
        if entry.get("reason") == "NotImplementedError":
            entry = dict(entry, error="excluded")
        if infrastructure(h) or infrastructure(entry):
            status = "infrastructure"
            entry = dict(entry, header_status=h["status"])
        elif "fingerprint" in entry:
            from eligibility import template_status

            entry = dict(
                entry, chat_template_status=template_status(entry["chat_template"])
            )
            status = "measured"
        elif entry:
            status = str(entry.get("error", entry.get("gate", "infrastructure")))
        elif h["status"] == "mirror":
            status = "mirror"
        else:
            status = "excluded"
        rows.append(
            dict(
                entry,
                repo=name,
                revision=h["revision"],
                status=status,
                attempted=name in by_name,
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
    import sys

    sys.path.append(
        str(
            root.parents[2]
            / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
        )
    )
    from eligibility import eligibility
    from receipt import receipt, reconcile

    jobs = {
        p.stem: read(p)
        for p in folder.glob("*.json")
        if p.stem.startswith(
            ("batch", "giant", "atlas-templates", "charts", "parity", "extended")
        )
    }
    if "atlas-templates" in jobs:
        records = reconcile(records, jobs["atlas-templates"])
    records.extend(read(folder / f"giant{n}.json") for n in (32, 72))
    measured = measured_donors(records, headers)
    blocked = set(read(root / "results/screening.json")["excluded"])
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
        "atlas": study(measured, headers, cfg["cosine_distance"], blocked),
    }
    emit(root / "results/eligibility.json", eligibility(measured))
    emit(root / "results/compute_cost_receipt.json", receipt(jobs, records))
    emit(root / "results/open.json", {"rows": rows})
    emit(root / "results/development.json", summary)
    print(coverage, controls, summary["swap"])


if __name__ == "__main__":
    import sys

    develop(Path(__file__).resolve().parent, Path(sys.argv[1]))
