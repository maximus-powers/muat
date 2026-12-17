"""Prequential donor admission and assessment on disjoint items."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from eligibility import verify_template
from statistics_panel import ARMS, report

ROOT = Path(__file__).parent
Row = dict[str, Any]
MIN_RESERVED_MEASURED = 50
MAX_INFRA_PERCENT = 10


def cohort_counts(
    headers: list[Row], rows: list[Row], *, sealed: bool
) -> dict[str, int]:
    """Check roster coverage and reconstruct the sealed contrast from measured rows."""
    eligible = {r["repo"]: r["stage"] for r in headers if r["status"] == "eligible"}
    if len(rows) != len(eligible) or {r["repo"] for r in rows} != eligible.keys():
        raise ValueError("incomplete or cross-cohort inference")
    if not sealed:
        return {}

    measured = {1: 0, 2: 0}

    transport = re.compile(
        r"timeout|connection|ssl|chunked|short_read|inconsistent_range|bad_digest|"
        r"metadata_error_|transport|protocolerror|oserror|unavailable|http_(?!(?:401|403|404|410|451)\b)",
        re.IGNORECASE,
    )
    failures = sum(
        h["stage"] == 2 and transport.search(h["status"]) is not None for h in headers
    )
    for row in rows:
        stage = eligible[row["repo"]]
        gate = row.get("gate")
        if gate == "pass":
            fingerprint = row.get("fingerprint", [])
            correct = row.get("correct", [])
            if (
                "error" in row
                or len(fingerprint) != 256
                or any(
                    len(item) != 4
                    or any(
                        type(x) not in (int, float) or not math.isfinite(x)
                        for x in item
                    )
                    for item in fingerprint
                )
                or len(correct) != 320
                or any(type(x) is not int or x not in (0, 1) for x in correct)
            ):
                raise ValueError("invalid measured donor")
            verify_template(row)
            measured[stage] += 1
        elif stage == 2 and ("error" in row or gate not in ("nonfinite", "collapsed")):
            # Unknown failures count against health, never as scientific exclusions.
            failures += row.get("error") != "excluded" or bool(
                transport.search(str(row.get("reason", "")))
            )
    reserved = sum(stage == 2 for stage in eligible.values())
    if measured[2] < MIN_RESERVED_MEASURED:
        raise ValueError(f"insufficient reserved cohort: {measured[2]} measured")
    if 100 * failures > MAX_INFRA_PERCENT * reserved:
        raise ValueError(f"reserved infrastructure failures: {failures}/{reserved}")
    return {
        "n_open_measured": measured[1],
        "n_reserved_measured": measured[2],
        "n_infra_failures": failures,
    }


def irt(reference: list[Row], row: Row) -> float:
    """Smoothed one-parameter logistic model. Use 16 balanced anchors of 64."""
    rates = [
        (1 + sum(r["correct"][i] for r in reference)) / (len(reference) + 2)
        for i in range(64)
    ]
    difficulties = [math.log((1 - p) / p) for p in rates]
    idx = [i for i in range(64) if i % 16 < 4]
    observed: int = sum(row["correct"][i] for i in idx)
    lo, hi = -8.0, 8.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if sum(1 / (1 + math.exp(difficulties[i] - mid)) for i in idx) < observed:
            lo = mid
        else:
            hi = mid
    return (
        observed
        + sum(
            1 / (1 + math.exp(d - mid))
            for i, d in enumerate(difficulties)
            if i not in idx
        )
    ) / 64


def atlas(reference: list[Row], row: Row) -> float:
    distances: list[float] = [
        sum(
            (x - y) ** 2
            for a, b in zip(row["fingerprint"], r["fingerprint"])
            for x, y in zip(a, b)
        )
        / 1024
        for r in reference
    ]
    weights = [1 / (0.1 + d) for d in distances]
    return sum(
        w * float(mean(r["correct"][:64])) for w, r in zip(weights, reference)
    ) / sum(weights)


def diagnose(reference: list[Row], rows: list[Row]) -> list[Row]:
    from behavioral_algebra.wild_hub_ingestor import (
        BenchmarkContaminationQuarantine as Screen,
    )

    results = []
    for r in rows:
        clean = [x for x in reference if x["repo"] != r["repo"]]
        if len(clean) < 4:
            raise ValueError("insufficient calibration")
        pred = irt(clean, r)
        expected = atlas(clean, r)
        errors = [
            mean(x["correct"][:64]) - atlas([y for y in clean if y != x], x)
            for x in clean
        ]
        sigma = max(1 / 64, stdev(errors))
        observed = mean(r["correct"][:64])
        record: Row = {
            "repo": r["repo"],
            "irt": pred,
            "observed": observed,
            "atlas": expected,
            "sigma": sigma,
            "residual": (observed - expected) / sigma,
        }
        for key in ("evidence", "decoy"):
            decision = Screen.decide(r[key], observed, expected, sigma)
            record[key] = {
                "oren": decision.order_flag,
                "min_k": decision.canary_flag,
                "residual": decision.residual_flag,
                "union": decision.quarantined,
            }
        results.append(record)
    return results


def select(rows: list[Row], arm: str, incumbent: list[Row] | None) -> list[Row]:
    if not rows:
        raise ValueError("empty pool")
    blocked = set(
        json.loads((ROOT / "results/screening.json").read_bytes())["excluded"]
    )
    allowed = [i for i in range(64, 192) if i + 256 not in blocked]
    default = max(rows, key=lambda r: sum(r["correct"][i] for i in allowed))
    if arm == "best_single_clean":
        return [default] * 4
    winners = list(incumbent or [default] * 4)
    for j, base in enumerate(winners):
        margin = 0.0
        for other in rows:
            delta = [
                other["correct"][i] - base["correct"][i] for i in allowed if i % 4 == j
            ]
            lower = mean(delta) - 1.96 * stdev(delta) / math.sqrt(len(delta))
            if lower > margin:
                margin = lower
                winners[j] = other
    return winners


def analyze(headers: list[Row], data: Row, sealed: bool = False) -> Row:
    ordered = sorted(headers, key=lambda r: r["stage"])
    positions = {r["repo"]: i + 1 for i, r in enumerate(ordered)}
    counts = cohort_counts(
        ordered if sealed else ordered[:500], data["rows"], sealed=sealed
    )
    donors = sorted(
        [r for r in data["rows"] if r.get("gate") == "pass"],
        key=lambda r: positions[r["repo"]],
    )

    if not sealed:
        for donor in donors:
            verify_template(donor)
    reference = [r for r in donors if positions[r["repo"]] <= 100]
    diagnostics = diagnose(reference, donors)
    curve: dict[str, dict[str, list[int]]] = {}
    selection: Row = {}
    last: dict[str, list[Row]] = {}
    for n in [100, 300, 500, 1000] if sealed else [100, 300, 500]:
        scores = {}
        selection[str(n)] = {}
        for arm in ARMS:
            flag = arm if arm in ("oren", "min_k") else "union"
            pool = [
                r
                for r, d in zip(donors, diagnostics)
                if r["chat_template"]
                and positions[r["repo"]] <= n
                and (arm == "unquarantined" or not d["evidence"][flag])
            ]
            last[arm] = select(pool, arm, last.get(arm))
            scores[arm] = [last[arm][i % 4]["correct"][i] for i in range(192, 320)]
            selection[str(n)][arm] = {
                "admitted": len(pool),
                "winners": [x["repo"] for x in last[arm]],
            }
        curve[str(n)] = scores
    stats = report(curve)
    count = len(donors)
    checks = {
        k: {
            "recall": sum(d["decoy"][k] for d in diagnostics) / count,
            "fpr": sum(d["evidence"][k] for d in diagnostics) / count,
        }
        for k in ("oren", "min_k", "residual", "union")
    }
    return {
        **counts,
        "donors": count,
        "diagnostics": diagnostics,
        "screen": checks,
        "irt_mae": mean(abs(r["irt"] - r["observed"]) for r in diagnostics),
        "selection": selection,
        "curve": curve,
        "report": stats,
        "monotone": all(
            x["increment"]["delta"] >= 0 for x in stats.values() if "increment" in x
        ),
        "passes_screen": checks["union"]["recall"] >= 0.95
        and checks["union"]["fpr"] <= 0.05,
    }


if __name__ == "__main__":
    start = time.process_time()
    root = ROOT / "results"
    headers = json.loads((root / "headers.json").read_text())["rows"]
    analysis = analyze(headers, json.loads((root / "open.json").read_text()))
    analysis["cpu_seconds"] = time.process_time() - start
    (root / "development.json").write_text(
        json.dumps(analysis, allow_nan=False, sort_keys=True) + "\n"
    )
    print(
        {
            k: v
            for k, v in analysis.items()
            if k not in ("diagnostics", "curve", "selection")
        }
    )
