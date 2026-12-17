"""Deterministic paired analysis shared by development and dependency-free replay."""

from __future__ import annotations

import math
import random
import re
from typing import Any

Row = dict[str, Any]


def check_panel(roster: list[Row], headers: list[Row]) -> None:
    if (
        len(roster) != 10000
        or len({r["repo"].casefold() for r in roster}) != 10000
        or any(sum(r["stage"] == s for r in roster) != 5000 for s in (1, 2))
        or any(
            not re.fullmatch("[0-9a-f]{40}", r["revision"])
            or r["trust_remote_code"] is not False
            for r in roster
        )
    ):
        raise ValueError("roster")
    for r, h in zip((r for r in roster if r["stage"] == 1), headers, strict=True):
        if r["precision"] in ("NF4", "4BIT_TAG") and (
            h["precision"] != r["precision"] or h["parent_eligible"]
        ):
            raise ValueError("four-bit parent surrogate")
        if any(h[k] != v for k, v in r.items() if k != "precision"):
            raise ValueError("header identity")


def paired_interval(gains: list[int], draws: int = 5000) -> list[int]:
    if not gains or any(type(x) is not int for x in gains) or draws < 100:
        raise ValueError("paired counts")
    rng = random.Random(38071)
    totals = sorted(sum(rng.choices(gains, k=len(gains))) for _ in range(draws))
    return [totals[draws // 40], totals[-1 - draws // 40]]


def paired_charts(results: Row) -> Row:
    def counts(method: str) -> list[int]:
        hits = [v for p in results[method]["pairs"].values() for v in p["hits"]]
        if len(hits) != 6 or any(
            type(i) is not int or i not in (0, 1) for row in hits for i in row
        ):
            raise ValueError("hit rows")
        return [sum(group) for group in zip(*hits, strict=True)]

    first = counts("isotropic")
    comparisons = {}
    for method in results:
        deltas = [a - b for a, b in zip(first, counts(method), strict=True)]
        comparisons[method] = {"gain": sum(deltas), "interval": paired_interval(deltas)}
    return comparisons


# Keep transport evidence even when an upstream worker labels a row excluded.
_TRANSPORT = re.compile(
    r"inconsistent_range|http_(?!(?:401|403|404|410|451)\b)|metadata_error_|timeout|connection|chunkedencoding|sslerror|short_read|"
    r"bad_digest|network|transport|proxyerror|requestexception|protocolerror|httperror|"
    r"contentdecoding|toomanyredirects|incompleteread|brokenpipe|"
    r"gaierror|dns|oserror|unavailable|retryerror|urlerror|socket|"
    r"remote(disconnected|protocol)|readerror|writeerror|connecterror|nameresolution|"
    r"tls|certificateerror|streamconsumed|unrewindablebody|"
    r"(?:^|\D)(?:408|429|5[0-9]{2}|5xx)(?:\D|$)",
    re.IGNORECASE,
)


def infrastructure(row: Row) -> bool:
    return any(
        value == "infrastructure" or _TRANSPORT.search(str(value)) is not None
        for value in (
            row.get(k, "")
            for k in ("status", "error", "reason", "header_status", "gate")
        )
    )


def analyze(
    roster: list[Row], measurements: list[Row], config: Row, *, reserved: bool
) -> Row:
    stage = 2 if reserved else 1
    expected = {r["repo"]: r["revision"] for r in roster if r["stage"] == stage}
    if (
        len(measurements) != len(expected)
        or {r["repo"]: r["revision"] for r in measurements} != expected
    ):
        raise ValueError("cohort mismatch")
    measured = errors = quarantined = 0
    for row in measurements:
        status = row["status"]
        if infrastructure(row):
            errors += 1
        elif status == "measured":
            matrix = row["fingerprint"]
            if len(matrix) != config["probe_count"] or any(
                len(v) != 4
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in v)
                for v in matrix
            ):
                raise ValueError("invalid probes")
            if type(row["quarantine"]) is not bool:
                raise ValueError("quarantine")
            measured += 1
            quarantined += int(row["quarantine"])
        elif status not in ("excluded", "mirror", "nonfinite", "collapsed"):
            raise ValueError("invalid disposition")
    if reserved and (
        len(expected) != config["reserved"]
        or measured < config["minimum_reserved_measured"]
        or errors > len(expected) * config["maximum_reserved_infrastructure_fraction"]
    ):
        raise ValueError("reserved coverage")
    return {
        "measured": measured,
        "infrastructure": errors,
        "quarantined": quarantined,
        "total": len(expected),
    }


def verify_assignment(pair: Row, n: int) -> None:
    """An alternative bijection decomposes into cycles of reassigned columns.

    Every cycle must have strictly positive cost for uniqueness. The cheapest
    cycle is the second-best gap. Integer arithmetic preserves exact ties.
    """
    grid = pair["grid"]
    chosen = pair["assignment"]
    if (
        sorted(chosen) != list(range(n))
        or len(grid) != n
        or any(
            len(row) != n or any(type(x) is not int or abs(x) > 10**12 for x in row)
            for row in grid
        )
    ):
        raise ValueError("assignment grid")
    losses = [
        [grid[i][chosen[i]] - grid[i][chosen[j]] for j in range(n)] for i in range(n)
    ]
    paths = [row.copy() for row in losses]
    for k in range(n):
        via = paths[k]
        for row in paths:
            prefix = row[k]
            for j, value in enumerate(via):
                row[j] = min(row[j], prefix + value)
    gap = min(losses[i][j] + paths[j][i] for i in range(n) for j in range(n) if i != j)
    if gap < 0 or pair["min_gap"] != gap / 1e12 or pair["unique"] is not (gap > 0):
        raise ValueError("assignment certificate")
    correct = sum(i == j for i, j in enumerate(chosen)) if gap > 0 else None
    hits = [
        [int(sum(x >= row[i] for x in row) <= 5) for i, row in enumerate(matrix)]
        for matrix in (grid, list(zip(*grid)))
    ]
    if pair["correct"] != correct or pair["hits"] != hits:
        raise ValueError("retrieval mismatch")
