"""Select one lower-confidence-bound champion per behavioral vertex and suite."""

from __future__ import annotations

import json
import math
from statistics import mean, stdev
from typing import Any

from behavioral_fingerprinting.decontamination import BENCHMARKS
from paths import ATLAS, ROOT

from custody import emit, read
from eligibility import eligibility, verify_template
from panel import panel

Row = dict[str, Any]
VERTICES = ("sum", "difference", "maximum", "minimum")


def harvest(rows: list[Row], blocked: set[int]) -> tuple[Row, Row]:
    donors = [row for row in rows if row["status"] == "measured"]
    matrix = eligibility(donors)
    truth = panel(771343)[1]
    bounds: dict[str, list[float]] = {}
    giants = []
    for donor in donors:
        verify_template(donor)
        name = donor["repo"]
        if "verified_shards" in donor:
            giants.append(
                {
                    "repo": name,
                    "revision": donor["revision"],
                    "eligible": [s for s in BENCHMARKS if matrix[name][s]["eligible"]],
                }
            )
            continue
        if not donor["chat_template"]:
            continue
        picks = [max(range(4), key=v.__getitem__) for v in donor["fingerprint"]]
        scores = []
        for j in range(4):
            folds = [
                mean(
                    int(picks[i] == truth[i])
                    for i in range(j + 4 * f, 256, 32)
                    if i not in blocked
                )
                for f in range(8)
            ]
            scores.append(mean(folds) - 1.96 * stdev(folds) / math.sqrt(len(folds)))
        bounds[name] = scores
    revisions = {r["repo"]: r["revision"] for r in donors}
    roster: Row = {}
    for suite in BENCHMARKS:
        allowed = [name for name in bounds if matrix[name][suite]["eligible"]]
        roster[suite] = {}
        for j, vertex in enumerate(VERTICES):
            chosen = min(allowed, key=lambda name: (-bounds[name][j], name))
            roster[suite][vertex] = {
                "repo": chosen,
                "revision": revisions[chosen],
                "lcb": bounds[chosen][j],
            }
    return matrix, {"champions": roster, "contrasts": giants}


def develop() -> None:
    rows = read(ATLAS / "results/open.json")["rows"]
    blocked = set(read(ROOT / "results/screening.json")["excluded"])
    matrix, roster = harvest(rows, blocked)
    if matrix != read(ATLAS / "results/eligibility.json"):
        raise ValueError("screening disagreement")
    emit(ROOT / "results/eligibility.json", matrix)
    emit(ROOT / "results/roster.json", roster)
    print(
        json.dumps(
            {
                suite: sum(not row[suite]["eligible"] for row in matrix.values())
                for suite in BENCHMARKS
            }
        )
    )


if __name__ == "__main__":
    develop()
