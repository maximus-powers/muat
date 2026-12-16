"""Stage one has exactly two fixed cohorts and no split argument."""

import csv
import time
from pathlib import Path

from circuits import GAUGES, stage_one_seeds
from decoder import BUDGETS, METHODS, RANKS
from matrix import Row, hypernet, measure, training

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def write(path: Path, rows: list[Row]) -> None:
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def aggregate(rows: list[Row], count: int) -> list[Row]:
    width = len(GAUGES) * len(BUDGETS) * len(METHODS) * len(RANKS)
    if len(rows) != count * width:
        raise ValueError("Incomplete cohort")
    summary = []
    for i in range(width):
        group = rows[i::width]
        result = {k: group[0][k] for k in ("gauge", "method", "probes", "rank")}
        for key in list(group[0])[5:]:
            vals = [float(row[key]) for row in group]
            result[key] = max(vals) if key.endswith("_max") else sum(vals) / count
        summary.append(result)
    return summary


def run() -> None:
    RESULTS.mkdir(exist_ok=True)
    start = time.monotonic()
    data = training()
    for split, first, count, n in (
        ("development", 1000, 32, 512),
        ("validation", 3000, 16, 1024),
    ):
        rows: list[Row] = []
        for i in range(count):
            net = hypernet(data, i if split == "development" else None)
            rows.extend(measure(first + i, i, n, net))
            print(
                split, i + 1, len(rows), round(time.monotonic() - start, 2), flush=True
            )
        write(RESULTS / f"{split}.csv", aggregate(rows, count))
        write(RESULTS / f"{split}_teachers.csv", rows)


def main() -> None:
    with stage_one_seeds() as counts:
        run()
    write(
        RESULTS / "seed_counts.csv",
        [{"seed": k, "calls": v} for k, v in sorted(counts.items())],
    )


if __name__ == "__main__":
    main()
