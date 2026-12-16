"""Post-selection routing and donor coverage audit from saved correctness only."""

import json
from pathlib import Path
from collections import Counter
from analysis_plan import HAND, RAND, Row
from score_frozen import encoded


def audit(rows: list[Row]) -> Row:
    groups = {}
    for pair, label in enumerate(
        ("SQL to fractions", "logic to Python", "SQL to Python", "logic to fractions"),
        6,
    ):
        subset = [r for r in rows if r["family"].split(".")[0] == str(pair)]
        counts: Counter[str] = Counter()
        for r in subset:
            counts["items"] += 1
            counts["handoff"] += r["correct"][HAND]
            counts["shuffled"] += r["correct"][RAND]
            counts["both_correct"] += r["hop1"][HAND] * r["correct"][HAND]
            counts["no_direct_success"] += int(not any(r["donors"]))
            missed = not any(
                a * b for a, b in zip(r["first_correct"], r["same"], strict=True)
            )
            counts["no_donor_both"] += int(missed)
            counts["rescued_both"] += int(missed) * r["hop1"][HAND] * r["correct"][HAND]
            counts["distinct_donors"] += int(r["trace"][HAND][1] != r["trace"][HAND][2])
        groups[label] = dict(counts)
    return groups


if __name__ == "__main__":
    result = audit(json.loads(Path("results/validation_vectors.json").read_bytes()))
    Path("results/coverage.json").write_bytes(encoded(result))
    print(result)
