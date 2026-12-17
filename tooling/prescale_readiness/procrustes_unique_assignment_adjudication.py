"""Check assignment uniqueness on exported Procrustes paired vectors.

Contrast A requires the frozen gate and a unique global optimum. Within-domain
seed identification is inconclusive if any domain has multiple optima. Hits
and permutation tails remain descriptive in the presence of ties. A unique
assignment alone does not establish an advantage over the polished prior.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

STUDY = (
    "04_weight_decoding.D_reproduced_medium_experiments."
    "procrustes_gauge_pinning_and_teacher_scaling_law"
)
RESULTS = Path(__file__).resolve().parents[2].joinpath(*STUDY.split("."), "results")
frozen = import_module(f"{STUDY}.inference")
Matrix = list[list[int]]
hungarian: Callable[[Matrix], list[int]] = frozen.hungarian
DOMAINS = 8


@dataclass(frozen=True)
class Identification:
    teachers: int
    global_hits: int
    global_p: float
    within_domain_hits: int
    within_domain_p: float
    strict_row_preferences: int
    min_global_gap: int
    block_gaps: tuple[int, ...]
    min_block_gap: int
    unique_global: bool
    unique_within_domain: bool


def assignment_gap(cost: Matrix) -> int:
    """Return the cheapest distinct assignment's excess cost in nanonats."""
    # Even with signed costs, any assignment using this edge is worse
    # than every feasible alternative. Stay below the solver's slack limit.
    forbidden = 2 * sum(sum(map(abs, row)) for row in cost) + 1
    if forbidden >= 10**29:
        raise ValueError("costs exceed the frozen solver's working range")
    match = hungarian(cost)
    total = sum(row[j] for row, j in zip(cost, match, strict=True))
    gaps = []
    # Every other permutation omits at least one edge of this optimum.
    for i, j in enumerate(match):
        changed = cost.copy()
        changed[i] = cost[i].copy()
        changed[i][j] = forbidden
        alternative = hungarian(changed)
        alt_total = sum(row[k] for row, k in zip(cost, alternative, strict=True))
        if alternative[i] == j or alt_total < total:
            raise ArithmeticError("invalid constrained assignment")
        gaps.append(alt_total - total)
    return min(gaps)


def identify(costs: list[list[float]]) -> Identification:
    n = len(costs)
    if n not in (32, 64) or any(len(row) != n for row in costs):
        raise ValueError("expected a square matrix of 32 or 64 teachers")
    cost = [[round(value * 10**9) for value in row] for row in costs]
    global_gap = assignment_gap(cost)
    # Teachers cycle through the eight domains in the frozen export.
    gaps = tuple(
        assignment_gap([[cost[i][j] for j in indices] for i in indices])
        for indices in (range(g, n, DOMAINS) for g in range(DOMAINS))
    )
    stats = frozen.identification(cost)
    strict = sum(row[i] < min(row[:i] + row[i + 1 :]) for i, row in enumerate(cost))
    return Identification(
        teachers=n,
        global_hits=stats["hits"],
        global_p=stats["p"],
        within_domain_hits=stats["within_domain_hits"],
        within_domain_p=stats["within_domain_p"],
        strict_row_preferences=strict,
        min_global_gap=global_gap,
        block_gaps=gaps,
        min_block_gap=min(gaps),
        unique_global=global_gap > 0,
        unique_within_domain=min(gaps) > 0,
    )


def adjudicate(data: dict[str, Any]) -> dict[str, Any]:
    """Retain all frozen gates and apply the extra condition only to A."""
    selected = json.loads((RESULTS / "dev_freeze_manifest.json").read_bytes())[
        "selected"
    ]
    main = f"{selected}_512"
    shuffle = "Shuffle" + main
    arms = {key: identify(data[key]["cost"]) for key in (main, "Prior", shuffle)}
    validation = arms[main].teachers == 32
    summary = frozen.summary(data, None if validation else selected)
    if summary["selected"] != selected:
        raise ValueError("validation selection differs from the freeze")
    gates = summary["gates"]
    return {
        "stage": "validation" if validation else "heldout",
        "selected": selected,
        "frozen_gates": gates,
        "adjudicated_gates": {**gates, "A": gates["A"] and arms[main].unique_global},
        "gap_unit": "nanonats",
        "arms": {key: asdict(result) for key, result in arms.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_vectors", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(adjudicate(json.loads(args.paired_vectors.read_bytes())), indent=2)
    )
