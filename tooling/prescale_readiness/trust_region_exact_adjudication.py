"""Adjudicate paired trust-region results without changing the frozen analysis.

Run with python -m tooling.prescale_readiness.trust_region_exact_adjudication
and the path to validation_paired_vectors.json or heldout_paired_vectors.json.
"""

import argparse
import json
import random
from dataclasses import asdict, dataclass
from functools import reduce
from hashlib import sha256
from operator import add
from pathlib import Path
from runpy import run_path
from typing import TypedDict

STUDY = (
    "04_weight_decoding.E_empirical_large_experiments."
    "trust_region_repacking_and_superposition_net2wider_1b_3b"
)
RESULTS = Path(__file__).resolve().parents[2].joinpath(*STUDY.split("."), "results")
# The original Python 3.11 bootstrap sums left to right. Python 3.12
# compensates floating sums, changing frozen quantiles by a few ulps.
# Isolate the original reduction in a private module namespace.
plan = run_path(
    str(RESULTS.parent / "analysis_plan.py"),
    init_globals={"sum": lambda values: reduce(add, values, 0)},
)
ARMS: tuple[str, ...] = plan["ARMS"]
GROUPS = {"A": ("A",), "B": ("B.cold", "B.low"), "C": ("C.solve", "C.final")}


class Family(TypedDict):
    first: list[int]
    second: list[int]
    solve: int


class Arm(TypedDict):
    families: list[Family]
    general: float
    technical: float
    repeated: list[float]
    distinct: list[float]


@dataclass(frozen=True)
class Comparison:
    frozen_lower99: float
    frozen_passes: bool
    lower99_count: int
    denominator: int
    interval95_counts: tuple[int, int]
    general_ratio: float
    repeat_drift: float

    @property
    def passes(self) -> bool:
        return (
            self.frozen_passes
            and self.lower99_count > 0
            and self.general_ratio <= 1.010
            and self.repeat_drift <= 0.010
        )


def _count(family: Family, label: str) -> int:
    if label == "C.solve":
        return family["solve"]
    if label == "C.final":
        return sum(family["second"])
    return sum(family["first"]) + sum(family["second"])


def adjudicate(data: dict[str, Arm], *, heldout: bool) -> dict[str, Comparison]:
    """Reuse frozen validation, selection and gates. Resample integer counts."""
    selected = None
    if heldout:
        # The family bootstrap belongs to the original validation panel.
        # The current ARC manifest binds a different comparison.
        validation = (RESULTS / "validation_summary.json").read_bytes()
        if (
            sha256(validation).hexdigest()
            != "4e73c9cfbd12ab9a5212df5557bfcdc47d8be40efab30cb581a1ed254b9f4732"
        ):
            raise ValueError("Invalid validation summary")
        selected = json.loads(validation)["selected"]
        if selected not in ARMS[2:]:
            raise ValueError("Invalid frozen selection")
    frozen = plan["summary"](data, selected)
    chosen = frozen["selected"]
    results = {}
    for label, candidate, comparator, denominator in (
        ("A", ARMS[2], ARMS[0], frozen["items"]),
        ("B.cold", ARMS[3], ARMS[6], frozen["items"]),
        ("B.low", ARMS[3], ARMS[5], frozen["items"]),
        ("C.solve", chosen, ARMS[0], 48),
        ("C.final", chosen, ARMS[0], frozen["pairs"]),
    ):
        count_deltas = [
            _count(a, label) - _count(b, label)
            for a, b in zip(
                data[candidate]["families"], data[comparator]["families"], strict=True
            )
        ]
        rng = random.Random(34881)
        draws = sorted(sum(rng.choices(count_deltas, k=48)) for _ in range(10000))
        paired = frozen["paired"][label]
        metrics = frozen["arms"][candidate]
        results[label] = Comparison(
            paired["lower99"],
            paired["passes"],
            draws[99],
            denominator,
            (draws[249], draws[9749]),
            metrics["general_ratio"],
            metrics["repeat_drift"],
        )
    return results


def decisions(results: dict[str, Comparison]) -> dict[str, dict[str, bool]]:
    return {
        group: {
            "frozen_passes": all(results[k].frozen_passes for k in keys),
            "passes": all(results[k].passes for k in keys),
        }
        for group, keys in GROUPS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path)
    path: Path = parser.parse_args().vectors
    if path.name not in {
        "validation_paired_vectors.json",
        "heldout_paired_vectors.json",
    }:
        parser.error("Expected a validation or heldout paired vectors file")
    results = adjudicate(
        json.loads(path.read_bytes()), heldout=path.name.startswith("heldout_")
    )
    paired = {
        key: asdict(row)
        | {"lower99": row.lower99_count / row.denominator, "passes": row.passes}
        for key, row in results.items()
    }
    print(json.dumps({"paired": paired, "decisions": decisions(results)}, indent=2))


if __name__ == "__main__":
    main()
