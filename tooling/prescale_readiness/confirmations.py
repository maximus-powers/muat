"""Recompute confirmation decisions from authenticated observations only."""

import json
import operator
import sys
from collections import Counter
from dataclasses import asdict
from functools import reduce
from hashlib import sha256
from importlib import import_module
from itertools import permutations
from pathlib import Path
from types import ModuleType

from ._paired_pins import CONSENSUS, OBSERVABILITY, PINNING, PRECISION, TRUST
from .frontier import BINDING, MANIFEST
from .releases import ALGEBRA, LIBRARIES
from .replay import Record, check, digest, read, study_imports


def inventory(repo: Path, path: Path) -> dict[str, str]:
    result = {}
    for name, package in LIBRARIES.items():
        src = repo / package / "src" / name
        files = {
            str(p.relative_to(src)): digest(p)
            for p in src.rglob("*")
            if p.is_file() and (path != PRECISION or p.suffix == ".py")
        }
        if path == PRECISION:
            text = json.dumps(files, sort_keys=True)
        elif path == TRUST:
            text = json.dumps(files, sort_keys=True, separators=(",", ":")) + "\n"
        else:
            text = json.dumps(files, sort_keys=True, indent=2) + "\n"
        result[name] = sha256(text.encode()).hexdigest()
    return result


def within_rule(match: list[int]) -> tuple[int, int]:
    """Count hits under independent permutations of donor labels in each rule."""
    counts = Counter({0: 1})
    for rule in range(8):
        ids = range(rule, 32, 8)
        block = Counter(
            sum(match[i] == j for i, j in zip(ids, order, strict=True))
            for order in permutations(ids)
        )
        combined: Counter[int] = Counter()
        for i, a in counts.items():
            for j, b in block.items():
                combined[i + j] += a * b
        counts = combined
    hits = sum(i == j for i, j in enumerate(match))
    return sum(v for k, v in counts.items() if k >= hits), sum(counts.values())


def sensitivity(data: Record, summary: Record, stats: ModuleType) -> Record:
    from .procrustes_unique_assignment_adjudication import assignment_gap, hungarian

    result = {}
    for name in data["subjects"][0]["transfer"]:
        cost = [
            [stats.units(x) for x in row["transfer"][name]["cost"]]
            for row in data["subjects"]
        ]
        check([len(row) for row in cost], [32] * 32, "assignment size")
        match = hungarian(cost)
        arm = (summary["gate3"]["arms"] | summary["ablations"])[name]
        check(match, arm["assignment"], name)
        gap = assignment_gap(cost)
        if gap <= 0:
            raise ValueError(f"Nonunique assignment for {name}")
        strict = sum(row[i] < min(row[:i] + row[i + 1 :]) for i, row in enumerate(cost))
        tail, total = within_rule(match)
        result[name] = {
            "gap_units": gap,
            "strict": strict,
            "hits": arm["hits"],
            "tail": tail,
            "permutations": total,
        }
    arms = summary["gate3"]["arms"]
    check(
        arms["pooled"]["assignment"],
        arms["mean"]["assignment"],
        "shape prior permutation",
    )
    return result


def confirmation(folder: Path, path: Path, repo: Path) -> Record:
    results = folder / "results"
    manifest = read(folder / MANIFEST)
    receipt = read(results / "heldout_receipt.json")
    data = read(results / "heldout_paired_vectors.json")
    summary = read(results / "heldout_summary.json")
    binding = digest(folder / BINDING)
    if path != CONSENSUS:
        check(inventory(repo, path), manifest["packages"], f"{path.name} packages")
    with study_imports(folder):
        scorer = import_module("score_frozen")
        if path == PRECISION:
            scorer.verify()
            scorer.replay({k: (results / k).read_bytes() for k in scorer.FILES})
            return {
                k: summary[k]
                for k in (
                    "teachers",
                    "precision",
                    "gauge_max",
                    "r2_log2",
                    "worst_median_s",
                    "controls",
                )
            }
        if path == CONSENSUS:
            source = repo / ALGEBRA / "src"
            check(
                digest(source / "behavioral_algebra/lcb_routing.py"),
                manifest["library"],
                "cluster package",
            )
            sys.path.insert(0, str(source))
            scorer.check(package=True)
            check(receipt["record"]["binding"], binding, "consensus binding")
            recomputed = scorer.verify_vectors(data, receipt["seed"], package=True)
            check(recomputed, summary, "consensus decisions")
            for name, payload in scorer.artifacts(
                data, receipt["seed"], receipt["record"]
            ).items():
                check((results / name).read_bytes(), payload, name)
            return {"draws": 10000, "families": 120, **summary}
        if path == TRUST:
            from . import trust_region_exact_adjudication as exact

            # Python 3.12 changed sum(float). The frozen bootstrap accumulated left to right.
            plan = import_module("analysis_plan")
            vars(plan)["sum"] = lambda values: reduce(operator.add, values, 0)

            scorer.verify()
            scorer.replay(results)
            decisions = exact.adjudicate(data, heldout=True)
            for k, value in decisions.items():
                check(value.frozen_passes, summary["paired"][k]["passes"], k)
            return {
                "draws": 10000,
                "families": 48,
                "paired": summary["paired"],
                "counts": {k: asdict(v) for k, v in decisions.items()},
                "decisions": exact.decisions(decisions),
            }
        if path == PINNING:
            from . import procrustes_unique_assignment_adjudication as unique

            scorer.replay(scorer.verify())
            verdict = unique.adjudicate(data)
            check(verdict["frozen_gates"], summary["gates"], "pinning gates")
            return {"intervals": summary["intervals"], **verdict}
        if path == OBSERVABILITY:
            scorer.verify(receipt["binding"])
            scorer.replay(results)
            return {
                "draws": 10000,
                "scale": 10**12,
                "sensitivity": sensitivity(data, summary, import_module("inference")),
                **summary,
            }
    raise ValueError(f"Unknown study {path}")
