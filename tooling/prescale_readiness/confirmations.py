"""Recompute confirmation decisions from authenticated observations only."""

import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
from itertools import permutations
from pathlib import Path
from types import ModuleType

from ._paired_pins import CONSENSUS, OBSERVABILITY, PINNING, PRECISION, TRUST
from .comparisons import BLUEPRINT, FUSED, PILOTS, VOCABULARY, WILD_ATLAS, authenticate
from .frontier import BINDING, MANIFEST
from .releases import ALGEBRA, LIBRARIES, WEIGHTS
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

            # Both the byte replay and independent decision checks use the
            # original scalar reduction. The study import is private to this call.
            vars(scorer)["summary"] = exact.plan["summary"]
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


def verify_pilot_packages(root: Path, folder: Path, path: Path) -> None:
    """Check the mounted source files that the portable scorers cannot see."""
    binding = read(folder / "scorer_binding.json")
    manifest = read(folder / "dev_freeze_manifest.json")
    for name, pin in binding["study"].items():
        check(digest(folder / name), pin, name)
    configs = root / WEIGHTS / "configs"
    packages = [binding["packages"]]
    if path == VOCABULARY:
        config = configs / "unmodified_harness_track_a_compiler.json"
        check(digest(config), manifest["config_sha256"], config.name)
        packages.append(manifest["development_packages"])
    else:
        config = configs / "superposition_custom_blueprint_compiler.json"
        check(digest(config), binding["config"], config.name)
    for files in packages:
        for name, pin in files.items():
            package = LIBRARIES[Path(name).parts[0]]
            check(digest(root / package / "src" / name), pin, name)


def pilot_results(root: Path) -> dict[Path, Record]:
    """Replay the scored export and distinguish a sealed hold from spent claims."""
    results: dict[Path, Record] = {}
    for path in PILOTS:
        folder = authenticate(root, path)
        if path in (VOCABULARY, BLUEPRINT):
            verify_pilot_packages(root, folder, path)
        output = subprocess.run(
            [sys.executable, "-B", "-E", "-S", "score_frozen.py"],
            cwd=folder,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        ).stdout
        evidence = folder / "results"
        if path == FUSED:
            report = read(evidence / "heldout.json")["report"]
            check(json.loads(output), report, "held-out replay")
            results[path] = {"status": "scored", "report": report}
            continue
        check(
            output, "Development freeze verified. Stage 2 remains sealed.\n", path.name
        )
        receipt = read(
            evidence
            / (
                "stage2_realism_hold_receipt.json"
                if path == VOCABULARY
                else "heldout_abort_receipt.json"
            )
        )
        identity = receipt.get("frozen_stage1_identity", receipt)
        for key in ("dev_freeze_manifest", "scorer_binding"):
            check(digest(folder / f"{key}.json"), identity[f"{key}_sha256"], key)
        if path == WILD_ATLAS:
            trace = receipt["single_use_execution_trace"]
        elif path == VOCABULARY:
            trace = receipt["live_custody_verification"]
        else:
            trace = receipt
        spent = int(path != VOCABULARY)
        counts = {key: trace[key] for key in ("claims", "locks", "outputs")}
        check(counts, {"claims": spent, "locks": spent, "outputs": 0}, path.name)
        results[path] = {
            "status": "aborted_after_claim" if spent else "held_before_claim",
            **counts,
            "sha256": {
                entry.name: digest(entry)
                for entry in [
                    *evidence.glob("*_receipt.json"),
                    evidence / "heldout_report.md",
                ]
            },
        }
    return results
