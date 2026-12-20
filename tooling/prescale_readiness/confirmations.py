"""Recompute confirmation decisions from authenticated observations only."""

import json
import sys
from collections import Counter
from hashlib import sha256
from importlib import import_module
from itertools import permutations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import ModuleType

from ._omnimodal_pins import FLAGSHIP, HUB_ATLAS, OMNIMODAL
from ._paired_pins import CONSENSUS, OBSERVABILITY, PINNING, PRECISION
from .circuits import score, stage_pinned
from .frontier import BINDING, MANIFEST
from .releases import (
    ALGEBRA,
    LIBRARIES,
    WEIGHTS,
    decoding_initializer,
    decoding_source_additions,
    previous_decoding_initializer,
    synthesis_source_additions,
)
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


def verify_package_sources(
    root: Path, spec: Record, *, historical: bool = True
) -> None:
    """Reconstruct earlier 1.0.0 or 1.1.0 inventories or verify the current 1.2.0 tree."""
    root = root.resolve()
    files = {}
    versions = spec.get("versions")
    if historical:
        version = "1.0.0"
    elif isinstance(versions, dict) and "weight-decoding" in versions:
        version = str(versions["weight-decoding"])
    elif len(spec["files"]) == 115:
        version = "1.1.0"
    else:
        version = "1.2.0"
    if version == "1.0.0":
        additions = decoding_source_additions()
        expected_count = 111
    elif version == "1.1.0":
        additions = synthesis_source_additions()
        expected_count = 115
    else:
        additions = set()
        expected_count = 122
    initializer = WEIGHTS / "src/weight_decoding/__init__.py"
    for file in root.glob("0*/[a-z]*-*/src/**/*.py"):
        if file.resolve() != file:
            raise ValueError(f"Linked package source: {file}")
        path = file.relative_to(root)
        if path in additions:
            continue
        if path == initializer and version == "1.0.0":
            files[str(path)] = sha256(decoding_initializer(file)).hexdigest()
        elif path == initializer and version == "1.1.0":
            files[str(path)] = sha256(previous_decoding_initializer(file)).hexdigest()
        else:
            files[str(path)] = digest(file)
    check(len(files), expected_count, "package source count")
    check(files, spec["files"], "package sources")


def atlas_summary(atlas: Path, flagship: Path) -> Record:
    """Join the eligible fit donors to the exact revisions consumed downstream."""
    provenance = read(flagship / "donor_provenance.json")
    manifest = atlas / "manifest.json"
    check(digest(manifest), provenance["atlas_bundle_sha256"], "donor atlas")
    donors = read(atlas / "clean_donors_manifest.json")["donors"]
    check(
        {
            key: (row["revision"], row["component"], sorted(row["quality"]))
            for key, row in donors.items()
        },
        {
            row["repo"].lower(): (
                row["revision"],
                row["lineage_id"],
                sorted(k for k, ok in row["eligibility"].items() if ok),
            )
            for row in provenance["fit_donors"]
        },
        "fit donor provenance",
    )
    summary = read(manifest)["summary"]
    report = read(atlas / "heldout.json")["report"]
    return {
        "repositories": summary["rows"],
        "live": summary["live"],
        "split": summary["split"],
        "reserved_bridges": summary["reserved_bridges"],
        "fit_donors": len(donors),
        "fit_lineages": len({row["component"] for row in donors.values()}),
        "arms": {
            name: {
                "pairs": row["pairs"],
                "mse": row["mse"],
                "r2": row["r2"],
                "mean_utility": fmean(r["utility"] for r in row["retrieval"].values()),
            }
            for name, row in report.items()
        },
    }


def flagship_summary(result: Record) -> Record:
    check(result["kind"], "production", "confirmation evidence")
    arms = result["arms"]
    primary = {k: v for k, v in arms.items() if "holm_p" in v}
    return {
        "stock_floors": sum(map(len, result["stock_floors"].values())),
        "stock_failures": result["stock_failures"],
        "rollouts": sum(row["retention"]["pooled"]["n"] for row in arms.values()),
        "holm_p": {k: v["holm_p"] for k, v in primary.items()},
        "confirmed": sorted(k for k, v in primary.items() if v["confirmed"]),
        "arms": {
            name: {
                "clean_hits": row["full"]["clean"]["hits"],
                "fresh_clean_hits": row["fresh"]["clean"]["hits"],
                "perplexity": row["retention"]["pooled"]["perplexity"],
                "veto": row["veto"],
            }
            for name, row in arms.items()
        },
    }


def replay_omnimodal(root: Path) -> dict[Path, Record]:
    """Require both held-out exports, even when the saved report is optional."""
    with TemporaryDirectory() as tmp:
        atlas, flagship = Path(tmp) / HUB_ATLAS, Path(tmp) / FLAGSHIP
        for path, pins in OMNIMODAL.items():
            stage_pinned(root, path, Path(tmp) / path, pins)
        spec = read(atlas / "packages.json")
        check(read(flagship / "packages.json"), spec, "shared packages")
        verify_package_sources(root, spec)
        (atlas_result,) = score(atlas, "--verify")
        check(json.loads(atlas_result)["heldout"], "replayed", "held-out atlas")
        (flagship_result,) = score(flagship, "--verify")
        summaries = {
            HUB_ATLAS: atlas_summary(atlas, flagship),
            FLAGSHIP: flagship_summary(json.loads(flagship_result)),
        }
        return {
            path: {"status": "scored", "integrity": OMNIMODAL[path], "summary": summary}
            for path, summary in summaries.items()
        }
