"""Calibration controls, open lineage retrieval and observed sizing frontiers."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from importlib import import_module
from typing import Any

import numpy as np
from behavioral_algebra.atlas import QuotientHNSW, unit
from behavioral_algebra.vertex_champion_and_mink_gate import mink_canary_quarantine_gate
from behavioral_fingerprinting.wild_10k_atlas_cartographer import minimum_viable
from numpy.typing import NDArray

Row = dict[str, Any]


def screen(records: list[Row]) -> Row:
    def gap(row: Row, kind: str) -> float:
        a = row[kind]
        return float(mink_canary_quarantine_gate(a["verbatim"], a["twin"]).gap)

    ordered = sorted(
        [r for r in records if "planted" in r and not r.get("extended")],
        key=lambda r: hashlib.sha256(r["repo"].encode()).digest(),
    )
    cut = len(ordered) // 2
    if cut < 50:
        raise ValueError("insufficient controls")
    fit, test = ordered[:cut], ordered[cut:]
    supplementary = [r for r in records if r.get("extended") and "planted" in r]
    for r in fit:
        r["control_split"] = "fit"
    for r in test + supplementary:
        r["control_split"] = "validation"
    threshold = max(0.0, max(gap(r, "clean") for r in fit))

    def point(r: Row) -> list[float]:
        x = np.asarray(r["fingerprint"])
        return [float(np.std(x[:16])), float(np.std(x[16:]))]

    x, y = np.asarray([point(r) for r in fit]).T
    slope, offset = np.polyfit(x, y, 1)
    sigma = float(np.std(y - slope * x - offset))
    if not sigma > 0:
        raise ValueError("constant control")
    residual = [float(slope), float(offset), sigma]
    for row in records:
        annotate(row, threshold, residual)
    result: Row = {"threshold": threshold, "residual": residual}
    for split, group in (
        ("fit", fit),
        ("validation", test + supplementary),
        ("initial_validation", test),
    ):
        result[split] = {
            "n": len(group),
            "fpr": sum(r["quarantine"] for r in group) / len(group),
            "recall": sum(gap(r, "planted") > threshold for r in group) / len(group),
        }
    return result


def annotate(row: Row, threshold: float, residual: list[float]) -> None:
    slope, offset, sigma = residual
    a = row["clean"]
    x = np.asarray(row["fingerprint"])
    before, after = float(np.std(x[:16])), float(np.std(x[16:]))
    z = float((after - slope * before - offset) / sigma)
    decision = mink_canary_quarantine_gate(
        a["verbatim"],
        a["twin"],
        threshold=threshold,
        oren_exchangeability_p=a["oren"],
        manifold_residual_z=z,
    )
    row.update(quarantine=decision.quarantine, forensics=asdict(decision))


def retrieval(index_rows: NDArray[np.float32], queries: NDArray[np.float32]) -> Row:
    import_module("faiss").omp_set_num_threads(1)
    atlas = QuotientHNSW(index_rows)
    reference = unit(index_rows)
    latencies = []
    correct = 0
    for q in queries:
        scores = reference @ unit(q)
        expected = np.lexsort((-np.arange(len(scores)), -scores))[:10]
        start = time.perf_counter_ns()
        found = atlas.search(q)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
        correct += len(set(found) & set(expected))
    return {
        "n": len(index_rows),
        "queries": len(queries),
        "recall": correct / (10 * len(queries)),
        "median_ms": float(np.median(latencies)),
    }


def study(
    measured: list[Row], headers: list[Row], tolerance: float, blocked: set[int]
) -> Row:
    metadata = {r["repo"]: r for r in headers}
    representatives: dict[str, Row] = {}
    for row in sorted(
        measured, key=lambda r: ("base" in metadata[r["repo"]], r["repo"])
    ):
        if row["quarantine"]:
            continue
        h = metadata[row["repo"]]
        representatives.setdefault(str(h.get("base_sha", h["revision"])), row)
    names = [r["repo"] for r in representatives.values()]
    matrix = np.asarray(
        [r["fingerprint"] for r in representatives.values()], np.float32
    ).reshape(len(names), -1)
    for i in blocked:
        matrix[:, 4 * i : 4 * i + 4] = 0
    rng = np.random.default_rng(771343)
    if len(matrix) < 12:
        raise ValueError("too few lineages")
    # Open queries are disjoint from corpus rows.
    q = max(1, len(matrix) // 5)
    live = retrieval(matrix[q:], matrix[:q])

    # One representative per lineage, 64 disjoint four-probe blocks per row.
    # Hold back eight entire lineages for queries. Zero rows have no cosine.
    def blocks(rows: NDArray[np.float32]) -> NDArray[np.float32]:
        values = rows.reshape(-1, 16)
        return np.asarray(values[values.any(axis=1)], dtype=np.float32)

    corpus = blocks(matrix[8:])
    queries = blocks(matrix[:8])
    if len(corpus) < 10 or len(queries) < 128:
        raise ValueError("insufficient observed blocks")
    block_score = retrieval(corpus[:10000], queries[:128])
    block_score["available"] = len(corpus)
    block_score["zero_blocks"] = 64 * len(matrix) - len(queries) - len(corpus)
    # Artificial scale test, never counted as measured checkpoints.
    synthetic = rng.normal(size=(10128, 256)).astype(np.float32)
    stress = retrieval(synthetic[:10000], synthetic[10000:])
    # A second, structured workload retains the local clusters of open responses.
    rng = np.random.default_rng(28022)
    prototypes = matrix[:, :256]
    prototypes = unit(prototypes[prototypes.any(1)])

    def mixture(n: int) -> NDArray[np.float32]:
        a = prototypes[rng.integers(len(prototypes), size=n)]
        b = prototypes[rng.integers(len(prototypes), size=n)]
        return unit(
            a + 0.25 * b + 0.20 * unit(rng.normal(size=a.shape).astype(np.float32))
        )

    structured = retrieval(mixture(10000), mixture(128))
    library = [
        i
        for i, name in enumerate(names)
        if metadata[name].get("parent_eligible")
        and metadata[name].get("parameters")
        and all(metadata[name]["architecture"])
    ]
    targets = []
    for i in library:
        if not matrix[i, :512].any() or not matrix[i, 512:].any():
            targets.append(
                {"repo": names[i], "match": None, "reason": "undefined_cosine"}
            )
            continue
        others = [
            j
            for j in library
            if j != i and matrix[j, :512].any() and matrix[j, 512:].any()
        ]
        configs = [tuple(metadata[names[j]]["architecture"]) for j in others]
        costs = [metadata[names[j]]["parameters"] for j in others]
        choice = minimum_viable(
            matrix[i, :512].astype(float),
            matrix[others, :512].astype(float),
            configs,
            tolerance,
            costs=costs,
        )
        entry: Row = {"repo": names[i], "match": None}
        if choice is not None:
            j = others[choice]
            distance = 1 - float(unit(matrix[i, 512:]) @ unit(matrix[j, 512:]))
            entry.update(
                match=names[j],
                architecture=configs[choice],
                parameters=costs[choice],
                distance=distance,
                viable=distance <= tolerance,
            )
        targets.append(entry)
    return {
        "lineages": len(names),
        "open": live,
        "observed_blocks": block_score,
        "synthetic": stress,
        "structured": structured,
        "sizing": targets,
    }
