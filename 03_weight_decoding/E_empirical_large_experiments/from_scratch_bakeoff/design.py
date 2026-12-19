"""Frozen CIFAR-100 metadata and task sampling. Never open the test split here."""

from __future__ import annotations

import functools
import operator
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
from weight_decoding.from_scratch_heads import GRAPHS, SKIP

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    digest,
    fetch,
    file_hash,
    state_dir,
)

SEED = 20261215
REV = "aadb3af77e9048adbea6b47c21a81e47dd092ae5"
TRAIN = "694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23"
TEST = "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68"
SOURCE = f"https://huggingface.co/datasets/uoft-cs/cifar100/resolve/{REV}/cifar100"
SEEN = tuple(GRAPHS)[:3]
UNSEEN = tuple(GRAPHS)[3]
INTERIOR = tuple(
    (c, n)
    for c in (250000, 1000000, 4000000, 16000000, 64000000)
    for n in (12, 24, 48, 96)
)
FRONTIER = tuple(
    (c, 192) for c in (250000, 1000000, 4000000, 16000000, 64000000)
) + tuple((256000000, n) for n in (48, 96, 192))
CELLS = INTERIOR + FRONTIER + ((64000000, 96),)


def tasks() -> dict[str, list[int]]:
    rng = random.Random(SEED)
    result = {}
    used = set()
    for split, total, start, end in (
        ("train", 64, 0, 80),
        ("val", 8, 0, 80),
        ("seen", 8, 0, 80),
        ("unseen", 8, 80, 100),
        ("fresh", 8, 80, 100),
    ):
        for i in range(total):
            while True:
                order = rng.sample(range(start, end), 10)
                key = tuple(sorted(order))
                if key not in used:
                    break
            used.add(key)
            result[f"{split}{i:02d}"] = order
    return result


def partition(labels: np.ndarray) -> dict:
    if labels.shape != (50000,) or not np.array_equal(
        np.bincount(labels), np.full(100, 500)
    ):
        raise ValueError("Invalid CIFAR class histogram")
    rng = random.Random(SEED)
    val = []
    seen = []
    for i in range(80):
        indices = np.flatnonzero(labels == i).tolist()
        rng.shuffle(indices)
        val.extend(indices[:50])
        seen.extend(indices[50:])
    rng.shuffle(seen)
    probe, fit = seen[:256], seen[256:]
    out = {
        "probe": probe,
        "val": val,
        "fit": fit,
        "heldout_fit": np.flatnonzero(labels >= 80).tolist(),
    }
    all_rows = functools.reduce(operator.iadd, out.values(), [])
    if sorted(all_rows) != list(range(50000)):
        raise ValueError("Overlapping or incomplete training partition")
    return out


def selected(labels: np.ndarray, pool: list[int], slots: list[int]) -> list[int]:
    return np.asarray(pool)[np.isin(labels[pool], slots)].tolist()


def manifest(labels: np.ndarray) -> dict:
    rows = partition(labels)
    roster = tasks()
    teachers = {}
    for name, slots in roster.items():
        pool = rows["fit" if max(slots) < 80 else "heldout_fit"]
        fit = selected(labels, pool, slots)
        teachers[name] = {
            "slots": slots,
            "slot_sha256": digest(slots),
            "fit_indices_sha256": digest(fit),
            "n_fit": len(fit),
        }
    graphs = {k: [asdict(layer) for layer in v] for k, v in GRAPHS.items()}
    graphs[UNSEEN].append(dict(asdict(SKIP), source_block=1, destination_block=3))
    ordered = [[f"train{i:02d}", g] for i in range(64) for g in SEEN]
    return {
        "protocol_v2_sha256": PROTOCOL,
        "source": {
            "repo": "uoft-cs/cifar100",
            "revision": REV,
            "training_sha256": TRAIN,
            "sealed_test_sha256": TEST,
        },
        "seed": SEED,
        "row_hashes": {k: digest(v) for k, v in rows.items()},
        "training_counts": {k: len(v) for k, v in rows.items()},
        "official_test_index_sha256": digest(["test", list(range(10000))]),
        "official_test_opened": False,
        "graphs": graphs,
        "graph_sha256": digest(graphs),
        "tasks": teachers,
        "nested_order": ordered,
        "prefix_sha256": {str(n): digest(ordered[:n]) for n in (12, 24, 48, 96, 192)},
        "identity": "Unique ten-class sets. Classes recur across tasks. Split 2 reuses Split 1 unseen tasks on a different graph.",
        "cells": [
            {
                "capacity": c,
                "subjects": n,
                "seed": SEED + i,
                "storage": "float16" if i == 28 else "float32",
            }
            for i, (c, n) in enumerate(CELLS)
        ],
    }


def training_file(state: Path) -> Path:
    path = state / "train.parquet"
    if not path.exists():
        fetch(SOURCE + "/train-00000-of-00001.parquet", path, 118518617, TRAIN)
    if file_hash(path) != TRAIN:
        raise ValueError("Training data digest mismatch")
    return path


def main():
    import pyarrow.parquet as pq

    state = state_dir()
    admit(160 * MIB)
    path = training_file(state)
    labels = pq.read_table(path, columns=["fine_label"])["fine_label"].to_numpy()
    value = manifest(labels)
    dest = state / "split_manifest.json"
    if dest.exists():
        raise FileExistsError(dest)
    print(value["training_counts"], atomic_json(dest, value))


if __name__ == "__main__":
    main()
