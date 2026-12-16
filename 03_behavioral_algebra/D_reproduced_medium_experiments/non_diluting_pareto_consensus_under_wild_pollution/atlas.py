"""Power-law atlas with one CLR block per four-choice probe."""

from pathlib import Path
from time import perf_counter_ns
from typing import Any

import faiss
import numpy as np

N, D, Q = 160000, 256, 1000
M, EF = 768, 1300
Array = np.ndarray[Any, Any]


def unit(x: Array) -> Array:
    return np.ascontiguousarray(
        x / np.linalg.norm(x, axis=1, keepdims=True), dtype=np.float32
    )


def clr(x: Array) -> Array:
    blocks = x.reshape(-1, D // 4, 4)
    return unit((blocks - blocks.mean(axis=2, keepdims=True)).reshape(-1, D))


def sizes() -> Array:
    rank = np.arange(1, 13, dtype=float) ** -1.05
    head = np.floor(128000 * rank / rank.sum()).astype(int)
    head[0] += 128000 - head.sum()
    tail = np.full(188, 32000 // 188)
    tail[: 32000 % 188] += 1
    return np.concatenate((head, tail))


def generate(seed: int) -> tuple[Array, Array, Array]:
    rng = np.random.default_rng(seed)

    def noise(n: int) -> Array:
        return clr(rng.standard_normal((n, D), dtype=np.float32))

    bases = noise(200)
    branch = noise(200 * 16)
    common = noise(1)
    ids = np.repeat(np.arange(200), sizes())
    rng.shuffle(ids)

    def draw(i: Array) -> Array:
        n = len(i)
        b = 16 * i + rng.integers(16, size=n)
        outlier = (i >= 12) & (rng.random(n) < 0.15)
        scale = rng.uniform(0.80, 1.20, (n, 1)).astype("f")
        # A small fraction of light adaptations retain most of the parent.
        scale[scale[:, 0] < 0.804] *= 0.38
        x = unit(
            0.33 * common
            + bases[i]
            + 0.48 * branch[b]
            + 0.18 * branch[b ^ 1]
            + scale * noise(n)
        )
        x[outlier] = noise(int(outlier.sum())) if outlier.any() else x[outlier]
        return x

    x = draw(ids)
    # Exact duplicate exports within the same base lineage.
    for i in range(200):
        rows = np.where(ids == i)[0]
        n = len(rows) // 25
        x[rows[:n]] = x[rows[n : 2 * n]]
    return x, draw(rng.choice(ids, Q)), ids


def skew(neighbors: Array, n: int) -> float:
    counts = np.bincount(neighbors.ravel(), minlength=n).astype(float)
    return float(np.mean(((counts - counts.mean()) / counts.std()) ** 3))


def exact(x: Array, q: Array) -> Array:
    index = faiss.IndexFlatIP(D)
    index.add(x)
    return np.asarray(index.search(q, 10)[1])


def graph(x: Array) -> Any:
    index = faiss.IndexHNSWFlat(D, 48, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 240
    index.hnsw.efSearch = EF
    index.add(x)
    return index


def benchmark(seed: int, root: Path) -> dict[str, Any]:
    faiss.omp_set_num_threads(8)
    x, q, ids = generate(seed)
    root.mkdir(parents=True, exist_ok=True)
    for name, data in [("atlas", x), ("queries", q), ("lineage", ids)]:
        np.save(root / name, data)
    rng = np.random.default_rng(seed + 1)
    control = clr(rng.standard_normal((N + Q, D), dtype="f"))
    iso = skew(exact(control[:N], control[N:]), N)
    del control
    gold = exact(x, q)
    raw = skew(gold, N)
    print("skew", raw, iso, raw / iso, flush=True)
    out: dict[str, Any] = {
        "power_skew": raw,
        "isotropic_skew": iso,
        "sizes": sizes().tolist(),
    }
    for centered in (True, False):
        faiss.omp_set_num_threads(8)
        if centered:
            _, rep, inv = np.unique(
                x.view("V1024").reshape(-1), return_index=True, return_inverse=True
            )
            order = np.argsort(inv)
            offsets = np.r_[0, np.cumsum(np.bincount(inv))]
            center = x[rep].mean(0)
            index = graph(unit(x[rep] - center))
        else:
            index = graph(x)
        faiss.omp_set_num_threads(1)
        hits = []
        times = []
        for row, target in zip(q, gold):
            start = perf_counter_ns()
            if centered:
                cand = index.search(unit(row[None, :] - center), M)[1][0]
                if float((x[rep[cand[:16]]] @ row).max()) < 0.45:
                    index.hnsw.efSearch = 12288
                    cand = index.search(unit(row[None, :] - center), 8192)[1][0]
                    index.hnsw.efSearch = EF
                # Expand exact twins before raw-cosine rescoring.
                starts = offsets[cand]
                lengths = offsets[cand + 1] - starts
                pos = np.repeat(
                    starts - np.cumsum(lengths) + lengths, lengths
                ) + np.arange(int(lengths.sum()))
                subset = order[pos]
                scores = x[subset] @ row
                found = subset[np.lexsort((-subset, -scores))[:10]]
            else:
                found = index.search(row[None, :], 10)[1][0]
            times.append(perf_counter_ns() - start)
            hits.append(len(set(found) & set(target)))
        name = "Quotient-HNSW" if centered else "Unrescaled-ANN"
        out[name] = {"hits": hits, "nanoseconds": times, "nodes": int(index.ntotal)}
        print(name, np.mean(hits) / 10, np.median(times) / 1e6, flush=True)
        del index
    return out
