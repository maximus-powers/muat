"""Centered HNSW candidate generation and raw-cosine twin expansion."""

from importlib import import_module

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


def unit(x: Array) -> Array:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Expected finite nonzero vectors")
    return np.ascontiguousarray(x / norms, dtype=np.float32)


class QuotientHNSW:
    """Index unit CLR rows once per exact twin group. Install the atlas extra."""

    def __init__(self, rows: Array, *, neighbors: int = 48, effort: int = 1300):
        if rows.ndim != 2 or min(rows.shape) < 1 or neighbors < 1 or effort < 1:
            raise ValueError("Invalid atlas")
        faiss = import_module("faiss")
        self.rows = unit(rows)
        reps, inv = np.unique(self.rows, axis=0, return_inverse=True)
        self.order = np.argsort(inv.reshape(-1))
        self.offsets = np.r_[0, np.cumsum(np.bincount(inv.reshape(-1)))]
        self.center = reps.mean(0) if len(reps) > 1 else np.zeros_like(reps[0])
        self.reps = reps
        self.index = faiss.IndexHNSWFlat(
            rows.shape[1], neighbors, faiss.METRIC_INNER_PRODUCT
        )
        self.index.hnsw.efConstruction = 240
        self.index.hnsw.efSearch = effort
        self.index.add(unit(reps - self.center))

    def search(self, query: Array, k: int = 10, *, candidates: int = 768) -> list[int]:
        """Break raw cosine ties by descending row ID, as in the strict ID benchmark."""
        if (
            query.shape != (self.rows.shape[1],)
            or not 0 < k <= len(self.rows)
            or candidates < k
        ):
            raise ValueError("Invalid query or search budget")
        row = unit(query)
        q = unit(row[None, :] - self.center)

        def shortlist(count: int, effort: int) -> NDArray[np.int64]:
            params = import_module("faiss").SearchParametersHNSW()
            params.efSearch = effort
            ids = self.index.search(q, min(count, len(self.reps)), params=params)[1][0]
            return np.asarray(ids[ids >= 0], dtype=np.int64)

        ids = shortlist(candidates, max(candidates, self.index.hnsw.efSearch))
        if (
            len(ids) < min(k, len(self.reps))
            or (self.reps[ids[:16]] @ row).max() < 0.45
        ):
            ids = shortlist(max(8192, candidates), max(12288, candidates))
        subset = np.concatenate(
            [self.order[self.offsets[i] : self.offsets[i + 1]] for i in ids]
        )
        if len(subset) < k:
            raise ValueError("Insufficient candidates")
        scores = self.rows[subset] @ row
        return [int(i) for i in subset[np.lexsort((-subset, -scores))[:k]]]
