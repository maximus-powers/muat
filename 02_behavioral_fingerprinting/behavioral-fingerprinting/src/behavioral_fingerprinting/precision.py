"""Canonical token paths and centered UTF-8 contrasts and scale diagnostics."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

Tokens = tuple[int, ...]


@dataclass(frozen=True)
class Codec:
    encode: Callable[[str], Tokens]
    decode: Callable[[Tokens], str]

    def checked(self, text: str) -> Tokens:
        ids = self.encode(text)
        if self.decode(ids).encode() != text.encode():
            raise ValueError("non-lossless tokenizer")
        return ids

    def prefix(self, prompt: str, full: str) -> tuple[Tokens, Tokens, int]:
        if not full.startswith(prompt):
            raise ValueError("invalid split")
        a, b = self.checked(prompt), self.checked(full)
        # Back up to a character boundary, then verify token identity on both paths.
        for i in range(len(a), 0, -1):
            if a[:i] != b[:i]:
                continue
            try:
                clean = self.decode(a[:i])
            except UnicodeDecodeError:
                continue
            if (
                prompt.startswith(clean)
                and len(prompt.encode()) - len(clean.encode()) >= 16
                and self.encode(clean) == a[:i]
            ):
                return a, b, i
        if not a or a[:1] != b[:1]:
            raise ValueError("a common BOS is required")
        return a, b, 0


def healed(
    a: Tokens, b: Tokens, start: int, score: Callable[[Tokens, int], float]
) -> float:
    if not 0 <= start <= min(len(a), len(b)) or a[:start] != b[:start]:
        raise ValueError("unshared prefix")
    return score(b, start) - score(a, start)


def clr(logs: list[float]) -> list[float]:
    if not logs or not all(map(math.isfinite, logs)):
        raise ValueError("Expected finite log scores")
    center = math.fsum(logs) / len(logs)
    return [v - center for v in logs]


def spectrum(jac: Array) -> list[float]:
    """Mean normalized effective rank, entropy and participation ratio over panels."""
    if jac.ndim < 2 or not jac.size or not np.isfinite(jac).all():
        raise ValueError("Invalid probe Jacobian")
    s = np.linalg.svd(jac, compute_uv=False)
    size = s.shape[-1]
    if size < 2 or np.any(s.sum(-1) == 0):
        raise ValueError("degenerate Jacobian")
    p = s / s.sum(-1, keepdims=True)
    h = -(p * np.log(np.maximum(p, 1e-300))).sum(-1)
    pr = (s**2).sum(-1) ** 2 / (s**4).sum(-1)
    return [float(np.mean(x)) for x in (np.exp(h) / size, h / np.log(size), pr / size)]


def framed_profile(
    codec: Codec,
    prompt: str,
    completions: list[str],
    score: Callable[[Tokens, int], float],
) -> list[float]:
    """Compare base or chat frames on the same ordered set of completions."""
    return clr(
        [
            healed(*codec.prefix(prompt, prompt + suffix), score)
            for suffix in completions
        ]
    )


@dataclass(frozen=True)
class Twin:
    relative: float
    hit: bool


def precision_twins(parents: Array, twins: Array, lineages: list[str]) -> list[Twin]:
    """Measure RMS profile displacement relative to the cross-lineage median."""
    if (
        parents.ndim != 3
        or parents.shape != twins.shape
        or len(parents) != len(lineages)
        or not parents.size
        or len(set(lineages)) < 2
        or not np.isfinite(parents).all()
        or not np.isfinite(twins).all()
    ):
        raise ValueError(
            "Expected finite [model, probe, choice] panels from multiple lineages"
        )

    def distances(row: Array) -> Array:
        return np.linalg.norm(parents - row, axis=(1, 2)) / math.sqrt(parents.shape[1])

    scale = median(
        float(v)
        for i, x in enumerate(parents)
        for j, v in enumerate(distances(x))
        if j > i and lineages[i] != lineages[j]
    )
    if scale <= 0:
        raise ValueError("Zero cross-lineage distance")
    return [
        Twin(float(d[i]) / scale, bool(d[i] < np.delete(d, i).min()))
        for i, d in enumerate(map(distances, twins))
    ]
