"""Regression metrics, cluster bootstrap IUT and group-respecting permutations.

Standard library only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def mae(y: Sequence[float], yhat: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y, yhat, strict=True)) / len(y)


def r2(y: Sequence[float], yhat: Sequence[float]) -> float:
    mean = sum(y) / len(y)
    ss_tot = sum((a - mean) ** 2 for a in y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, yhat, strict=True))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _average_ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(_average_ranks(x), _average_ranks(y))


def regression_report(y: Sequence[float], yhat: Sequence[float]) -> dict[str, float]:
    return {
        "r2": r2(y, yhat),
        "mae": mae(y, yhat),
        "spearman": spearman(y, yhat),
        "n": float(len(y)),
    }


def _check_paired(
    candidate: Mapping[str, float],
    comparators: Mapping[str, Mapping[str, float]],
    clusters: Mapping[str, str],
) -> list[str]:
    ids = sorted(candidate)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    for name, scores in comparators.items():
        if set(scores) != set(ids):
            raise ValueError(f"comparator {name} is not paired with the candidate")
    missing = [i for i in ids if i not in clusters]
    if missing:
        raise ValueError(f"{len(missing)} items have no cluster id")
    return ids


def paired_bootstrap_iut(
    candidate: Mapping[str, float],
    comparators: Mapping[str, Mapping[str, float]],
    clusters: Mapping[str, str],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, object]:
    """Intersection-union test: the candidate beats every comparator.

    Items are resampled by cluster (each item belongs to exactly one cluster,
    for example its benchmark or its source problem). For each comparator the
    one-sided bootstrap p-value is the share of resampled mean differences at
    or below zero; the IUT p-value is the maximum over comparators.
    """
    ids = _check_paired(candidate, comparators, clusters)
    by_cluster: dict[str, list[str]] = {}
    for item in ids:
        by_cluster.setdefault(clusters[item], []).append(item)
    cluster_ids = sorted(by_cluster)
    rng = random.Random(seed)
    diffs = {
        name: {i: candidate[i] - scores[i] for i in ids}
        for name, scores in comparators.items()
    }
    sums = {
        name: {c: sum(d[i] for i in by_cluster[c]) for c in cluster_ids}
        for name, d in diffs.items()
    }
    sizes = {c: len(by_cluster[c]) for c in cluster_ids}
    draws: dict[str, list[float]] = {name: [] for name in comparators}
    for _ in range(n_boot):
        pick = [cluster_ids[rng.randrange(len(cluster_ids))] for _ in cluster_ids]
        n_items = sum(sizes[c] for c in pick)
        for name in comparators:
            draws[name].append(sum(sums[name][c] for c in pick) / n_items)
    per: dict[str, dict[str, float]] = {}
    for name, vals in draws.items():
        vals.sort()
        lo = vals[max(0, int(math.floor(alpha * n_boot)) - 1)]
        p = (1 + sum(v <= 0.0 for v in vals)) / (1 + n_boot)
        mean_diff = sum(diffs[name].values()) / len(ids)
        per[name] = {"mean_diff": mean_diff, "lower_bound": lo, "p_value": p}
    p_iut = max(v["p_value"] for v in per.values()) if per else 1.0
    return {
        "n_items": len(ids),
        "n_clusters": len(cluster_ids),
        "alpha": alpha,
        "per_comparator": per,
        "p_iut": p_iut,
        "passed": bool(per) and p_iut < alpha,
    }


def cross_group_permutation(
    groups: Sequence[str], rng: random.Random, max_tries: int = 1000
) -> list[int]:
    """Uniform permutation with `groups[pi[i]] != groups[i]` (rejection sampled).

    Whole checkpoints are permuted; a checkpoint is never paired with a member
    of its own lineage group. Raises if no such permutation is found.
    """
    n = len(groups)
    idx = list(range(n))
    for _ in range(max_tries):
        rng.shuffle(idx)
        if all(groups[idx[i]] != groups[i] for i in range(n)):
            return list(idx)
    raise ValueError("no cross-group permutation found; groups too unbalanced")


def diagonal_permutation_test(
    m: Sequence[Sequence[float]],
    groups: Sequence[str],
    *,
    n_perm: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Test mean diagonal of `m` against row and column permutations.

    `m[i][j]` scores condition `i` against target `j`. The row statistic uses
    `m[i][pi(i)]` (deranged target); the column statistic uses `m[pi(i)][i]`
    (shuffled condition). P-values use the `(1 + count) / (1 + n_perm)` rule.
    """
    if n_perm < 2000:
        raise ValueError("use at least 2000 permutations")
    n = len(m)
    diag = sum(m[i][i] for i in range(n)) / n
    rng = random.Random(seed)
    ge_row = ge_col = 0
    null_row: list[float] = []
    for _ in range(n_perm):
        pi = cross_group_permutation(groups, rng)
        row = sum(m[i][pi[i]] for i in range(n)) / n
        col = sum(m[pi[i]][i] for i in range(n)) / n
        null_row.append(row)
        ge_row += row >= diag
        ge_col += col >= diag
    return {
        "mean_diagonal": diag,
        "mean_null_row": sum(null_row) / n_perm,
        "p_row": (1 + ge_row) / (1 + n_perm),
        "p_col": (1 + ge_col) / (1 + n_perm),
        "n_perm": float(n_perm),
    }
