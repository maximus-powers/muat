"""Regression metrics, exact discordance IUT and lineage-group permutations.

Standard library only.
"""

from __future__ import annotations

import itertools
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


def _is_binary(scores: Mapping[str, float]) -> bool:
    return all(float(v) in (0.0, 1.0) for v in scores.values())


def exact_paired_discordance_pvalue(
    cand_scores: Mapping[str, float] | Sequence[float],
    comp_scores: Mapping[str, float] | Sequence[float],
) -> dict[str, float]:
    """Exact one-sided sign test on discordant binary items.

    `wins = #(c > b)`, `losses = #(c < b)`; under the null each discordant
    item is a fair coin, so `p = P(Binomial(wins + losses, 1/2) >= wins)`.
    Ties carry no information. Mappings are paired by key.
    """
    if isinstance(cand_scores, Mapping) != isinstance(comp_scores, Mapping):
        raise TypeError("pass two mappings or two sequences")
    if isinstance(cand_scores, Mapping):
        if set(cand_scores) != set(comp_scores):
            raise ValueError("score maps are not paired")
        keys = sorted(cand_scores)
        c = [float(cand_scores[k]) for k in keys]
        b = [float(comp_scores[k]) for k in keys]
    else:
        c, b = [float(x) for x in cand_scores], [float(x) for x in comp_scores]
        if len(c) != len(b):
            raise ValueError("score sequences differ in length")
    if any(x not in (0.0, 1.0) for x in c + b):
        raise ValueError("discordance test needs binary per-item scores")
    wins = sum(x > y for x, y in zip(c, b, strict=True))
    losses = sum(x < y for x, y in zip(c, b, strict=True))
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(wins, n + 1))
        p = min(1.0, tail / 2**n)
    return {"wins": float(wins), "losses": float(losses), "ties": float(
        len(c) - n), "n_discordant": float(n), "p_one_sided": p}


def paired_bootstrap_ci(
    candidate: Mapping[str, float],
    comparators: Mapping[str, Mapping[str, float]],
    clusters: Mapping[str, str],
    *,
    n_boot: int = 10_000,
    levels: Sequence[float] = (0.99, 0.95),
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Two-sided percentile intervals of the mean paired difference.

    Items are resampled by cluster. Descriptive only: no p-value is read from
    these draws.
    """
    ids = _check_paired(candidate, comparators, clusters)
    by_cluster: dict[str, list[str]] = {}
    for item in ids:
        by_cluster.setdefault(clusters[item], []).append(item)
    cluster_ids = sorted(by_cluster)
    rng = random.Random(seed)
    sums = {
        name: {c: sum(candidate[i] - sc[i] for i in by_cluster[c]) for c in cluster_ids}
        for name, sc in comparators.items()
    }
    sizes = {c: len(by_cluster[c]) for c in cluster_ids}
    draws: dict[str, list[float]] = {name: [] for name in comparators}
    for _ in range(n_boot):
        pick = [cluster_ids[rng.randrange(len(cluster_ids))] for _ in cluster_ids]
        n_items = sum(sizes[c] for c in pick)
        for name in comparators:
            draws[name].append(sum(sums[name][c] for c in pick) / n_items)
    out: dict[str, dict[str, object]] = {}
    for name, vals in draws.items():
        vals.sort()
        row: dict[str, object] = {
            "mean_diff": sum(sums[name].values()) / len(ids)
        }
        for lev in levels:
            lo = vals[max(0, int(math.floor((1 - lev) / 2 * n_boot)))]
            hi = vals[min(n_boot - 1, int(math.ceil((1 + lev) / 2 * n_boot)) - 1)]
            row[f"ci{round(lev * 100)}"] = [lo, hi]
        out[name] = row
    return out


def paired_discordance_iut(
    candidate: Mapping[str, float],
    comparators: Mapping[str, Mapping[str, float]],
    clusters: Mapping[str, str],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, object]:
    """Intersection-union test: the candidate beats every comparator.

    Per comparator the confirmatory p-value is the exact one-sided sign test
    on discordant binary items; the IUT passes when the maximum p-value is
    below `alpha` and the observed mean gain is positive against every
    comparator. Cluster-bootstrap 99% and 95% intervals are reported
    alongside and never enter the decision.
    """
    ids = _check_paired(candidate, comparators, clusters)
    binary = _is_binary(candidate) and all(map(_is_binary, comparators.values()))
    if not binary:
        raise ValueError("the IUT needs binary per-item verdicts")
    cis = paired_bootstrap_ci(candidate, comparators, clusters, n_boot=n_boot,
                              seed=seed)
    per: dict[str, dict[str, object]] = {}
    for name, scores in comparators.items():
        exact = exact_paired_discordance_pvalue(candidate, scores)
        per[name] = {**exact, **cis[name], "p_value": exact["p_one_sided"]}
    p_iut = max(float(v["p_value"]) for v in per.values()) if per else 1.0
    all_gain = bool(per) and all(float(v["mean_diff"]) > 0 for v in per.values())
    return {
        "n_items": len(ids),
        "n_clusters": len(set(clusters[i] for i in ids)),
        "alpha": alpha,
        "test": "exact_one_sided_discordance_sign_test",
        "per_comparator": per,
        "p_iut": p_iut,
        "passed": all_gain and p_iut < alpha,
    }


def group_matrix(
    m: Sequence[Sequence[float]], groups: Sequence[str]
) -> tuple[list[str], list[list[float]]]:
    """Equal-weight `G x G` block means of an `n x n` matrix."""
    labels = sorted(set(groups))
    members = {g: [i for i, x in enumerate(groups) if x == g] for g in labels}
    out = [
        [
            sum(m[i][j] for i in members[a] for j in members[b])
            / (len(members[a]) * len(members[b]))
            for b in labels
        ]
        for a in labels
    ]
    return labels, out


def group_permutation_test(
    m: Sequence[Sequence[float]],
    groups: Sequence[str],
    *,
    n_perm: int = 10_000,
    exact_max_groups: int = 8,
    seed: int = 0,
) -> dict[str, object]:
    """Calibrated test of matched lineage groups against all bijections.

    `m[i][j]` scores the decoded weights of checkpoint `i` against the true
    weights of checkpoint `j`. It is averaged to independent lineage groups,
    `T(pi) = mean_g M_group[g, pi(g)]`, and `T(id)` is ranked against every
    `pi` in `S_G` (identity and fixed points included). With `G <= 8` the
    p-value is exact over all `G!` bijections; otherwise it uses `n_perm`
    uniform draws and `(1 + count) / (1 + n_perm)`. Row and column
    permutations give the same statistic up to `pi -> pi^-1`, so there is a
    single test. The mean off-diagonal contrast is descriptive only.
    """
    labels, mg = group_matrix(m, groups)
    g = len(labels)
    if g < 2:
        raise ValueError("need at least two lineage groups")

    def stat(pi: Sequence[int]) -> float:
        return sum(mg[a][pi[a]] for a in range(g)) / g

    t_id = stat(range(g))
    if g <= exact_max_groups:
        count = total = 0
        for pi in itertools.permutations(range(g)):
            total += 1
            count += stat(pi) >= t_id - 1e-12
        p, method, n_used = count / total, "exact", total
    else:
        if n_perm < 10_000:
            raise ValueError("use at least 10000 random permutations")
        rng = random.Random(seed)
        idx = list(range(g))
        count = 0
        for _ in range(n_perm):
            rng.shuffle(idx)
            count += stat(idx) >= t_id - 1e-12
        p, method, n_used = (1 + count) / (1 + n_perm), "monte_carlo", n_perm
    all_mean = sum(map(sum, mg)) / (g * g)
    off_mean = (sum(map(sum, mg)) - sum(mg[a][a] for a in range(g))) / (g * g - g)
    item_diag = sum(m[i][i] for i in range(len(m))) / len(m)
    return {
        "n_groups": g,
        "statistic": t_id,
        "null_mean": all_mean,
        "group_contrast": t_id - all_mean,
        "descriptive_derangement_contrast": t_id - off_mean,
        "mean_item_diagonal": item_diag,
        "p_value": p,
        "method": method,
        "n_permutations": n_used,
    }
