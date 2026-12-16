"""Confirmatory statistics for the single frozen generalist checkpoint.

Everything here is stdlib-only and deterministic:
- `equal_pillar_macro`: `(coding + science_math + general_knowledge +
  knowledge_work_if) / 4`, the one score used for dev selection, test display,
  and the IUT effect.
- `exact_binomial_discordance_pvalue`: one-sided exact sign test on paired
  binary outcomes (`P(X >= wins)`, `X ~ Binomial(wins + losses, 1/2)`).
- `cluster_sign_flip_pvalue`: null-calibrated paired sign-flip test over
  preregistered independent clusters, weighted so the statistic equals the
  equal-pillar macro difference. Exact enumeration up to 20 informative
  clusters, otherwise `>= 20,000` Rademacher draws with `(1 + hits) / (1 + B)`.
- `paired_cluster_bootstrap_ci`: stratified cluster bootstrap intervals for
  the macro difference (reported, never used for the decision).
- `confirmatory_iut`: the intersection-union test of one candidate against
  every required comparator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .data import PILLARS

EXACT_SIGN_FLIP_MAX_CLUSTERS = 20
MIN_SIGN_FLIP_DRAWS = 20_000


@dataclass(frozen=True)
class ScoredItem:
    """One confirmatory item: its pillar, preregistered cluster, arm scores."""

    item_id: str
    pillar: str
    cluster_id: str
    scores: Mapping[str, float]


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def equal_pillar_macro(
    scores_by_pillar: Mapping[str, Sequence[float]],
    pillars: Sequence[str] = PILLARS,
) -> float:
    """Mean of per-pillar means; every pillar must hold at least one score."""
    missing = [p for p in pillars if not scores_by_pillar.get(p)]
    if missing:
        raise ValueError(f"Equal-pillar macro needs every pillar; missing {missing}")
    return _mean([_mean(list(scores_by_pillar[p])) for p in pillars])


def arm_macro(
    items: Sequence[ScoredItem], arm: str, pillars: Sequence[str] = PILLARS
) -> float:
    by_pillar: dict[str, list[float]] = {}
    for it in items:
        by_pillar.setdefault(it.pillar, []).append(float(it.scores[arm]))
    return equal_pillar_macro(by_pillar, pillars)


def exact_binomial_discordance_pvalue(wins: int, losses: int) -> float:
    """Upper tail `P(X >= wins)` for `X ~ Binomial(wins + losses, 0.5)`."""
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be non-negative.")
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(wins, n + 1))
    return float(tail) / float(2**n)


def _is_binary(values: Sequence[float]) -> bool:
    return all(v in (0.0, 1.0) for v in values)


def cluster_weights(
    items: Sequence[ScoredItem], pillars: Sequence[str] = PILLARS
) -> dict[str, float]:
    """`w_c = n_c / (P * N_pillar(c))` so `sum_c w_c d_c` is the macro difference."""
    n_by_pillar: dict[str, int] = {}
    n_by_cluster: dict[str, int] = {}
    pillar_of: dict[str, str] = {}
    for it in items:
        n_by_pillar[it.pillar] = n_by_pillar.get(it.pillar, 0) + 1
        n_by_cluster[it.cluster_id] = n_by_cluster.get(it.cluster_id, 0) + 1
        prev = pillar_of.setdefault(it.cluster_id, it.pillar)
        if prev != it.pillar:
            raise ValueError(f"Cluster {it.cluster_id!r} spans several pillars.")
    return {
        c: n / (len(pillars) * n_by_pillar[pillar_of[c]])
        for c, n in n_by_cluster.items()
    }


def cluster_differences(
    items: Sequence[ScoredItem], candidate: str, comparator: str
) -> dict[str, float]:
    """`d_c`: candidate minus comparator mean score within each cluster."""
    sums: dict[str, list[float]] = {}
    for it in items:
        diff = float(it.scores[candidate]) - float(it.scores[comparator])
        sums.setdefault(it.cluster_id, []).append(diff)
    return {c: _mean(v) for c, v in sums.items()}


def cluster_sign_flip_pvalue(
    weighted_diffs: Sequence[float],
    *,
    n_draws: int = MIN_SIGN_FLIP_DRAWS,
    seed: int = 0,
) -> dict[str, Any]:
    """One-sided paired sign-flip p-value for `T = sum_c a_c` (`a_c = w_c d_c`).

    Exact ties (`a_c == 0`) carry no sign information and are discarded. Under
    the null every informative cluster's sign is an independent fair coin.
    """
    vals = [float(a) for a in weighted_diffs if a != 0.0]
    n = len(vals)
    observed = math.fsum(vals)
    if n == 0:
        return {"p_one_sided": 1.0, "n_informative": 0, "method": "no_information",
                "observed": 0.0, "n_draws": 0}
    mags = [abs(a) for a in vals]
    tol = 1e-12 * max(1.0, math.fsum(mags))
    if n <= EXACT_SIGN_FLIP_MAX_CLUSTERS:
        sums = [0.0]
        for m in mags:
            sums = [s + m for s in sums] + [s - m for s in sums]
        hits = sum(1 for s in sums if s >= observed - tol)
        return {
            "p_one_sided": hits / float(len(sums)),
            "n_informative": n,
            "method": "exact_sign_flip_enumeration",
            "observed": observed,
            "n_draws": len(sums),
        }
    if n_draws < MIN_SIGN_FLIP_DRAWS:
        raise ValueError(f"Monte Carlo sign flips need >= {MIN_SIGN_FLIP_DRAWS} draws.")
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_draws):
        stat = math.fsum(m if rng.random() < 0.5 else -m for m in mags)
        if stat >= observed - tol:
            hits += 1
    return {
        "p_one_sided": (1.0 + hits) / (1.0 + n_draws),
        "n_informative": n,
        "method": "monte_carlo_rademacher_sign_flip",
        "observed": observed,
        "n_draws": n_draws,
    }


def paired_cluster_bootstrap_ci(
    items: Sequence[ScoredItem],
    candidate: str,
    comparator: str,
    *,
    levels: Sequence[float] = (0.95, 0.99),
    n_boot: int = 2000,
    seed: int = 0,
    pillars: Sequence[str] = PILLARS,
) -> dict[str, list[float]]:
    """Two-sided percentile intervals of the macro difference (clusters resampled
    within pillar, items resampled within cluster)."""
    by_pillar: dict[str, dict[str, list[float]]] = {}
    for it in items:
        diff = float(it.scores[candidate]) - float(it.scores[comparator])
        by_pillar.setdefault(it.pillar, {}).setdefault(it.cluster_id, []).append(diff)
    groups = [[by_pillar[p][c] for c in sorted(by_pillar[p])] for p in pillars]
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(n_boot):
        pillar_means = []
        for clusters in groups:
            tot, cnt = 0.0, 0
            for _ in range(len(clusters)):
                diffs = clusters[rng.randrange(len(clusters))]
                for _ in range(len(diffs)):
                    tot += diffs[rng.randrange(len(diffs))]
                    cnt += 1
            pillar_means.append(tot / cnt)
        stats.append(_mean(pillar_means))
    stats.sort()
    out: dict[str, list[float]] = {}
    for level in levels:
        lo = _quantile(stats, (1.0 - level) / 2.0)
        hi = _quantile(stats, 1.0 - (1.0 - level) / 2.0)
        out[f"ci{int(round(level * 100))}"] = [lo, hi]
    return out


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    h = (len(sorted_vals) - 1) * float(q)
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def compare_arms(
    items: Sequence[ScoredItem],
    candidate: str,
    comparator: str,
    *,
    n_draws: int = MIN_SIGN_FLIP_DRAWS,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Macro difference, cluster sign-flip p, item discordance p, and CIs."""
    weights = cluster_weights(items)
    diffs = cluster_differences(items, candidate, comparator)
    flip = cluster_sign_flip_pvalue(
        [weights[c] * diffs[c] for c in sorted(diffs)], n_draws=n_draws, seed=seed
    )
    cand = [float(it.scores[candidate]) for it in items]
    comp = [float(it.scores[comparator]) for it in items]
    wins = sum(1 for a, b in zip(cand, comp, strict=True) if a > b)
    losses = sum(1 for a, b in zip(cand, comp, strict=True) if a < b)
    binary = _is_binary(cand) and _is_binary(comp)
    discord = exact_binomial_discordance_pvalue(wins, losses) if binary else None
    p_values = [flip["p_one_sided"]] + ([discord] if discord is not None else [])
    return {
        "macro_diff": arm_macro(items, candidate) - arm_macro(items, comparator),
        "p_cluster_sign_flip": flip["p_one_sided"],
        "sign_flip_method": flip["method"],
        "n_informative_clusters": flip["n_informative"],
        "item_wins": wins,
        "item_losses": losses,
        "p_item_discordance": discord,
        "p_one_sided": max(p_values),
        "bootstrap_ci": paired_cluster_bootstrap_ci(
            items, candidate, comparator, n_boot=n_boot, seed=seed
        ),
    }


def confirmatory_iut(
    items: Sequence[ScoredItem],
    candidate: str,
    comparators: Sequence[str],
    *,
    required: Sequence[str],
    alpha: float = 0.01,
    n_draws: int = MIN_SIGN_FLIP_DRAWS,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Pass only if the candidate beats every comparator at `p < alpha`.

    Each comparator's p-value is the larger of the cluster sign-flip p-value
    and (for binary items) the exact item discordance p-value.
    """
    from .generalist import assert_no_fold_prefixed_items

    missing = [c for c in required if c not in comparators]
    if missing:
        raise ValueError(f"IUT is missing required comparators: {missing}")
    if not items:
        raise ValueError("IUT needs at least one confirmatory item.")
    assert_no_fold_prefixed_items([it.item_id for it in items])
    for it in items:
        lacks = [a for a in (candidate, *comparators) if a not in it.scores]
        if lacks:
            raise ValueError(f"Item {it.item_id!r} lacks scores for {lacks}")
    per = {
        comp: compare_arms(
            items, candidate, comp, n_draws=n_draws, n_boot=n_boot, seed=seed
        )
        for comp in comparators
    }
    max_p = max(v["p_one_sided"] for v in per.values())
    min_diff = min(v["macro_diff"] for v in per.values())
    return {
        "candidate": candidate,
        "comparators": list(comparators),
        "alpha": alpha,
        "n_items": len(items),
        "candidate_macro": arm_macro(items, candidate),
        "max_p_one_sided": max_p,
        "min_macro_diff": min_diff,
        "iut_passed": bool(max_p < alpha and min_diff > 0.0),
        "per_comparator": per,
    }
