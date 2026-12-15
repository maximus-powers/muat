"""Paired subject and anchor inference, confined to one model and batch size."""

from math import comb

import numpy as np

SEED = 119
DRAWS = 10_000
CONTRASTS = {
    "route_bounded": {"early_opt": 1, "late_opt": -1},
    "external_combined": {"early_opt": 1, "combined_050": -1},
    "route_direct": {"early_direct": 1, "late_direct": -1},
    "solver_early": {"early_opt": 1, "early_direct": -1},
    "solver_late": {"late_opt": 1, "late_direct": -1},
    "interaction": {
        "early_opt": 1,
        "late_opt": -1,
        "early_direct": -1,
        "late_direct": 1,
    },
    "uncapped_minus_bounded": {"early_uncapped": 1, "early_opt": -1},
}
BINARY = ("subject_both_paraphrases_hit", "subject_any_paraphrase_hit")


def mcnemar(left, right) -> dict:
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 1 or a.shape != b.shape or not np.isin([a, b], [0, 1]).all():
        raise ValueError("Expected paired binary subject vectors")
    wins, losses = int((a > b).sum()), int((b > a).sum())
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    return {"wins": wins, "losses": losses, "p_two_sided": min(1.0, 2 * tail / 2**n)}


def interval(point, samples):
    return {
        "estimate": float(point),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def compare(
    rows: list[dict],
    weights: list[int],
    base_hits: list[int],
    *,
    seed: int,
    draws: int = DRAWS,
) -> dict:
    """Each historical fraction encodes the number of new hits in a pair divided by two."""
    k = len(base_hits)
    w = np.asarray(weights)
    if len(rows) != len(w) or weights not in ([1, -1], [1, -1, -1, 1]):
        raise ValueError("Invalid contrast")
    fractions = np.asarray([r["paraphrase"] for r in rows])
    if fractions.shape != (len(w), k) or not np.isin(fractions, [0, 0.5, 1]).all():
        raise ValueError("Mismatched subject clusters")
    # Fractions alone suffice only if both Base predictions missed.
    if any(base_hits) and any("hit_counts" not in r for r in rows):
        raise ValueError("Need raw paired predictions for pre-existing hits")
    hits = np.asarray(
        [r.get("hit_counts", 2 * f) for r, f in zip(rows, fractions, strict=True)]
    )
    if (
        hits.shape != fractions.shape
        or not np.isin(hits, [0, 1, 2]).all()
        or (
            (hits < 2 * fractions).any()
            or (hits > 2 * fractions + np.asarray(base_hits)).any()
        )
    ):
        raise ValueError("Inconsistent raw hit counts")
    metrics = {
        "paraphrase": fractions,
        "flips": np.asarray([r["flips"] for r in rows]),
        "causal": np.asarray([r["causal"] for r in rows]),
        BINARY[0]: hits == 2,
        BINARY[1]: hits >= 1,
    }
    rng = np.random.default_rng(seed)
    subjects = rng.integers(k, size=(draws, k))
    out = {}
    for name, values in metrics.items():
        if values.shape != fractions.shape:
            raise ValueError("Mismatched subject vectors")
        diff = w @ values
        out[name] = interval(diff.mean(), diff[subjects].mean(axis=1))
    if len(w) == 2:
        out["mcnemar"] = {key: mcnemar(*metrics[key]) for key in BINARY}
    tokens = np.asarray([r["tokens"] for r in rows])
    nll = np.asarray([r["nll"] for r in rows])
    if (
        nll.shape != tokens.shape
        or not (tokens == tokens[0]).all()
        or (tokens <= 0).any()
    ):
        raise ValueError("Mismatched anchor panels")
    count = tokens.shape[1]
    ids = rng.integers(count, size=(draws, count))
    logs = nll.sum(1) / tokens.sum(1)
    sampled = nll[:, ids].sum(-1) / tokens[0, ids].sum(-1)
    out["anchor_ppl_difference"] = interval(w @ np.exp(logs), w @ np.exp(sampled))
    out["anchor_ppl_ratio"] = interval(np.exp(w @ logs), np.exp(w @ sampled))
    return out


def contrasts(arms: dict, size: int, base_hits: list[int]) -> dict:
    if (
        size not in (8, 16, 32)
        or len(base_hits) != size
        or any(
            len(row["tokens"]) != 64 or len(row["causal"]) != size
            for row in arms.values()
        )
    ):
        raise ValueError("Use one complete batch with 64 paired anchors")
    return {
        name: compare(
            [arms[key] for key in terms],
            list(terms.values()),
            base_hits,
            seed=SEED + size,
        )
        for name, terms in CONTRASTS.items()
    }
