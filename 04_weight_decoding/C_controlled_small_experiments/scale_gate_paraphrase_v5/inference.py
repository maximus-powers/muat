"""Paired contrasts preserve subject clusters and distinguish Base from edited hits."""

from math import comb

import numpy as np

DRAWS = 10_000
SEED = 119
SIZES = {8: 56, 16: 224, 32: 896}


def mcnemar(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 1 or a.shape != b.shape or not np.isin([a, b], [0, 1]).all():
        raise ValueError("Expected paired binary subject vectors")
    wins, losses = int((a > b).sum()), int((b > a).sum())
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    return {"wins": wins, "losses": losses, "p_two_sided": min(1.0, 2 * tail / 2**n)}


def vectors(arm):
    y = np.asarray(arm["labels"])
    n = len(y)
    if (
        y.shape != (n,)
        or not n
        or any(np.shape(arm[k]) != (2 * n,) for k in ("para_top1", "para_base"))
    ):
        raise ValueError("Require subject-major paraphrase pairs")
    hit = np.asarray(arm["para_top1"]).reshape(n, 2) == y[:, None]
    miss = np.asarray(arm["para_base"]).reshape(n, 2) != y[:, None]
    causal = np.asarray(arm["causal"])
    if causal.shape != (n,) or not np.isin(causal, [0, 1]).all():
        raise ValueError("Invalid LOEO vector")
    return (
        hit,
        miss,
        {
            "any_hit": hit.any(1),
            "both_hit": hit.all(1),
            "both_new_flip": (hit & miss).all(1),
            "new_flip": (hit & miss).mean(1),
            "prompt_hit": hit.mean(1),
            "strict_loeo": causal,
        },
    )


def alignment(left, right, eligible):
    """Gains and losses are for the left arm relative to the right."""
    return {
        "denominator": int(eligible.sum()),
        "retained": int((eligible & left & right).sum()),
        "gained": int((eligible & left & ~right).sum()),
        "lost": int((eligible & ~left & right).sum()),
        "neither": int((eligible & ~left & ~right).sum()),
    }


def conditional_interval(delta, counts, indices):
    """Retain whole subjects when denominators differ by subject."""
    total = int(counts.sum())
    if not total:
        return {"difference": None, "ci95": None, "defined_draws": 0}
    denominators = counts[indices].sum(1)
    numerators = delta[indices].sum(1)
    valid = denominators > 0
    samples = numerators[valid] / denominators[valid]
    return {
        "difference": float(delta.sum() / total),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else None,
        "defined_draws": int(valid.sum()),
    }


def compare(left, right):
    if left["labels"] != right["labels"]:
        raise ValueError("Target order mismatch")
    a, ma, x = vectors(left)
    b, mb, y = vectors(right)
    n = len(a)
    common = ma & mb
    both = common.all(1)
    indices = np.random.default_rng(SEED + n).integers(n, size=(DRAWS, n))
    boot = {}
    for key in x:
        delta = x[key].astype(float) - y[key]
        boot[key] = {
            "difference": float(delta.mean()),
            "ci95": np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist(),
        }
    boot["new_flip_on_common_misses"] = conditional_interval(
        (a & common).sum(1) - (b & common).sum(1), common.sum(1), indices
    )
    boot["both_new_on_common_misses"] = conditional_interval(
        (x["both_hit"] & both).astype(int) - (y["both_hit"] & both).astype(int),
        both,
        indices,
    )
    return {
        "subjects": n,
        "prompts": 2 * n,
        "common_base_miss_prompts": int(common.sum()),
        "common_both_base_miss_subjects": int(both.sum()),
        "left_both_new_on_common": int((both & x["both_hit"]).sum()),
        "right_both_new_on_common": int((both & y["both_hit"]).sum()),
        "left_new_prompts_on_common": int((common & a).sum()),
        "right_new_prompts_on_common": int((common & b).sum()),
        "all_prompts": alignment(a, b, np.ones_like(common)),
        "common_miss_prompts": alignment(a, b, common),
        "subjects_by_endpoint": {
            k: {
                "all": alignment(x[k], y[k], np.ones_like(both)),
                "common_both_miss": alignment(x[k], y[k], both),
            }
            for k in ("any_hit", "both_hit")
        },
        "mcnemar": {k: mcnemar(x[k], y[k]) for k in ("any_hit", "both_hit")},
        "paired_bootstrap": boot,
    }


def scorecard(arm, base_ppl, size):
    from replay import counts

    summary = counts(arm)
    if (
        summary["subjects"] != size
        or arm["cross"]["n"] != SIZES[size]
        or arm["controls"]["n"] != 32
        or len(arm["tokens"]) != 64
        or len(arm["relative_steps"]) != size + 1
        or len(arm["omitted_hits"]) != size
        or summary["para_count"] != arm["para_count"]
        or len(arm["cross"]["pairs"]) != size
    ):
        raise ValueError("Incomplete omission, bleed, control or anchor records")
    for i, pair in enumerate(arm["cross"]["pairs"]):
        eligible = [
            j for j, label in enumerate(arm["labels"]) if label != arm["labels"][i]
        ]
        if pair["i"] != i or pair["j"] != eligible:
            raise ValueError("Wrong eligible pairs")
    return {
        **summary,
        "loeo": arm["loeo"],
        "base_ppl": base_ppl,
        "anchor_ppl": arm["anchor_ppl"],
        "anchor_ratio": arm["anchor_ppl"] / base_ppl,
        "bleed": {k: arm["cross"][k] for k in ("n", "count", "rate")},
        "controls": {
            k: arm["controls"][k]
            for k in ("n", "count", "rate", "preserved", "preservation")
        },
    }
