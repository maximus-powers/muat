"""Portable integer assignment and paired inference on archived vectors."""

import random
from decimal import Decimal
from functools import lru_cache
from math import comb, factorial
from typing import Any

Record = dict[str, Any]
SCALE = 10**12
DRAWS = 10000
FAMILY = 20
ALPHA = 0.05 / FAMILY
SCARCE_ARMS = ("pooled", "native", "raw", "prior", "shuffled")
TRANSFER_ARMS = ("pooled", "random", "nearest", "mean")


def units(x: float) -> int:
    return int((Decimal(str(x)) * SCALE).to_integral_value())


def avg(xs: list[float]) -> float:
    return sum(map(units, xs)) / (SCALE * len(xs))


@lru_cache(None)
def draws(n: int) -> list[list[int]]:
    rng = random.Random(87971)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(DRAWS)]


def contrast(a: list[float], b: list[float], limit: float = 0.0) -> Record:
    diff = [units(u) - units(v) for u, v in zip(a, b, strict=True)]
    n = len(a)
    sums = sorted(sum(diff[i] for i in sample) for sample in draws(n))
    upper = sums[DRAWS - 1 - DRAWS // (20 * FAMILY)] / (n * SCALE)
    return {
        "mean": sum(diff) / (n * SCALE),
        "upper": upper,
        "limit": limit,
        "pass": upper < limit,
    }


def assignment(cost: list[list[float]]) -> list[int]:
    """Hungarian shortest augmenting paths, ascending index resolves ties."""
    n = len(cost)
    a = [list(map(units, row)) for row in cost]
    if not n or any(len(row) != n for row in a):
        raise ValueError("Expected a nonempty square matrix")
    u, v, p, way = ([0] * (n + 1) for _ in range(4))
    for i in range(1, n + 1):
        p[0] = i
        j = 0
        slack = [10**100] * (n + 1)
        seen = set()
        while p[j]:
            seen.add(j)
            r = p[j]
            for k in range(1, n + 1):
                if k not in seen:
                    value = a[r - 1][k - 1] - u[r] - v[k]
                    if value < slack[k]:
                        slack[k], way[k] = value, j
            next_j = min(
                (k for k in range(1, n + 1) if k not in seen), key=slack.__getitem__
            )
            delta = slack[next_j]
            for k in range(n + 1):
                if k in seen:
                    u[p[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = next_j
        while j:
            p[j] = p[way[j]]
            j = way[j]
    result = [0] * n
    for j in range(1, n + 1):
        result[p[j] - 1] = j - 1
    return result


def permutation_tail(n: int, hits: int) -> float:
    derange = [1, 0]
    for k in range(2, n + 1):
        derange.append((k - 1) * (derange[-1] + derange[-2]))
    return sum(comb(n, k) * derange[n - k] for k in range(hits, n + 1)) / factorial(n)


def paired_tail(left: list[int], right: list[int]) -> float:
    wins = sum(
        a == i and b != i for i, (a, b) in enumerate(zip(left, right, strict=True))
    )
    losses = sum(
        a != i and b == i for i, (a, b) in enumerate(zip(left, right, strict=True))
    )
    m = wins + losses
    return sum(comb(m, k) for k in range(wins, m + 1)) / (1 << m)


def summarize(data: Record) -> Record:
    rows = data["subjects"]
    n = len(rows)
    pairs = data["pairs"]
    if (
        n not in (16, 32)
        or len(pairs) * 2 != n
        or len({r[k] for r in rows for k in ("user", "donor")}) != 2 * n
    ):
        raise ValueError("Incomplete panel")
    audits = [r[key] for r in rows for key in ("audit", "foreign_audit")]
    maxima = {k: max(a[k] for a in audits) for k in audits[0]}
    canonical = [r["canonical"] for r in pairs]
    raw = [r["raw"] for r in pairs]
    orbit = contrast(canonical, raw)
    gate1 = {
        "maxima": maxima,
        "canonical": avg(canonical),
        "raw": avg(raw),
        "contrast": orbit,
        "pass": orbit["pass"]
        and maxima["fp32"] < 5e-5
        and maxima["rounded_weights"] < 2e-6
        and maxima["fp64"] < 1e-12
        and maxima["inverse"] < 1e-12,
    }
    scarce = {k: [r["scarce"][k] for r in rows] for k in SCARCE_ARMS}
    comparisons = {k: contrast(scarce["pooled"], scarce[k]) for k in SCARCE_ARMS[1:]}
    gate2 = {
        "kl": {k: avg(values) for k, values in scarce.items()},
        "contrasts": comparisons,
        "pass": all(c["pass"] for c in comparisons.values()),
    }
    transfer: Record = {}
    diagonal = {}
    for name in TRANSFER_ARMS:
        outputs = [r["transfer"][name] for r in rows]
        costs = [o["cost"] for o in outputs]
        perm = assignment(costs)
        hits = sum(i == j for i, j in enumerate(perm))
        diagonal[name] = [row[i] for i, row in enumerate(costs)]
        rollouts = sum(
            o["rollout"]["printable"]
            and len(set(o["rollout"]["tokens"])) >= 8
            and len(o["rollout"]["tokens"]) == 32
            for o in outputs
        )
        transfer[name] = {
            "kl": avg(diagonal[name]),
            "assignment": perm,
            "hits": hits,
            "p": permutation_tail(n, hits),
            "prose": avg([o["prose"] for o in outputs]),
            "rollouts": rollouts,
        }
    leader = transfer["pooled"]
    for name in TRANSFER_ARMS[1:]:
        control = transfer[name]
        control["contrast"] = contrast(diagonal["pooled"], diagonal[name])
        control["paired_p"] = paired_tail(leader["assignment"], control["assignment"])
    prose_ratio = [r["transfer"]["pooled"]["prose"] / r["donor_prose"] for r in rows]
    general = contrast(prose_ratio, [1.0] * n, 0.02)
    gate3 = {
        "arms": transfer,
        "prose": general,
        "pass": general["pass"]
        and leader["rollouts"] == n
        and leader["p"] < ALPHA
        and all(
            transfer[k]["contrast"]["pass"] and transfer[k]["paired_p"] < ALPHA
            for k in TRANSFER_ARMS[1:]
        ),
    }
    edits = {
        arm: {
            key: [r["editing"][arm][key] for r in rows]
            for key in ("donor", "accuracy", "original", "prose")
        }
        for arm in ("user", "aligned", "raw", "replacement")
    }
    aligned = edits["aligned"]
    checks = {
        f"donor_vs_{k}": contrast(aligned["donor"], edits[k]["donor"])
        for k in ("user", "raw")
    }
    checks["accuracy_gain"] = contrast(edits["user"]["accuracy"], aligned["accuracy"])
    for key in ("original", "prose"):
        checks[key + "_retention"] = contrast(
            [x / y for x, y in zip(aligned[key], edits["user"][key], strict=True)],
            [1.0] * n,
            0.02,
        )
        checks[key + "_vs_replacement"] = contrast(
            aligned[key], edits["replacement"][key]
        )
    identity = all(
        maxima[p + dtype] == 0
        for dtype in ("fp32", "fp64")
        for p in ("identity_", "collateral_")
    )
    gate4 = {
        "identity": identity,
        "arms": {
            arm: {k: avg(v) for k, v in values.items()} for arm, values in edits.items()
        },
        "contrasts": checks,
        "pass": identity and all(c["pass"] for c in checks.values()),
    }
    intervention: Record = {}
    for condition in ("scarce", "unseen"):
        for i, phase in enumerate(("before", "after")):
            matched = [r["intervention"][condition + "_correct"][i] for r in rows]
            shuffled = [r["intervention"][condition + "_shuffled"][i] for r in rows]
            intervention[condition + "_" + phase] = {
                "matched": avg(matched),
                "shuffled": avg(shuffled),
                **contrast(matched, shuffled),
            }
    ablations: Record = {}
    for method in ("weights", "same_shape", "pooled"):
        arm = "aligned" if method == "pooled" else method
        costs = [r["transfer"][method]["cost"] for r in rows]
        perm = assignment(costs)
        hits = sum(i == j for i, j in enumerate(perm))
        scarce_kl = [r["scarce"][method] for r in rows]
        unseen_kl = [row[i] for i, row in enumerate(costs)]
        edit_kl = [r["editing"][arm]["donor"] for r in rows]
        ablations[method] = {
            "scarce": avg(scarce_kl),
            "unseen": avg(unseen_kl),
            "assignment": perm,
            "hits": hits,
            "p": permutation_tail(n, hits),
            "prose": avg([r["transfer"][method]["prose"] for r in rows]),
            "rollouts": sum(
                r["transfer"][method]["rollout"]["printable"]
                and len(set(r["transfer"][method]["rollout"]["tokens"])) >= 8
                for r in rows
            ),
            "edit": avg(edit_kl),
            "original": avg([r["editing"][arm]["original"] for r in rows]),
            "retained_prose": avg([r["editing"][arm]["prose"] for r in rows]),
            "scarce_change": contrast(scarce["pooled"], scarce_kl),
            "unseen_change": contrast(diagonal["pooled"], unseen_kl),
            "edit_change": contrast(aligned["donor"], edit_kl),
        }
    return {
        "ablations": ablations,
        "intervention": intervention,
        "n": n,
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
        "donor_prose": avg([r["donor_prose"] for r in rows]),
        "donor_accuracy": avg([r["donor_accuracy"] for r in rows]),
    }
