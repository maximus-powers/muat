"""Dependency-free fit, validation selection and paired inference."""

import math
import random
from collections.abc import Iterable
from math import fsum
from typing import Any

Row = dict[str, Any]
Rows = list[Row]
Vector = list[float]
METHODS = ("combined", "jac", "gaps", "compression", "pr", "rank", "sae")
LOADS = (0.5, 1.0, 2.0, 4.0, 8.0)


def mean(x: Iterable[float]) -> float:
    values = list(x)
    return fsum(values) / len(values)


def ranks(x: Vector) -> Vector:
    return [fsum(1 if y < v else 0.5 if y == v else 0 for y in x) for v in x]


def rho(x: Vector, y: Vector) -> float | None:
    a, b = ranks(x), ranks(y)
    ax, by = mean(a), mean(b)
    denom = math.sqrt(fsum((i - ax) ** 2 for i in a) * fsum((j - by) ** 2 for j in b))
    return (
        round(fsum((i - ax) * (j - by) for i, j in zip(a, b, strict=True)) / denom, 10)
        if denom
        else None
    )


def features(row: Row, key: str) -> Vector:
    b, w = row["black"], row["white"]
    if key == "combined":
        return [*b["jac"], *b["gaps"], *b["compression"]]
    if key in b:
        return list(b[key])
    if key in ("pr", "rank"):
        return [w[key]]
    a = w["grid"][key]
    return [a["active"], a["entropy"], a["l0"]]


def solve(matrix: list[Vector], rhs: Vector) -> Vector:
    # Positive definite ridge normal equations, augmented elimination.
    z = [[*r, v] for r, v in zip(matrix, rhs, strict=True)]
    for i in range(len(z)):
        z[i] = [x / z[i][i] for x in z[i]]
        for j in range(len(z)):
            if i != j:
                z[j] = [u - z[j][i] * v for u, v in zip(z[j], z[i], strict=True)]
    return [r[-1] for r in z]


def fit(rows: Rows, key: str, penalty: float) -> Row:
    cols = list(zip(*(features(r["original"], key) for r in rows), strict=True))
    mu = [mean(c) for c in cols]
    sd = [
        max(1e-7, math.sqrt(mean((v - m) ** 2 for v in c)))
        for c, m in zip(cols, mu, strict=True)
    ]
    z = [[(v - m) / s for v in c] for c, m, s in zip(cols, mu, sd, strict=True)]
    y = [math.log2(r["load"]) for r in rows]

    def dot(a: Vector, b: Vector) -> float:
        return fsum(i * j for i, j in zip(a, b, strict=True))

    beta = solve(
        [
            [dot(a, b) + penalty * (i == j) for j, b in enumerate(z)]
            for i, a in enumerate(z)
        ],
        [dot(a, y) for a in z],
    )
    return {
        "key": key,
        "penalty": penalty,
        "mu": mu,
        "sd": sd,
        "beta": beta,
        "intercept": mean(y),
    }


def predict(model: Row, obs: Row) -> float:
    v = features(obs, model["key"])
    y = model["intercept"] + fsum(
        b * (x - m) / s
        for b, x, m, s in zip(model["beta"], v, model["mu"], model["sd"], strict=True)
    )
    return round(max(-1.0, min(3.0, float(y))), 10)


def select(data: Row) -> Row:
    train, val = data["fit"], data["validation"]
    grid = sorted(train[0]["original"]["white"]["grid"])

    def mse(m: Row) -> float:
        return mean(
            (predict(m, r["original"]) - math.log2(r["load"])) ** 2 for r in val
        )

    models = {
        k: min((fit(train, k, penalty) for penalty in (0.1, 1.0, 10.0, 100.0)), key=mse)
        for k in (*METHODS[:-1], *grid)
    }
    models["sae"] = min([models[k] for k in grid], key=mse)
    return models


def auc(rows: Rows, key: str) -> float:
    high = [r["pred"][key] for r in rows if r["load"] >= 4]
    low = [r["pred"][key] for r in rows if r["scar"]]
    return mean(float(i > j) + 0.5 * (i == j) for i in high for j in low)


def paired(rows: Rows, models: Row) -> Rows:
    out = []
    for r in rows:
        p, t = [
            {k: predict(m, r[side]) for k, m in models.items()}
            for side in ("original", "twin")
        ]
        drift = {k: abs(p[k] - t[k]) for k in METHODS}
        settings = r["original"]["white"]["grid"]
        sensitivity = max(abs(p["sae"] - s[k]) for k in settings for s in (p, t))
        errors = {k: (p[k] - math.log2(r["load"])) ** 2 for k in METHODS}
        out.append(
            {
                "pair": r["pair"],
                "load": r["load"],
                "scar": r["scar"],
                "pred": p,
                "twin": t,
                "drift": drift,
                "sae_sensitivity": sensitivity,
                "error": errors,
                "A": errors["combined"] - min(errors["pr"], errors["sae"]),
                "B": drift["combined"] - min(drift["pr"], sensitivity),
                "kl": r["slack"]["kl"],
            }
        )
    return out


def slack_metrics(rows: Rows) -> Row:
    return {
        k: rho([r["pred"][k] for r in rows], [r["kl"] for r in rows])
        for k in rows[0]["pred"]
    }


def summarize(rows: Rows) -> Row:
    result: Row = {"slack_rho": slack_metrics(rows)}
    for k in METHODS:
        stats: Row = {"auc": auc(rows, k), "drift": mean(r["drift"][k] for r in rows)}
        for subset, cut in (("all", 0.5), ("overcomplete", 1.0)):
            group = [r for r in rows if r["load"] >= cut]
            truth = [math.log2(r["load"]) for r in group]
            mse = mean(r["error"][k] for r in group)
            stats[subset] = {
                "mse": mse,
                "r2": 1 - mse / mean((x - mean(truth)) ** 2 for x in truth),
                "rho": rho(truth, [r["pred"][k] for r in group]),
            }
        result[k] = stats
    return result


def bootstrap(rows: Rows) -> Row:
    # Matched seeds across loads. Stratify by regime to preserve rare scar controls.
    rng = random.Random(302191)
    groups = [[r for r in rows if r["pair"] == i] for i in range(8)]
    if (
        any(sorted(r["load"] for r in g) != list(LOADS) for g in groups)
        or len(rows) != 40
    ):
        raise ValueError("incomplete cohort")

    def contrasts(sample: Rows) -> Vector:
        return [
            mean(r["A"] for r in sample),
            mean(r["B"] for r in sample),
            auc(sample, "combined") - auc(sample, "pr"),
        ]

    draws = []
    for _ in range(10000):
        sample = [r for i in range(8) for r in groups[2 * rng.randrange(4) + i % 2]]
        draws.append(contrasts(sample))
    result: Row = {}
    for j, k in enumerate("ABC"):
        q = 0.05 / 3 if j == 2 else 1 - 0.05 / 3
        bound = round(sorted(v[j] for v in draws)[math.ceil(q * len(draws)) - 1], 10)
        result[k] = {
            "estimate": round(contrasts(rows)[j], 10),
            "bound": bound,
            "tail": "lower" if j == 2 else "upper",
            "passes": bound > 0 if j == 2 else bound < 0,
        }
    return result
