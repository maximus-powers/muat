"""Portable replay from paired observations. No refitting or parameter choice."""

import math
import statistics
from typing import Any

Row = dict[str, Any]
MODES = ("fp16", "int8", "nf4")


def basis(features: list[float]) -> list[float]:
    r, h, p = features
    return [1, r, h, p, r * r, p * p, r * p, p**3]


def predict(features: list[float], coefficients: list[float]) -> float:
    values = basis(features)
    return math.fsum(x * y for x, y in zip(values, coefficients, strict=True))


def distance(left: list[Row], right: list[Row], method: str = "healed") -> float:
    terms = []
    for x, y in zip(left, right, strict=True):
        a, b = x[method], y[method]
        if method == "raw":
            terms.append(
                math.fsum(
                    (a.get(k, 0) - b.get(k, 0)) ** 2
                    for k in sorted(a.keys() | b.keys())
                )
            )
        else:
            terms.append(math.fsum((u - v) ** 2 for u, v in zip(a, b, strict=True)))
    return math.sqrt(statistics.mean(terms))


def subset(rows: list[Row], mask: int, side: int) -> list[Row]:
    return [r for i, r in enumerate(rows) if (i & mask) == side]


def analyze(models: list[Row], method: str) -> Row:
    parents = [m["profiles"]["bf16"] for m in models]
    median = statistics.median(
        distance(a, b, method)
        for i, a in enumerate(parents)
        for j, b in enumerate(parents)
        if i < j and models[i]["repo"] != models[j]["repo"]
    )
    data: Row = {"cross_median": median}
    for mask, label in [(1, "split"), (2, "paraphrase"), (4, "frame")]:
        gaps = [
            distance(subset(rows, mask, 0), subset(rows, mask, mask), method) / median
            for rows in parents
        ]
        data[label] = {"mean": statistics.mean(gaps), "max": max(gaps)}
    pairs = []
    for i, model in enumerate(models):
        for j, other in enumerate(models):
            if model["repo"] + "-Instruct" == other["repo"]:
                ref = subset(parents[i], 4, 0)
                scores = [distance(ref, subset(row, 4, 4), method) for row in parents]
                pairs.append(
                    {
                        "base": model["repo"],
                        "relative": scores[j] / median,
                        "rank": 1
                        + sum(
                            d <= scores[j]
                            for k, d in enumerate(scores)
                            if k not in (i, j)
                        ),
                    }
                )
    data["lineage"] = pairs
    return data


def summarize(vectors: Row, coef: list[float]) -> Row:
    teachers = vectors["teachers"]
    models = vectors["models"]
    errors = []
    drifts = []
    for t in teachers:
        pred = predict(t["features"], coef)
        drifts.append(abs(pred - predict(t["twin"], coef)))
        errors.append((pred - math.log2(t["load"])) ** 2)
    result: Row = {
        "teachers": len(errors),
        "r2_log2": 1 - statistics.mean(errors) / 2,
        "gauge_max": max(drifts),
        "jacobian_max": max(t["max_delta"] for t in teachers),
    }
    result["controls"] = {
        key: analyze(models, key) for key in ("healed", "naive", "raw")
    }
    median = result["controls"]["healed"]["cross_median"]
    parents = [m["profiles"]["bf16"] for m in models]
    quant: Row = {}
    for mode in MODES:
        twins = []
        for i, m in enumerate(models):
            scores = [distance(m["profiles"][mode], p) for p in parents]
            twins.append(
                {
                    "relative": scores[i] / median,
                    "hit": all(scores[i] < s for k, s in enumerate(scores) if k != i),
                }
            )
        ratios = [r["relative"] for r in twins]
        quant[mode] = {
            "twins": twins,
            "median": statistics.median(ratios),
            "maximum": max(ratios),
            "below_five_percent": sum(v < 0.05 for v in ratios),
            "recall": statistics.mean(int(r["hit"]) for r in twins),
        }
    result["precision"] = quant
    meters = []
    for m in models:
        meter = m["meter"]
        meters.append(
            {
                "name": m["repo"].split("/")[-1],
                "step": m["step"],
                "normalized_rank": meter["features"][0],
                "log2": predict(meter["features"], coef),
                "seconds": statistics.median(meter["seconds"]),
            }
        )
    result["meters"] = meters
    result["outside_fit_range"] = sum(not -1 <= m["log2"] <= 3 for m in meters)
    result["clipped"] = 0
    result["worst_median_s"] = max(m["seconds"] for m in meters)
    trajectory = [m for m in meters if m["name"] == "pythia-160m"]
    if len(trajectory) == 3:
        result["increasing"] = {
            key: trajectory[0][key] < trajectory[1][key] < trajectory[2][key]
            for key in ("normalized_rank", "log2")
        }
    return result


def report(s: Row, title: str) -> str:
    lines = [
        "# " + title,
        "",
        f"Across {s['teachers']} teachers, log2-load R-squared was {s['r2_log2']:.6f}. Maximum twin drift was {s['gauge_max']:.6g}.",
        "",
        "| Precision | Median ratio | Maximum ratio | Below 5% | Recall at 1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        q = s["precision"][mode]
        lines.append(
            f"| {mode} | {q['median']:.2%} | {q['maximum']:.2%} | {q['below_five_percent']}/{len(q['twins'])} | {q['recall']:.2%} |"
        )
    lines += [
        "",
        "Mean distances relative to each method's cross-model median. Lineage ranks compare base completion with chat responses.",
        "",
        "| Method | Split | Paraphrase | Frame | Lineage ranks |",
        "|---|---:|---:|---:|---|",
    ]
    for key in ("healed", "naive", "raw"):
        c = s["controls"][key]
        ranks = ", ".join(str(x["rank"]) for x in c["lineage"])
        lines.append(
            f"| {key} | {c['split']['mean']:.6f} | {c['paraphrase']['mean']:.4f} | {c['frame']['mean']:.4f} | {ranks} |"
        )
    lines += [
        "",
        "| Model | Step | Rank fraction | Predicted log2 load | Warm seconds |",
        "|---|---|---:|---:|---:|",
    ]
    for m in s["meters"]:
        lines.append(
            f"| {m['name']} | {m['step']} | {m['normalized_rank']:.4f} | {m['log2']:.4f} | {m['seconds']:.5f} |"
        )
    lines += [
        "",
        f"No clipping was applied. {s['outside_fit_range']} estimates were outside the planted target interval. Real checkpoint load has no ground truth here.",
    ]
    return "\n".join(lines) + "\n"
