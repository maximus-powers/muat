"""Standard-library paired estimates. No fitting, ML toolkit or execution engines."""

from collections import defaultdict
from math import fsum, isfinite
from random import Random
from typing import Any

DRAWS = 10000
ALPHA = 0.05 / 3
N = 24
AE = "BehavioralManifoldAutoencoder"
POOL = "ClusterLCB-CrossSeed-OrbitConsensus"
HAND = "MidRollout-MultiSpecialist-Handoff"
RAND = "Shuffled-Handoff-Control"
BEST = "Best-Single-Specialist"
LINE = "Linear-Logit-Secant"
MID = "Unchanged-Mid-Checkpoint"
METHODS = (
    AE,
    POOL,
    HAND,
    RAND,
    "Uniform-LogPool",
    LINE,
    "Two-point secant",
    "Cluster only",
)
Row = dict[str, Any]


def mean(values: list[float]) -> float:
    return fsum(values) / len(values)


def columns(rows: list[list[float]]) -> list[float]:
    return [mean(list(col)) for col in zip(*rows, strict=True)]


def metrics(rows: list[Row]) -> Row:
    by = {}
    for name, group in (
        ("all", rows),
        ("composite", [r for r in rows if r["composite"]]),
        ("single", [r for r in rows if not r["composite"]]),
    ):
        donors = columns([r["donors"] for r in group])
        same = columns([r["same"] for r in group])
        accuracy = {k: mean([r["correct"][k] for r in group]) for k in METHODS}
        accuracy[BEST] = max(donors)
        accuracy["Same donor both hops"] = max(same)
        by[name] = {
            "items": len(group),
            "families": len({r["family"] for r in group}),
            "accuracy": accuracy,
            "donors": donors,
            "same": same,
            "best_index": donors.index(max(donors)),
            "kl": {k: mean([r["kl"][k] for r in group]) for k in (AE, LINE, MID)},
        }
    return by


def contrast(values: list[float], which: str) -> float:
    if which == "C":
        return min(values[1:]) - values[0]
    return values[0] - max(values[1:])


def interval(rows: list[Row], which: str, choice: str, draws: int = DRAWS) -> Row:
    families: dict[str, list[list[float]]] = defaultdict(list)
    for r in rows:
        if which == "A":
            vector = [r["correct"][choice], *r["donors"]]
        elif which == "B":
            if not r["composite"]:
                continue
            vector = [r["correct"][HAND], r["correct"][RAND], *r["donors"], *r["same"]]
        elif which == "C":
            vector = [r["kl"][k] for k in (AE, LINE, MID)]
        else:
            raise ValueError(which)
        families[r["family"]].append(vector)
    if len(set(map(len, families.values()))) != 1:
        raise ValueError("unequal family sizes")
    groups = [columns(g) for g in families.values()]
    rng = Random(41819)
    boots = sorted(
        contrast(columns(rng.choices(groups, k=len(groups))), which)
        for _ in range(draws)
    )
    lower = boots[int(draws * ALPHA / 2)]
    upper = boots[-1 - int(draws * ALPHA / 2)]
    return {
        "estimate": contrast(columns(groups), which),
        "families": len(groups),
        "lower": lower,
        "upper": upper,
        "passes": lower > 0,
    }


def summarize(rows: list[Row], choice: str) -> Row:
    if choice not in (AE, POOL):
        raise ValueError("choice")
    for r in rows:
        if (
            len(r["donors"]) != N
            or len(r["same"]) != N
            or set(r["correct"]) != set(METHODS)
        ):
            raise ValueError("roster")
        if not all(
            x in (0, 1) for x in r["donors"] + r["same"] + list(r["correct"].values())
        ):
            raise ValueError("accuracy")
        if not all(isfinite(x) and x >= 0 for x in r["kl"].values()):
            raise ValueError("KL")
    return {
        "choice": choice,
        "draws": DRAWS,
        "alpha": ALPHA,
        "metrics": metrics(rows),
        "contrasts": {k: interval(rows, k, choice) for k in "ABC"},
    }


def report(summary: Row, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"Single-pass choice is {summary['choice']}. Accuracy in percent.",
        "",
        "| Method | All | Single | Composite |",
        "|---|---:|---:|---:|",
    ]
    for key in (*METHODS, BEST, "Same donor both hops"):
        vals = [
            summary["metrics"][s]["accuracy"][key]
            for s in ("all", "single", "composite")
        ]
        lines.append(
            f"| {key} | {vals[0] * 100:.2f} | {vals[1] * 100:.2f} | {vals[2] * 100:.2f} |"
        )
    lines += [
        "",
        "Best rows maximize each column separately. Handoff rows use consensus on single-hop tasks.",
        "",
        "| Contrast | Estimate | Lower | Upper |",
        "|---|---:|---:|---:|",
    ]
    for k, c in summary["contrasts"].items():
        lines.append(
            f"| {k} | {c['estimate']:.6f} | {c['lower']:.6f} | {c['upper']:.6f} |"
        )
    lines += [
        "",
        "A and B use accuracy fractions. C uses forward KL reduction in nats. Intervals use 10,000 paired family resamples with Bonferroni correction.",
        "",
        "Mean forward KL in nats",
        "",
    ]
    lines += [f"- {k} {v:.6f}" for k, v in summary["metrics"]["all"]["kl"].items()]
    return "\n".join(lines) + "\n"
