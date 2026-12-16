"""Paired whole-family inference. Only standard library arithmetic is used here."""

from math import fsum, isfinite
from random import Random
from typing import Any

Row = dict[str, Any]
DRAWS = 10_000
ALPHA = 0.05 / 3
NAMES = ("forecast", "denoise", "consensus")
KL = ("mid", "temperature", "secant", "forecast", "single", "reconstruction")


def effects(rows: list[Row]) -> list[float]:
    n = len(rows)
    mid, temp, sec, pred, single, recon = [fsum(x[k] for x in rows) / n for k in KL]
    best = max(map(sum, zip(*(x["specialists"] for x in rows), strict=True)))
    return [
        min(mid, temp, sec) - pred,
        single - recon,
        (sum(x["correct"] for x in rows) - best) / (12 * n),
    ]


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    x = q * (len(values) - 1)
    i = int(x)
    return round(
        fsum(
            ((1 - (x - i)) * values[i], (x - i) * values[min(i + 1, len(values) - 1)])
        ),
        12,
    )


def summarize(rows: list[Row], *, confirm: bool) -> Row:
    expected = [
        (d, f) for d in range(6) for f in (range(8, 16) if confirm else range(6, 8))
    ]
    if [(r.get("domain"), r.get("family")) for r in rows] != expected:
        raise ValueError("incomplete family set")
    for row in rows:
        if len(row["specialists"]) != (90 if confirm else 18) or any(
            type(x) is not int or not 0 <= x <= 12
            for x in [row["correct"], *row["specialists"]]
        ):
            raise ValueError("invalid paired accuracy counts")
        if any(not isfinite(row[k]) or row[k] < 0 for k in KL):
            raise ValueError("invalid divergence")
    out: Row = {"families": len(rows), "items": len(rows) * 12}
    out.update({k: round(fsum(x[k] for x in rows) / len(rows), 12) for k in KL})
    out["accuracy"] = round(sum(x["correct"] for x in rows) / out["items"], 12)
    out["best"] = round(
        max(map(sum, zip(*(x["specialists"] for x in rows), strict=True)))
        / out["items"],
        12,
    )
    est = effects(rows)
    out["gains"] = dict(zip(NAMES, [round(x, 12) for x in est], strict=True))
    if confirm:
        rng = Random(93431)
        boot = [
            effects([rows[rng.randrange(len(rows))] for _ in rows])
            for _ in range(DRAWS)
        ]
        out["draws"] = DRAWS
        out["intervals"] = {
            k: [quantile(list(v), q) for q in (ALPHA / 2, 1 - ALPHA / 2)]
            for k, v in zip(NAMES, zip(*boot, strict=True), strict=True)
        }
        out["positive"] = {k: out["intervals"][k][0] > 0 for k in NAMES}
    return out


def report(summary: Row) -> str:
    lines = [
        "# Cross-architecture transfer",
        "",
        "48 generator families, 576 items. Paired Bonferroni intervals (10,000 draws).",
        "",
    ]
    for name in NAMES:
        unit = "accuracy fraction" if name == "consensus" else "nats"
        lo, hi = summary["intervals"][name]
        lines.append(
            f"- {name} ({unit}): {summary['gains'][name]:.9f} [{lo:.9f}, {hi:.9f}]"
        )
    return "\n".join(lines) + "\n"
