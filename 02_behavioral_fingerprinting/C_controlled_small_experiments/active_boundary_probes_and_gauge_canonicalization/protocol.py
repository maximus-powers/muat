"""Frozen split, paired estimands and reporting. Standard library only."""

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
POLICIES = (
    "Random-Dense",
    "Variance-Greedy-Active",
    "LogDet-Leverage-Diversified",
    "Boundary-Curvature-Plus-LogDet",
)
OPERATORS = (
    "Uncanonicalized",
    "Balanced-Norm-Canonicalization",
    "Behavioral-Curvature-Canonicalization",
)
GAUGES = ("identity", "compact", "quarter", "four", "combined")
BUDGETS = (64, 128, 256, 512)
PRIMARY = 128
FIT = tuple(range(1000, 1032))
VAL = tuple(range(2000, 2016))
METRICS = (
    "mse",
    "normal_mse",
    "boundary_mse",
    "normal_kl",
    "boundary_kl",
    "observed_normal_mse",
    "observed_boundary_mse",
    "observed_normal_kl",
    "observed_boundary_kl",
    "teacher_drift",
    "decoder_drift",
    "scale_mae",
    "id_error",
    "relative_code_error",
)
Row = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(obj: object) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def choose(scores: dict[str, float]) -> str:
    return min(POLICIES[2:], key=scores.__getitem__)


def primary(
    scores: dict[str, float], plain: float, chosen: str
) -> tuple[float, float, float]:
    return (
        scores[chosen] - scores[POLICIES[0]],
        scores[chosen] - scores[POLICIES[1]],
        scores[POLICIES[3]] - plain,
    )


def cells() -> list[tuple[int, str, str, str]]:
    return [
        (n, p, g, o)
        for n in BUDGETS
        for p in POLICIES
        for g in GAUGES
        for o in OPERATORS
    ]


def summarize(rows: list[Row], ids: tuple[int, ...]) -> list[Row]:
    expected = cells()
    if len(rows) != len(expected) * len(ids):
        raise ValueError("incomplete matrix")
    matrix = []
    for i, (n, p, g, o) in enumerate(expected):
        group = rows[i :: len(expected)]
        keys = dict(budget=n, policy=p, gauge=g, operator=o)
        for uid, row in zip(ids, group, strict=True):
            if row.keys() != keys.keys() | {"teacher"} | set(METRICS) or any(
                row[k] != v for k, v in dict(keys, teacher=uid).items()
            ):
                raise ValueError("invalid teacher or cell")
            for metric in METRICS:
                v = row[metric]
                if (
                    type(v) not in (float, int)
                    or not math.isfinite(v)
                    or v < 0
                    or (metric == "id_error" and v not in (0, 1))
                ):
                    raise ValueError("invalid observation")
            if row["mse"] != (row["normal_mse"] + row["boundary_mse"]) / 2:
                raise ValueError("inconsistent loss")
        matrix.append(
            {**keys, **{k: math.fsum(r[k] for r in group) / len(ids) for k in METRICS}}
        )
    return matrix


def losses(matrix: list[Row]) -> tuple[dict[str, float], float]:
    chosen = {
        (r["policy"], r["operator"]): r["mse"]
        for r in matrix
        if r["budget"] == PRIMARY and r["gauge"] == "combined"
    }
    return {p: chosen[p, OPERATORS[2]] for p in POLICIES}, chosen[
        POLICIES[3], OPERATORS[0]
    ]


def inference(rows: list[Row], chosen: str) -> Row:
    size = len(cells())
    diffs = []
    for i in range(0, len(rows), size):
        scores, plain = losses(rows[i : i + size])
        diffs.append(primary(scores, plain, chosen))
    rng = random.Random(81357)
    boot: list[list[float]] = [[], [], []]
    for _ in range(10000):
        sample = rng.choices(diffs, k=len(diffs))
        for j, values in enumerate(zip(*sample, strict=True)):
            boot[j].append(math.fsum(values) / len(sample))
    bounds = [sorted(b)[9874] for b in boot]
    return dict(
        mean=[math.fsum(col) / len(diffs) for col in zip(*diffs, strict=True)],
        upper=bounds,
        A_met=max(bounds[:2]) < 0,
        B_met=bounds[2] < 0,
    )


def report(summary: Row, title: str) -> str:
    lines = [
        "# " + title,
        "",
        f"Teachers = {summary['count']}. Locked A policy = {summary['chosen']}.",
        "",
        "Canonical MSE at 128 probes, equally weighted over normal and boundary inputs.",
        "",
        "| Policy | Gauge | Uncanonicalized | Balanced | Behavioral |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    matrix = summary["matrix"]
    for p in POLICIES:
        for g in GAUGES:
            values = [
                r["mse"]
                for r in matrix
                if r["policy"] == p and r["gauge"] == g and r["budget"] == PRIMARY
            ]
            lines.append(
                f"| {p} | {g} | " + " | ".join(f"{v:.8g}" for v in values) + " |"
            )
    lines.extend(
        [
            "",
            "Paired differences in order are A vs random, A vs greedy and B vs uncanonicalized.",
            "Negative favors the proposed method.",
            "",
            "```json",
            dump(summary["contrasts"]).strip(),
            "```",
            "",
            "The accompanying summary gives all budgets, forward KL, observed-function losses, drift and identification errors.",
        ]
    )
    return "\n".join(lines) + "\n"


def validation(rows: list[Row], env: Row, stats: list[Row]) -> tuple[Row, Row]:
    matrix = summarize(rows, VAL)
    scores, plain = losses(matrix)
    chosen = choose(scores)
    summary = dict(
        matrix=matrix,
        count=len(VAL),
        chosen=chosen,
        contrasts=dict(mean=primary(scores, plain, chosen)),
        panel_diagnostics=stats,
    )
    manifest = dict(
        runtime=env,
        fit=FIT,
        validation=VAL,
        confirmation_count=32,
        sampling=dict(
            probe_seeds=[701, 702],
            enrollment_seed=805,
            enrollment_rows=64,
            normal_offset=10000,
            boundary_offset=20000,
            rows_per_distribution=256,
            scale_offset=30000,
            compact_offset=40000,
        ),
        source_sha256={
            name: digest(ROOT / name)
            for name in ("experiment.py", "evaluate.py", "protocol.py")
        },
        measurement=dict(
            logits=16,
            context=32,
            blocks=2,
            alpha=[0.25, 4.0],
            ridge=0.02,
            leverage_ridge=0.01,
        ),
        policies=POLICIES,
        operators=OPERATORS,
        gauges=GAUGES,
        budgets=BUDGETS,
        panels=stats,
        primary_budget=PRIMARY,
        chosen=chosen,
        metric="equal normal and boundary canonical per-coordinate MSE under combined rescaling",
        selection="lower validation mean behavioral MSE of the two diversified policies, first on tie",
        A="chosen behavioral minus each behavioral baseline, both upper bounds below zero",
        B="boundary behavioral minus boundary uncanonicalized, upper bound below zero",
        bootstrap=dict(
            seed=81357, draws=10000, unit="paired teacher", upper_order=9875
        ),
        retries=0,
        validation_sha256=hashlib.sha256(dump(summary).encode()).hexdigest(),
        vectors_sha256=hashlib.sha256(dump(rows).encode()).hexdigest(),
    )
    return summary, manifest
