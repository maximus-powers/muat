"""Pure Python decision rule shared by development, confirmation and replay."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import permutations
from typing import Any

Row = dict[str, Any]
Vector = list[float]
ARMS = ("stitched", "shuffled", "truncated", "unstitched", "random")
DIM = 2
TOP = 3


def canonical(x: object) -> bytes:
    return (
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def distance(a: Vector, b: Vector) -> float:
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def affine(x: Vector, matrix: list[Vector]) -> Vector:
    return [dot(x + [1.0], w) for w in matrix]


def mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def retrieve(
    arm: str, q: Vector, suite: str, source: str, key: str, donors: Row
) -> list[str]:
    ranked: list[tuple[float, float, str]] = []
    for donor, row in donors.items():
        if suite not in row["quality"]:
            continue
        if arm == "unstitched" and source not in row["vectors"]:
            continue
        chart = source if arm == "unstitched" else row["chart"]
        if arm == "random":
            rank = int(sha(canonical([46, key, source, suite, row["component"]])), 16)
            ranked.append((rank, 0.0, donor))
        else:
            ranked.append(
                (
                    distance(q, row["vectors"][chart][arm]),
                    -row["quality"][suite][0],
                    donor,
                )
            )
    selected = []
    used = set()
    best = math.inf
    for _, loss, name in sorted(ranked):
        component = donors[name]["component"]
        if component in used or arm != "random" and loss >= best:
            continue
        selected.append(name)
        best = loss
        used.add(component)
        if len(selected) == TOP:
            break
    return selected


def compare(common: Row, cases: Row) -> Row:
    require(bool(cases), "no cases")
    report = {}
    for arm in ARMS:
        rows = []
        gains: dict[str, list[float]] = {s: [] for s in common["suites"]}
        for key, views in sorted(cases.items()):
            require(len(views) >= 2 and key not in common["fit"], "unseen bridges only")
            for source, target in permutations(sorted(views), 2):
                a, b = views[source], views[target]
                if arm == "random":
                    bank = common["random"][target]
                    pred = bank[
                        int(sha(canonical([46, key, source, target])), 16) % len(bank)
                    ]
                    pool = common["random"][source]
                    cycle = pool[
                        int(sha(canonical([47, key, source, target])), 16) % len(pool)
                    ]
                elif arm == "unstitched":
                    pred = a["pc"]
                    cycle = pred
                else:
                    maps = common["maps"][arm]
                    pred = affine(a[arm], maps[target]["decode"])
                    cycle = affine(
                        affine(pred, maps[target]["encode"]), maps[source]["decode"]
                    )
                truth = b["pc"]
                norm = math.sqrt(dot(pred, pred) * dot(truth, truth))
                rows.append(
                    (
                        truth,
                        distance(pred, truth) ** 2,
                        dot(pred, truth) / norm if norm else 0.0,
                        distance(cycle, a["pc"]) ** 2,
                    )
                )
            for source, v in sorted(views.items()):
                for suite in gains:
                    if not any(
                        source in d["vectors"] and suite in d["quality"]
                        for d in common["donors"].values()
                    ):
                        continue
                    names = retrieve(
                        arm, v.get(arm, v["pc"]), suite, source, key, common["donors"]
                    )
                    if names:
                        gains[suite].append(
                            mean(
                                [
                                    common["donors"][d]["quality"][suite][1]
                                    for d in names
                                ]
                            )
                        )
        center = [
            mean(list(column)) for column in zip(*(r[0] for r in rows), strict=True)
        ]
        denom = math.fsum(distance(row[0], center) ** 2 for row in rows)
        report[arm] = dict(
            pairs=len(rows),
            mse=mean([r[1] for r in rows]) / DIM,
            r2=1 - math.fsum(r[1] for r in rows) / denom if denom else None,
            cosine=mean([r[2] for r in rows]),
            cycle_rmse=math.sqrt(mean([r[3] for r in rows]) / DIM)
            if arm != "unstitched"
            else None,
            retrieval={
                s: dict(queries=len(vals), utility=mean(vals) if vals else None)
                for s, vals in gains.items()
            },
        )
    canonical(report)
    return report


def smoke() -> Row:
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    charts = ("left", "right")
    common = {
        "fit": [],
        "donors": {},
        "suites": [],
        "random": {c: [[0.0, 0.0]] for c in charts},
        "maps": {
            a: {c: {"encode": identity, "decode": identity} for c in charts}
            for a in ARMS[:3]
        },
    }
    item = {c: {label: [1.0, 2.0] for label in (*ARMS[:3], "pc")} for c in charts}
    result = compare(common, {"synthetic": item})
    require(result["stitched"]["mse"] == 0 and result["random"]["mse"] > 0, "smoke")
    return {"items": 1, "sha256": sha(canonical(result))}
