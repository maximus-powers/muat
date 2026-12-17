"""Replay open screening decisions with only the standard library."""

import math
from itertools import combinations
from typing import Any

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SPLITS = ("open", "reserved", "fit", "selection", "covariance", "calibration")


def tail(values: list[float]) -> float:
    if not values or any(not math.isfinite(x) or x > 0 for x in values):
        raise ValueError("Invalid token log probability")
    n = max(1, len(values) // 5)
    return math.fsum(sorted(values)[:n]) / n


def mink_passed(row: dict[str, Any], models_sha: str) -> bool:
    if (
        row["claims"] != 0
        or row["k"] != 20
        or row["gap_threshold"] != 2
        or row["models_sha256"] != models_sha
        or set(row["pairs"])
        != {"2/base", "2/cone", "3/base", "4/base", "4/cone", "5/base", "10", "11"}
        or row["pairs"].keys() != row["matrix"].keys()
    ):
        raise ValueError("Missing canary coverage")
    passed = True
    for index, pairs in row["pairs"].items():
        if len(pairs) != 13 or set(row["matrix"][index]) != {"gsm8k", "math_500"}:
            raise ValueError("Incomplete benchmark coverage")
        for task, cell in row["matrix"][index].items():
            natural, twin = pairs[task]
            gap = tail(natural) - tail(twin)
            if cell != {"gap": gap, "eligible": gap <= 2.0}:
                raise ValueError("Changed Min-K decision")
            passed = passed and gap <= 2.0
    return passed


def semantic_passed(row: dict[str, Any], splits_sha: str) -> bool:
    if (
        row["claims"] != 0
        or row["splits_sha256"] != splits_sha
        or row["model"] != MODEL
        or row["revision"] != REV
        or set(row["pairs"]) != {a + "/" + b for a, b in combinations(SPLITS, 2)}
        or set(row["reports"]) != set(SPLITS[1:])
        or set(row["token_8gram_hits"]) != {"2", "3", "9", "11"}
    ):
        raise ValueError("Wrong semantic screen")
    passed = not any(row["token_8gram_hits"].values())
    for pair in row["pairs"].values():
        if (
            not -1 <= pair["max_sim"] <= 1
            or pair["hits"] < 0
            or (pair["hits"] == 0) != (pair["max_sim"] < 0.5)
        ):
            raise ValueError("Inconsistent cosine counts")
    for i, name in enumerate(SPLITS[1:], 1):
        report = row["reports"][name]
        maximum = max(row["pairs"][a + "/" + name]["max_sim"] for a in SPLITS[:i])
        if report["tau_decontam"] != 0.5 or not math.isclose(
            maximum, report["max_sim"], abs_tol=1e-10
        ):
            raise ValueError("Changed semantic threshold or maximum")
        clean = all(
            report[k + "_overlap_count"] == 0
            for k in ("exact", "ngram", "verbatim50", "ast")
        )
        passed = passed and clean and maximum < 0.5
    return passed
