"""Paired, one-sided tests. Integer numerators keep replay portable."""

from random import Random
from statistics import median
from typing import Any

from population import FAMILIES
from study import FULL, INV, METHODS, ORACLE, PRIOR

DRAWS = 10000
RANK = 99  # 0.05 / five primary lower bounds


def trial(rows: list[list[int]], regime: str) -> dict[str, Any]:
    n = 6 * FAMILIES
    if len(rows) != n or any(
        len(row) != len(METHODS) + 100
        or any(type(v) is not int or v not in (0, 1) for v in row)
        for row in rows
    ):
        raise ValueError("malformed correctness")

    def scores(totals: list[int]) -> dict[str, int]:
        return dict(zip(METHODS, totals)) | {ORACLE: max(totals[len(METHODS) :])}

    point = scores(list(map(sum, zip(*rows))))
    # The busiest possible 16-bit column holds 720 successes.
    packed = [
        int.from_bytes(
            b"".join(sum(col).to_bytes(2, "little") for col in zip(*rows[t : t + 6])),
            "little",
        )
        for t in range(0, n, 6)
    ]
    width = len(rows[0])
    rng = Random(7629)
    draws: dict[str, list[int]] = {m: [] for m in point}
    for _ in range(DRAWS):
        word = sum(rng.choices(packed, k=FAMILIES)).to_bytes(width * 2, "little")
        result = scores(
            [int.from_bytes(word[i : i + 2], "little") for i in range(0, len(word), 2)]
        )
        for name, count in result.items():
            draws[name].append(result[FULL] - count)
    lower = {m: sorted(v)[RANK] for m, v in draws.items()}
    gain = point[FULL] - point[ORACLE]
    passed = (
        (gain >= 0 and lower[ORACLE] * 200 > -n and min(lower[PRIOR], lower[INV]) > 0)
        if regime == "A"
        else (100 * gain >= 3 * n and lower[ORACLE] > 0)
    )
    return {"n": n, "correct": point, "gain": gain, "lower": lower, "passed": passed}


def atlas_scores(atlas: dict[str, Any]) -> dict[str, Any]:
    report = {k: atlas[k] for k in ("power_skew", "isotropic_skew")}
    for name in ("Quotient-HNSW", "Unrescaled-ANN"):
        row = atlas[name]
        hits, times = row["hits"], row["nanoseconds"]
        if (
            len(hits) != 1000
            or len(times) != 1000
            or any(type(v) is not int or not 0 <= v <= 10 for v in hits)
            or any(type(t) is not int or t <= 0 for t in times)
        ):
            raise ValueError("invalid query trace")
        rng = Random(67821)
        lower = sorted(sum(rng.choices(hits, k=1000)) for _ in range(DRAWS))[RANK]
        report[name] = {
            "matches": sum(hits),
            "lower": lower,
            "median_ns": median(times),
            "nodes": row["nodes"],
        }
    main = report["Quotient-HNSW"]
    report["passed"] = (
        main["matches"] >= 9900
        and main["lower"] >= 9850
        and main["median_ns"] < 5000000
    )
    return report


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    return {k: trial(data[k]["correct"], k) for k in "AB"} | {
        "C": atlas_scores(data["C"])
    }


def report(s: dict[str, Any], title: str) -> str:
    lines = [
        "# " + title,
        "",
        "Synthetic four-choice accuracy on 120 independent families. Lower bounds are paired full-minus-comparator differences in percentage points. The oracle is reselected on every draw.",
        "",
        "| Method | A (%) | A lower | B (%) | B lower |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in METHODS + [ORACLE]:
        values = [
            f"{100 * s[k][v][m] / s[k]['n']:.3f}"
            for k in "AB"
            for v in ("correct", "lower")
        ]
        lines.append("| " + " | ".join([m] + values) + " |")
    lines += [
        "",
        "| Index | Recall@10 | Query lower | Median ms |",
        "|---|---:|---:|---:|",
    ]
    for m in ("Quotient-HNSW", "Unrescaled-ANN"):
        v = s["C"][m]
        lines.append(
            f"| {m} | {v['matches'] / 10000:.4f} | {v['lower'] / 10000:.4f} | {v['median_ns'] / 1e6:.3f} |"
        )
    lines += [
        "",
        f"Power-law skew {s['C']['power_skew']:.3f}. Isotropic Gaussian skew {s['C']['isotropic_skew']:.3f}.",
        "",
        "Gate outcomes on this panel only. "
        + ", ".join(k + " " + ("pass" if s[k]["passed"] else "miss") for k in "ABC")
        + ".",
        "",
    ]
    return "\n".join(lines)
