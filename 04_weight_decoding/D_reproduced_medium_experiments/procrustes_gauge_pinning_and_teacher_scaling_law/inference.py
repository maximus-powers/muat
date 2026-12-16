"""Portable confirmatory statistics on quantized, paired teacher vectors."""

from decimal import Decimal as Dec
from decimal import localcontext
from math import comb, factorial
from random import Random
from typing import Any

UNIT = 10**9
SIZES = (16, 64, 256, 512)


def hungarian(cost: list[list[int]]) -> list[int]:
    n = len(cost)
    u, v, p, way = ([0] * (n + 1) for _ in range(4))
    for row in range(1, n + 1):
        p[0] = row
        j = 0
        slack = [10**30] * (n + 1)
        used = set()
        while p[j]:
            used.add(j)
            i = p[j]
            for k in range(1, n + 1):
                if k not in used:
                    reduced = cost[i - 1][k - 1] - u[i] - v[k]
                    if reduced < slack[k]:
                        slack[k] = reduced
                        way[k] = j
            delta, best = min((slack[k], k) for k in range(1, n + 1) if k not in used)
            for k in range(n + 1):
                if k in used:
                    u[p[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = best
        while j:
            k = way[j]
            p[j] = p[k]
            j = k
    result = [0] * n
    for j in range(1, n + 1):
        result[p[j] - 1] = j - 1
    return result


def fixed_tail(n: int, hits: int, groups: int = 1) -> float:
    """Convolve exact fixed-point distributions under uniform permutations."""
    der = [1, 0]
    for k in range(2, n + 1):
        der.append((k - 1) * (der[-1] + der[-2]))
    counts = [comb(n, k) * der[n - k] for k in range(n + 1)]
    dist = [1]
    for _ in range(groups):
        new = [0] * (len(dist) + n)
        for i, x in enumerate(dist):
            for j, y in enumerate(counts):
                new[i + j] += x * y
        dist = new
    return float(sum(dist[hits:]) / factorial(n) ** groups)


def identification(cost: list[list[int]]) -> dict[str, Any]:
    matched = hungarian(cost)
    hits = sum(i == j for i, j in enumerate(matched))
    within = 0
    n = len(cost)
    for g in range(8):
        indices = range(g, n, 8)
        block = [[cost[i][j] for j in indices] for i in indices]
        within += sum(i == j for i, j in enumerate(hungarian(block)))
    return {
        "assigned": matched,
        "hits": hits,
        "p": fixed_tail(n, hits),
        "within_domain_hits": within,
        "within_domain_p": fixed_tail(n // 8, within, 8),
        "row_preferences": [
            [j for j, v in enumerate(row) if v == min(row)] for row in cost
        ],
        "diagonal_minus_best_other": [
            (row[i] - min(row[:i] + row[i + 1 :])) / UNIT for i, row in enumerate(cost)
        ],
    }


def power(values: list[float], prior: float) -> dict[str, Any]:
    """Profile least squares, nonnegative amplitude and asymptote, fixed grid."""
    if len(values) != 3:
        raise ValueError("fit only three rungs")
    with localcontext() as ctx:
        ctx.prec = 34
        y = [Dec(str(v)) for v in values]
        sy = sum(y, Dec(0))
        candidates = []
        ratio = Dec(4) ** Dec("-0.001")
        r = Dec(1)
        for step in range(1, 3001):
            r *= ratio
            x = [Dec(1), r, r * r]
            sx = sum(x, Dec(0))
            xx = sum((v * v for v in x), Dec(0))
            xy = sum((a * b for a, b in zip(x, y, strict=True)), Dec(0))
            b = max(Dec(0), (3 * xy - sx * sy) / (3 * xx - sx * sx))
            c = (sy - b * sx) / 3
            if c < 0:
                b, c = xy / xx, Dec(0)
            error = sum(
                ((v - b * t - c) ** 2 for v, t in zip(y, x, strict=True)), Dec(0)
            )
            candidates.append((error, step, b, c))
        _, step, b, c = min(candidates)
        alpha = Dec(step) / 1000
        amp = b * Dec(16) ** alpha
        crossing = None
        if b and Dec(str(prior)) > c:
            crossing = str(+((amp / (Dec(str(prior)) - c)) ** (1 / alpha)))
        return {
            "a": float(amp),
            "alpha": float(alpha) if b else None,
            "c": float(c),
            "forecast": float(amp * Dec(512) ** (-alpha) + c),
            "crossover": crossing,
            "boundary": step in (1, 3000) or not b,
        }


def bounds(diffs: list[list[int]]) -> list[dict[str, float]]:
    rng = Random(92177)
    n = len(diffs[0])
    samples: list[list[int]] = [[] for _ in diffs]
    for _ in range(10000):
        indices = [
            family + 8 * rng.randrange(n // 8)
            for family in (rng.randrange(8) for _ in range(8))
            for _ in range(n // 8)
        ]
        for output, d in zip(samples, diffs, strict=True):
            output.append(sum(d[i] for i in indices))
    for series in samples:
        series.sort()
    return [
        {
            "mean": sum(d) / (UNIT * n),
            "lower": s[99] / (UNIT * n),
            "upper": s[9900] / (UNIT * n),
        }
        for d, s in zip(diffs, samples, strict=True)
    ]


def summary(data: dict[str, Any], selected: str | None = None) -> dict[str, Any]:
    n = 32 if selected is None else 64

    def matrix(key: str) -> list[list[int]]:
        return [[round(v * UNIT) for v in row] for row in data[key]["cost"]]

    def diagonal(key: str) -> list[int]:
        cost = matrix(key)
        return [row[i] for i, row in enumerate(cost)]

    def avg(key: str) -> float:
        return sum(diagonal(key)) / (n * UNIT)

    if selected is None:
        selected = min(("A", "B"), key=lambda m: avg(m + "_512"))
    keys = ["Prior"] + [
        f"{m}_{s}" for s in SIZES for m in ("A", "B", "Unpinned", "Shuffle" + selected)
    ]
    table = {}
    for key in ["teacher", *keys]:
        item = data[key]
        if any(
            len(item[field]) != n for field in ("nll", "solve", "repeat", "collapse")
        ):
            raise ValueError("teacher count")
        if key != "teacher" and (
            len(matrix(key)) != n or any(len(row) != n for row in matrix(key))
        ):
            raise ValueError("cost shape")
        table[key] = {
            "kl": avg(key) if key != "teacher" else 0.0,
            "solve": sum(item["solve"]) / (16 * n),
            "nll": sum(round(x * UNIT) for x in item["nll"]) / (n * UNIT),
            "repeat": sum(item["repeat"]) / (61 * 24 * n),
            "collapse": sum(item["collapse"]),
        }
    main = selected + "_512"

    def diff(a: str, b: str, solve: bool = False) -> list[int]:
        if solve:
            return [
                (x - y) * UNIT // 16
                for x, y in zip(data[a]["solve"], data[b]["solve"], strict=True)
            ]
        return [x - y for x, y in zip(diagonal(a), diagonal(b), strict=True)]

    tests = bounds(
        [
            diff(main, "Prior"),
            diff(main, "Shuffle" + main),
            diff("B_512", "Unpinned_512"),
            diff(main, "Prior", True),
            diff(main, "Unpinned_512", True),
        ]
    )
    ident = identification(matrix(main))
    ratio = table[main]["nll"] / table["teacher"]["nll"]
    drift = table[main]["repeat"] - table["teacher"]["repeat"]
    return {
        "selected": selected,
        "metrics": table,
        "identification": ident,
        "power": power([avg(f"B_{s}") for s in SIZES[:3]], avg("Prior")),
        "intervals": dict(
            zip(
                (
                    "kl_prior",
                    "kl_shuffle",
                    "kl_pinning",
                    "solve_prior",
                    "solve_unpinned",
                ),
                tests,
                strict=True,
            )
        ),
        "nll_ratio": ratio,
        "repetition_drift": drift,
        "gates": {
            "A": max(t["upper"] for t in tests[:2]) < 0 and ident["p"] < 0.0001,
            "B": tests[2]["upper"] < 0,
            "C": min(t["lower"] for t in tests[3:]) > 0
            and ratio <= 1.02
            and drift <= 0.01
            and not table[main]["collapse"],
        },
    }
