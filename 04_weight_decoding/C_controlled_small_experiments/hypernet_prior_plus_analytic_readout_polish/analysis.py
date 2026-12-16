"""Teacher-level aggregation and paired, stratified inference."""

from math import isfinite
from random import Random
from statistics import mean, median

from protocol import (
    ALPHA,
    CONDITIONS,
    DRAWS,
    POOLS,
    RAW,
    SCRATCH,
    SEED,
    Row,
    arm,
    costs,
    roster,
    scratch_arm,
)


def check_rows(rows: list[Row], heldout: bool) -> None:
    expected = costs()
    lengths = {
        arm(pool, s, c): 1 + max(1, 4 * s)
        for c in CONDITIONS
        for pool in POOLS
        for s in range(4)
    }
    for row, teacher in zip(rows, roster(heldout), strict=True):
        if (
            set(row) != {"teacher", "arms"}
            or row["teacher"] != list(teacher)
            or row["arms"].keys() != expected.keys()
        ):
            raise ValueError("Wrong roster or arms")
        for name, values in row["arms"].items():
            gate = values["gate"]
            if set(values) != {"mse", "kl", "ms", "polish_ms", "gate"} or len(
                gate
            ) != lengths.get(name, 0):
                raise ValueError("Wrong measurement schema")
            if any(
                type(x) not in (int, float) or not isfinite(x) or x < 0
                for x in [
                    values["mse"],
                    values["kl"],
                    values["ms"],
                    values["polish_ms"],
                    *gate,
                ]
            ):
                raise ValueError("Invalid measurement")
            if (
                values["ms"] <= 0
                or values["polish_ms"] > values["ms"]
                or (gate and values["polish_ms"] <= 0)
                or any(b > a for a, b in zip(gate, gate[1:]))
            ):
                raise ValueError("Invalid latency or acceptance history")


def aggregate(rows: list[Row]) -> Row:
    table: Row = {}
    for name, flops in costs().items():
        values = [row["arms"][name] for row in rows]
        table[name] = dict(
            flops=flops,
            **{
                key: fn(v[key] for v in values)
                for key, fn in [
                    ("mse", mean),
                    ("kl", mean),
                    ("ms", median),
                    ("polish_ms", median),
                ]
            },
        )
    for value in table.values():
        value["K_eq"] = next(
            (str(k) for k in SCRATCH if table[scratch_arm(k)]["mse"] <= value["mse"]),
            ">256",
        )
    return table


def frontier(table: Row, cost: str, metric: str) -> list[str]:
    best = float("inf")
    names = []
    for name in sorted(table, key=lambda n: (table[n][cost], table[n][metric], n)):
        if table[name][metric] < best:
            best = table[name][metric]
            names.append(name)
    return names


def summarize(rows: list[Row], heldout: bool = False) -> Row:
    check_rows(rows, heldout)
    table = aggregate(rows)
    summary: Row = {
        "teachers": len(rows),
        "table": table,
        "frontiers": {
            c + "_" + m: frontier(table, c, m)
            for c in ("flops", "ms")
            for m in ("mse", "kl")
        },
    }
    if not heldout:
        candidates = [
            (pool, s)
            for pool in POOLS
            for s in range(4)
            if table[arm(pool, s)]["polish_ms"] < 50
        ]
        pool, s = min(
            candidates,
            key=lambda p: (table[arm(*p)]["mse"], table[arm(*p)]["flops"], p),
        )
        summary["selection"] = {
            "pool": pool,
            "sweeps": s,
            "arm": arm(pool, s),
            "control": arm(pool, s, CONDITIONS[1]),
        }
    return summary


def confirm(rows: list[Row], selection: Row) -> Row:
    result = summarize(rows, True)
    selected = selection["arm"]
    latency = result["table"][selected]["polish_ms"]
    deltas = {
        key: [r["arms"][selected]["mse"] - r["arms"][ref]["mse"] for r in rows]
        for key, ref in [("A", RAW), ("B", selection["control"])]
    }
    draws: dict[str, list[float]] = {"A": [], "B": []}
    random = Random(SEED)
    for _ in range(DRAWS):
        indices = [
            random.randrange(start, start + 16) for start in (0, 16) for _ in range(16)
        ]
        for key, v in deltas.items():
            draws[key].append(sum(v[i] for i in indices) / 32)
    result["selection"] = selection
    result["contrasts"] = {}
    for key, v in deltas.items():
        samples = sorted(draws[key])
        upper = samples[int((1 - ALPHA) * DRAWS) - 1]
        result["contrasts"][key] = {
            "delta": mean(v),
            "seen": mean(v[:16]),
            "unseen": mean(v[16:]),
            "upper": upper,
            "passes": upper < 0 and (key != "A" or latency < 50),
        }
    return result


def report(summary: Row) -> str:
    held = "contrasts" in summary
    title = "Held-out evaluation" if held else "Development validation"
    selected = summary["selection"]["arm"]
    lines = [
        f"# {title}",
        "",
        f"{summary['teachers']} equally weighted teachers. Frozen analytic arm `{selected}`.",
        "",
    ]
    if held:
        lines += [
            "Paired MSE differences with one-sided 97.5% bootstrap upper bounds. A also requires median polish below 50 ms.",
            "",
            "| Contrast | Difference | Seen | Unseen | Upper | Pass |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for key, v in summary["contrasts"].items():
            lines.append(
                f"| {key} | {v['delta']:.7f} | {v['seen']:.7f} | {v['unseen']:.7f} | {v['upper']:.7f} | {v['passes']} |"
            )
    else:
        lines += [
            "Stage 2 remains sealed. Validation selected the lowest mean MSE among conditioned analytic arms under 50 ms. The same teachers supply the estimates below. They do not independently confirm that choice."
        ]
    lines += [
        "",
        "Mean logit MSE and forward KL in nats on 512 new sequences per teacher. Times are medians in ms. K_eq is the first sampled scratch budget matching or beating mean MSE. Costs exclude teacher queries and evaluation.",
        "",
        "| Arm | MSE | KL | Modeled FLOPs | Total ms | Update ms | K_eq |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in costs():
        r = summary["table"][name]
        lines.append(
            f"| {name} | {r['mse']:.7f} | {r['kl']:.7f} | {r['flops']} | {r['ms']:.4f} | {r['polish_ms']:.4f} | {r['K_eq']} |"
        )
    lines += [
        "",
        "## Pareto frontiers",
        "",
        "Ordered by increasing cost, including controls. Scratch times include initialization and all steps in the total column.",
        "",
    ]
    for key, names in sorted(summary["frontiers"].items()):
        lines.append(f"- {key} " + ", ".join(f"`{n}`" for n in names))
    return "\n".join(lines) + "\n"
