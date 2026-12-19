"""Recompute every worker statistic and paired contrast from row observations."""

from __future__ import annotations
from collections import defaultdict
import math
from cohort import N, WORKERS, WIDTHS, coverage, panel_ids, positions
from metrics import ARMS, SUITES, Row, decision, fidelity, need, pack, paired


def check_panel(panel: Row, ids: list[int], width: int) -> None:
    need(
        set(panel) == {"ids", "n", "target", "arms"}
        and type(panel["n"]) is int
        and panel["n"] == len(ids) > 0
        and pack(panel["ids"]) == pack(ids)
        and isinstance(panel["target"], list)
        and len(panel["target"]) == len(ids)
        and set(panel["arms"]) == set(ARMS),
        "worker panel",
    )
    for arm in panel["arms"].values():
        need(
            set(arm) == {"prediction", "metrics"}
            and isinstance(arm["prediction"], list),
            "worker measures",
        )
        expected = fidelity(panel["target"], arm["prediction"], width)
        need(pack(arm["metrics"]) == pack(expected), "worker statistics")


def paired_errors(panel: Row, pin: Row) -> Row:
    components = {i: component for i, component, _ in pin["response"]}
    tests: Row = {}
    for name in ARMS[4:]:
        differences: dict[str, list[float]] = defaultdict(list)
        for pos, y, control, full in zip(
            panel["ids"],
            panel["target"],
            panel["arms"][name],
            panel["arms"][ARMS[3]],
            strict=True,
        ):
            differences[components[pos]].append(
                math.fsum(
                    (a - t) ** 2 - (b - t) ** 2
                    for a, b, t in zip(control, full, y, strict=True)
                )
                / len(y)
            )
        tests[name] = paired([math.fsum(v) / len(v) for v in differences.values()])
    return tests


def comparisons(bridge: Row, pin: Row, behavior: Row, roster: Row) -> Row:
    tests = paired_errors(bridge, pin)
    retention: Row = {}
    for suite in SUITES:
        cases = behavior[suite]["cases"]
        for flag, table in ((False, tests), (True, retention)):
            table[suite] = paired(
                [
                    c["scores"][ARMS[3]][0] - c["scores"]["native"][0]
                    for c in cases
                    if c["retention"] is flag
                ]
            )
    # Native and edited token likelihoods exist only for development receivers.
    independent = all(behavior[s]["repo"] in roster["reserved"] for s in SUITES)
    return decision(tests, retention, independent=independent)


def _aggregate(rows: list[Row], roster: Row, pin: Row, behavior: Row) -> Row:
    coverage(roster, pin)
    ids = panel_ids(pin)
    combined: list[Row] = [
        dict(ids=[], target=[], arms={a: [] for a in ARMS}) for _ in WIDTHS
    ]
    need(len(rows) == WORKERS, "worker count")
    for index, row in enumerate(rows):
        required = {str(k) for k, group in enumerate(ids) if index < len(group)}
        need(
            set(row) == {"partition", "count", "panels"}
            and type(row["partition"]) is int
            and row["partition"] == index
            and type(row["count"]) is int
            and row["count"] == len(positions(index, N))
            and set(row["panels"]) == required,
            "worker record",
        )
        for key, panel in row["panels"].items():
            k = int(key)
            check_panel(panel, ids[k][index::WORKERS], WIDTHS[k])
            total = combined[k]
            total["ids"].extend(panel["ids"])
            total["target"].extend(panel["target"])
            for name in ARMS:
                total["arms"][name].extend(panel["arms"][name]["prediction"])
    need(sorted(combined[0]["ids"]) == list(range(N)), "reserved coverage")
    totals: Row = {}
    for k, panel in enumerate(combined):
        totals[str(k)] = {}
        for name, prediction in panel["arms"].items():
            result = fidelity(panel["target"], prediction, WIDTHS[k])
            need(len(prediction) == 1 or result["tss"] > 0, "pooled variance")
            totals[str(k)][name] = dict(n=len(prediction), **result)
    inference = comparisons(combined[2], pin, behavior, roster)
    inference["response_by_lineage"] = paired_errors(combined[1], pin)
    inference["confirmed_transfer"] = bool(
        totals["2"][ARMS[3]]["r2"] is not None
        and totals["2"][ARMS[3]]["r2"] > 0
        and all(
            inference["comparisons"][a]["passed"]
            and totals["2"][ARMS[3]]["mse"] < totals["2"][a]["mse"]
            for a in ARMS[4:]
        )
    )
    return dict(scores=totals, inference=inference, operator="unmeasured")


def aggregate(rows: list[Row], roster: Row, pin: Row, behavior: Row) -> Row:
    try:
        report = _aggregate(rows, roster, pin, behavior)
        pack(report)
        return report
    except (KeyError, IndexError, TypeError, ArithmeticError, AttributeError) as exc:
        raise ValueError("invalid worker evidence") from exc
