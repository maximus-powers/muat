"""Standard-library validation and paired inference. Rates are fractions."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from panels import PANELS

Row = dict[str, Any]
Scores = dict[str, dict[str, int]]
TASKS = tuple(sorted(t for tasks in PANELS.values() for t in tasks))
EOS = {151645, 151643}
SIZES = ("3B", "7B", "32B")
PRIMARY = (
    "3B-A",
    "3B-B1",
    "3B-C-shrinkage",
    "7B-A",
    "7B-B1",
    "7B-C-peer",
    "32B-A",
    "32B-C-peer",
)
ABLATIONS = ("3B-C-peer", "7B-C-shrinkage")
CONTROLS = tuple(f"{s}-{m}" for s in SIZES for m in ("ties", "moe"))
DEV = (*SIZES, *PRIMARY, *ABLATIONS, *CONTROLS)
ROSTER = DEV[:-2]
PRIOR = {
    "aime24": 11,
    "aime25": 5,
    "bigcodebench": 43,
    "humaneval": 49,
    "livecodebench": 28,
}
S_CLEAN = tuple(
    sorted(
        {
            ("aime_2024_2025" if t in ("aime24", "aime25") else t)
            for t in TASKS
            if t != "mbpp"
        }
    )
)


def need(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique(pairs: list[tuple[str, Any]]) -> Row:
    result = dict(pairs)
    need(len(pairs) == len(result), "duplicate JSON key")
    return result


def parse(blob: bytes | str) -> Row:
    data = json.loads(blob, object_pairs_hook=unique)
    need(isinstance(data, dict), "expected object")
    canonical(data)
    return dict(data)


def load(path: Path) -> Row:
    return parse(path.read_bytes())


def check_metrics(expected: Row, observed: Row) -> float:
    errors = []
    for k, v in expected.items():
        need(type(observed[k]) in (int, float), k)
        errors.append(abs(v - observed[k]))
    need(max(errors) < 1e-14, "metric drift")
    return float(max(errors))


def retention(witnesses: list[Row], ids: list[int]) -> Row:
    need(
        len(ids) == len(set(ids)) > 0 and [w["id"] for w in witnesses] == ids,
        "passage identity",
    )
    logs: list[float] = []
    repeat = []
    for w in witnesses:
        need(
            set(w)
            == {
                "token_ids",
                "id",
                "finish_reason",
                "stopped_on_eos",
                "total_4grams",
                "unique_4grams",
                "prose_logprobs",
                "prose_token_count",
                "completion_sha256",
            }
            and len(bytes.fromhex(w["completion_sha256"])) == 32,
            "witness schema",
        )
        tokens = w["token_ids"]
        need(
            type(w["id"]) is int
            and isinstance(tokens, list)
            and 0 < len(tokens) <= 512
            and all(type(i) is int and 0 <= i < 151936 for i in tokens),
            "token IDs",
        )
        stop = tokens[-1] in EOS
        at_cap = len(tokens) == 512
        need(
            type(w["stopped_on_eos"]) is bool
            and w["finish_reason"] == ("stop" if w["stopped_on_eos"] else "length")
            and (
                (w["stopped_on_eos"] and stop) or (not w["stopped_on_eos"] and at_cap)
            ),
            "natural EOS",
        )
        core = tokens[:-1] if stop else tokens
        need(EOS.isdisjoint(core), "interior EOS")
        grams = list(zip(core, core[1:], core[2:], core[3:]))
        n = len(grams)
        u = len(set(grams))
        need(
            type(w["total_4grams"]) is type(w["unique_4grams"]) is int
            and (n, u) == (w["total_4grams"], w["unique_4grams"]),
            "4-gram count",
        )
        repeat.append((n - u) / n if n else 0.0)
        lp = w["prose_logprobs"]
        need(
            type(w["prose_token_count"]) is int
            and isinstance(lp, list)
            and len(lp) == w["prose_token_count"] > 0
            and all(
                type(x) in (float, int) and math.isfinite(x) and x <= 0 for x in lp
            ),
            "prose log probabilities",
        )
        logs.extend(lp)
    return dict(
        n=len(ids),
        eos=sum(w["stopped_on_eos"] for w in witnesses) / len(ids),
        repetition=statistics.mean(repeat),
        perplexity=math.exp(-math.fsum(logs) / len(logs)),
        prose_token_count=len(logs),
    )


def veto(x: Row, base: Row) -> list[str]:
    errors = []
    if x["eos"] < 0.50:
        errors.append("absolute EOS")
    if x["eos"] < base["eos"] - 0.01:
        errors.append("relative EOS")
    if x["repetition"] > base["repetition"] + (
        0.0015 if base["repetition"] < 0.02 else 0
    ):
        errors.append("repetition")
    if x["perplexity"] > 1.005 * base["perplexity"]:
        errors.append("perplexity")
    return errors


def judge(status: Any, hard: bool) -> int:
    need(
        isinstance(status, list)
        and len(status) == (1 if hard else 2)
        and all(type(s) is str and s in ("pass", "fail", "timeout") for s in status),
        "native status",
    )
    return int(all(s == "pass" for s in status))


def validate_panel(
    group: str, rec: Row, ids: dict[str, list[int]], code: Row
) -> Scores:
    scores: Scores = rec["scores"]
    need(set(scores) == set(PANELS[group]), "panel membership")
    for t, values in scores.items():
        need(
            values
            and set(values) == set(map(str, ids[t]))
            and all(type(i) is int and i in (0, 1) for i in values.values()),
            "question IDs or indicators",
        )
        if t in code:
            names = code[t]["ids"]
            need(
                len(set(names)) == len(names) == len(values)
                and all(type(k) is str and k for k in names),
                "code IDs",
            )
            if t == "livecodebench":
                need(
                    rec["upstream_revision"]
                    == "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
                    "LiveCodeBench revision",
                )
            else:
                native = rec["statuses"]
                need(set(native) == set(names), "native question ID")
                for i, k in zip(ids[t], names, strict=True):
                    need(
                        judge(native[k], t == "bigcodebench") == values[str(i)],
                        "status mismatch",
                    )
    if group not in ("humaneval", "mbpp", "bigcodebench"):
        need("statuses" not in rec, "unexpected statuses")
    return scores


def macro(scores: Scores, aux: bool = False) -> float:
    rates = {
        t: sum(v.values()) / len(v) for t, v in scores.items() if aux or t != "mbpp"
    }
    if "aime24" in rates:
        rates["aime_2024_2025"] = (rates.pop("aime24") + rates.pop("aime25")) / 2
    return statistics.mean(rates.values())


def floor(k: int, n: int, reserved: int) -> float:
    p = k / n
    return (
        0.0
        if k <= 4
        else max(0.0, min(0.65 * p, p - 3.5 * math.sqrt(p * (1 - p) / reserved)))
    )


def paired(x: Scores, stock: Scores) -> Row:
    need(
        set(x) == set(stock) and all(set(x[t]) == set(stock[t]) for t in x), "unpaired"
    )
    vals = [(i, stock[t][k]) for t, v in x.items() for k, i in v.items()]
    n = len(vals)
    wins = sum(i > j for i, j in vals)
    losses = sum(i < j for i, j in vals)
    d = wins + losses

    def upper(k: int) -> float:
        return sum(math.comb(d, i) for i in range(k, d + 1)) / (1 << d)

    diff = (wins - losses) / n
    bound = math.sqrt(2 * math.log(40) / n)
    return dict(
        n=n,
        hits=sum(i for i, j in vals),
        stock_hits=sum(j for i, j in vals),
        accuracy=sum(i for i, j in vals) / n,
        stock_accuracy=sum(j for i, j in vals) / n,
        delta=diff,
        wins=wins,
        losses=losses,
        p_greater=upper(wins),
        p_two_sided=min(1.0, 2 * upper(max(wins, losses))),
        paired_ci95=[max(-1.0, diff - bound), min(1.0, diff + bound)],
    )


def holm(values: dict[str, float]) -> dict[str, float]:
    result = {}
    running = 0.0
    for i, (name, p) in enumerate(sorted(values.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(values) - i) * p))
        result[name] = running
    return result


def compare(
    scores: dict[str, Scores],
    guards: dict[str, Row],
    floors: Row,
    fresh: dict[str, set[str]],
) -> Row:
    failures = [
        (a, t)
        for a in SIZES
        for t, v in scores[a].items()
        if sum(v.values()) / len(v) < floors[a][t]
    ]
    results: Row = {}
    tests: dict[str, float] = {}
    for arm in ROSTER:
        size = arm.split("-")[0]
        x = scores[arm]
        stock = scores[size]

        def report(tasks: Scores) -> Row:
            base = {t: {i: stock[t][i] for i in v} for t, v in tasks.items()}
            return dict(
                **paired(tasks, base),
                macro=macro(tasks, True),
                stock_macro=macro(base, True),
                macro_delta=macro(tasks, True) - macro(base, True),
                panels=sorted(tasks),
            )

        item: Row = dict(
            retention=guards[arm],
            veto=veto(guards[arm]["pooled"], guards[size]["pooled"]),
            per_panel={t: paired({t: x[t]}, {t: stock[t]}) for t in TASKS},
            aime_2024_2025=report({t: x[t] for t in ("aime24", "aime25")}),
        )
        for label in ("full", "fresh"):
            subset = {
                t: {i: s for i, s in v.items() if label == "full" or i in fresh[t]}
                for t, v in x.items()
                if label == "full" or fresh[t]
            }
            item[label] = dict(
                including_mbpp=report(subset),
                clean=report({t: v for t, v in subset.items() if t != "mbpp"}),
            )
            need(
                (item[label]["including_mbpp"]["n"], item[label]["clean"]["n"])
                == ((575, 511) if label == "full" else (439, 375)),
                "panel denominator",
            )
        if arm in PRIMARY:
            tests[arm] = max(
                item[label]["clean"]["p_greater"] for label in ("full", "fresh")
            )
        results[arm] = item
    adjusted = holm(tests)
    for arm, p in adjusted.items():
        r = results[arm]
        r.update(
            intersection_p=tests[arm],
            holm_p=p,
            confirmed=not failures
            and p <= 0.05
            and not r["veto"]
            and all(
                r[label]["clean"]["macro_delta"] > 0 for label in ("full", "fresh")
            ),
        )
    return dict(stock_failures=failures, stock_floors=floors, arms=results)
