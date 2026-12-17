"""Admission uses probe scores and generated probe strings alone."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Protocol, TypedDict

Row = tuple[float, ...]
Panel = list[list[Row]]


def pick(p: Row) -> int:
    return max(range(4), key=p.__getitem__)


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> Sequence[int]: ...


def repetition(text: str | Sequence[int], tokenizer: Tokenizer | None = None) -> float:
    """Fraction of token four-grams that duplicate a preceding occurrence."""
    tokens: Sequence[int] | Sequence[str]
    if isinstance(text, str):
        tokens = (
            re.findall(r"\w+|[^\w\s]", text)
            if tokenizer is None
            else tokenizer.encode(text, add_special_tokens=False)
        )
    else:
        if any(type(t) is not int or t < 0 for t in text):
            raise ValueError("Expected nonnegative integer token IDs")
        tokens = text
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    return (len(grams) - len(set(grams))) / len(grams) if grams else 0.0


@dataclass(frozen=True)
class NaturalStopMetrics:
    count: int
    eos_rate: float
    repetition_rate: float
    forced_post_eos_repetition: float | None = None


def evaluate_natural_stop_rollouts(
    rollouts: Sequence[Sequence[int]], *, eos_token_id: int
) -> NaturalStopMetrics:
    """Measure continuations up to first EOS. Capped generations count as incomplete."""
    if len(rollouts) < 64 or type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("Expected at least 64 rollouts and a valid EOS token")
    natural: list[float] = []
    forced: list[float] = []
    completed = 0
    for row in rollouts:
        if not row or any(type(t) is not int or t < 0 for t in row):
            raise ValueError("Expected a nonempty sequence of token IDs")
        if eos_token_id in row:
            completed += 1
            stop = row.index(eos_token_id)
            if stop + 1 < len(row):
                forced.append(repetition(row[stop + 1 :]))
            row = row[:stop]
        natural.append(repetition(row))
    return NaturalStopMetrics(
        len(natural),
        completed / len(natural),
        math.fsum(natural) / len(natural),
        math.fsum(forced) / len(forced) if forced else None,
    )


def natural_stop_dual_veto(
    *,
    base_cal: NaturalStopMetrics,
    candidate_cal: NaturalStopMetrics,
    base_heldout: NaturalStopMetrics,
    candidate_heldout: NaturalStopMetrics,
    cal_ppl_ratio: float,
    heldout_ppl_ratio: float,
    min_eos_rate: float = 0.50,
) -> bool:
    """Return True if either split vetoes the candidate. Rates are fractions."""
    if not 0 < min_eos_rate <= 1:
        raise ValueError("Expected a positive EOS completion floor at most one")
    for base, candidate, ratio, cap, drift in (
        (base_cal, candidate_cal, cal_ppl_ratio, 1.005, 0.0),
        (base_heldout, candidate_heldout, heldout_ppl_ratio, 1.010, 0.005),
    ):
        if (
            type(base.count) is not int
            or type(candidate.count) is not int
            or base.count != candidate.count
            or base.count < 64
            or any(
                not 0 <= rate <= 1
                for panel in (base, candidate)
                for rate in (panel.eos_rate, panel.repetition_rate)
            )
            or not 0 < ratio <= cap
            or candidate.repetition_rate > base.repetition_rate + drift
            or candidate.eos_rate < max(min_eos_rate, base.eos_rate - 0.01)
        ):
            return True
    return False


def reject(values: Sequence[Row], strings: Sequence[str]) -> str:
    if (
        not values
        or len(values) != len(strings)
        or any(
            len(p) != 4
            or any(not math.isfinite(x) or x < 0 or x > 1 for x in p)
            or abs(sum(p) - 1) > 1e-8
            for p in values
        )
    ):
        return "invalid"
    if sum(map(repetition, strings)) > 0.5 * len(strings):
        return "repeat"
    if (
        sum(-x * math.log(x) for p in values for x in p if x) / len(values)
        > math.log(4) - 1e-5
    ):
        return "uniform"
    if max(Counter(map(pick, values)).values()) >= 0.98 * len(values):
        return "constant"
    return ""


TAU = 0.002


def quotient(panel: Panel, admitted: list[int], tau: float = TAU) -> list[list[int]]:
    if not panel or not 0 < tau <= 2:
        raise ValueError("Invalid clone panel or threshold")
    roots = {i: i for i in admitted}

    def root(i: int) -> int:
        while i != roots[i]:
            i = roots[i]
        return i

    vectors: dict[int, list[float]] = {}
    for i in sorted(admitted):
        vec: list[float] = []
        for row in panel:
            logs = [math.log(max(x, 1e-12)) for x in row[i]]
            vec.extend(x - sum(logs) / 4 for x in logs)
        length = math.hypot(*vec)
        if not length:
            raise ValueError("constant CLR")
        vec = [x / length for x in vec]
        for j, other in vectors.items():
            if 1 - sum(a * b for a, b in zip(vec, other)) < tau:
                a, b = root(i), root(j)
                roots[max(a, b)] = min(a, b)
        vectors[i] = vec
    groups: dict[int, list[int]] = {}
    for i in sorted(admitted):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


Weights = dict[int, float]
MARGIN = 0.0
FOLDS = 5


def votes(row: list[Row], w: Weights, log: bool = False) -> int:
    return pick(
        tuple(
            sum(
                a * (math.log(max(row[i][j], 1e-15)) if log else row[i][j])
                for i, a in w.items()
            )
            for j in range(4)
        )
    )


def lower(rows: list[list[int]], seed: int = 42) -> list[int]:
    """Fifth percentiles of bootstrap totals, with families as rows."""
    rng = Random(seed)
    n = len(rows)
    if not n or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular panel")
    cols: list[list[int]] = [[] for _ in rows[0]]
    for _ in range(1000):
        for col, values in zip(
            cols, zip(*rng.choices(rows, k=n), strict=True), strict=True
        ):
            col.append(sum(values))
    return [sorted(col)[49] for col in cols]


def fw(panel: Panel, labels: list[int], ids: list[int], train: list[int]) -> Weights:
    """Frank-Wolfe on mean negative log likelihood with discrete line search."""
    likelihood = {i: [max(panel[t][i][labels[t]], 1e-12) for t in train] for i in ids}

    def loss(x: list[float]) -> float:
        return round(-sum(map(math.log, x)), 9)

    start = min(ids, key=lambda i: loss(likelihood[i]))
    mix = likelihood[start]
    w = {start: 1.0}
    for _ in range(4):
        best = max(
            ids, key=lambda i: round(sum(y / x for x, y in zip(mix, likelihood[i])), 9)
        )

        def step(k: int, mix: list[float] = mix, best: int = best) -> list[float]:
            return [x + (y - x) * k / 32 for x, y in zip(mix, likelihood[best])]

        k = min(range(33), key=lambda z: loss(step(z)))
        if k == 0:
            break
        mix = step(k)
        w = {i: a * (1 - k / 32) for i, a in w.items() if k < 32}
        w[best] = w.get(best, 0.0) + k / 32
    return w


def gate(vertex: int, candidate: Weights, bound: int, n: int) -> Weights:
    return candidate if bound > n * MARGIN else {vertex: 1.0}


class Route(TypedDict):
    vertex: int
    bound: int
    candidate: Weights
    weights: Weights


def router(
    panel: Panel,
    labels: list[int],
    families: list[int],
    items: list[int],
    ids: list[int],
) -> Route:
    """Fit one four-choice prompt cluster using out-of-family predictions."""
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(set(items)) != len(items)
        or any(
            t < 0
            or t >= len(panel)
            or not 0 <= labels[t] < 4
            or any(i < 0 or i >= len(panel[t]) for i in ids)
            for t in items
        )
    ):
        raise ValueError("Invalid fit indices")
    groups = sorted({families[t] for t in items})
    folds = {f: j % FOLDS for j, f in enumerate(groups)}
    if len(groups) < FOLDS:
        raise ValueError("insufficient independent families")
    oof = {f: [0] * (len(ids) + 1) for f in groups}
    for fold in range(FOLDS):
        train = [t for t in items if folds[families[t]] != fold]
        w = fw(panel, labels, ids, train)
        for t in items:
            if folds[families[t]] != fold:
                continue
            table = oof[families[t]]
            for j, i in enumerate(ids):
                table[j] += int(pick(panel[t][i]) == labels[t])
            table[-1] += int(votes(panel[t], w) == labels[t])
    rows = list(oof.values())
    bounds = lower(rows)
    j = max(range(len(ids)), key=lambda i: bounds[i])
    delta = lower([[v[-1] - v[j]] for v in rows])[0]
    candidate = fw(panel, labels, ids, items)
    return {
        "vertex": ids[j],
        "bound": delta,
        "candidate": candidate,
        "weights": gate(ids[j], candidate, delta, len(items)),
    }
