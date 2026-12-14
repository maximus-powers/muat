"""Next-token observations with an explicit history and round budget."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, inf, isclose, isfinite, log
from random import Random

Prefix = tuple[int, ...]
NextToken = Callable[[Prefix], Sequence[float]]


@dataclass(frozen=True)
class Reading:
    prefix: Prefix
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class Transcript:
    readings: tuple[Reading, ...]
    rounds: int
    generated: Prefix = ()


def _read(model: NextToken, prefix: Prefix) -> Reading:
    p = tuple(float(x) for x in model(prefix))
    if not p or not all(isfinite(x) and x >= 0 for x in p):
        raise ValueError("Expected finite nonnegative probabilities")
    total = fsum(p)
    if not isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError("Expected a next-token distribution of unit mass")
    return Reading(prefix, tuple(x / total for x in p))


def fixed_panel(model: NextToken, prefixes: Iterable[Prefix]) -> Transcript:
    """One nonadaptive round. Cache repeated prefixes in first-seen order.

    Round count measures feedback dependencies, not the number of calls to
    this scalar reference implementation.
    """
    panel = tuple(dict.fromkeys(prefixes))
    return Transcript(tuple(_read(model, p) for p in panel), int(bool(panel)))


def path_prefixes(prompt: Prefix, continuation: Prefix) -> tuple[Prefix, ...]:
    """The prefixes used to score the supplied tokens, without looking ahead."""
    return tuple(prompt + continuation[:i] for i in range(len(continuation)))


def shared_prefixes(traces: Iterable[Transcript], budget: int) -> tuple[Prefix, ...]:
    """Freeze a breadth-first panel from training traces before scoring subjects.

    Sorting by length assumes common prompt length. Bank construction is a
    separate cost. Fail if the bank cannot supply the requested budget.
    """
    if budget < 0:
        raise ValueError("Negative prefix budget")
    bank = {r.prefix for trace in traces for r in trace.readings}
    if len(bank) < budget:
        raise ValueError("Too few distinct training prefixes")
    return tuple(sorted(bank, key=lambda p: (len(p), p))[:budget])


def rollout(
    model: NextToken,
    prompt: Prefix,
    horizon: int,
    *,
    rng: Random | None = None,
    eos: int | None = None,
) -> Transcript:
    """Sample with an explicit RNG. With no RNG, take the first maximizing token."""
    if horizon < 0:
        raise ValueError("Negative horizon")
    readings = []
    prefix = prompt
    for _ in range(horizon):
        reading = _read(model, prefix)
        readings.append(reading)
        p = reading.probabilities
        if rng is None:
            token = max(range(len(p)), key=p.__getitem__)
        else:
            token = rng.choices(range(len(p)), weights=p, k=1)[0]
        prefix += (token,)
        if token == eos:
            break
    return Transcript(tuple(readings), len(readings), prefix[len(prompt):])


def log_probability(model: NextToken, prompt: Prefix, continuation: Prefix) -> float:
    """Total natural log probability of an ordered path, including EOS if present."""
    terms = []
    for prefix, token in zip(path_prefixes(prompt, continuation), continuation, strict=True):
        p = _read(model, prefix).probabilities
        if not 0 <= token < len(p):
            raise ValueError("Continuation token outside vocabulary")
        if p[token] == 0:
            return -inf
        terms.append(log(p[token]))
    return fsum(terms)


def binary_path_limit(horizon: int, budgets: Sequence[int]) -> tuple[int, Fraction]:
    """Worst compatible word count and minimax TV for independent binary tables.

    Each round can read one hard next bit per queried prefix. The target is
    the complete deterministic word, and predictions must be probability laws.
    """
    if any(type(n) is not int or n < 0 for n in (horizon, *budgets)):
        raise ValueError("Horizon and round budgets must be nonnegative integers")
    resolved = sum((q + 1).bit_length() - 1 for q in budgets)
    words = 1 << max(0, horizon - resolved)
    return words, Fraction(words - 1, words)
