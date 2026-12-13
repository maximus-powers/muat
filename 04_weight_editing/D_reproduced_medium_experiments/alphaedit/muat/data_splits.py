import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache


def normalize(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not text:
        raise ValueError("Empty identifier")
    return text


def subject(row):
    return normalize(row["requested_rewrite"]["subject"])


def validate(dev, test):
    ids = [str(row["case_id"]) for group in (dev, test) for row in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case_id")
    if set(map(subject, dev)).intersection(map(subject, test)):
        raise ValueError("Subject overlap")


def partition(rows, dev_size, test_size, reserved_prefix=1000):
    """Keep the v5 development bank independent of confirmation length."""
    # Retain the keyword for older callers. The v5 reservation is immutable.
    if dev_size < 0 or test_size < 1:
        raise ValueError("Invalid split sizes")
    reserved = rows[:1000]
    subjects = set(map(subject, reserved))
    dev = []
    cursor = 1000
    while len(dev) < dev_size and cursor < len(rows):
        if subject(rows[cursor]) not in subjects:
            dev.append(rows[cursor])
        cursor += 1
    if len(dev) != dev_size or len(reserved) < 1000:
        raise ValueError("Insufficient disjoint cases")
    validate(dev, reserved)
    test = reserved[:test_size]
    if test_size > 1000:
        taken = {str(r["case_id"]) for r in dev + reserved}
        excluded = set(map(subject, dev))
        for row in rows[cursor:]:
            if str(row["case_id"]) in taken or subject(row) in excluded:
                continue
            test.append(row)
            if len(test) == test_size:
                break
    if len(test) != test_size:
        raise ValueError("Insufficient confirmation cases")
    validate(dev, test)
    return dev, test


def validate_probes(*groups) -> None:
    """Reject overlap in prompts, completions and across their join."""
    from weight_editing.behavioral_sensor import YonedaBehavioralSensor

    banned = exclusions(*groups)
    for prompt, choices in YonedaBehavioralSensor.probes:
        check_anchor(prompt, banned)
        for choice in choices:
            check_anchor(choice, banned)
            check_anchor(prompt + choice, banned)


def exclusions(*groups):
    return frozenset(
        normalize(row["requested_rewrite"][key]["str"])
        for group in groups
        for row in group
        for key in ("target_new", "target_true")
    )


@lru_cache(maxsize=4)
def target_pattern(terms):
    phrases = "|".join(re.escape(term) for term in sorted(terms))
    return re.compile(r"(?<!\w)(?:" + phrases + r")(?!\w)")


def contains_target(text, banned):
    terms = frozenset(banned)
    return bool(terms and target_pattern(terms).search(normalize(text)))


def check_anchor(text, banned):
    if contains_target(text, banned):
        raise ValueError("Edit target in anchor bank")


@dataclass(frozen=True)
class Setting:
    beta: float
    gamma: float | None = None
    power: int = 1


def objective(metrics, penalty=1.0):
    return metrics["preference_score"] - penalty * max(
        0, metrics["anchor_ppl_ratio"] - 1.05
    )


def select(dev, evaluate, spectral):
    grid = [Setting(0.0), Setting(0.25)]
    if spectral:
        grid = [
            Setting(0.25, gamma, power)
            for gamma in (0.01, 0.02)
            for power in (1, 2)
        ]
    return max(grid, key=lambda s: objective(evaluate(dev, s)))


def calibrate_threshold(
    dev: list, size: int, trajectory: Callable, setting: Setting,
    output: dict, persist: Callable,
) -> float:
    """Fit only on adjacent observations of four static development batches."""
    if size != 100 or len(dev) != 400:
        raise ValueError("Calibration requires four batches of 100")
    trajectory(dev, "AlphaEdit", setting, output, persist, dev=True, calibrate=True)
    drifts = output["dev_drifts"]
    if len(drifts) != 4 or any(d < 0 or not math.isfinite(d) for d in drifts):
        raise ValueError("Invalid development drift history")
    return 1.5 * sum(drifts) / 4
