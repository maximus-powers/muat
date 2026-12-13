import re
import unicodedata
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
    """Reserve the original paper order for confirmation."""
    if dev_size < 0 or test_size < 1:
        raise ValueError("Invalid split sizes")
    boundary = max(1000, reserved_prefix, test_size)
    reserved = rows[:boundary]
    subjects = set(map(subject, reserved))
    dev = [r for r in rows[boundary:] if subject(r) not in subjects][:dev_size]
    if len(dev) != dev_size or len(reserved) < boundary:
        raise ValueError("Insufficient disjoint cases")
    validate(dev, reserved)
    return dev, reserved[:test_size]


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
