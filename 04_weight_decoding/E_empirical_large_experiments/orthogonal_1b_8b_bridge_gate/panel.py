"""Hash whole families before rendering any question.

Score only the four single-byte continuations after the final prompt prefix.
Uniform random tie breaking gives expected length-only accuracy of 1/4.
Fit items expose a membership check, with no label in the returned record.
The held-out flag is an explicit Stage 2 workflow gate, not encryption.
"""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from . import verifiers as v

_FAMILIES = {
    "python_algorithms": "span window hops paths subset merge heap prefix cycle rob",
    "relational_sql": "ranking offset rolling absence outer pairs hierarchy totals coverage distinct",
    "competition_math": "crt euler squares series recurrence caps onto integral roots paths",
    "clinical_pharmacology_qa": "cyp clearance receptor gap buffer coagulation complement binding efficacy accumulation",
    "formal_logic_sat": "horn cnf witness converse speakers knowledge schedule lattice parity coloring",
}
DOMAINS = tuple(_FAMILIES)
_COUNTS = {"screen": 30, "probe": 60, "fit": 60, "val": 75, "heldout": 75}
_LETTERS = tuple("ABCD")


def _hash(value: str) -> str:
    return sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Reservation:
    domain: str
    split: str
    family: str
    variant: int

    @property
    def cluster_id(self) -> str:
        return f"{self.domain}/{self.family}"

    @property
    def item_id(self) -> str:
        return _hash(f"{self.cluster_id}/{self.variant}")


@dataclass(frozen=True)
class Item:
    reservation: Reservation
    prompt: str
    options: tuple[str, ...]
    answer: str | None
    choices: tuple[str, ...] = _LETTERS

    @property
    def item_id(self) -> str:
        return self.reservation.item_id

    @property
    def domain(self) -> str:
        return self.reservation.domain

    @property
    def split(self) -> str:
        return self.reservation.split

    @property
    def cluster_id(self) -> str:
        return self.reservation.cluster_id


def reservations() -> tuple[Reservation, ...]:
    """Assign two complete families per split, sharing odd quotas 37/38."""
    rows: list[Reservation] = []
    for domain, names in _FAMILIES.items():
        families = iter(
            sorted(names.split(), key=lambda name: _hash(f"{domain}/{name}"))
        )
        for split, count in _COUNTS.items():
            for size in (count // 2, count - count // 2):
                family = next(families)
                rows.extend(Reservation(domain, split, family, i) for i in range(size))
    return tuple(rows)


def _case(row: Reservation, *, allow_unsealed_heldout: bool = False) -> v.Case:
    if row.split == "heldout" and allow_unsealed_heldout is not True:
        raise PermissionError("Held-out prompts require Stage 2 unsealing")
    factories: dict[str, Callable[[str, int], v.Case]] = {
        "python_algorithms": v.python_case,
        "relational_sql": v.sql_case,
        "competition_math": v.math_case,
        "clinical_pharmacology_qa": v.clinical_case,
        "formal_logic_sat": v.logic_case,
    }
    return factories[row.domain](row.family, row.variant)


def _render(row: Reservation, *, allow_unsealed_heldout: bool = False) -> Item:
    case = _case(row, allow_unsealed_heldout=allow_unsealed_heldout)
    options = tuple(sorted(case.options, key=lambda o: _hash(row.item_id + o)))
    lines = [f"{k}) {o}" for k, o in zip(_LETTERS, options, strict=True)]
    prompt = "\n".join([case.stem, *lines, "Reply with one letter. Answer:"])
    answer = None
    if row.split != "fit":
        (answer,) = (
            k for k, o in zip(_LETTERS, options, strict=True) if case.accepts(o)
        )
    return Item(row, prompt, options, answer)


def verify(item: Item, choice: str, *, allow_unsealed_heldout: bool = False) -> bool:
    """Check a candidate against the generated reference, never execute input text."""
    if choice not in _LETTERS:
        return False
    case = _case(item.reservation, allow_unsealed_heldout=allow_unsealed_heldout)
    option = item.options[_LETTERS.index(choice)]
    return option in case.options and case.accepts(option)


def load_split(split: str, *, allow_unsealed_heldout: bool = False) -> tuple[Item, ...]:
    if split not in _COUNTS:
        raise ValueError(split)
    if split == "heldout" and allow_unsealed_heldout is not True:
        raise PermissionError("Held-out prompts require Stage 2 unsealing")
    return tuple(
        _render(r, allow_unsealed_heldout=allow_unsealed_heldout)
        for r in reservations()
        if r.split == split
    )


def load_open_splits() -> dict[str, tuple[Item, ...]]:
    return {s: load_split(s) for s in ("screen", "probe", "fit", "val")}
