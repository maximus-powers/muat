"""Split identities and evidence tiers for behavioral targets."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

ClaimTier = Literal["confirmatory", "exploratory"]


def _check_disjoint(*groups: Sequence[Hashable]) -> None:
    seen: set[Hashable] = set()
    for group in groups:
        if seen.intersection(group) or len(set(group)) != len(group):
            raise ValueError("Duplicate split identity")
        seen.update(group)


@dataclass(frozen=True)
class DisjointSplitSpec:
    """Use globally unique row IDs. Optional content hashes detect aliases."""

    probe_ids: tuple[Hashable, ...]
    fit_ids: tuple[Hashable, ...]
    val_ids: tuple[Hashable, ...]
    test_ids: tuple[Hashable, ...]
    hashes: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self) -> None:
        groups = (self.probe_ids, self.fit_ids, self.val_ids, self.test_ids)
        _check_disjoint(*groups)
        if self.hashes is not None:
            if tuple(map(len, self.hashes)) != tuple(map(len, groups)):
                raise ValueError("Supply one content hash per split row")
            _check_disjoint(*self.hashes)
