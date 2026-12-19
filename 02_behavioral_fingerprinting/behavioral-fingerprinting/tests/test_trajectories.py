"""Check path budgets independently by enumerating possible transcripts."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import exp, inf
from random import Random

import pytest

from behavioral_fingerprinting.trajectories import (
    binary_path_limit,
    fixed_panel,
    log_probability,
    path_prefixes,
    rollout,
    shared_prefixes,
)


def test_minimax_by_exhaustive_protocol_search() -> None:
    # No use of the depth bound in the search. For each panel, the adversary
    # picks a response cell, and the next panel may depend on that cell.
    tables = tuple(product((0, 1), repeat=7))

    def leaf(row: tuple[int, ...]) -> int:
        node = 0
        for _ in range(3):
            node = 2 * node + 1 + row[node]
        return node

    @lru_cache(None)
    def solve(subjects: tuple[int, ...], budgets: tuple[int, ...]) -> int:
        if not budgets:
            return len({leaf(tables[i]) for i in subjects})
        opt = 8
        for panel in combinations(range(7), budgets[0]):
            cells: dict[tuple[int, ...], list[int]] = {}
            for i in subjects:
                cell = tuple(tables[i][j] for j in panel)
                cells.setdefault(cell, []).append(i)
            worst = max(solve(tuple(rows), budgets[1:]) for rows in cells.values())
            opt = min(opt, worst)
            if opt == 1:
                break
        return opt

    for budgets in [(q,) for q in range(8)] + [(1, 2), (2, 1), (1, 3), (3, 1), (1, 1, 1)]:
        m = solve(tuple(range(128)), budgets)
        assert binary_path_limit(3, budgets) == (m, Fraction(m - 1, m))
    assert binary_path_limit(6, [3, 3]) == (4, Fraction(3, 4))
    assert binary_path_limit(6, [3] * 3) == (1, 0)
    assert binary_path_limit(0, []) == (1, 0)
    with pytest.raises(ValueError):
        binary_path_limit(3, [-1])


def test_shared_replay_and_termination() -> None:
    def flip(prefix: tuple[int, ...]) -> tuple[float, float]:
        return (0.0, 1.0) if prefix[-1] == 0 else (1.0, 0.0)

    trace = rollout(flip, (1,), 8, eos=1)
    assert trace.generated == (0, 1) and trace.rounds == 2
    bank = shared_prefixes([trace], 2)
    assert bank == path_prefixes((1,), (0, 1))
    fixed = fixed_panel(flip, (*bank, bank[0]))
    assert fixed.readings == trace.readings and fixed.rounds == 1
    assert log_probability(flip, (1,), (0, 1)) == 0
    assert log_probability(flip, (1,), (1,)) == -inf
    with pytest.raises(ValueError, match="Too few"):
        shared_prefixes([trace], 3)


def test_fixed_conditionals_determine_path_mass_and_sampling_replays() -> None:
    def coin(p: tuple[int, ...]) -> tuple[float, float]:
        return (0.75, 0.25) if not p else (0.4, 0.6)

    assert exp(log_probability(coin, (), (0, 1))) == pytest.approx(0.45)
    assert sum(exp(log_probability(coin, (), y)) for y in product(range(2), repeat=2)) == pytest.approx(1)
    assert rollout(coin, (), 8, rng=Random(19)) == rollout(coin, (), 8, rng=Random(19))
    assert rollout(coin, (), 0).rounds == 0
    with pytest.raises(ValueError):
        rollout(lambda _: (0.0, 0.1), (), 1)
    with pytest.raises(ValueError):
        log_probability(coin, (), (-1,))
