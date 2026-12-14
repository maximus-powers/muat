"""Check the counting argument independently of the experiment summaries."""

from itertools import product

import pytest

from evidence import HERE, agreement_bounds, correct, read_summary, render


def test_agreement_extremes_with_three_labels() -> None:
    # Rename the correct class to 0 separately on every example.
    for n in range(1, 5):
        possible: dict[tuple[int, int], set[int]] = {}
        predictions = list(product(range(3), repeat=n))
        for a, b in product(predictions, repeat=2):
            key = a.count(0), b.count(0)
            possible.setdefault(key, set()).add(
                sum(x == y for x, y in zip(a, b, strict=True))
            )
        for (t, s), counts in possible.items():
            assert agreement_bounds(t, s, n) == (min(counts), max(counts))


def test_summary_integrity() -> None:
    with pytest.raises(ValueError, match="summary changed"):
        read_summary(HERE / "evidence.tex", "changed")
    with pytest.raises(ValueError, match="inconsistent"):
        correct(0.5637, 1000)
    with pytest.raises(ValueError, match="Impossible"):
        agreement_bounds(0, 11, 10)


def test_replay() -> None:
    replay = render()
    assert replay == (HERE / "evidence.tex").read_text()
    assert r"\newcommand{\Disagreements}{2,297}" in replay
    assert r"\newcommand{\AgreeLow}{3,391}" in replay
    assert r"\newcommand{\AgreeHigh}{5,703}" in replay
    assert r"2 & 2 & 23.35" in replay
