"""Check scientific eligibility separately from retention and stock gates."""

import json
import math
from pathlib import Path

import pytest

from admission import (
    DONORS,
    OPEN_FLOORS,
    eligibility,
    margin_floor,
    retention,
    stock_sanity,
)


def test_cell_quarantine() -> None:
    runs = json.loads(
        (Path(__file__).parent / "results/development_runs.json").read_text()
    )["runs"]
    matrix = eligibility(runs)
    assert matrix.keys() == DONORS.keys()
    assert {k for k, v in matrix["1.5B/compiled"].items() if not v} == {
        "ifeval",
        "minerva_math",
        "math_500",
    }
    assert {k for k, v in matrix["1.5B/r1_only"].items() if not v} == {"ifeval"}
    assert all(matrix["1.5B/same_size_champion"].values())
    runs["math-1.5B"]["mink"]["aime25"] = 2.0
    revised = eligibility(runs)
    assert not revised["1.5B/ties"]["aime25"]
    assert revised["1.5B/ties"]["aime24"]
    assert revised["1.5B/r1_only"]["aime25"]
    runs["math-1.5B"]["mink"]["aime25"] = math.nan
    with pytest.raises(ValueError):
        eligibility(runs)


def test_retention_independent() -> None:
    runs = json.loads(
        (Path(__file__).parent / "results/development_runs.json").read_text()
    )["runs"]
    assert not retention(runs["1.5B"], runs["1.5B-same_size_champion"])
    assert retention(runs["1.5B"], runs["1.5B"])
    assert all(eligibility(runs)["1.5B/same_size_champion"].values())


def test_stock_admission() -> None:
    stock_sanity(OPEN_FLOORS, OPEN_FLOORS)
    for task, floor in OPEN_FLOORS.items():
        for bad in [floor - 0.001, math.nan, 1.1, True]:
            with pytest.raises(ValueError):
                stock_sanity({**OPEN_FLOORS, task: bad}, OPEN_FLOORS)
        with pytest.raises(ValueError):
            stock_sanity(
                {k: v for k, v in OPEN_FLOORS.items() if k != task}, OPEN_FLOORS
            )


def test_heldout_sampling() -> None:
    assert margin_floor("aime25", 0, 8, 8) == 0
    assert margin_floor("ifeval", 4, 4, 120) == 0
    assert margin_floor("minerva_math", 15, 16, 16) == 0
    assert margin_floor("ifeval", 8, 8, 8) == 0.65
    assert margin_floor("leaderboard_bbh", 79, 192, 100) == pytest.approx(
        79 / 192 - 3.5 * math.sqrt(79 / 192 * 113 / 192 / 100)
    )
    for invalid in [(9, 8, 8), (0, 8, 0), (-1, 8, 8), (True, 8, 8)]:
        with pytest.raises(ValueError):
            margin_floor("aime24", *invalid)


def test_comparator_only_strips_registered_frames() -> None:
    import sys

    sys.path.insert(
        1,
        str(
            Path(__file__).resolve().parent.parent
            / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
        ),
    )
    from pilot.instances import BBH_HEADERS, instance, instances

    for task, prefix in BBH_HEADERS.items():
        rows = [prefix + "unique problem", prefix + "unique answer"]
        assert instances(rows, {task: [0, 1]}) == ["unique problem", "unique answer"]
        assert rows[0] == prefix + "unique problem"
        with pytest.raises(ValueError):
            instances(["different header"], {task: [0]})
    assert (
        instance("leaderboard_musr", "Who is the most likely murderer? Ada") == " Ada"
    )
    assert (
        instance(
            "leaderboard_musr",
            "Which location is the most likely place Kim would look to find a key given the story?",
        )
        == "Kim a key"
    )
    assert (
        instance("bigcodebench", "The function should output with: dates") == " dates"
    )
    assert (
        instance("livecodebench", "Sample Input 1\n17\nSample Output 1\n18")
        == "\n17\n\n18"
    )
    assert instance("math_500", "Sample Input 1\n17") == "Sample Input 1\n17"
