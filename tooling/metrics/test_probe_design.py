"""Checks for the finite robust recovery calculation in Paper 1."""

import json
from fractions import Fraction
from itertools import product

import pytest

from tooling.metrics.probe_design import assess, main


def test_design_with_and_without_an_extra_probe() -> None:
    settings = {"targets": [[0], [1]], "tolerance": 0.1, "lipschitz": 8}
    clean = assess(probes=[[0], [0.01]], noise=0, **settings)
    assert clean.minimum_lipschitz == 80
    assert clean.lipschitz_error == Fraction(46, 100)
    assert clean.observation_error == 0
    touching = assess(probes=[[0], [0.01]], noise=0.005, **settings)
    assert touching.minimum_lipschitz is None
    assert touching.observation_error == touching.lipschitz_error == Fraction(1, 2)
    assert touching.limiting_pair == (0, 1, 0)
    added = assess(probes=[[0, 0], [0.01, 0.11]], noise=0.005, **settings)
    assert added.lipschitz_error == Fraction(1, 10)
    assert added.minimum_lipschitz == 8
    assert added.meets_tolerance


def test_witness_and_slope_can_come_from_different_pairs() -> None:
    report = assess([[0], [1], [11]], [[2, 0], [2, 3], [12, 2]], 0, 1, 0)
    assert report.limiting_pair == (0, 2, 0)
    assert report.lipschitz_error == 5
    assert report.minimum_lipschitz == 1
    assert not report.meets_tolerance


def test_constant_and_coincident_cases() -> None:
    assert assess([[1]], [[3]], 0, 0, 0).limiting_pair is None
    report = assess([[0], [0]], [[-1], [1]], 1, 1, 0)
    assert report.meets_tolerance and report.minimum_lipschitz == 0
    assert report.lipschitz_error == report.observation_error == 1


def test_small_grid_against_explicit_scalar_predictors() -> None:
    # The lower envelope has half-integer values at these integral observation sites.
    for targets in product(range(3), repeat=3):
        for slope in range(3):
            report = assess([[0], [1], [2]], [[t] for t in targets], 0, 0, slope)
            optimum = min(
                max(abs(2 * t - p) for t, p in zip(targets, points, strict=True))
                for points in product(range(5), repeat=3)
                if all(abs(points[i] - points[i + 1]) <= 2 * slope for i in (0, 1))
            )
            assert report.lipschitz_error == Fraction(optimum, 2)


@pytest.mark.parametrize(
    "bad",
    [
        {"targets": []},
        {"targets": [[0]]},
        {"targets": [[0], []]},
        {"probes": [[], []]},
        {"probes": "12"},
        {"probes": [[False], [1]]},
        {"probes": [[0], [float("nan")]]},
        {"noise": -1},
        {"tolerance": -1},
        {"lipschitz": float("inf")},
        {"lipschitz": -1},
    ],
)
def test_invalid_design(bad: dict) -> None:
    args = {
        "probes": [[1], [2]],
        "targets": [[0], [1]],
        "noise": 0,
        "tolerance": 0,
        "lipschitz": 0,
    }
    with pytest.raises((ValueError, TypeError)):
        assess(**(args | bad))


def test_exact_json_endpoint(monkeypatch, capsys) -> None:
    import io

    source = """{"probes":[[0],[0.01000000000000000001]],"targets":[[0],[1]],
                 "noise":0.005,"tolerance":0.1,"lipschitz":80000000000000000000}"""
    monkeypatch.setattr("sys.stdin", io.StringIO(source))
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["minimum_lipschitz"] == "80000000000000000000"
    assert result["meets_tolerance"] is True
