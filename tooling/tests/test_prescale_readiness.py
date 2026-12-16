"""Analytic fixtures and frozen-summary checks for pre-scale diagnostics."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]


def test_separation_strict_boundary_and_infinite_sensitivity() -> None:
    from tooling.prescale_readiness.probe_separation import separation

    delta = [[0, 2, 5], [2, 0, 3], [5, 3, 0]]
    x = np.array([0, 0, 2]).reshape(3, 1, 1)
    report = separation(delta, eps=1, features=x)
    assert report.violations == () and report.l_min == 1.5
    report = separation(delta, eps=1, panel=np.zeros((3, 3)))
    assert report.violations == ((0, 2), (1, 2))
    assert report.l_min == float("inf") and report.exact_collisions == 2
    near = separation(delta, eps=1, features=x, tol=2)
    assert near.l_min == float("inf") and near.exact_collisions == 0
    assert separation(delta, eps=3, features=x).l_min == 0
    with pytest.raises(ValueError):
        separation(delta, eps=1, panel=np.eye(2))


@pytest.mark.parametrize("scale", [1e-200, 1e-18, 1.0, 1e18, 1e200])
def test_separation_scale_invariance(scale: float) -> None:
    from tooling.prescale_readiness.probe_separation import separation

    delta = scale * np.array([[0, 1], [1, 0]])
    features = scale * np.array([[[0, 0]], [[0.6, 0.8]]])
    panel = separation(delta, eps=0, tol=0, panel=delta)
    observed = separation(delta, eps=0, tol=0, features=features)
    for report in (panel, observed):
        assert report.l_min == pytest.approx(1.0, abs=1e-12)
        assert report.violations == () and not report.numeric_overflow


def test_separation_distinguishes_collision_from_quotient_overflow() -> None:
    from tooling.prescale_readiness.probe_separation import separation

    delta = [[0, 1e200], [1e200, 0]]
    panel = [[0, 1e-200], [1e-200, 0]]
    collision = separation(delta, eps=0, panel=panel, tol=1e-200)
    assert collision.l_min == float("inf") and collision.violations == ((0, 1),)
    assert collision.exact_collisions == 0 and not collision.numeric_overflow
    overflow = separation(delta, eps=0, panel=panel, tol=0)
    assert overflow.l_min == float("inf") and overflow.violations == ()
    assert overflow.exact_collisions == 0 and overflow.numeric_overflow


def test_panel_selection_nested_and_centered() -> None:
    from tooling.prescale_readiness.probe_separation import probe_subsets

    x = np.zeros((3, 256, 1))
    x[:, 0, 0] = 100
    x[:, 1, 0] = [0, 1, 2]
    x[:, 2, 0] = [0, 0, 5]
    for method, panels in probe_subsets(x).items():
        assert list(panels) == [16, 32, 64, 128, 256]
        assert panels[16][0] == (1 if method == "greedy" else 2)
        assert panels[16][:2] in ((1, 2), (2, 1))
        for k, subset in panels.items():
            assert len(set(subset)) == k and panels[256][:k] == subset


def test_weak_observation_is_not_a_kernel_direction() -> None:
    from tooling.prescale_readiness.ball_bounds import ball_bounds

    u, v = np.array([[1, -1, 0, 0], [0, 0, 1, -1]]) / np.sqrt(2)
    a, b = np.column_stack([u, 0.005 * v]), np.column_stack([2 * u, 3 * v])
    result = ball_bounds(a, b, rank=1, receiver=[[1, 2], [0, 0]])
    assert result.kernel_floor < 1e-12
    assert result.truncated_observation == pytest.approx({0.001: 0, 0.01: 3, 0.1: 3})
    assert result.receiver_floor == pytest.approx(3)
    assert result.rank_tail == pytest.approx(2)
    assert result.dominant == ("receiver",)
    assert ball_bounds(a[:, :1], b, rank=2).kernel_floor == pytest.approx(3)
    assert ball_bounds(a * 0, b * 0, rank=0).dominant == ()
    with pytest.raises(ValueError):
        ball_bounds(a + 1, b, rank=1)


def test_triangle_detects_interior_failure_on_flat_edges() -> None:
    from tooling.prescale_readiness.simplex_continuity import triangle_jump

    result = triangle_jump(np.eye(3), lambda w: np.array([27 * np.prod(w)]))
    assert result.edge_max == 0 and result.barycenter_max == pytest.approx(1)
    assert np.isinf(result.ratio)
    assert triangle_jump(np.eye(3), lambda w: w).ratio == 0


def test_gauge_and_sample_estimates() -> None:
    from tooling.prescale_readiness.simplex_continuity import (
        gauge_witness,
        sample_sizes,
    )

    witness = gauge_witness()
    assert witness["endpoint_error"] < 1e-12
    assert witness["midpoint_std"] == 0 < witness["original_std"]
    assert witness["triangle_ratio"] > 1
    small, large = (sample_sizes(d, 0.1) for d in [2, 10])
    assert small.cover == 100 and large.cover == 10**10
    assert small.average < large.average < 1000


def test_nested_transfer_with_constant_column_and_strict_p() -> None:
    from tooling.prescale_readiness.transfer_and_attribution import grouped_transfer

    x = np.arange(12.0)
    features = np.column_stack((x, np.ones(12)))
    families = np.repeat(np.arange(4), 3)
    args = features, 2 * x + 1, families, np.arange(12)
    result = grouped_transfer(*args, permutations=199)
    assert result.r2 > 0.999 and result.p == 0.005 and result.passed
    assert result.baseline_sse == pytest.approx(992)
    assert not grouped_transfer(*args, permutations=99).passed
    with pytest.raises(ValueError, match="lineage"):
        grouped_transfer(features, x, families, np.zeros(12, dtype=int))
    with pytest.raises(ValueError, match="variance"):
        grouped_transfer(features, x * 0, families, np.arange(12))


def test_permutation_respects_blocks_and_strata() -> None:
    from tooling.prescale_readiness.transfer_and_attribution import lineage_permutation

    rng = np.random.default_rng(42)
    parents = np.repeat([0, 1, 2, 3], 2)
    for _ in range(12):
        ids = lineage_permutation(parents, rng, strata=[0] * 4 + [1] * 4)
        assert sorted(ids[:4]) == [0, 1, 2, 3]
        assert sorted(ids[4:]) == [4, 5, 6, 7]
        np.testing.assert_array_equal(ids[1::2], ids[::2] + 1)
    with pytest.raises(ValueError, match="exchangeable"):
        lineage_permutation([0, 0, 1], rng)


def test_gap_resamples_tasks_and_loeo_requires_own_flip() -> None:
    from tooling.prescale_readiness.transfer_and_attribution import (
        loeo,
        weight_bottleneck_gap,
    )

    gap = weight_bottleneck_gap([2, 4, 6], [1, 3, 5])
    assert gap.mean == 1 and gap.ci95 == (1, 1)
    result = loeo([0, 0, 1], [1, 1, 1], [[0, 1, 1], [0, 1, 1], [1, 1, 0]], [1, 1, 1])
    assert result.attributed == (True, False, False)
    assert result.flip_count == 2 and result.attributed_count == 1


def test_projection_uses_both_limits() -> None:
    from tooling.prescale_readiness.resource_extrapolator import Receipt, project

    rows = [Receipt(k, 100 + 2 * k, 10 / k) for k in (1, 2, 3)]
    result = project(rows, target=10, memory_limit=115, min_throughput=0.9)
    assert result.peak_bytes == pytest.approx(120)
    assert result.throughput == pytest.approx(1)
    assert result.blocks == ("memory",)
    assert project(rows, 10, 130, 2).blocks == ("throughput",)
    with pytest.raises(ValueError):
        project(rows[:1], 10, 100, 1)


def test_scorecard_reproducible_and_data_driven() -> None:
    from tooling.prescale_readiness.paths import study_path
    from tooling.prescale_readiness.scorecard import assess, markdown, wave0

    card = wave0(ROOT)
    assert [r["status"] for r in card["checks"]] == ["BLOCK"] * 3
    assert card["checks"][0]["r2"] == pytest.approx(-0.079113)
    assert card["checks"][2]["functional_wins"] == 0
    assert card["checks"][2]["weight_mse_kl"] < card["checks"][2]["zero_kl"]
    prefix = ROOT / "tooling/prescale_readiness/wave0_retrospective_scorecard"
    assert json.loads(prefix.with_suffix(".json").read_text()) == card
    assert prefix.with_suffix(".md").read_text() == markdown(card)
    b1, a1 = [json.loads((ROOT / study_path(p)).read_bytes()) for p in card["inputs"]]
    b1["full"]["cv"].update(grouped_r2=[1] * 6, p=0.001)
    a1["methods"]["SANE-ChunkParallel"]["metrics"]["residual_unseen"]["kl"] = 0
    assert [r["status"] for r in assess(b1, a1)] == ["PASS", "BLOCK", "PASS"]


def test_train_fold_scaling_matches_half_shrinkage() -> None:
    from tooling.prescale_readiness.transfer_and_attribution import grouped_transfer

    x = np.arange(12.0)
    # Each training fold has nine standardized observations. Lambda 9 halves
    # the prediction relative to that fold's mean, quartering the null SSE.
    result = grouped_transfer(
        x[:, None],
        np.column_stack([2 * x + 1, x]),
        np.repeat(np.arange(4), 3),
        np.arange(12),
        penalties=[9],
        permutations=4,
    )
    assert result.sse == pytest.approx(310)
    assert result.r2 == pytest.approx(0.75)


def test_cli_accepts_resource_receipts(capsys: pytest.CaptureFixture[str]) -> None:
    from tooling.prescale_readiness.cli import main

    request = {
        "receipts": [
            {"scale": 1, "peak_bytes": 100, "throughput": 2},
            {"scale": 2, "peak_bytes": 200, "throughput": 1},
        ],
        "target": 4,
        "memory_limit": 300,
        "min_throughput": 1,
    }
    main(["resources", json.dumps(request)])
    assert json.loads(capsys.readouterr().out)["blocks"] == ["memory", "throughput"]


def test_cli_collision_round_trip(capsys: pytest.CaptureFixture[str]) -> None:
    from tooling.prescale_readiness.cli import main

    main(["separation", '{"delta":[[0,1],[1,0]],"panel":[[0,0],[0,0]],"eps":0}'])
    report = json.loads(capsys.readouterr().out)
    assert report["l_min"] == "inf"
    assert report["violations"] == [[0, 1]]


def test_transfer_null_includes_permutation_ties() -> None:
    from tooling.prescale_readiness.transfer_and_attribution import grouped_transfer

    result = grouped_transfer(
        np.zeros((6, 1)),
        [1, 1, 4, 4, 7, 7],
        [0, 0, 1, 1, 2, 2],
        [0, 0, 1, 1, 2, 2],
        permutations=17,
    )
    assert result.r2 == 0 and result.hits == 17 and result.p == 1
    assert not result.passed


def test_greedy_prioritizes_only_relevant_pairs() -> None:
    from tooling.prescale_readiness.probe_separation import probe_subsets

    x = np.array([[0, 0], [1, 0], [2, 5]])[:, :, None]
    d = [[0, 2, 4], [2, 0, 2], [4, 2, 0]]
    assert probe_subsets(x, sizes=(1,))["greedy"][1] == (0,)
    assert probe_subsets(x, delta=d, eps=1, sizes=(1,))["greedy"][1] == (1,)
