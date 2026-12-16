import json
from collections.abc import Callable
from itertools import combinations, pairwise
from pathlib import Path

import pytest
import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    BeamSearchConfig,
    DisjointSplitSpec,
    DualStateWeightRefiner,
    RefinerConfig,
    build_hashed_split_spec,
    candidate_block_beam_search,
    compare_beam_vs_iso_flop_greedy,
    hash_tensor_rows,
    normalize_stream_state,
    prefix_depth_compression_metrics,
    prefix_preservation_kl,
    soft_tikhonov_project_read_matrix,
    tikhonov_penalty,
    verify_disjoint_splits,
)
from torch import Tensor


@pytest.mark.parametrize(("i", "j"), list(combinations(range(4), 2)))
def test_pairwise_overlap(i: int, j: int) -> None:
    groups = [[k] for k in range(4)]
    groups[j] = groups[i]
    with pytest.raises(ValueError, match="Duplicate"):
        verify_disjoint_splits(*groups)


def test_content_hash_aliases() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        DisjointSplitSpec(
            (1,), (2,), (), (3,), hashes=(("abc",), ("def",), (), ("abc",))
        )


@pytest.mark.parametrize(
    "create",
    [
        lambda: RefinerConfig(4, 4, 0),
        lambda: RefinerConfig(4, 4, 1, depth=0),
        lambda: BeamSearchConfig(0),
        lambda: BeamSearchConfig(1, beam_keep=2),
        lambda: BeamSearchConfig(1, damping=-0.2),
        lambda: BeamSearchConfig(1, collateral_weight=float("nan")),
    ],
)
def test_invalid_config(create: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        create()


def test_config_files() -> None:
    paths = Path(__file__).parents[1] / "configs"
    configs = {path.stem: json.loads(path.read_text()) for path in paths.glob("*.json")}
    default = RefinerConfig(**configs["dual_state_default"])
    assert default.conditioning_mode == "dual_state"
    assert len(configs["conditioning_ablation_2x2"]["conditioning_modes"]) == 4
    grid = configs["conditioning_ablation_2x2"]
    targets = configs["pareto_and_secant_targets"]
    assert grid["claim_tier"] == targets["claim_tier"] == "confirmatory"
    assert grid["depths"] == targets["depths"] == [1, 2, 4, 8]
    assert grid["depth_mode"] == "depth_indexed" and not grid["use_anchor_context"]
    assert grid["dual_state_with_anchors"] == {
        "conditioning_mode": "dual_state",
        "use_anchor_context": True,
    }
    assert targets["clamp_modes"] == [False, True]
    assert targets["gammas"] == [1.25, 1.5, 2.0, 3.0]
    assert configs["weight_tied_extrapolation"]["train_depth"] == default.depth
    assert (
        configs["pareto_and_secant_targets"]["control"]
        == "fit_temperature_scaling_control"
    )
    search = configs["candidate_block_beam_search"]
    assert [b * search["depth"] for b in search["beam_widths"]] == search[
        "greedy_depths"
    ]


def test_tikhonov_reduces_anchor_drift_preserving_null_space() -> None:
    anchors = torch.tensor([[2.0, 0.0], [-2.0, 0.0]])
    read = torch.tensor([[1.0, 2.0]])
    drifts = []
    penalties = []
    for damping in (0.0, 0.1, 1.0, 10.0):
        result = soft_tikhonov_project_read_matrix(read, anchors, damping)
        assert result[0, 1] == 2
        delta = anchors @ result.T
        logits = torch.cat((delta, -delta), 1)
        drifts.append(
            float(prefix_preservation_kl(torch.zeros_like(logits), logits).mean())
        )
        penalties.append(float(tikhonov_penalty(result, anchors, 1.0)))
    for values in (drifts, penalties):
        assert all(a > b for a, b in pairwise(values))
    with pytest.raises(ValueError):
        soft_tikhonov_project_read_matrix(read, anchors, -1.0)


def test_compression_and_perturbation_curve() -> None:
    subject = torch.ones(2, 1)
    clean = torch.stack((0.5 * subject, 0.9 * subject, subject))
    noise = torch.tensor([0.25, 0.5])[:, None, None].expand(2, 2, 1)
    noisy = clean + noise[:, None] * torch.tensor([1.0, 2.0, 3.0])[None, :, None, None]
    metrics = prefix_depth_compression_metrics(subject, clean, noisy, noise, tau=0.95)
    assert metrics.minimum_depth == 2
    torch.testing.assert_close(metrics.sensitivity, torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(
        metrics.degradation[:, -1], torch.tensor([0.75**2, 1.5**2])
    )
    assert (
        prefix_depth_compression_metrics(
            subject, clean[:1], noisy[:, :1], noise
        ).minimum_depth
        is None
    )


def setup_search() -> tuple[
    AnytimeResidualStream, DualStateWeightRefiner, Tensor, Tensor
]:
    stream = AnytimeResidualStream(2, 4, 2)
    model = DualStateWeightRefiner(
        RefinerConfig(6, 4, 2, hidden_dim=16, conditioning_mode="open_loop")
    )
    return stream, model, torch.randn(3, 2), torch.randn(3, 2)


def test_more_proposals_improve_planted_probe_objective() -> None:
    stream, model, probes, z = setup_search()
    # Remove target dependence to plant the fourth proposal as the optimum.
    with torch.no_grad():
        model.target.weight.zero_()
    proposals = model.propose(
        z, z, [], count=4, generator=torch.Generator().manual_seed(3)
    )
    target = stream.forward(probes, [proposals.select(3)])
    results = [
        candidate_block_beam_search(
            stream,
            model,
            probes,
            target,
            BeamSearchConfig(1, b),
            generator=torch.Generator().manual_seed(3),
        )
        for b in (1, 4)
    ]
    assert results[1].objectives[0] < 1e-10 < results[0].objectives[0]


@pytest.mark.parametrize("keep", [1, 2])
def test_disjoint_greedy_budget_and_replay(keep: int) -> None:
    stream, _, probes, z = setup_search()
    refiner = DualStateWeightRefiner(RefinerConfig(6, 4, 2, hidden_dim=16))
    inputs, labels = torch.randn(4, 2), torch.randn(4, 2)
    result = compare_beam_vs_iso_flop_greedy(
        stream,
        refiner,
        probes,
        z,
        inputs,
        labels,
        DisjointSplitSpec((1, 2, 3), (4,), (5,), (6, 7, 8, 9)),
        BeamSearchConfig(3, 4, keep, 0.1, 0.2),
    )
    assert result.greedy is result.iso_flop_greedy
    assert result.same_depth_greedy.search.forward_blocks == 3
    assert len(result.same_depth_greedy.search.blocks) == 3
    assert result.beam.search.atom_updates == 3 * keep
    assert result.same_depth_greedy.search.atom_updates == 3
    assert result.greedy.search.atom_updates == 12
    assert result.greedy.search.forward_blocks == 12
    assert len(result.greedy.search.blocks) == 12
    assert result.beam.search.forward_blocks == 4 + 8 * keep
    assert (
        result.beam.search.projection_flops == result.greedy.search.projection_flops
    ) == (keep == 1)
    for evaluation in (result.beam, result.same_depth_greedy, result.greedy):
        search = evaluation.search
        assert search.seconds > 0
        heldout = (stream.forward(inputs, search.blocks) - labels).square().mean()
        probe = (stream.forward(probes, search.blocks) - z).square().mean()
        assert evaluation.heldout_losses[-1] == pytest.approx(heldout.item())
        assert search.probe_losses[-1] == pytest.approx(probe.item())
        assert evaluation.generalization_gaps[-1] == pytest.approx(
            (heldout - probe).item(), abs=1e-6
        )


def test_reject_identical_inputs_under_distinct_ids() -> None:
    stream, model, probes, z = setup_search()
    with pytest.raises(ValueError, match="overlap"):
        compare_beam_vs_iso_flop_greedy(
            stream,
            model,
            probes,
            z,
            probes.clone(),
            z,
            DisjointSplitSpec((1, 2, 3), (), (), (4, 5, 6)),
            BeamSearchConfig(2),
        )


@pytest.mark.parametrize(("i", "j"), list(combinations(range(4), 2)))
def test_raw_content_overlap_under_distinct_ids(i: int, j: int) -> None:
    panels = list(torch.arange(24).reshape(4, 2, 3).unbind())
    panels[j][1] = panels[i][0].clone()
    with pytest.raises(ValueError, match="Duplicate"):
        build_hashed_split_spec([0, 1], [2, 3], [4, 5], [6, 7], *panels)


def test_raw_hashes_bind_shape_dtype_and_stable_ids() -> None:
    rows = torch.arange(24).reshape(3, 8).T
    hashes = hash_tensor_rows(rows)
    assert hashes == hash_tensor_rows(rows.contiguous())
    assert hashes != hash_tensor_rows(rows.double())
    assert hashes != hash_tensor_rows(rows.reshape(8, 1, 3))
    assert all(len(h) == 64 for h in hashes)
    panels = rows.chunk(4)
    spec = build_hashed_split_spec([0, 1], [2, 3], [4, 5], [6, 7], *panels)
    assert spec.hashes == tuple(hash_tensor_rows(panel) for panel in panels)
    with pytest.raises(ValueError, match="Duplicate"):
        build_hashed_split_spec([0, 1], [2, 3], [4, 5], [6, 0], *panels)
    with pytest.raises(ValueError, match="hash"):
        build_hashed_split_spec([0], [2, 3], [4, 5], [6, 7], *panels)


def test_beam_uses_normalized_anchors_and_caches_projected_history() -> None:
    stream, _, probes, z = setup_search()
    model = DualStateWeightRefiner(RefinerConfig(6, 4, 2, use_anchor_context=True))
    config = BeamSearchConfig(depth=3, damping=0.7)
    result = candidate_block_beam_search(stream, model, probes, z, config)
    h = stream.initial_state(probes)
    for k, block in enumerate(result.blocks):
        anchors = normalize_stream_state(h)
        expected = model.forward(z, z - stream.predict(h), result.blocks[:k], anchors)
        read = soft_tikhonov_project_read_matrix(expected.read, anchors, config.damping)
        torch.testing.assert_close(block.read, read)
        torch.testing.assert_close(block.write, expected.write)
        torch.testing.assert_close(block.alpha, expected.alpha)
        h = stream.forward_step_from_state(h, block)


def test_single_column_hash_ignores_storage_stride() -> None:
    values = torch.arange(5).to(torch.bfloat16)
    assert hash_tensor_rows(values[None, :].T) == hash_tensor_rows(values[:, None])
