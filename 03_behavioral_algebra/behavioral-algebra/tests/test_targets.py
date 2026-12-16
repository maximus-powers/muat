import json
from itertools import combinations
from pathlib import Path

import pytest
import torch
from behavioral_algebra import (
    behavioral_subtraction_target,
    compile_orbit_denoised_target,
    compile_secant_extrapolation_target,
    compile_subspace_pareto_target,
    cross_family_analogy_target,
    disagreement_probe_selection,
    fit_temperature_scaling_control,
    unobserved_kernel_operator_norm,
    verify_specialist_competence,
)


def test_pareto_selects_validation_best_and_gates_each_domain() -> None:
    readings = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    losses = torch.tensor([[0.1, 0.8], [0.6, 0.2]])
    baseline = torch.tensor([0.4, 0.5])
    target = compile_subspace_pareto_target(
        readings, losses, baseline, competence_margin=0.2
    )
    assert torch.equal(target, torch.tensor([1.0, 4.0]))
    with pytest.raises(ValueError, match="competence"):
        compile_subspace_pareto_target(
            readings, losses, torch.tensor([0.4, 0.3]), competence_margin=0.2
        )


def test_orbit_average() -> None:
    orbit = torch.tensor([[[1.0, 3.0], [3.0, 1.0]], [[4.0, 6.0], [8.0, 6.0]]])
    assert torch.equal(
        compile_orbit_denoised_target(orbit), torch.tensor([[2.0, 2.0], [6.0, 6.0]])
    )


@pytest.mark.parametrize("simplex", [False, True])
def test_analogy_and_subtraction(simplex: bool) -> None:
    base, specialized, target = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])
    result = cross_family_analogy_target(
        target, specialized, base, 0.5, simplex=simplex
    )
    if simplex:
        expected = target * (specialized / base).sqrt()
        expected = expected / expected.sum()
    else:
        expected = target + 0.5 * (specialized - base)
    torch.testing.assert_close(result, expected)
    restored = behavioral_subtraction_target(
        result, specialized, base, 0.5, simplex=simplex
    )
    torch.testing.assert_close(restored, target)


def test_secant_probability_ratio() -> None:
    a, b = torch.tensor([[0.7, 0.3], [0.4, 0.6]])
    result = compile_secant_extrapolation_target(a, b, 2, simplex=True)
    raw = b.square() / a
    torch.testing.assert_close(result.target, raw / raw.sum())
    with pytest.raises(ValueError):
        compile_secant_extrapolation_target(
            a, torch.tensor([0.0, 1.0]), 2, simplex=True
        )


def test_validation_curvature_clamped_and_raw() -> None:
    a, b = torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0])
    validation = (torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([3.0]))
    result = compile_secant_extrapolation_target(a, b, 3.0, validation=validation)
    assert 1 < result.gamma < result.critical_gamma < 3
    torch.testing.assert_close(result.target, b + (result.gamma - 1) * (b - a))
    raw = compile_secant_extrapolation_target(
        a, b, 3.0, validation=validation, clamp=False
    )
    assert result.clamped and not raw.clamped
    assert raw.critical_gamma == result.critical_gamma
    assert raw.gamma == raw.requested_gamma == result.requested_gamma == 3.0
    torch.testing.assert_close(raw.target, b + 2 * (b - a))
    for clamp in (True, False):
        boundary = compile_secant_extrapolation_target(
            a, b, raw.critical_gamma, validation=validation, clamp=clamp
        )
        assert boundary.clamped == clamp
        assert boundary.gamma == (result.gamma if clamp else raw.critical_gamma)


@pytest.mark.parametrize("flat", [False, True])
def test_zero_validation_step_returns_endpoint_only_when_clamped(flat: bool) -> None:
    a, b = torch.tensor([0.2, 0.8]), torch.tensor([0.4, 0.6])
    validation = (b if flat else a, b, b)
    capped = compile_secant_extrapolation_target(
        a, b, 2, validation=validation, simplex=True
    )
    raw = compile_secant_extrapolation_target(
        a, b, 2, validation=validation, simplex=True, clamp=False
    )
    assert capped.gamma == capped.critical_gamma == raw.critical_gamma == 1.0
    assert capped.clamped and torch.equal(capped.target, b)
    assert not raw.clamped and raw.gamma == capped.requested_gamma == 2.0


def test_competence_is_per_specialist_even_when_one_wins_both_domains() -> None:
    baseline = torch.ones(2)
    losses = torch.tensor([[0.1, 0.2], [0.3, 0.75]])
    assert verify_specialist_competence(losses, baseline, competence_margin=0.1) == (
        True,
        True,
    )
    with pytest.raises(ValueError, match="competence"):
        verify_specialist_competence(losses, baseline, competence_margin=0.25)
    assert verify_specialist_competence(
        losses, baseline, [1, 0], competence_margin=0.25
    ) == (True, True)
    for homes in (None, [-1], [2], [0, 1]):
        with pytest.raises(ValueError, match="home"):
            verify_specialist_competence(
                losses[:1], baseline, homes, competence_margin=0.1
            )


def test_linear_validation_keeps_requested_gamma() -> None:
    x = torch.tensor([1.0, 3.0])
    result = compile_secant_extrapolation_target(
        x, 2 * x, 4, validation=(x, 2 * x, 3 * x)
    )
    assert torch.equal(result.target, 5 * x)


def test_temperature_control() -> None:
    logits = torch.randn(32, 5, dtype=torch.double)
    truth = (logits / 2.4).softmax(-1)
    assert fit_temperature_scaling_control(logits, truth) == pytest.approx(
        2.4, abs=1e-7
    )


def test_variance_selection_shrinks_kernel_faster_than_uniform() -> None:
    coordinates = torch.eye(5)
    operator = torch.diag(torch.tensor([0.0, 0.0, 0.0, 2.0, 8.0]))
    subjects = torch.stack((operator, -operator))
    chosen = disagreement_probe_selection(subjects, 2)
    assert chosen.tolist() == [4, 3]
    # Average over all equally likely coordinate subsets of the given size.
    for count, expected in enumerate((8.0, 2.0, 0.0)):
        cost = unobserved_kernel_operator_norm(coordinates[chosen[:count]], operator)
        assert cost == pytest.approx(expected)
        if count:
            uniform = list(combinations(range(5), count))
            average = sum(
                unobserved_kernel_operator_norm(coordinates[list(indices)], operator)
                for indices in uniform
            ) / len(uniform)
            assert cost < average
    assert unobserved_kernel_operator_norm(coordinates, operator) == 0.0


def test_prefix_divergence_selection() -> None:
    coarse = torch.zeros(3, 2)
    fine = torch.tensor([[1.0, 1.0], [4.0, -4.0], [1.0, 0.0]])
    assert disagreement_probe_selection(
        coarse, 2, method="prefix_kl", fine=fine
    ).tolist() == [1, 2]


def test_target_config() -> None:
    config = Path(__file__).parents[1] / "configs/pareto_and_secant_targets.json"
    targets = json.loads(config.read_text())
    assert targets["claim_tier"] == "confirmatory"
    assert targets["depths"] == [1, 2, 4, 8]
    assert targets["clamp_modes"] == [False, True]
    assert targets["gammas"] == [1.25, 1.5, 2.0, 3.0]
    assert targets["control"] == "fit_temperature_scaling_control"
