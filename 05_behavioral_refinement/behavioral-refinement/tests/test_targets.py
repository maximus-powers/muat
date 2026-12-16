from itertools import combinations

import pytest
import torch
from behavioral_refinement import (
    behavioral_subtraction_target,
    compile_orbit_denoised_target,
    compile_secant_extrapolation_target,
    compile_subspace_pareto_target,
    cross_family_analogy_target,
    disagreement_probe_selection,
    fit_temperature_scaling_control,
    unobserved_kernel_operator_norm,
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


def test_validation_curvature_clamps_or_rejects() -> None:
    a, b = torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0])
    validation = (torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([3.0]))
    result = compile_secant_extrapolation_target(a, b, 3.0, validation=validation)
    assert 1 < result.gamma < result.critical_gamma < 3
    torch.testing.assert_close(result.target, b + (result.gamma - 1) * (b - a))
    with pytest.raises(ValueError, match="curvature"):
        compile_secant_extrapolation_target(
            a, b, 3.0, validation=validation, clamp=False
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
