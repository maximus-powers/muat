import pytest
import torch

from behavioral_algebra.vertex_champion_and_mink_gate import (
    ClusterVertexChampionField,
    mink_canary_quarantine_gate,
    project_onto_receiver_superposition_cone,
)


def test_only_lower_tail_gap_can_quarantine() -> None:
    clean = mink_canary_quarantine_gate(
        [-1] * 5,
        [-1, -1, -1, -3, -1],
        oren_exchangeability_p=0.001,
        manifold_residual_z=3,
    )
    assert clean.gap == 2 and not clean.quarantine
    assert clean.oren_holm_p == pytest.approx(0.002)
    assert clean.residual_holm_p == pytest.approx(0.002)
    flagged = mink_canary_quarantine_gate([-5] * 10, [-10, -6] + [0] * 8)
    assert flagged.gap == 3 and flagged.quarantine
    assert flagged.oren_holm_p is flagged.residual_holm_p is None
    assert not mink_canary_quarantine_gate([-10], [-1]).quarantine


@pytest.mark.parametrize("values", [[], [0.1], [float("-inf")]])
def test_invalid_log_probabilities(values: list[float]) -> None:
    with pytest.raises(ValueError):
        mink_canary_quarantine_gate(values, [-1])


def test_pure_vertex_and_fold_uncertainty() -> None:
    prompts = ["evaluate integral", "translate phrase"] * 2
    scores = torch.tensor([[1, 8], [0, 2], [1, -2], [0, 2]])
    field = ClusterVertexChampionField.fit(prompts, scores, [0, 0, 1, 1], k=2)
    # The variable donor has a higher mean in the first cell but a lower bound.
    assert field.champions.tolist() == [0, 1]
    logits = torch.tensor([[[4.0, 1.0], [1.0, 3.0]], [[2.0, 1.0], [7.0, 0.0]]])
    expected = torch.tensor([[4.0, 1.0], [7.0, 0.0]])
    assert torch.equal(field.target(prompts[:2], logits), expected)
    edited = field.target(
        prompts[:2],
        logits,
        delta=torch.tensor([[1.0, -2.0], [-1.0, 3.0]]),
        rays=torch.eye(2),
    )
    torch.testing.assert_close(
        edited, expected + torch.tensor([[1.0, 0.0], [0.0, 3.0]])
    )
    with pytest.raises(ValueError, match="folds"):
        ClusterVertexChampionField.fit(prompts, scores, [0, 1, 0, 1], k=2)


def test_nonorthogonal_cone_projection() -> None:
    projected = project_onto_receiver_superposition_cone(
        torch.tensor([0.0, 2.0]), torch.tensor([[1.0, 1.0], [0.0, 1.0]])
    )
    torch.testing.assert_close(projected, torch.ones(2))


def test_reversed_forensic_order_uses_step_down_adjustment() -> None:
    decision = mink_canary_quarantine_gate(
        [-1], [-1], oren_exchangeability_p=0.7, manifold_residual_z=3
    )
    assert decision.residual_holm_p == pytest.approx(0.002699796)
    assert decision.oren_holm_p == 0.7
    assert not decision.quarantine
