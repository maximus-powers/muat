import pytest
import torch

from behavioral_algebra.fusion import (
    TrajectoryDenoiser,
    cluster_lcb,
    orbit_consensus,
    two_hop_handoff,
)


def test_consensus_rewards_reliable_stable_majorities() -> None:
    correct = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    scores = cluster_lcb(correct, torch.tensor([0, 0, 1]))
    assert scores[0, 0] > scores[0, 2] and scores[1, 0] < scores[1, 2]
    raw = torch.tensor([[[4.0, 0.0], [3.0, 1.0], [0.0, 4.0]]])
    alt = raw.clone()
    alt[:, 1] = raw[:, 2]
    fused, w = orbit_consensus(scores[:1], raw, alt, seeds=3)
    assert w[0, 0] > w[0, 1] and w[0, 0] > w[0, 2]
    torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))
    torch.testing.assert_close(fused, (w[..., None] * (raw + alt) / 2).sum(1))
    with pytest.raises(ValueError):
        orbit_consensus(scores, raw, alt, seeds=2)


def test_handoff_conditions_on_the_predicted_branch() -> None:
    first = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    second = torch.zeros(1, 2, 2, 3)
    second[0, 1, 1, 2] = 1
    mid, answer, trace = two_hop_handoff(
        first, second, torch.tensor([[1.0, 0.0]]), torch.eye(2)[None]
    )
    assert (mid.item(), answer.item(), trace.tolist()) == (1, 2, [[0, 1]])


def test_forecast_excludes_future_and_trains_both_codes() -> None:
    torch.manual_seed(43)
    model = TrajectoryDenoiser(10, 4, rank=3)
    panel, local = torch.randn(6, 3, 10), torch.randn(5, 6, 3, 4)
    loss = model.loss(panel, local, seeds=2, noise=0.1)
    torch.autograd.backward(loss)
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    assert model.forecast(panel[:, :2], local[:, :, :2]).shape == (5, 6, 4)
    assert model(panel, local).shape == local.shape
    with pytest.raises(ValueError):
        model.forecast(panel, local)
