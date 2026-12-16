"""Closed-loop operator orientation, probe gates and disjoint transfer controls."""

import json
from dataclasses import replace
from math import log
from pathlib import Path

import behavioral_refinement as br
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F


def test_ridge_config() -> None:
    path = Path(__file__).parents[1] / "configs/closed_loop_ridge_refiner.json"
    config = br.RidgeRefinerConfig(**json.loads(path.read_text()))
    assert config == br.RidgeRefinerConfig(64, 10)
    for field, value in (
        ("rank", 65),
        ("depth", True),
        ("num_subspaces", 3),
        ("ridge", 0),
        ("head_ridge", float("inf")),
        ("step_reg", -0.1),
        ("monotone_gate", 1),
        ("preactivation_scale", float("nan")),
        ("tikhonov_damping", -1),
    ):
        with pytest.raises(ValueError):
            br.RidgeRefinerConfig(**{**json.loads(path.read_text()), field: value})


@pytest.mark.parametrize("isotropic", [False, True])
def test_factor_orientation(isotropic: bool) -> None:
    stream = br.AnytimeResidualStream(6, 6, 4).double()
    cfg = br.RidgeRefinerConfig(6, 2, monotone_gate=False)
    h = (
        torch.eye(6, dtype=torch.double)
        if isotropic
        else torch.randn(16, 6, dtype=torch.double)
    )
    target = torch.randn(len(h), 4, dtype=h.dtype)
    block = br.ClosedLoopRidgeResidualRefiner(cfg).emit_block(stream, h, target)
    x = br.normalize_stream_state(h)
    w = stream.head.weight
    eye = torch.eye(6, dtype=h.dtype)
    delta = (
        (target - stream.predict(h))
        @ w
        @ torch.linalg.inv(w.T @ w + cfg.head_ridge * eye)
    )
    operator = torch.linalg.solve(x.T @ x + len(x) * cfg.ridge * eye, x.T @ delta)
    u, s, vh = torch.linalg.svd(operator)
    actual = (x @ block.read.T) @ block.write.T
    torch.testing.assert_close(
        actual, x @ (u[:, :2] * s[:2]) @ vh[:2], atol=1e-6, rtol=0
    )
    if isotropic:
        # Only a scaled isometry guarantees that truncation commutes with x.
        u, s, vh = torch.linalg.svd(x @ operator)
        torch.testing.assert_close(
            actual, (u[:, :2] * s[:2]) @ vh[:2], atol=1e-6, rtol=0
        )


def test_monotone_beyond_training_depth_and_zero_residual() -> None:
    stream = br.AnytimeResidualStream(8, 12, 4).requires_grad_(False)
    probes, target = torch.randn(40, 8), torch.randn(40, 4)
    model = br.ClosedLoopRidgeResidualRefiner(br.RidgeRefinerConfig(12, 3))
    h = stream.initial_state(probes)
    base = stream.predict(h)
    blocks = model.rollout(stream, probes, target, depth=32)
    assert len(blocks) == 32
    losses = [F.mse_loss(base, target)]
    for block in blocks:
        h = stream.forward_step_from_state(h, block)
        losses.append(F.mse_loss(stream.predict(h), target))
        assert losses[-1] <= losses[-2] + 1e-7
        if block.alpha != 0:
            assert losses[-1] < losses[-2]
    assert losses[1] < losses[0]
    assert all(b.alpha == 0 for b in model.rollout(stream, probes, base, depth=3))


def test_gate_refines_between_grid_points_and_rejects_ties() -> None:
    stream = br.AnytimeResidualStream(4, 4, 2).double()
    h = torch.randn(16, 4, dtype=torch.double)
    block = br.RefinementBlock(h.new_ones(4, 1), h.new_ones(1, 4), h.new_tensor(0.7))
    ideal = replace(block, alpha=h.new_tensor(0.37))
    target = stream.predict(stream.forward_step_from_state(h, ideal))
    fit = br.fit_monotone_step_gate(stream, h, block, target, loss_fn=F.l1_loss)
    assert float(fit.alpha) == pytest.approx(0.37, abs=1e-4)
    regularized = br.fit_monotone_step_gate(stream, h, block, target, step_reg=1)
    assert 0 <= regularized.alpha < fit.alpha
    tied = br.fit_monotone_step_gate(
        stream, h, block, target, loss_fn=lambda pred, _: pred.new_ones(())
    )
    assert tied.alpha == 0
    with pytest.raises(ValueError, match="scalar"):
        br.fit_monotone_step_gate(
            stream, h, block, target, loss_fn=lambda pred, _: pred
        )


def test_ten_class_teacher_transfer_without_training() -> None:
    stream = br.AnytimeResidualStream(32, 64, 10).requires_grad_(False)
    x = torch.randn(3072, 32)
    probes, test = x[:1024], x[1024:]
    teacher = x @ torch.randn(32, 10) / 32**0.5
    target = teacher[:1024].softmax(1)
    model = br.ClosedLoopRidgeResidualRefiner(br.RidgeRefinerConfig(64, 10))

    def accuracy(readings: Tensor) -> float:
        blocks = model.rollout(stream, probes, readings, logit_space=True)
        prediction = stream.forward(test, blocks)
        return float((prediction.argmax(1) == teacher[1024:].argmax(1)).float().mean())

    assert accuracy(target) > 0.85
    assert 0.07 < accuracy(target[torch.randperm(len(probes))]) < 0.13


@pytest.mark.parametrize("seed", [17, 29, 41])
def test_anchor_routing_preserves_orthogonal_specialist(seed: int) -> None:
    torch.manual_seed(seed)
    stream = br.AnytimeResidualStream(4, 7, 3).requires_grad_(False)
    stream.encoder.weight.copy_(torch.eye(7, 4))
    stream.encoder.bias.zero_()
    stream.head.weight.copy_(torch.eye(7)[4:])
    stream.head.bias.zero_()

    def panel() -> tuple[Tensor, Tensor]:
        # The first specialist has two high slopes but little variation on axis two.
        x = torch.zeros(256, 4)
        x[:128, 0] = 1
        x[:128, 1] = 0.1 * torch.randn(128)
        x[128:, 2] = 1
        x[128:, 3] = 0.1 * torch.randn(128)
        return x, x[:, :3] * torch.tensor([1.25, 1.0, 0.75])

    probes, target = panel()
    test, truth = panel()

    def error(count: int) -> Tensor:
        cfg = br.RidgeRefinerConfig(7, 2, depth=1, ridge=0.001, num_subspaces=count)
        model = br.ClosedLoopRidgeResidualRefiner(cfg)
        blocks = model.rollout(stream, probes, target)
        return F.mse_loss(stream.forward(test, blocks), truth)

    assert error(2) < 0.1 * error(1)


def test_additive_correction_starts_at_ridge_and_learns_on_disjoint_fit() -> None:
    stream = br.AnytimeResidualStream(5, 8, 3).requires_grad_(False)
    probes, fit = torch.randn(32, 5), torch.randn(21, 5)
    teacher = torch.randn(5, 3)
    target = probes @ teacher
    cfg = br.RidgeRefinerConfig(8, 3, depth=3)
    pure = br.ClosedLoopRidgeResidualRefiner(cfg)
    correction = br.DualStateWeightRefiner(
        br.RefinerConfig(96, 8, 3, use_anchor_context=True)
    )
    learned = br.ClosedLoopRidgeResidualRefiner(cfg, correction)
    blocks = learned.rollout(stream, probes, target)
    for a, b in zip(pure.rollout(stream, probes, target), blocks, strict=True):
        assert torch.equal(a.write, b.write) and torch.equal(a.read, b.read)
        assert torch.equal(a.alpha, b.alpha)
    loss = F.mse_loss(stream.forward(fit, blocks), fit @ teacher)
    params = dict(learned.named_parameters())
    grads = dict(
        zip(params, torch.autograd.grad(loss, tuple(params.values())), strict=True)
    )
    grad = grads["learned_correction.output.weight"]
    assert grad[:24].norm() > 0 and grad[24:-1].norm() > 0
    assert all(g.isfinite().all() for g in grads.values())


def test_protected_anchors_damp_reads() -> None:
    stream = br.AnytimeResidualStream(4, 6, 2)
    h, target = torch.randn(18, 6), torch.randn(18, 2)
    model = br.ClosedLoopRidgeResidualRefiner(
        br.RidgeRefinerConfig(6, 2, tikhonov_damping=2)
    )
    anchors = torch.randn(4, 6)
    raw = model.emit_block(stream, h, target)
    damped = model.emit_block(stream, h, target, protected_anchors=anchors)
    expected = br.soft_tikhonov_project_read_matrix(
        raw.read, br.normalize_stream_state(anchors), 2
    )
    torch.testing.assert_close(damped.read, expected)


def test_valid_answer_chance_and_baseline_both_bind() -> None:
    losses = torch.tensor([[log(2), 1.5]])
    uniform = torch.tensor([log(64), log(64)])
    assert br.verify_specialist_competence(
        losses, uniform, [0], competence_margin=0.25
    ) == (True,)
    verify = br.verify_valid_alphabet_competence
    with pytest.raises(ValueError, match="competence"):
        verify(losses, uniform, [2, 10], [0], competence_margin=0.25)
    assert verify(losses, uniform, [2, 10], [1], competence_margin=0.25) == (True,)
    with pytest.raises(ValueError, match="competence"):
        verify(losses, torch.tensor([4.0, 1.75]), [2, 10], [1], competence_margin=0.25)
    with pytest.raises(ValueError, match="alphabet"):
        verify(losses, uniform, [1, 10], [1], competence_margin=0.25)


def test_gain_and_realization_gap_use_different_references() -> None:
    summary = br.summarize_target_vs_weight_realization(2.0, 0.5, [1.1, 0.6, 0.6, 1.25])
    assert summary.target_gain == 1.5 and summary.realization_gap == 0.75
    assert summary.best_prefix_index == 2
    for invalid in ([], [float("nan")]):
        with pytest.raises(ValueError):
            br.summarize_target_vs_weight_realization(1, 0, invalid)
