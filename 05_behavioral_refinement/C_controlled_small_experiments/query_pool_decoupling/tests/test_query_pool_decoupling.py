"""Small deterministic checks. No CIFAR targets or GPU needed."""

import json
from copy import deepcopy
from unittest.mock import MagicMock, patch

import behavioral_refinement as br
import pytest
import torch
from behavioral_refinement import build_hashed_split_spec
from torch import Tensor

from tooling.prescale_readiness.replay import PACKAGE_RELEASES

from .. import score_frozen
from ..data import CFG, development_ids, tasks
from ..dev_freeze import MANIFEST, RECEIPT, SUMMARY, check_budget, code_hashes
from ..experiments import difference, measures, select
from ..models import CrossCovarianceProjector, Pair, prefix_loss
from ..specialists import fit_pca, project
from ..training import cells, name, schedule


def test_balanced_distinct_tasks() -> None:
    for role, panels in tasks().items():
        lo, hi = CFG["classes_inclusive"][role]
        assert len({tuple(sorted(p)) for p in panels}) == CFG["tasks"][role]
        assert all(len(set(p)) == 10 for p in panels)
        labels = [label for p in panels for label in p]
        assert set(labels) == set(range(lo, hi + 1))
        assert {labels.count(label) for label in labels} == (
            {32} if role == "train" else {4}
        )


def test_seal_and_pixel_aliases() -> None:
    labels = torch.tensor([1, 60, 80, 99])
    for role in ("teacher_fit", "screen"):
        assert development_ids(
            {"train_ids": {role: [0, 1, 2, 3]}}, labels, role
        ).tolist() == [0, 1]
    with pytest.raises(ValueError, match="Sealed"):
        development_ids({"train_ids": {"candidate": [0, 2]}}, labels, "candidate")
    a = torch.ones(1, 3, 32, 32, dtype=torch.uint8)
    with pytest.raises(ValueError, match="Duplicate"):
        build_hashed_split_spec([0], [1], [], [], a, a.clone(), a[:0], a[:0])


def test_only_one_reuse_and_identical_budgets() -> None:
    grid = list(cells())
    assert len(set(grid)) == 10
    assert [cell for cell in grid if cell[2]] == [(256, 256, True)]
    with pytest.raises(ValueError):
        name(64, 256, True)
    rows = {
        name(p, q, r): {
            "steps": 3072,
            "task_slot_sha256": "common",
            "draw_sha256": str(q),
            "draws": 393216,
            "distinct_drawn": q,
            "alias_fit_to_probes": r,
            "capacity": Pair().capacity(),
        }
        for p, q, r in grid
    }
    check_budget(rows)
    rows[name(256, 256, True)]["steps"] = 3073
    with pytest.raises(ValueError, match="budget"):
        check_budget(rows)


@pytest.mark.parametrize("size", [32, 64, 128, 256, 1024])
def test_frozen_set_projection(size: int) -> None:
    model = Pair()
    x = torch.randn(size, 64)
    t = torch.randn(size, 10)
    order = torch.randperm(size)
    z = model.projector.forward(x, t)
    assert z.shape == (1, 640)
    torch.testing.assert_close(z, model.projector.forward(x[order], t[order]))
    slots = torch.randperm(10)
    torch.testing.assert_close(
        z.view(64, 10)[:, slots], model.projector.forward(x, t[:, slots]).view(64, 10)
    )
    torch.testing.assert_close(
        z, model.projector.forward(x.repeat(2, 1), t.repeat(2, 1))
    )
    assert not list(model.projector.parameters())
    assert model.capacity()["shared_frozen"] == 0
    assert model.capacity()["dual"] == model.capacity()["parallel"] == 419969


def test_rematerialized_equals_explicit_after_update() -> None:
    reference = Pair()
    actual = deepcopy(reference)
    p = torch.randn(17, 64)
    x = torch.randn_like(p)
    y = torch.randn(17, 10)
    t = torch.randn_like(y)
    direct = prefix_loss(reference.receiver, x, t, reference.blocks(p, y))
    recurrent = actual.losses(p, y, x, t)[0]
    torch.testing.assert_close(direct, recurrent)
    for model, loss in [(reference, direct), (actual, recurrent)]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        torch.autograd.backward(loss)
        optimizer.step()
    for a, b in zip(reference.parameters(), actual.parameters(), strict=True):
        if a.grad is None:
            assert b.grad is None
        else:
            assert b.grad is not None and b.grad.isfinite().all()
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)


def test_fit_changes_do_not_change_emissions() -> None:
    model = Pair()
    p = torch.randn(11, 64)
    y = torch.randn(11, 10)
    t = torch.randn_like(y)

    def run(x: Tensor) -> list[Tensor]:
        with patch.object(
            model.dual, "propose_from_state", wraps=model.dual.propose_from_state
        ) as emit:
            model.losses(p, y, x, t, checkpointed=False)
            assert emit.call_count == 8
            return [
                v
                for call in emit.call_args_list
                for v in (*call.args[:3], call.args[4])
            ]

    for a, b in zip(run(torch.randn_like(p)), run(torch.randn_like(p)), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError, match="overlap"):
        model.losses(p, y, p, y)
    assert model.losses(p, y, p, y, reuse=True)[0].isfinite()


def test_task_and_all_metrics_are_separate() -> None:
    target = torch.eye(10) * 10
    pred = target.clone()
    pred[1:] = target[0]
    truth = torch.tensor([0] + [-1] * 9)
    values = measures(pred, target, truth)
    assert values[:3] == [1, 0, 1]
    assert values[3] > 0 and values[4] == pytest.approx(0.1)
    assert measures(pred, target, truth, True)[0] == 0.1


def test_selection_excludes_alias() -> None:
    rows = {
        name(p, q, r): {
            f"dual_{k}": {"macro": [0, 0, 0, 0 if r else 1]} for k in (1, 2, 4, 8)
        }
        for p, q, r in cells()
    }
    assert select(rows) == (1, 1, 64, 256)


def test_receipt_exclusive_and_fail_closed() -> None:
    path = MagicMock()
    path.open.side_effect = FileExistsError
    with pytest.raises(FileExistsError):
        score_frozen.begin(path, "unapproved")
    path.open.assert_called_once_with("x")
    with (
        patch.object(score_frozen, "RECEIPT", path),
        pytest.raises(RuntimeError, match="already"),
    ):
        score_frozen.verify("invalid")


def test_shuffle_destroys_balanced_feature_logit_pairing() -> None:
    # Each feature meets each slot exactly once after transposing the grid.
    labels = torch.arange(10).repeat_interleave(10)
    x = torch.nn.functional.pad(torch.eye(10)[labels] - 0.1, (0, 54))
    y = 8 * torch.eye(10)[labels]
    order = torch.arange(100).view(10, 10).T.flatten()
    projector = CrossCovarianceProjector()
    assert projector.forward(x, y).norm() > 0.25
    assert projector.forward(x, y[order]).norm() < 1e-6


def test_pca_ignores_validation_and_whitens_training_only() -> None:
    features = torch.randn(160, 72, generator=torch.Generator().manual_seed(17))
    labels = torch.tensor([59] * 128 + [60] * 32)
    axes, mean, scale = fit_pca(features, labels)
    features[128:] *= 1000
    torch.testing.assert_close((axes, mean, scale), fit_pca(features, labels))
    state = {"W_pca": axes, "mean": mean, "scale": scale}
    z = project(features[:128], state)
    torch.testing.assert_close(z.mean(0), torch.zeros(64), atol=1e-6, rtol=0)
    torch.testing.assert_close(z.T @ z / 127, torch.eye(64), atol=1e-5, rtol=0)


def test_schedule_matches_across_cells() -> None:
    tasks, perms, draws = schedule(256)
    assert tasks.bincount().tolist() == [16] * 192
    assert torch.equal(perms.sort(1).values, torch.arange(10).expand(3072, -1))
    assert torch.equal(draws, schedule(256)[2])
    for q in (256, 4096, 24000):
        order, slots, indices = schedule(q)
        assert torch.equal(tasks, order)
        assert torch.equal(perms, slots)
        assert indices.shape == (3072, 128)
        assert torch.equal(torch.unique(indices), torch.arange(q))


def test_traced_training_path_matches_package_gradients() -> None:
    model = Pair()
    p, x = torch.randn(32, 64), torch.randn(16, 64)
    y, t = torch.randn(32, 10), torch.randn(16, 10)
    inputs = (p, y, x, t)
    with pytest.warns(Warning):
        traced = torch.jit.trace_module(
            model, {"rollout_losses": inputs}, check_trace=False
        )  # type: ignore[no-untyped-call]
    inputs = (p, y.flip(1), x, t.flip(1))
    eager = model.losses(*inputs)
    actual = traced.rollout_losses(*inputs)
    torch.testing.assert_close(eager, actual)
    expected = torch.autograd.grad(eager[0] + eager[1], tuple(model.parameters()))
    gradients = torch.autograd.grad(actual[0] + actual[1], tuple(model.parameters()))
    torch.testing.assert_close(expected, gradients, atol=1e-5, rtol=1e-5)


def test_heldout_contrast_and_receipt() -> None:
    receipt = json.loads(RECEIPT.read_text())
    held = json.loads(SUMMARY.read_text())
    pin = score_frozen.digest(MANIFEST)
    assert pin == MANIFEST.with_suffix(".sha256").read_text().split()[0]
    assert pin == receipt["approved_sha256"] == held["freeze"]
    frozen = json.loads(MANIFEST.read_text())
    assert frozen["environment"]["package"] == "0.1.1"
    hashes = code_hashes()
    if br.__version__ != "0.1.1":
        hashes["package"] = PACKAGE_RELEASES["0.1.1"]
    assert frozen["code"] == hashes
    assert min(held["competence"]) >= CFG["competence_floor"]
    report = held["report"]
    assert report["in_task_counts"] == [1000] * 8
    grid = report["part_a"]
    assert set(grid) == {name(*cell) for cell in cells()}
    assert difference(grid) == report["primary"]
    assert held["validation_selected"] == grid[name(1024, 256, False)]["dual_4"]
    with pytest.raises(RuntimeError, match="already"):
        score_frozen.verify(pin)
