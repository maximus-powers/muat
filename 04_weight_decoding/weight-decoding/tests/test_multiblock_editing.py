import pytest
import torch
from weight_editing.loeo_attribution import attribute
from weight_editing.multiblock_allocator import (
    allocate,
    calibrate,
    sequential,
    solve,
)
from weight_editing.nullspace_merge import merge, ties


def test_energy_excludes_protected_directions_and_orders_by_both_scores():
    x, y, z = torch.eye(3).split(1)
    blocks = {
        0: calibrate(x.T, (10 * x + y).T, 0),
        1: calibrate(x.T, (2 * z).T, 0),
        2: calibrate(torch.cat([x, y]).T, (2 * z).T, 0),
    }
    assert blocks[0].energy == 1
    assert blocks[1].slack == 2
    assert allocate(blocks, 2) == [1, 2]
    assert allocate(blocks, 1) == [1]
    with pytest.raises(ValueError):
        allocate(blocks, 4)


def test_woodbury_and_remaining_residual():
    a, k = torch.eye(2).split(1)
    block = calibrate(a.T, k.T, 0)
    target = torch.tensor([[4.0]])
    edits = sequential([block, block], [k.T, k.T], target, 1)
    torch.testing.assert_close(edits[0], torch.tensor([[0.0, 2.0]]))
    torch.testing.assert_close(edits[1], torch.tensor([[0.0, 1.0]]))
    assert (edits[0] @ a.T).item() == 0
    with pytest.raises(ValueError):
        solve(block, k.T, target, 0)


def test_dense_solution_and_relative_cutoff():
    torch.manual_seed(13)
    keys = torch.randn(5, 3, dtype=torch.double)
    anchors = torch.eye(5, dtype=torch.double)[:, :2]
    anchors[:, 1] *= 0.01
    block = calibrate(anchors, keys, 0.001)
    assert block.slack == 4
    target = torch.randn(2, 3, dtype=torch.double)
    delta = solve(block, keys, target, 0.5)
    projected = keys.clone()
    projected[0] = 0
    cov = projected @ projected.T + 0.5 * torch.eye(5)
    torch.testing.assert_close(delta @ cov, target @ projected.T)


def test_remove_one_refits_and_excludes_diagonal_and_shared_flips():
    def evaluate(ids):
        return {
            (0, 1): ([True, True], [10.0, 8.0]),
            (1,): ([False, True], [0.0, 7.0]),
            (0,): ([True, True], [13.0, 5.0]),
        }[ids]

    result = attribute(2, evaluate)
    assert result.batch_flip_rate == 1
    assert result.loeo_causal_flip_rate == 0.5
    assert result.cross_edit_interference == 2
    assert result.causal == (True, False)


def test_reciprocal_protection_and_ties_sign_vote():
    a, b = torch.eye(2).split(1)
    base = torch.tensor([[10.0, 20.0]])
    left = torch.tensor([[1.0, 4.0]])
    right = torch.tensor([[-3.0, 2.0]])
    edited = merge(base, left, right, a.T, b.T, 1e-6)
    torch.testing.assert_close(edited, torch.tensor([[11.0, 22.0]]))
    torch.testing.assert_close(ties(left, right, 1), torch.tensor([[-3.0, 3.0]]))
    torch.testing.assert_close(ties(left, right, 0.5), torch.tensor([[-3.0, 4.0]]))


def test_singleton_removal_evaluates_clean_origin_and_has_no_other_targets():
    def evaluate(ids):
        return [bool(ids)], [1.0 if ids else -2.0]

    result = attribute(1, evaluate)
    assert result.loeo_causal_flip_rate == 1.0
    assert result.cross_edit_interference == 0.0
    with pytest.raises(ValueError):
        attribute(2, evaluate)


def test_full_anchor_rank_and_duplicate_columns():
    x = torch.eye(2, dtype=torch.double)
    block = calibrate(torch.cat((x, x), 1), x, 0)
    assert block.slack == 0
    torch.testing.assert_close(
        solve(block, x, x, 0.01), torch.zeros_like(x), atol=1e-10, rtol=0
    )
