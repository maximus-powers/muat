import torch

from weight_editing.projection import leakage, project


def test_hard_projector_annihilates_protected_direction():
    cov = torch.diag(torch.tensor([0.0, 3.0]))
    matrix, rank = project(cov, 0.02)
    assert rank == 1
    torch.testing.assert_close(matrix, torch.diag(torch.tensor([1.0, 0.0])))
    assert leakage(matrix, cov) == 0
