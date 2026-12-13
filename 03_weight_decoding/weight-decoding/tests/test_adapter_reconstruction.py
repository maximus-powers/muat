import torch

from weight_decoding.regression import ridge_dual


def test_weighted_ridge_matches_diagonal_solution():
    z = torch.eye(2, dtype=torch.float64)
    weights = torch.tensor([1.0, 3.0], dtype=z.dtype)
    torch.testing.assert_close(
        ridge_dual(z, 1.0, weights), torch.diag(weights / (weights + 1))
    )
