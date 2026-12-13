import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class Projection(unittest.TestCase):
    def test_hard_projector_annihilates_protected_direction(self):
        import torch
        from weight_editing.projection import leakage, project

        cov = torch.diag(torch.tensor([0.0, 3.0]))
        matrix, rank = project(cov, 0.02)
        self.assertEqual(rank, 1)
        torch.testing.assert_close(matrix, torch.diag(torch.tensor([1.0, 0.0])))
        self.assertEqual(leakage(matrix, cov), 0)
