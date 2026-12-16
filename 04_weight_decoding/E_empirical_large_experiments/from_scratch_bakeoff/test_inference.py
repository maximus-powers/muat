import numpy as np
import pytest
from design import FRONTIER, INTERIOR
from inference import assignment, paired, surface


def test_strict_ties_and_unit_of_inference():
    assert paired(np.zeros(8))["two_sided_p"] == 1
    assert paired(np.ones(8))["two_sided_p"] == 2 / 256
    assert assignment(np.zeros((8, 8, 3)))["p"] == 1
    costs = np.tile((1 - np.eye(8))[:, :, None], (1, 1, 3))
    assert assignment(costs)["p"] == 1 / 40320
    with pytest.raises(ValueError):
        paired(np.ones((8, 3)))


def test_nnls_recovers_interior_law_without_frontier_access():
    def target(c, n):
        return 0.1 + 100 * c**-0.5 + 3 * n**-0.2

    result = surface([target(*v) for v in INTERIOR])
    assert result["alpha"] == 0.5 and result["beta"] == 0.2
    np.testing.assert_allclose(
        result["predicted_frontier"], [target(*v) for v in FRONTIER], atol=1e-11
    )
    with pytest.raises(ValueError):
        surface([1] * 28)
