import numpy as np
import pytest
import torch
from design import SEEN, UNSEEN
from evaluate import Evaluation, metrics, prediction_errors, verify_predictions


def test_interior_denies_frontier_and_nonprimary_panels(tmp_path):
    ev = Evaluation.__new__(Evaluation)
    ev.interior = True
    for args in [
        ("cell20", "unseen", SEEN[0]),
        ("cell00", "fresh", SEEN[0]),
        ("cell00", "unseen", UNSEEN),
        ("arm1-rate1", "unseen", SEEN[0]),
    ]:
        with pytest.raises(ValueError, match="restricted"):
            ev.run(*args)
    with pytest.raises(RuntimeError, match="digest"):
        verify_predictions(tmp_path, "seal", None)


def test_disagreement_and_scaling_summary():
    a = torch.tensor([[[3.0, 1.0], [0.0, 2.0]]])
    y = torch.tensor([[0, 1]])
    match = metrics(a, a, a, y)[0]
    assert match["kl"] == 0 and match["agreement_on_disagreements"] is None
    different = metrics(a, -a, a, y)[0]
    assert (
        different["agreement_on_disagreements"] == 1 and different["disagreements"] == 2
    )
    assert prediction_errors([{"mean_kl": 1}, {"mean_kl": 3}], np.array([2, 2])) == {
        "mae": 1,
        "rmse": 1,
    }
