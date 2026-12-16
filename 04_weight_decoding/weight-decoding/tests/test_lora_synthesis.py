import inspect

import pytest
import torch
from weight_decoding.lora_synthesis import (
    AdapterBank,
    Synthesizer,
    effective,
    gauge_witness,
    qv_delta,
)


def test_gl_invariance_of_scaled_operator_and_canonical_bank():
    torch.manual_seed(212)
    a = torch.randn(3, 5, dtype=torch.double)
    b = torch.randn(7, 3, dtype=torch.double)
    r = torch.randn(3, 3, dtype=torch.double) + 3 * torch.eye(3, dtype=torch.double)
    other = (torch.linalg.solve(r, a), b @ r)
    target = 2.5 * b @ a
    torch.testing.assert_close(effective((a, b), 7.5), target)
    torch.testing.assert_close(effective(other, 7.5), target)
    bank = AdapterBank([{"q": (a, b)}, {"q": other}], 7.5)
    torch.testing.assert_close(
        bank.operators(torch.tensor([0.25, 0.75], dtype=a.dtype))["q"], target
    )
    witness = gauge_witness()
    assert witness["output_error"] == 0 and witness["midpoint_error"] > 0


def test_interleaved_qv_leaves_keys_unchanged():
    q, v = torch.randn(2, 5, 12), torch.randn(2, 5, 12)
    delta = qv_delta(q, v, 3).reshape(2, 5, 3, 3, 4)
    torch.testing.assert_close(delta[:, :, :, 0].flatten(-2), q)
    torch.testing.assert_close(delta[:, :, :, 2].flatten(-2), v)
    assert not delta[:, :, :, 1].count_nonzero()


def test_test_time_interface_accepts_only_observations():
    assert list(inspect.signature(Synthesizer.forward).parameters) == [
        "self",
        "observation",
    ]
    with pytest.raises(ValueError):
        Synthesizer("bad", torch.randn(16, 4), 16, 8)
    with pytest.raises(ValueError):
        AdapterBank([], 8)
