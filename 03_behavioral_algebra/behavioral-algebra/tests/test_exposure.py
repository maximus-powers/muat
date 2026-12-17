import pytest
from behavioral_algebra.exposure import MinKGate


def test_lower_tail_and_strict_paired_cutoffs() -> None:
    gate = MinKGate()
    assert gate.quarantine([-1.0] * 5, [-4.0] * 5)
    assert not gate.quarantine([-2.0] + [-0.1] * 4, [-5.0] * 5)
    assert not gate.quarantine([-1.0] * 5, [-3.0] * 5)
    assert not gate.quarantine([-1.0] * 5, [-1.0] * 5)
    with pytest.raises(ValueError):
        gate.quarantine([float("nan")], [-4.0])
    with pytest.raises(ValueError):
        MinKGate(percent=0)
