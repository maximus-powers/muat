import numpy as np
import pytest
from behavioral_fingerprinting.precision import (
    Codec,
    Tokens,
    framed_profile,
    precision_twins,
    spectrum,
)


def test_healing_removes_common_prefix_score() -> None:
    codec = Codec(lambda x: (256, *x.encode()), lambda ids: bytes(ids[1:]).decode())

    def score(ids: Tokens, start: int) -> float:
        return -float(sum(ids[start:]))

    shared = "a long sentence about a café"
    completions = [" noir", " blanc"]
    assert framed_profile(codec, shared, completions, score) == framed_profile(
        codec, shared[:-1], ["é" + x for x in completions], score
    )
    with pytest.raises(ValueError):
        codec.prefix("no", "yes")
    with pytest.raises(ValueError):
        Codec(codec.encode, lambda ids: "").checked("é")


def test_rank_and_strict_retrieval() -> None:
    np.testing.assert_allclose(spectrum(np.eye(4)), [1, 1, 1])
    assert spectrum(np.ones((2, 4)))[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        spectrum(np.zeros((4, 2)))
    parents = np.array([[[0.0, 0.0]], [[1.0, -1.0]]])
    diagnostics = precision_twins(parents, parents / 2, ["a", "b"])
    assert diagnostics[0].hit and diagnostics[0].relative == 0
    assert not diagnostics[1].hit and diagnostics[1].relative == pytest.approx(0.5)
