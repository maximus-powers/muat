from dataclasses import replace

import pytest
from behavioral_algebra.pareto import (
    NaturalStopMetrics,
    evaluate_natural_stop_rollouts,
    natural_stop_dual_veto,
    repetition,
)


def test_token_repetition() -> None:
    class Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert text == "word" and not add_special_tokens
            return [3] * 5

    assert repetition("a" * 50) == 0
    assert repetition("a . b ? a . b ?") == repetition([1, 2, 3, 4] * 2) == 0.2
    assert repetition("word", Tokenizer()) == 0.5


def test_first_eos() -> None:
    metrics = evaluate_natural_stop_rollouts(
        [[1, 2, 0] + [4] * 5] * 63 + [[1, 2]], eos_token_id=0
    )
    assert metrics.eos_rate == 63 / 64 and metrics.repetition_rate == 0
    assert metrics.forced_post_eos_repetition == 0.5
    with pytest.raises(ValueError):
        evaluate_natural_stop_rollouts([[1, 0]] * 63, eos_token_id=0)


def test_veto_boundaries() -> None:
    base = NaturalStopMetrics(100, 1, 0.0)

    def veto(
        cal: NaturalStopMetrics = base,
        held: NaturalStopMetrics = base,
        c: float = 1.005,
        h: float = 1.010,
    ) -> bool:
        return natural_stop_dual_veto(
            base_cal=base,
            base_heldout=base,
            candidate_cal=cal,
            candidate_heldout=held,
            cal_ppl_ratio=c,
            heldout_ppl_ratio=h,
        )

    assert not veto(held=replace(base, eos_rate=0.99, repetition_rate=0.005))
    assert veto(cal=replace(base, repetition_rate=0.00001))
    assert veto(held=replace(base, repetition_rate=0.0051))
    assert veto(held=replace(base, eos_rate=0.98))
    assert veto(c=1.00501) and veto(h=1.01001) and veto(h=float("nan"))
    assert veto(cal=replace(base, count=63))


@pytest.mark.parametrize("completed,expected", [(0, True), (31, True), (32, False)])
def test_absolute_eos_floor(completed: int, expected: bool) -> None:
    panel = evaluate_natural_stop_rollouts(
        [[1, 0]] * completed + [[1]] * (64 - completed), eos_token_id=0
    )
    good = NaturalStopMetrics(64, 1.0, 0.0)

    def veto(
        cal: NaturalStopMetrics, held: NaturalStopMetrics, floor: float = 0.5
    ) -> bool:
        return natural_stop_dual_veto(
            base_cal=cal,
            candidate_cal=cal,
            base_heldout=held,
            candidate_heldout=held,
            cal_ppl_ratio=1,
            heldout_ppl_ratio=1,
            min_eos_rate=floor,
        )

    assert veto(panel, panel) is expected
    assert veto(panel, good) is expected
    assert veto(good, panel) is expected
    assert veto(panel, panel, 0.51)
    for invalid in (float("nan"), 0, 1.01):
        with pytest.raises(ValueError):
            veto(good, good, invalid)
