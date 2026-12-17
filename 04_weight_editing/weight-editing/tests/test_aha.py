import pytest
import torch
from weight_editing.aha import loop_onset, rank_one_patch, retry_stats, rewind_margin


def test_detector_reports_window_end_and_slice_starts():
    lead = list(range(80))
    block = list(range(100, 116))
    ids = lead + block * 40
    end = loop_onset(ids)
    assert end == 111
    assert ids[: end - rewind_margin()] == lead + block + block[:7]
    assert ids[: end - rewind_margin(window_start=True)] == lead + block


def test_detector_requires_a_sustained_tail():
    assert loop_onset([1] * 527) is None
    assert loop_onset([1] * 528) == 16
    assert loop_onset([1] * 600 + list(range(1000))) is None


def test_matched_pair_can_have_no_natural_stops():
    stats = retry_stats([[1] * 600, list(range(600))], budget=600)
    assert stats.matched and stats.loops == 1 and stats.stops == 0
    stats = retry_stats([[1, 2, 3]], budget=600)
    assert not stats.matched and stats.stops == 1
    with pytest.raises(ValueError):
        retry_stats([[1, 2]], budget=1)


def test_patch_preserves_other_columns_and_the_source():
    w = torch.ones(2, 3, dtype=torch.bfloat16)
    u = torch.tensor([1.0, -1.0])
    v = torch.tensor([0.0, 2.0, 0.0])
    result = rank_one_patch(w, u, v)
    assert result.dtype == w.dtype
    assert result.tolist() == [[1, 3, 1], [1, -1, 1]]
    assert torch.all(w == 1)
    with pytest.raises(ValueError):
        rank_one_patch(w, v, u)
    with pytest.raises(ValueError):
        rank_one_patch(w, u, v * float("nan"))
