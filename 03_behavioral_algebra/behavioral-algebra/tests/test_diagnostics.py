import pytest
import torch
from behavioral_algebra import (
    build_hashed_split_spec,
    summarize_target_vs_weight_realization,
    verify_valid_alphabet_competence,
)


def test_split_hash_detects_relabelled_rows() -> None:
    rows = torch.arange(4).reshape(4, 1, 1)
    spec = build_hashed_split_spec([0], [1], [2], [3], *rows)
    assert spec.hashes is not None and len(set(spec.hashes)) == 4
    with pytest.raises(ValueError, match="Duplicate"):
        build_hashed_split_spec([0], [1], [2], [3], rows[0], rows[1], rows[2], rows[0])


def test_chance_gate_is_independent_of_baseline() -> None:
    with pytest.raises(ValueError, match="competence"):
        verify_valid_alphabet_competence(
            torch.tensor([[0.8]]), torch.ones(1), [2], competence_margin=0.1
        )


def test_target_gain_can_be_lost_during_realization() -> None:
    result = summarize_target_vs_weight_realization(4, 2, [3, 5])
    assert result.target_gain == 2
    assert result.realization_gap == 3
    assert result.best_prefix_index == 1
