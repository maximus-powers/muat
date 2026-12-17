from dataclasses import replace

import pytest
import torch
from behavioral_algebra.base_family_headroom import BaseFamilySuperpositionHeadroom


def test_spectrum_nullity_and_veto() -> None:
    measure = BaseFamilySuperpositionHeadroom.measure
    result = measure(
        "Qwen2.5",
        parameters=2_000_000_000,
        features=6,
        protected_keys=torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        activations=torch.tensor(
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
        ),
        residual_before=5.0,
        residual_after=2.0,
        veto_clean=True,
    )
    assert result.nullity == 2
    assert result.spectral_headroom == pytest.approx(1 / 3)
    assert result.effective_load == pytest.approx(3.0)
    assert result.gain_per_billion == 1.5
    veto = measure(
        "Gemma-2",
        parameters=1_000_000_000,
        features=8,
        protected_keys=torch.eye(2),
        activations=torch.eye(2),
        residual_before=10.0,
        residual_after=0.0,
        veto_clean=False,
    )
    assert veto.gain_per_billion is None
    other = replace(result, family="Llama-3.1", nullity=1)
    assert BaseFamilySuperpositionHeadroom.select([veto, other, result]) == result
    with pytest.raises(ValueError):
        BaseFamilySuperpositionHeadroom.select([veto])
    with pytest.raises(ValueError):
        measure(
            "Mistral",
            parameters=10,
            features=1,
            protected_keys=torch.eye(3),
            activations=torch.ones(4, 3),
            residual_before=0.0,
            residual_after=0.0,
            veto_clean=True,
        )
