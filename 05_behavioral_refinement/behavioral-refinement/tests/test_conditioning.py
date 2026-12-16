from typing import get_args

import pytest
import torch
from behavioral_refinement import (
    ConditioningMode,
    DualStateWeightRefiner,
    RefinementBlock,
    RefinerConfig,
)


@pytest.mark.parametrize("mode", get_args(ConditioningMode))
def test_information_available_to_each_mask(mode: ConditioningMode) -> None:
    refiner = DualStateWeightRefiner(RefinerConfig(6, 4, 2, conditioning_mode=mode))
    z, delta = torch.randn(2, 6)
    anchors = torch.randn(3, 4)
    first = RefinementBlock(torch.randn(4, 2), torch.randn(2, 4), torch.randn(()))
    second = RefinementBlock(-first.write, first.read, first.alpha)
    original = refiner.forward(z, delta, [first], anchors)
    changed_weight = refiner.forward(z, delta, [second], anchors)
    changed_delta = refiner.forward(z, -delta, [first], anchors)
    changed_context = refiner.forward(z, delta, [first], -anchors)
    assert torch.equal(original.read, changed_weight.read) == (
        mode in ("open_loop", "residual_only")
    )
    assert torch.equal(original.read, changed_delta.read) == (
        mode in ("open_loop", "weight_only")
    )
    assert torch.equal(original.read, changed_context.read) == (mode != "dual_state")


def test_prefix_position_is_available_to_indexed_decoder() -> None:
    refiner = DualStateWeightRefiner(
        RefinerConfig(6, 4, 2, conditioning_mode="open_loop")
    )
    z = torch.randn(6)
    step = refiner.forward(z, z, [])
    assert not torch.equal(step.read, refiner.forward(z, z, [step]).read)
