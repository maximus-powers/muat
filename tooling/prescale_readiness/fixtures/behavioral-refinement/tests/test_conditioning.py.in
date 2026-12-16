from typing import get_args

import pytest
import torch
from behavioral_refinement import (
    ConditioningMode,
    DualStateWeightRefiner,
    RefinementBlock,
    RefinerConfig,
    active_parameter_count,
    allocated_parameter_count,
    match_parameter_count,
)


@pytest.mark.parametrize("anchors_enabled", [False, True])
@pytest.mark.parametrize("mode", get_args(ConditioningMode))
def test_information_available_to_each_mask(
    mode: ConditioningMode, anchors_enabled: bool
) -> None:
    refiner = DualStateWeightRefiner(
        RefinerConfig(
            6, 4, 2, conditioning_mode=mode, use_anchor_context=anchors_enabled
        )
    )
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
    assert torch.equal(original.read, changed_context.read) == (not anchors_enabled)
    if not anchors_enabled:
        assert torch.equal(original.read, refiner.forward(z, delta, [first]).read)

    state = refiner.initial_weight_state(z)
    assert state.shape == (refiner.config.hidden_dim,) and not state.any()
    cached = refiner.propose_from_state(
        z, delta, refiner.advance_weight_state(state, first), 1, anchors
    ).select(0)
    assert torch.equal(original.read, cached.read)

    control = match_parameter_count(refiner)
    allocated = allocated_parameter_count(refiner)
    assert (
        allocated
        == allocated_parameter_count(control)
        == active_parameter_count(control)
    )
    loss = original.read.sum() + original.write.sum() + original.alpha
    torch.autograd.backward(loss)
    # The disabled inputs have zero columns even when the combiner has a gradient.
    used = sum(
        p.grad.count_nonzero().item()
        for p in refiner.parameters()
        if p.grad is not None
    )
    assert active_parameter_count(refiner) == used
    assert (used == allocated) == (anchors_enabled and mode == "dual_state")


def test_prefix_position_is_available_to_indexed_decoder() -> None:
    refiner = DualStateWeightRefiner(
        RefinerConfig(6, 4, 2, conditioning_mode="open_loop")
    )
    z = torch.randn(6)
    step = refiner.forward(z, z, [])
    assert not torch.equal(step.read, refiner.forward(z, z, [step]).read)


def test_anchor_validation_and_boolean_flags() -> None:
    model = DualStateWeightRefiner(RefinerConfig(6, 4, 2, use_anchor_context=True))
    z = torch.randn(6)
    for anchors in (None, torch.empty(0, 4), torch.empty(4), torch.empty(2, 3)):
        with pytest.raises(ValueError, match="anchor"):
            model.forward(z, z, [], anchors)
    for field in ("use_anchor_context", "scale_by_residual_norm"):
        with pytest.raises(ValueError, match="boolean"):
            RefinerConfig(6, 4, 2, **{field: 1})  # type: ignore[arg-type]


def test_position_only_tying_preserves_raw_delta_and_unscaled_gate() -> None:
    model = DualStateWeightRefiner(
        RefinerConfig(
            6,
            4,
            2,
            conditioning_mode="residual_only",
            depth_mode="weight_tied",
            scale_by_residual_norm=False,
        )
    )
    z, delta = torch.randn(2, 6)
    first = model.forward(z, delta, [])
    assert torch.equal(first.read, model.forward(z, delta, [first]).read)
    assert not torch.equal(first.read, model.forward(z, 2 * delta, []).read)
    assert model.forward(z, torch.zeros_like(z), []).alpha != 0

    indexed = DualStateWeightRefiner(
        RefinerConfig(6, 4, 2, scale_by_residual_norm=True)
    )
    assert indexed.forward(z, torch.zeros_like(z), []).alpha == 0
