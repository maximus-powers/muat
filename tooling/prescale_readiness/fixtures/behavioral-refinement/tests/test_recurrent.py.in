from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    DualStateWeightRefiner,
    RefinerConfig,
    gradient_parity_error,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)
from torch import Tensor


@pytest.mark.parametrize("anchors", [False, True])
def test_emissions_are_identical_under_fit_replacement(anchors: bool) -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    refiner = DualStateWeightRefiner(
        RefinerConfig(6, 4, 2, use_anchor_context=anchors, depth=4)
    )
    probes, z = torch.randn(3, 3), torch.randn(3, 2)
    expected = rollout_refiner_blocks(stream, refiner, probes, z)
    assert len(expected) == 4
    for n in (5, 7):
        x, y = torch.randn(n, 3), torch.randn(n, 2)
        with patch.object(
            refiner, "advance_weight_state", wraps=refiner.advance_weight_state
        ) as advance:
            loss = rematerialized_refiner_anytime_loss(stream, refiner, probes, z, x, y)
        assert advance.call_count == len(expected)
        for call, block in zip(advance.call_args_list, expected, strict=True):
            emitted = call.args[1]
            assert torch.equal(emitted.read, block.read)
            assert torch.equal(emitted.write, block.write)
            assert torch.equal(emitted.alpha, block.alpha)
        predictions = stream.forward_prefixes(x, expected)
        torch.testing.assert_close(
            loss,
            torch.stack([(p - y).square().mean() for p in predictions.values()]).mean(),
        )


@pytest.mark.parametrize("anchors", [False, True])
def test_recurrent_gradient_and_adamw_parity(anchors: bool) -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    refiner = DualStateWeightRefiner(RefinerConfig(6, 4, 2, use_anchor_context=anchors))
    probes, z = torch.randn(3, 3), torch.randn(3, 2)
    x, y = torch.randn(5, 3), torch.randn(5, 2)

    def loss(checkpointed: bool) -> Tensor:
        return rematerialized_refiner_anytime_loss(
            stream, refiner, probes, z, x, y, checkpointed=checkpointed
        )

    params = [*stream.parameters(), *refiner.parameters()]
    assert gradient_parity_error(loss, params) <= 1e-6

    other_stream, other_refiner = deepcopy(stream), deepcopy(refiner)
    other_params = [*other_stream.parameters(), *other_refiner.parameters()]
    eager = torch.optim.AdamW(params)
    replay = torch.optim.AdamW(other_params)
    torch.autograd.backward(loss(False))
    torch.autograd.backward(
        rematerialized_refiner_anytime_loss(
            other_stream, other_refiner, probes, z, x, y
        )
    )
    assert other_refiner.atoms.projection.weight.grad is not None
    assert other_refiner.atoms.projection.weight.grad.abs().max() > 0
    eager.step()
    replay.step()
    for a, b in zip(params, other_params, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


def test_custom_prefix_loss_and_validation() -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    model = DualStateWeightRefiner(RefinerConfig(6, 4, 2))
    probes, z = torch.randn(3, 3), torch.randn(3, 2)
    x, y = torch.randn(5, 3), torch.randn(5, 2)
    blocks = rollout_refiner_blocks(stream, model, probes, z, depth=2)
    prefixes = stream.forward_prefixes(x, blocks)
    loss = rematerialized_refiner_anytime_loss(
        stream,
        model,
        probes,
        z,
        x,
        y,
        depth=2,
        loss_fn=lambda p, t: (p - t).abs().mean(),
    )
    torch.testing.assert_close(
        loss, torch.stack([(p - y).abs().mean() for p in prefixes.values()]).mean()
    )
    with pytest.raises(ValueError, match="overlap"):
        rematerialized_refiner_anytime_loss(
            stream, model, probes, z, torch.cat((x[:4], probes[1:2].clone())), y
        )
    for fit, target in ((x[:0], y[:0]), (x, y[:-1]), (x[:, :2], y), (x, y[:, :1])):
        with pytest.raises(ValueError):
            rematerialized_refiner_anytime_loss(stream, model, probes, z, fit, target)
    with pytest.raises(ValueError):
        rematerialized_refiner_anytime_loss(stream, model, probes, z, x, y, depth=0)
    with pytest.raises(ValueError):
        rollout_refiner_blocks(stream, model, probes[:0], z[:0])
    with pytest.raises(ValueError):
        rollout_refiner_blocks(stream, model, probes, z.flatten())
