from typing import get_args

import pytest
import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    ConditioningMode,
    DualStateWeightRefiner,
    RefinementBlock,
    RefinerConfig,
    WeightAtomEncoder,
    gradient_parity_error,
    match_parameter_count,
    rematerialized_anytime_loss,
)
from torch import Tensor


def random_block() -> RefinementBlock:
    return RefinementBlock(torch.randn(4, 3), torch.randn(3, 4), torch.randn(()))


def test_cached_states_and_truncations() -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    blocks = [random_block() for _ in range(8)]
    x = torch.randn(5, 3)
    predictions, states = stream.forward_prefixes(x, blocks, return_states=True)
    h = stream.initial_state(x)
    for k, block in enumerate(blocks, 1):
        h = stream.forward_step_from_state(h, block)
        assert torch.equal(states[k], h)
        assert torch.equal(predictions[k], stream.predict(h))
    subset = stream.forward_prefixes(x, blocks, [2, 5])
    assert list(subset) == [2, 5]
    assert torch.equal(subset[5], predictions[5])
    with pytest.raises(ValueError):
        stream.forward_prefixes(x, blocks, [9])


def test_weight_tied_fixed_point() -> None:
    refiner = DualStateWeightRefiner(RefinerConfig(6, 4, 2, depth_mode="weight_tied"))
    stream = AnytimeResidualStream(3, 4, 2)
    x = torch.randn(3, 3)
    first = random_block()
    h = stream.forward_step_from_state(stream.initial_state(x), first)
    target = stream.predict(h)
    block = refiner.forward(target, torch.zeros_like(target), [first], h)
    assert block.alpha.item() == 0
    assert torch.equal(h, stream.forward_step_from_state(h, block))
    assert torch.equal(target, stream.forward(x, [first, block]))


def test_autonomous_scale_normalization() -> None:
    refiner = DualStateWeightRefiner(
        RefinerConfig(
            6, 4, 2, conditioning_mode="residual_only", depth_mode="weight_tied"
        )
    )
    z, delta = torch.randn(2, 6)
    left = refiner.forward(z, delta, [])
    right = refiner.forward(z, 2 * delta, [random_block()])
    assert torch.equal(left.read, right.read)
    assert torch.equal(left.write, right.write)
    assert torch.equal(2 * left.alpha, right.alpha)


def test_rank_equivariance_and_invariant_pooling() -> None:
    encoder = WeightAtomEncoder(4, 7)
    block = random_block()
    order = [2, 0, 1]
    changed = RefinementBlock(block.write[:, order], block.read[order], block.alpha)
    assert torch.equal(
        encoder.atom_features(block)[order], encoder.atom_features(changed)
    )
    torch.testing.assert_close(encoder.forward(block), encoder.forward(changed))


def test_paired_sign_flip() -> None:
    encoder = WeightAtomEncoder(4, 7)
    block = random_block()
    signs = torch.tensor([-1, 1, -1])
    flipped = RefinementBlock(
        block.write * signs, block.read * signs[:, None], block.alpha
    )
    assert torch.equal(encoder.forward(block), encoder.forward(flipped))
    stream = AnytimeResidualStream(3, 4, 2)
    x = torch.randn(3, 3)
    assert torch.equal(stream.forward(x, [block]), stream.forward(x, [flipped]))


def test_checkpointed_gradients_include_weight_emission() -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    x, y = torch.randn(5, 3), torch.randn(5, 2)
    factors = torch.randn(4, 4, 2, requires_grad=True)

    def emit(index: int, h: Tensor) -> RefinementBlock:
        pair = factors[index]
        return RefinementBlock(pair, pair.T, h.mean().tanh())

    def loss(enabled: bool) -> Tensor:
        return rematerialized_anytime_loss(
            stream, x, y, emit, depth=4, checkpointed=enabled
        )

    assert gradient_parity_error(loss, [*stream.parameters(), factors]) <= 1e-6


def test_prebuilt_loss_matches_every_prefix() -> None:
    stream = AnytimeResidualStream(3, 4, 2)
    blocks = [random_block() for _ in range(3)]
    x, y = torch.randn(5, 3), torch.randn(5, 2)
    prefixes = stream.forward_prefixes(x, blocks)
    expected = torch.stack([(p - y).square().mean() for p in prefixes.values()]).mean()
    torch.testing.assert_close(
        rematerialized_anytime_loss(stream, x, y, blocks), expected
    )


def test_matched_controls() -> None:
    counts = set()
    for mode in get_args(ConditioningMode):
        refiner = DualStateWeightRefiner(
            RefinerConfig(6, 4, 2, depth=5, conditioning_mode=mode)
        )
        control = match_parameter_count(refiner)
        for model in (refiner, control):
            counts.add(sum(p.numel() for p in model.parameters()))
        blocks = control.forward(torch.randn(6))
        assert len(blocks) == 5 and not torch.equal(blocks[0].read, blocks[1].read)
        loss = torch.stack(
            [b.read.sum() + b.write.sum() + b.alpha for b in blocks]
        ).sum()
        gradients = torch.autograd.grad(loss, tuple(control.parameters()))
        assert all(g.isfinite().all() for g in gradients)
    assert len(counts) == 1


@pytest.mark.parametrize("mode", get_args(ConditioningMode))
def test_depth_two_sign_recovery(mode: ConditioningMode) -> None:
    """Fit the second write by least squares with a fixed read and gate.

    The first block moves the second coordinate by an unknown signed amount
    on the first basis vector. The second basis vector is the only probe.
    """
    model = DualStateWeightRefiner(
        RefinerConfig(2, 2, 1, conditioning_mode=mode)
    ).double()
    stream = AnytimeResidualStream(2, 2, 2).double()
    identity = torch.eye(2, dtype=torch.double)
    read, probe = identity[:1], identity[1:]
    with torch.no_grad():
        for layer in (stream.encoder, stream.head):
            layer.weight.copy_(identity)
            layer.bias.zero_()
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[2] = 1.0
        model.output.bias[4] = torch.atanh(torch.tensor(0.5, dtype=torch.double))
    first = [
        RefinementBlock(sign * probe.T, read, identity.new_ones(())) for sign in (-1, 1)
    ]
    target = stream.predict(probe)

    def decode(block: RefinementBlock) -> RefinementBlock:
        anchor = stream.forward_step_from_state(probe, block)
        assert torch.equal(anchor, probe)
        return model.forward(target, target - stream.predict(anchor), [block], anchor)

    # With fixed reads and gates the final hidden coordinate is affine in
    # one output row. Its Jacobian gives the exact two-example design matrix.
    def error(block: RefinementBlock) -> Tensor:
        h = stream.forward_step_from_state(read, block)
        return stream.forward_step_from_state(h, decode(block))[0, 1]

    offsets = torch.stack([error(b) for b in first])
    design = torch.stack(
        [
            torch.autograd.grad(e, model.output.weight, retain_graph=True)[0][1]
            for e in offsets
        ]
    )
    with torch.no_grad():
        model.output.weight[1].copy_(-torch.linalg.pinv(design) @ offsets)
        losses = torch.stack(
            [
                (stream.forward(-read, [b, decode(b)]) - stream.predict(-read))
                .square()
                .mean()
                for b in first
            ]
        )
        if mode in ("weight_only", "dual_state"):
            assert float(losses.max()) < 1e-12
        else:
            assert float(losses.mean()) > 0.1


def test_atom_sensitivity_to_gate_and_function_changes() -> None:
    encoder = WeightAtomEncoder(4, 7)
    stream = AnytimeResidualStream(3, 4, 2)
    x, block = torch.randn(3, 3), random_block()
    for changed in (
        RefinementBlock(block.write, block.read, block.alpha + 1),
        RefinementBlock(-block.write, block.read, block.alpha),
        RefinementBlock(block.write, 2 * block.read, block.alpha),
    ):
        assert not torch.equal(stream.forward(x, [block]), stream.forward(x, [changed]))
        assert not torch.equal(encoder.forward(block), encoder.forward(changed))
