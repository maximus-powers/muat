"""Collect all unpadded token moments independently of validation and test."""

import torch
from hill_protocol import windows
from weight_editing.context_damped_multiblock import DampedMetric
from weight_editing.multiblock_allocator import Block


def moments(lm, layers: list[int]) -> tuple[dict, int]:
    corpus = windows()
    sums = {
        i: torch.zeros((lm.layers[i].in_features,) * 2, dtype=torch.double)
        for i in layers
    }
    count = 0

    def collect(i):
        def capture(module, args, output):
            x = args[0][valid].double()
            sums[i].addmm_(x.T, x)

        return capture

    with lm.hooks({i: collect(i) for i in layers}):
        for offset in range(0, len(corpus), 32):
            ids, mask, _ = lm.batch(corpus[offset : offset + 32])
            valid = mask.bool()
            count += int(valid.sum())
            lm.hidden(ids, mask)
    assert count > 4 * max(c.size(0) for c in sums.values())
    return {i: c / count for i, c in sums.items()}, count


def calibrations(cov: dict, dev: dict, fixed: dict, beta: float | None) -> dict:
    result = {}
    for i, c in cov.items():
        k = dev[i].double()
        if beta is None:
            values, basis = torch.linalg.eigh(c)
            active = basis[:, values > fixed["cutoff"] * values[-1]]
            # With no slack the exact null projector is zero.
            if active.size(1) == c.size(0):
                active = torch.eye(c.size(0), dtype=c.dtype)
            metric = Block(active, 0)
            energy = metric.project(k).square().sum()
        else:
            metric = DampedMetric.from_moment(c, beta)
            energy = (k * metric.apply(k)).sum()
        result[i] = metric, fixed["ridge"] * max(energy.item() / k.size(1), 1e-10)
    return result
