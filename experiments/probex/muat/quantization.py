"""Weight-only round trips with FP32 inference and independent source weights."""

import torch
from torch import nn
from torch.nn.functional import pad

PRECISIONS = ("FP32", "BF16", "INT8", "NF4")
NF4 = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def round_trip(weight, precision):
    w = weight.float()
    if precision == "FP32":
        return w
    if precision == "BF16":
        return w.bfloat16().float()
    if precision == "INT8":
        rows = w.flatten(1)
        scale = rows.abs().amax(1, keepdim=True) / 127
        codes = (rows / scale.masked_fill(scale == 0, 1)).clamp(-127, 127)
        return (codes.round() * scale).reshape_as(w)
    if precision == "NF4":
        blocks = pad(w.flatten(), (0, -w.numel() % 64)).view(-1, 64)
        scale = blocks.abs().amax(1, keepdim=True)
        levels = w.new_tensor(NF4)
        boundaries = (levels[1:] + levels[:-1]) / 2
        indices = torch.bucketize(blocks / scale.masked_fill(scale == 0, 1), boundaries)
        return (levels[indices] * scale).flatten()[: w.numel()].reshape_as(w)
    raise ValueError(precision)


@torch.no_grad()
def set_precision(model, state, precision):
    """Always start from the verified native state, preserving biases and buffers."""
    model.load_state_dict(state, strict=True)
    if precision != "FP32":
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.copy_(round_trip(module.weight, precision))
