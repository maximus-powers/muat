"""Probe conditioning, balanced channel gauges and activation pullback loss."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def balance_pair(source, target):
    """Equalize the two norms of each homogeneous hidden channel."""
    n = len(source.weight)
    incoming = source.weight.reshape(n, -1)
    if source.bias is not None:
        incoming = torch.cat([incoming, source.bias[:, None]], dim=1)
    outgoing = target.weight.view(target.weight.shape[0], n, -1)
    left = incoming.norm(dim=1)
    right = outgoing.transpose(0, 1).reshape(n, -1).norm(dim=1)
    scale = torch.where((left > 0) & (right > 0), (right / left).sqrt(), 1.0)
    source.weight.view(n, -1).mul_(scale[:, None])
    if source.bias is not None:
        source.bias.mul_(scale)
    outgoing.div_(scale[None, :, None])


def canonicalize(model):
    """Balance ReLU paths and only the internal BN → ReLU → conv in skips."""
    if hasattr(model, "module_list"):
        layers = model.module_list
        for i, j in ((0, 4), (4, 8), (8, 13), (13, 16)):
            if any(isinstance(m, (nn.ReLU, nn.LeakyReLU)) for m in layers[i + 1 : j]):
                balance_pair(layers[i], layers[j])
    else:
        for block in model.modules():
            if hasattr(block, "conv2") and hasattr(block, "bn1"):
                balance_pair(block.bn1, block.conv2)
    return model


@torch.no_grad()
def sense(model, images, covariance=False, *, penultimate=None):
    """Retain small factors X for Σ = XᵀX / n rather than dense Grams."""
    factors, handles = {}, []
    modules = dict(model.named_modules())

    def capture(layer, args):
        x = args[0] if penultimate is not None else args[0][:8]
        if penultimate is not None and layer is model.fc:
            penultimate.append(x.detach().cpu())
        if isinstance(layer, nn.Conv2d):
            x = F.unfold(
                x, layer.kernel_size, layer.dilation, layer.padding, layer.stride
            ).transpose(1, 2)
        x = x.reshape(-1, x.shape[-1])
        idx = torch.linspace(0, len(x) - 1, min(len(x), 32)).long()
        x = x[idx].cpu()
        if layer.bias is not None:
            x = F.pad(x, (0, 1), value=1)
        factors[layer] = x

    if penultimate is not None and not covariance:
        raise ValueError("Penultimate features require activation capture")
    if covariance:
        for layer in modules.values():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                handles.append(layer.register_forward_pre_hook(capture))
    try:
        logits = model.eval()(images).cpu()
    finally:
        for handle in handles:
            handle.remove()
    keys = [
        k
        for k in model.state_dict()
        if k.endswith(("weight", "running_mean", "running_var"))
    ]
    by_layer = {
        i: factors[modules[k.removesuffix(".weight")]]
        for i, k in enumerate(keys)
        if k.endswith(".weight") and modules[k.removesuffix(".weight")] in factors
    }
    return logits, by_layer


def project(logits, width, key=32):
    x = logits.flatten(1)
    basis = torch.randn(x.size(1), width, generator=torch.Generator().manual_seed(key))
    return torch.tanh(F.normalize(x, dim=1) @ basis)


@contextmanager
def condition(module, code):
    """Inject a fixed code at the actual encoder bottleneck, before both heads."""
    if code is None:
        yield
        return

    def fuse(layer, inputs, z):
        offsets = code.to(z)
        if len(offsets) == 1:
            offsets = offsets.expand(z.size(0), -1)
        if offsets.shape != (z.size(0), z.size(-1)):
            raise ValueError("Expected one code or one per encoder input")
        return z + offsets[:, None, :]

    handle = module.model.encoder_comp.register_forward_hook(fuse)
    try:
        yield
    finally:
        handle.remove()


def pullback(delta, inputs):
    """Compute tr(ΔW Σ ΔWᵀ) after joining chunks belonging to one output."""
    if delta.size(-1) != inputs.size(-1):
        raise ValueError("The entire input vector is required")
    return (delta @ inputs.T).square().sum() / len(inputs)


def window_loss(delta, positions, factors, scales, starts):
    """Include complete rows only. Boundary fragments retain the masked MSE."""
    terms = []
    width = delta.size(-1)
    for error, start, mapping in zip(delta, starts, factors, strict=True):
        end = start + len(error)
        window = positions[start:end]
        for layer in window[:, 1].unique().tolist():
            if layer not in mapping:
                continue
            x = mapping[layer]
            chunks = (x.size(1) + width - 1) // width
            offsets = torch.where(window[:, 1] == layer)[0]
            first = int(offsets[0])
            # The channel index repeats once per chunk. Skip a cut first row.
            if (
                start
                and first == 0
                and torch.equal(positions[start - 1, 1:], window[0, 1:])
            ):
                same_row = (window[:, 2] == window[0, 2]) & (window[:, 1] == layer)
                first = int(same_row.sum())
            rows = (int(offsets[-1]) + 1 - first) // chunks
            if rows:
                dw = error[first : first + rows * chunks].reshape(rows, -1)
                dw = dw[:, : x.size(1)].float() * scales[layer]
                terms.append(pullback(dw, x.to(dw)) / rows)
    return torch.stack(terms).mean() if terms else delta.sum() * 0


@contextmanager
def reconstruction(module, penalty, *, clean_target=None):
    if penalty is None:
        yield
        return

    def augment(layer, args, kwargs, losses):
        # Only the second view is in the canonical activation coordinates.
        target = kwargs["t"].chunk(2)[1] if clean_target is None else clean_target
        delta = kwargs["y"].chunk(2)[1] - target
        with torch.autocast(device_type=delta.device.type, enabled=False):
            losses["loss/loss"] = losses["loss/loss"] + penalty(delta.float())

    handle = module.criterion.register_forward_hook(augment, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
