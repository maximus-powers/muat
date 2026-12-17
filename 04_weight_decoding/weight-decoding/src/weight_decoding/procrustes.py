"""Probe-based gauge changes for affine-free RMSNorm and untied readout."""

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F

HEADS = 4


def norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def forward(w: Tensor, x: Tensor, trace: list[Tensor] | None = None) -> Tensor:
    b, n, t = x.shape
    d = w.size(-1)
    m = 256 // d
    emb = w[:, :m].flatten(1, 2)
    head = w[:, m + 1 : 2 * m + 1].flatten(1, 2)
    h = emb[torch.arange(b, device=x.device)[:, None, None], x] + w[:, m, None, :t]
    h = h.flatten(1, 2)
    if trace is not None:
        trace.append(h)
    for block in torch.split(w[:, 2 * m + 1 :], 13, dim=1):
        qkv = norm(h) @ block[:, :3].transpose(1, 2).flatten(2)
        q, k, v = (
            qkv.view(b * n, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = a.transpose(1, 2).reshape(b, n * t, d)
        h = h + out @ block[:, 3]
        gate, up = (norm(h) @ block[:, 4:10].transpose(1, 2).flatten(2)).chunk(
            2, dim=-1
        )
        act = F.silu(gate) * up
        h = h + act @ block[:, 10:].flatten(1, 2)
        if trace is not None:
            trace.extend([out, act, h])
    return (norm(h) @ head.transpose(1, 2)).view(b, n, t, 256)


def orthogonal(x: Tensor, y: Tensor) -> Tensor:
    u, _, vh = torch.linalg.svd(x.transpose(-1, -2) @ y)
    result: Tensor = u @ vh
    return result


def assignment(source: Tensor, target: Tensor) -> Tensor:
    def center(x: Tensor) -> Tensor:
        return F.normalize(x - x.mean(-1, keepdim=True))

    score = center(target) @ center(source).T
    return torch.tensor(
        linear_sum_assignment(-score.cpu().numpy())[1], device=source.device
    )


def residual(w: Tensor, q: Tensor) -> None:
    start = 512 // w.size(-1) + 1
    w[:start] = w[:start] @ q
    for block in torch.split(w[start:], 13):
        block[:3] = q.T @ block[:3]
        block[3] = block[3] @ q
        block[4:10] = q.T @ block[4:10]
        block[10:] = block[10:] @ q


def heads(block: Tensor, order: Tensor, rot: Tensor) -> None:
    d = block.size(-1)
    proj = block[:3].view(3, d, HEADS, -1)
    proj.copy_(proj[:, :, order])
    proj[2].copy_((proj[2].transpose(0, 1) @ rot).transpose(0, 1))
    out = block[3].view(HEADS, -1, d)
    out.copy_(rot.transpose(1, 2) @ out[order])


def neurons(block: Tensor, order: Tensor, scale: Tensor) -> None:
    d = block.size(-1)
    pair = (
        block[4:10].view(2, 3, d, d).transpose(1, 2).reshape(2, d, 3 * d)[:, :, order]
    )
    pair[1] *= scale
    block[4:10].copy_(pair.view(2, d, 3, d).transpose(1, 2).reshape(6, d, d))
    down = block[10:].view(-1, d)
    down.copy_(down[order] / scale[:, None])


def profiles(w: Tensor, probes: Tensor) -> list[Tensor]:
    trace: list[Tensor] = []
    forward(w[None], probes[None], trace)
    return [v.squeeze(0) for v in trace]


@torch.no_grad()
def pin(w: Tensor, ref: Tensor, probes: Tensor) -> Tensor:
    """Align packed byte Transformer blocks in residual, head and neuron order."""
    if (
        w.shape != ref.shape
        or w.ndim != 3
        or w.size(1) != w.size(2)
        or 256 % w.size(-1)
        or w.size(-1) % HEADS
        or (len(w) - 512 // w.size(-1) - 1) % 13
    ):
        raise ValueError("Invalid packed block shape")
    x = w.clone()
    d = w.size(-1)
    start = 512 // d + 1
    target = profiles(ref, probes)
    source = profiles(x, probes)
    residual(x, orthogonal(torch.cat(source[::3]), torch.cat(target[::3])))
    for i, block in enumerate(torch.split(x[start:], 13)):
        # Earlier head and neuron changes leave later residuals invariant.
        a, b = [
            s[1 + 3 * i].view(-1, HEADS, d // HEADS).transpose(0, 1)
            for s in (source, target)
        ]
        order = assignment(
            (a @ block[3].view(HEADS, -1, d)).flatten(1),
            (b @ ref[start + 13 * i + 3].view(HEADS, -1, d)).flatten(1),
        )
        heads(block, order, orthogonal(a[order], b))
        u, v = [s[2 + 3 * i].T for s in (source, target)]
        match = assignment(u, v)
        scale = v.norm(dim=1).clamp_min(1e-10) / u[match].norm(dim=1).clamp_min(1e-10)
        neurons(block, match, scale)
    return x
