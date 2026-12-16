"""Exact block softmax with replayable, bounded-memory query training."""

from collections.abc import Callable, Iterable
from typing import Any, cast

import torch
from torch import Tensor, nn

Blocks = Iterable[tuple[Tensor, Tensor]]


def _reduce(query: Tensor, blocks: Blocks) -> tuple[Tensor, Tensor]:
    maximum = query.new_full((query.size(0), 1), -torch.inf)
    mass = torch.zeros_like(maximum)
    acc = None
    for k, v in blocks:
        if k.ndim != 2 or v.ndim != 2 or len(k) != len(v):
            raise ValueError("Expected aligned matrices")
        if not len(k):
            continue
        scores = (query @ k.T) * query.size(1) ** -0.5
        top = torch.maximum(maximum, scores.amax(1, keepdim=True))
        scale = (maximum - top).exp()
        p = (scores - top).exp()
        mass = scale * mass + p.sum(1, keepdim=True)
        values = p @ v
        acc = values if acc is None else scale * acc + values
        maximum = top
    if acc is None:
        raise ValueError("Empty probe bank")
    return acc / mass, maximum + mass.log()


class OnlineInducingCrossAttention(nn.Module):
    """Consume fixed K,V blocks once for inference. Replay for query gradients.

    Supply a deterministic factory to train queries. No block graph survives
    a step. Activations are bounded by block size and the inducing dimensions.
    """

    def __init__(self, width: int, tokens: int = 64) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(tokens, width))

    def forward(self, blocks: Blocks | Callable[[], Blocks]) -> Tensor:
        with torch.no_grad():
            out, norm = _reduce(self.query, blocks() if callable(blocks) else blocks)
        if not torch.is_grad_enabled() or not self.query.requires_grad:
            return out
        if not callable(blocks):
            return out
        # Inject the exact query VJP on backward without retaining any keys.
        replay = blocks
        query = self.query

        def backward(gradient: Tensor) -> Tensor:
            with torch.no_grad():
                grad = torch.zeros_like(query)
                scale = query.size(1) ** -0.5
                center = (gradient * out).sum(1, keepdim=True)
                for k, v in replay():
                    p = (scale * (query @ k.T) - norm).exp()
                    grad.add_((p * (gradient @ v.T - center)) @ k, alpha=scale)
            return grad

        return cast(Tensor, _Replay.apply(query, out, backward))  # type: ignore[no-untyped-call]


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, query: Tensor, output: Tensor, vjp: Callable[[Tensor], Tensor]
    ) -> Tensor:
        ctx.vjp = vjp
        ctx.save_for_backward(query)
        return output

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        # Check the version of the saved query before replay.
        _ = ctx.saved_tensors
        return ctx.vjp(grad), None, None
