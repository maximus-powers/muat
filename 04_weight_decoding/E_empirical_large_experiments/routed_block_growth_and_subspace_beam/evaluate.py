"""Selection-free scoring and full-vocabulary anchor likelihood."""

from __future__ import annotations

from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from circuits import center
from panel import STATE


def load(name: str) -> dict[str, Tensor]:
    return load_file(str(STATE / (name + ".safetensors")))


def target(specialists: list[Tensor], sizes: list[int]) -> Tensor:
    # Three log-opinion pool weights for each domain, in panel order.
    weights = (
        torch.tensor([[6, 2, 2], [6, 2, 2], [2, 6, 2], [2, 4, 4]], dtype=torch.double)
        / 10
    )
    shares = torch.cat([weights.repeat_interleave(n // 4, 0) for n in sizes])
    return center(
        (torch.stack(specialists, dim=1).double() * shares[:, :, None]).sum(1)
    )


def metrics(
    h: Tensor, head: Tensor, y: Tensor, answers: Tensor
) -> tuple[Tensor, Tensor]:
    scores = h.double() @ head.double().T
    kl = (y.softmax(1) * (y.log_softmax(1) - scores.log_softmax(1))).sum(1)
    correct = (scores[:, :4].argmax(1) == answers).double()
    return kl, correct


@torch.inference_mode()
def likelihood(
    name: str, states: dict[str, Tensor], labels: Tensor
) -> dict[str, float]:
    from collect import model

    net: Any = model(name)
    head = net.get_output_embeddings().weight.float()
    result = {}
    for key, h in states.items():
        total = 0.0
        for j in range(0, len(h), 128):
            logits = h[j : j + 128].float().to("mps:0") @ head.T
            loss = torch.nn.functional.cross_entropy(
                logits, labels[j : j + 128].to("mps:0"), reduction="sum"
            )
            total += float(loss)
        result[key] = total / len(h)
    return result
