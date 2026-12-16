"""Selection-free scoring and full-vocabulary anchor likelihood."""

from __future__ import annotations

import math
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from circuits import BASE, Factors, Router, center, gates, replay
from panel import STATE, prose_panels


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
    return head_nll(net.get_output_embeddings().weight.float(), states, labels)


def head_nll(
    head: Tensor, states: dict[str, Tensor], labels: Tensor
) -> dict[str, float]:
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


def activation(g: Tensor, lengths: list[int]) -> dict[str, float]:
    fired = (g > 0).any(1)
    tokens = int(fired.sum())
    passages = sum(bool(part.any()) for part in torch.split(fired, lengths))
    return {
        "tokens": len(g),
        "passages": len(lengths),
        "firing_tokens": tokens,
        "firing_passages": passages,
        "token_rate": tokens / len(g),
        "passage_rate": passages / len(lengths),
    }


def prose_table(summary: Factors, routed: Factors) -> dict[str, dict[str, float]]:
    r = Router(*(routed[key] for key in Router._fields))
    table = {}
    for key, texts in prose_panels().items():
        lengths = summary[key + "_lengths"].tolist()
        if len(lengths) != len(texts) or min(lengths) < 1:
            raise ValueError(key)
        row = activation(gates(summary[key].double(), r), lengths)
        base, edited = summary[key + "_nll"].tolist()
        row.update(base_nll=base, edited_nll=edited, ppl_ratio=math.exp(edited - base))
        if not row["firing_tokens"] and edited != base:
            raise ValueError("Drift without activation")
        table[key] = row
    return table


@torch.inference_mode()
def prose_summary(
    name: str, routed: Factors, calibration: Factors, iso_states: Factors
) -> Factors:
    from collect import metal, model, tokenizer

    if not bool((routed["taps"] == 3).all()):
        raise ValueError("Prose summaries require a final-tap growth edit")
    summary: Factors = {}
    with metal(name):
        tok = tokenizer(name)
        net = model(name)
        head = net.get_output_embeddings().weight.float()
        for key, texts in prose_panels().items():
            seq = [tok.encode(s, add_special_tokens=False) for s in texts]
            lengths = [len(row) - 1 for row in seq]
            labels = torch.tensor([v for row in seq for v in row[1:]])
            if key == "calibration_anchors":
                if not torch.equal(labels, calibration["labels"]):
                    raise ValueError("Calibration tokenization changed")
                h = calibration["anchor"][-1].contiguous()
                nll = head_nll(head, iso_states, labels)
                for arm, value in nll.items():
                    summary[arm] = torch.tensor(value, dtype=torch.double)
            else:
                chunks: list[Tensor] = []
                for j in range(0, len(seq), 16):
                    batch = seq[j : j + 16]
                    width = max(map(len, batch))
                    x = torch.tensor(
                        [s + [0] * (width - len(s)) for s in batch], device="mps:0"
                    )
                    states = net.model(x, use_cache=False).last_hidden_state.cpu()
                    chunks.extend(states[i, : len(s) - 1] for i, s in enumerate(batch))
                h = torch.cat(chunks)
            # Growth reads only the final tap. Ignore padded positions and
            # the last token, which has no next-token label.
            edited = replay(h.unsqueeze(0).expand(4, -1, -1), routed)
            losses = head_nll(head, {BASE: h, "edited": edited}, labels)
            summary[key] = h
            summary[key + "_lengths"] = torch.tensor(lengths)
            summary[key + "_nll"] = torch.tensor(
                [losses[BASE], losses["edited"]], dtype=torch.double
            )
        del head, net
    return summary
