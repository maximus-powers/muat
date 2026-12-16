"""Batched independent specialists with a common starting point."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import CFG, Record, moment, validate

Bank = dict[str, Tensor]


def receiver(deep: bool = False) -> nn.Sequential:
    if deep:
        return nn.Sequential(
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 10),
        )
    return nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10))


def logits(bank: Bank, x: Tensor) -> Tensor:
    def layer(h: Tensor, key: str) -> Tensor:
        return h @ bank[key + ".weight"].transpose(1, 2) + bank[key + ".bias"][:, None]

    h = F.gelu(layer(x, "0"))
    if "4.weight" in bank:
        return layer(h + F.gelu(layer(h, "2")), "4")
    return layer(h, "2")


def screen_metrics(y: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    pred = y.argmax(-1)
    freq = F.one_hot(pred, 10).float().mean(1)
    return (pred == t).float().mean(1), -torch.special.xlogy(freq, freq).sum(1)


def train(
    data: Record, tasks: Tensor, seed: int, deep: bool = False
) -> tuple[Bank, Record]:
    validate(tasks, 0, 80)
    torch.manual_seed(seed)
    bank: Bank = {
        key: nn.Parameter(v.repeat(len(tasks), *([1] * v.ndim)).cuda())
        for key, v in receiver(deep).state_dict().items()
    }

    def rows(role: str, n: int) -> tuple[Tensor, Tensor]:
        labels = data[role + "_labels"]
        ids = torch.stack([(labels == i).nonzero().flatten()[:n] for i in range(80)])
        return data[role][ids[tasks]].flatten(1, 2), torch.arange(
            10, device="cuda"
        ).repeat_interleave(n).expand(len(tasks), -1)

    x, t = rows("teacher_fit", 115)
    opt = torch.optim.AdamW(list(bank.values()), lr=CFG["teacher_lr"], fused=True)
    for _ in range(CFG["teacher_steps"]):
        y = logits(bank, F.dropout(x, p=CFG["input_dropout"]))
        loss = F.cross_entropy(y.transpose(1, 2), t, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        opt.step()
    frozen = {k: v.detach() for k, v in bank.items()}
    sx, st = rows("screen", 30)
    acc, entropy = screen_metrics(logits(frozen, sx), st)
    print(
        "screen",
        seed,
        deep,
        len(tasks),
        float(acc.min()),
        acc[-8:].tolist(),
        float(entropy.min()),
        flush=True,
    )
    if not ((acc >= CFG["competence"]) & (entropy >= CFG["entropy_nats_min"])).all():
        raise ValueError("Competence or unigram gate failed")
    return frozen, {"accuracy": acc.tolist(), "entropy": entropy.tolist(), "seed": seed}


def permute(bank: Bank, x: Tensor) -> tuple[Bank, Record]:
    torch.manual_seed(CFG["permutation"])
    order = torch.rand(len(bank["0.bias"]), 64, device=x.device).argsort(1)
    result = {
        "0.weight": bank["0.weight"].gather(1, order[:, :, None].expand(-1, -1, 64)),
        "0.bias": bank["0.bias"].gather(1, order),
        "2.weight": bank["2.weight"].gather(2, order[:, None].expand(-1, 10, -1)),
        "2.bias": bank["2.bias"],
    }
    a, b = logits(bank, x), logits(result, x)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    za, zb = moment(x, a), moment(x, b)
    torch.testing.assert_close(za, zb, atol=1e-6, rtol=1e-5)
    return result, {
        "max_logit": float((a - b).abs().max()),
        "max_moment": float((za - zb).abs().max()),
        "orders": order.tolist(),
    }
