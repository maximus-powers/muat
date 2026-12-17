"""Numeric audits and per-subject metrics for the four decisions."""

from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from canonicalize import Shape, Weights, canonicalize, distance, logits, restore
from corpus import Subject, encode, gauge_probes, panel, prose, response, vocab
from decoder import edit

Record = dict[str, Any]


def gauge_audit(w: Weights, a: Shape, x: Tensor) -> tuple[Weights, Record]:
    probes = gauge_probes(str(x.device))
    audit: Record = {}
    c: Weights = {}
    for dtype, name in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        raw = {k: v.to(dtype) for k, v in w.items()}
        c, g = canonicalize(raw, a, probes)
        before = logits(raw, a, x)
        audit[name] = float((before - logits(c, a, x)).abs().max())
        if dtype == torch.float32:
            original = logits({k: v.double() for k, v in w.items()}, a, x)
            rounded = logits({k: v.double() for k, v in c.items()}, a, x)
            audit["rounded_weights"] = float((original - rounded).abs().max())
        zero = edit(raw, a, raw, raw, x, before)
        audit["identity_" + name] = distance(raw, zero)
        audit["collateral_" + name] = float((before - logits(zero, a, x)).abs().max())
        if dtype == torch.float64:
            audit["inverse"] = distance(raw, restore(c, a, g))
    return c, audit


def kl(target: Tensor, student: Tensor) -> Tensor:
    return (
        (target * (target.clamp_min(1e-12).log() - student.clamp_min(1e-12).log()))
        .sum(-1)
        .mean(-1)
    )


def language(w: Weights, a: Shape, role: int) -> float:
    # Sum native NLL over the same UTF-8 strings, dividing by bytes after the BOS space.
    rows = [encode(" " + prose(role, i), a.vocab) for i in range(24)]
    n = sum(sum(len(vocab(a.vocab)[t]) for t in row[1:]) for row in rows)
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in rows], batch_first=True
    ).to(w["head"].device)
    scores = logits(w, a, ids[:, :-1])
    return float(
        F.cross_entropy(
            scores.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=0, reduction="sum"
        )
        / n
    )


def rollout(w: Weights, a: Shape) -> Record:
    ids = torch.tensor([encode("One morning, ", a.vocab)], device=w["head"].device)
    start = ids.size(1)
    for _ in range(32):
        ids = torch.cat([ids, logits(w, a, ids)[:, -1].argmax(-1, keepdim=True)], 1)
    tail = ids[0, start:].tolist()
    data = b"".join(vocab(a.vocab)[j] for j in tail)
    return {
        "tokens": tail,
        "text": data.decode(errors="replace"),
        "distinct": len(set(tail)),
        "printable": all(32 <= b < 127 for b in data),
    }


def task_metrics(
    w: Weights, s: Subject, role: int, donor: Subject, goal: Tensor
) -> Record:
    device = str(w["head"].device)

    def scores(domain: int) -> tuple[Tensor, Tensor]:
        x, t = panel(role, 96, device, domain)
        return response(w, s.a, x), t

    p, y = scores(s.domain)
    q, t = scores(donor.domain)
    return {
        "prose": language(w, s.a, role + 1),
        "original": float(-p.gather(1, y[:, None]).clamp_min(1e-12).log().mean()),
        "donor": float(kl(goal, q)),
        "accuracy": float((q.argmax(1) == t).float().mean()),
    }
