"""Strict omission replay, paired collateral measurements and anchor losses."""

from statistics import mean

import torch
from edits import ppl
from weight_editing.loeo_attribution import attribute


def specificity(base: torch.Tensor, edited: torch.Tensor, labels: torch.Tensor) -> dict:
    before, after = base.argmax(1), edited.argmax(1)
    new = ~torch.isin(before, labels) & torch.isin(after, labels)
    p, q = base.double().log_softmax(1), edited.double().log_softmax(1)
    kl = (p.exp() * (p - q)).sum(1)
    return {
        "base": before.tolist(),
        "edited": after.tolist(),
        "n": len(before),
        "preserved": int((before == after).sum()),
        "preservation": float((before == after).sum()) / len(before),
        "new": new.tolist(),
        "count": int(new.sum()),
        "rate": int(new.sum()) / len(before),
        "kl": kl.tolist(),
        "mean_kl": kl.mean().item(),
    }


def cross_pairs(full, omit, labels, i):
    """Signed rank change is full minus omitted. Lower ranks are better."""
    y = int(labels[i])
    keep = torch.where(labels != y)[0]
    result = {"i": i, "j": keep.tolist(), "target": y}
    for key, logits in (("full", full), ("omit", omit)):
        scores = logits[keep]
        result[key] = {
            "top1": scores.argmax(1).tolist(),
            "logp": scores.double().log_softmax(1)[:, y].tolist(),
            "rank": (1 + (scores > scores[:, y, None]).sum(1)).tolist(),
        }
    return result


def bleed(pairs: list[dict]) -> dict:
    new, shifts = [], {"logp": [], "rank": []}
    for pair in pairs:
        a, b, y = pair["full"], pair["omit"], pair["target"]
        new.extend(x == y and z != y for x, z in zip(a["top1"], b["top1"], strict=True))
        for k, values in shifts.items():
            values.extend(x - z for x, z in zip(a[k], b[k], strict=True))
    return {
        "pairs": pairs,
        "n": len(new),
        "count": sum(new),
        "rate": mean(new),
        "mean_logp_shift": mean(shifts["logp"]),
        "mean_rank_shift": mean(shifts["rank"]),
    }


def paraphrases(panel):
    pred = panel.lm.logits(panel.paras).argmax(1)
    labels = panel.labels.repeat_interleave(2)
    flips = (pred == labels) & (panel.para_base != labels)
    return {
        "paraphrase": flips.double().view(-1, 2).mean(1).tolist(),
        "para_count": int(flips.sum()),
        "para_base": panel.para_base.tolist(),
        "para_top1": pred.tolist(),
        "para_flips": flips.view(-1, 2).tolist(),
    }


def score(panel, metrics: dict, target: tuple, *, tie_only: bool = False) -> dict:
    panel.subject, diagnostics = target
    n = len(panel.labels)
    if tie_only:
        with panel.apply(panel.fit_subject(tuple(range(n)), metrics), True):
            return paraphrases(panel)
    pairs, ratios, omitted_hits, full = [], [], [], {}
    lm = panel.lm

    def evaluate(retained):
        updates = panel.fit_subject(retained, metrics)
        with panel.apply(updates, True):
            logits = lm.logits(panel.prompts)
        ratios.append(
            [
                float(
                    (w.double() - lm.layers[l].weight.double()).norm()
                    / lm.layers[l].weight.double().norm()
                )
                for l, w in updates.items()
            ]
        )
        assert max(ratios[-1]) <= 0.25
        if len(retained) == n:
            full.update(weights=updates, logits=logits)
        else:
            i = len(pairs)
            omitted_hits.append(bool(logits[i].argmax() == panel.labels[i]))
            pairs.append(cross_pairs(full["logits"], logits, panel.labels, i))
        return panel.hits(logits).tolist(), logits[panel.index, panel.labels].tolist()

    stats = attribute(n, evaluate)
    with panel.apply(full["weights"], True):
        para = paraphrases(panel)
        loss = lm.losses(panel.anchors)
        controls = specificity(
            panel.control_base, lm.logits(panel.controls), panel.labels
        )
    return dict(
        flips=stats.flips,
        causal=stats.causal,
        loeo=mean(stats.causal),
        interference=stats.interference,
        base_misses=panel.missed.tolist(),
        labels=panel.labels.tolist(),
        base_top1=panel.base.argmax(1).tolist(),
        full_top1=full["logits"].argmax(1).tolist(),
        omitted_hits=omitted_hits,
        relative_steps=ratios,
        optimization=diagnostics,
        controls=controls,
        cross=bleed(pairs),
        anchor_ppl=ppl(loss),
        **loss,
        **para,
    )
