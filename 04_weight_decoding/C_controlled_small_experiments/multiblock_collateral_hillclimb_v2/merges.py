"""Four equal-budget searches on identical specialist tensors."""

import hashlib
from statistics import mean

import torch
from edits import ppl
from panels import anchors
from specialists import features, prepare
from weight_editing.hybrid_ties_nullspace import hybrid, matched, reciprocal
from weight_editing.nullspace_merge import ties

ARMS = (
    "TIES-Only",
    "SoftRidgeProtection-Only",
    "NormMatched-Shrinkage",
    "Hybrid-TIES-Then-RidgeProtection",
)


def grid(data: tuple, config: dict):
    a, b, x, y = data
    for density, strength in zip(config["density"], config["strength"], strict=True):
        ridge = reciprocal(a, b, x, y, strength)
        yield (
            ties(a, b, density),
            ridge,
            matched(a + b, ridge),
            hybrid(a, b, x, y, density, strength),
        )


def losses(lm, panel, delta):
    a, b = [row.loss(lm, delta).item() for row in panel]
    return {"a": a, "b": b, "mean": mean([a, b]), "norm": delta.double().norm().item()}


def develop_merges(lm, config: dict) -> tuple[dict, tuple]:
    data = prepare(lm)
    dev = [features(lm, domain, "dev") for domain in "AB"]
    scores = {arm: [] for arm in ARMS}
    for deltas in grid(data, config):
        for arm, delta in zip(ARMS, deltas, strict=True):
            scores[arm].append(losses(lm, dev, delta))
    chosen = {
        arm: min(range(len(rows)), key=lambda i: rows[i]["mean"])
        for arm, rows in scores.items()
    }
    digests = [
        hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in data
    ]
    return {"grid": scores, "chosen": chosen, "train_sha256": digests}, data


@torch.no_grad()
def evaluate_merges(
    lm, config: dict, selection: dict, data: tuple, previous: dict
) -> list:
    a, b, _, _ = data
    deltas = {"Base-Origin": torch.zeros_like(a), "Specialist-A": a, "Specialist-B": b}
    choices = selection["chosen"]
    candidates = list(grid(data, config))
    for j, arm in enumerate(ARMS):
        deltas[arm] = candidates[choices[arm]][j]
    deltas["NormMatched-AtRidgeWinner"] = candidates[choices[ARMS[1]]][2]
    test = [features(lm, name, "test") for name in "AB"]
    rows = []
    for arm, delta in deltas.items():
        with lm.edited({len(lm.layers) - 1: delta}):
            english = ppl(lm.losses(anchors(False)[:48]))
        if not rows:
            base = english
        rows.append(
            dict(
                arm=arm,
                **losses(lm, test, delta),
                anchor_ppl=english,
                absolute_gap=abs(english - base),
            )
        )
    for row, old in zip(
        rows[:4], previous["merges"][:3] + previous["merges"][5:6], strict=True
    ):
        for metric in ("a", "b", "anchor_ppl"):
            torch.testing.assert_close(row[metric], old[metric], atol=1e-5, rtol=1e-5)
    return rows
