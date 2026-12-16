"""Development allocation, live residual fitting and exact omission replay."""

from collections.abc import Callable
from statistics import mean

import torch
from models import LM
from panels import Association, anchors, associations
from scoring import summarize
from torch import Tensor
from torch.nn import functional as F
from weight_editing.loeo_attribution import attribute
from weight_editing.multiblock_allocator import allocate, calibrate, solve

ARMS = (
    "Origin-Unedited",
    "SingleBlock-MidLayer",
    "UniformMultiBlock-NaiveSum",
    "Theorem6-SequentialMultiBlock",
    "RandomNullspace-MatchedNorm",
)


class Calibration:
    def __init__(self, lm: LM, cutoff: float):
        self.lm = lm
        anchor = lm.observe(anchors(True))[0]
        dev = [item.prompts()[0] for item in associations(True)]
        keys = lm.observe(dev)[0]
        self.blocks = {
            i: calibrate(anchor[i].double(), key.double(), cutoff)
            for i, key in keys.items()
        }
        self.scale = {
            i: max(b.energy / len(dev), 1e-10) for i, b in self.blocks.items()
        }


class Batch:
    def __init__(self, lm: LM, rows: list[Association]):
        self.lm = lm
        texts = [r.prompts()[0] for r in rows]
        self.batch = lm.batch(texts)
        self.keys, pre, self.base = lm.observe(texts)
        labels = [lm.ids(r.target) for r in rows]
        assert all(len(label) == 1 for label in labels)
        self.labels = torch.tensor(labels).flatten()
        self.index = torch.arange(len(rows))
        self.missed = self.base.argmax(1) != self.labels
        direction = lm.head.weight[self.labels] * lm.norm.weight
        direction = direction - direction.mean(-1, keepdim=True)
        self.target = (
            F.normalize(direction) * pre.norm(dim=1, keepdim=True)
        ).T.double()
        self.paras = [text for r in rows for text in r.prompts()[1:]]

    def fit(
        self,
        cal: Calibration,
        selected: list[int],
        ridge: float,
        retained: tuple[int, ...],
        naive: bool = False,
    ) -> tuple[dict, Tensor]:
        ids, mask, last = self.batch
        subset = list(retained)
        residual = self.target[:, subset]
        updates = {}

        def hook(i: int) -> Callable:
            def edit(module, args, output):
                nonlocal residual
                live = args[0][self.index, last].T
                key = (self.keys[i] if naive else live)[:, subset].double()
                delta = solve(cal.blocks[i], key, residual, ridge * cal.scale[i])
                if not naive:
                    residual = residual - delta @ key
                updates[i] = delta.float()
                return output + F.linear(args[0], updates[i])

            return edit

        with self.lm.hooks({i: hook(i) for i in selected}):
            logits = self.lm.head(self.lm.hidden(ids, mask)[self.index, last])
        return updates, logits

    def hits(self, logits: Tensor) -> Tensor:
        return self.missed & (logits.argmax(1) == self.labels)


@torch.no_grad()
def tune(lm: LM, settings: dict) -> dict:
    batch = Batch(lm, associations(True))
    configs, diagnostics = [], {}
    baseline = lm.losses(anchors(True))
    base_loss = sum(baseline["nll"]) / sum(baseline["tokens"])
    for cutoff in settings["covariance_thresholds"]:
        cal = Calibration(lm, cutoff)
        diagnostics[str(cutoff)] = [
            {"layer": i, "slack": b.slack, "energy": b.energy}
            for i, b in cal.blocks.items()
        ]
        for count in settings["block_counts"]:
            if count > len(lm.layers):
                continue
            selected = allocate(cal.blocks, count)
            for ridge in settings["relative_ridges"]:
                updates, logits = batch.fit(cal, selected, ridge, tuple(range(12)))
                with lm.edited(updates):
                    loss = lm.losses(anchors(True))
                excess = sum(loss["nll"]) / sum(loss["tokens"]) - base_loss
                flips = batch.hits(logits).float().mean().item()
                configs.append(
                    {
                        "blocks": selected,
                        "ridge": ridge,
                        "cutoff": cutoff,
                        "flips": flips,
                        "excess_nll": excess,
                        "objective": flips - max(excess, 0),
                    }
                )
    best = max(
        (c for c in configs if len(c["blocks"]) >= 2), key=lambda c: c["objective"]
    )
    print("Editing selection", best, flush=True)
    return {"chosen": best, "grid": configs, "diagnostics": diagnostics}


def score(batch: Batch, cal: Calibration, cfg: dict, arm: str, seed: int) -> dict:
    lm = batch.lm
    n = len(batch.labels)
    chosen = cfg["blocks"]
    if arm == ARMS[1]:
        chosen = [len(lm.layers) // 2]
    if arm == ARMS[2]:
        chosen = (
            torch.linspace(0, len(lm.layers) - 1, len(chosen)).round().int().tolist()
        )
    full = {}
    randoms = {}
    omitted_hits = []
    if arm == ARMS[4]:
        for i in chosen:
            gen = torch.Generator(device="cpu").manual_seed(seed + i)
            noise = torch.randn(
                lm.layers[i].weight.shape, generator=gen, dtype=torch.double
            )
            unit = cal.blocks[i].project(noise.T).T
            randoms[i] = (unit / unit.norm()).float()

    def evaluate(ids: tuple[int, ...]) -> tuple[list[bool], list[float]]:
        updates, logits = {}, batch.base
        if arm != ARMS[0]:
            updates, logits = batch.fit(cal, chosen, cfg["ridge"], ids, arm == ARMS[2])
        if arm == ARMS[4]:
            updates = {i: randoms[i] * dw.norm() for i, dw in updates.items()}
            tokens, mask, last = batch.batch
            with lm.edited(updates):
                logits = lm.head(lm.hidden(tokens, mask)[batch.index, last])
        if len(ids) == n:
            full.update(updates)
        else:
            i = len(omitted_hits)
            omitted_hits.append(bool(logits[i].argmax() == batch.labels[i]))
        return batch.hits(logits).tolist(), logits[batch.index, batch.labels].tolist()

    stats = attribute(n, evaluate)
    base_para = lm.logits(batch.paras).argmax(1)
    with lm.edited(full):
        preds = lm.logits(batch.paras).argmax(1)
        labels = batch.labels.repeat_interleave(2)
        para = (preds == labels) & (base_para != labels)
        loss = lm.losses(anchors(False))
    return dict(
        omitted_hits=omitted_hits,
        flips=stats.flips,
        causal=stats.causal,
        interference=stats.interference,
        paraphrase=para.float().view(n, 2).mean(1).tolist(),
        **loss,
    )


@torch.no_grad()
def test_edits(lm: LM, settings: dict, freeze: dict) -> list[dict]:
    cfg = freeze["chosen"]
    cal = Calibration(lm, cfg["cutoff"])
    assert allocate(cal.blocks, len(cfg["blocks"])) == cfg["blocks"]
    result = []
    start = 0
    for n in (8, 16, 32):
        batch = Batch(lm, associations(False)[start : start + n])
        start += n
        for arm in ARMS:
            row = score(batch, cal, cfg, arm, settings["seed"])
            if arm == ARMS[0]:
                origin = row
            summary = summarize(
                row, origin, settings["bootstrap_draws"], settings["seed"] + n
            )
            result.append(
                {
                    "size": n,
                    "arm": arm,
                    "summary": summary,
                    "items": row,
                    "base_misses": batch.missed.tolist(),
                }
            )
            print(n, arm, mean(row["flips"]), mean(row["causal"]), flush=True)
    return result
