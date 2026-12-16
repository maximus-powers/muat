"""Development search and paired, complete omission replay."""

import math
from statistics import mean

import torch
from contexts import Panel
from covariance import calibrations, moments
from hill_protocol import choose
from panels import anchors, associations
from scoring import summarize
from weight_editing.loeo_attribution import attribute

ARMS = (
    "Ctrl-ExpandedAllTokenAnchors",
    "Ablation-PrefixContextOnly",
    "Ablation-TikhonovCapOnly",
    "Combined-PrefixTikhonovCap",
)


def ppl(loss: dict) -> float:
    return math.exp(sum(loss["nll"]) / sum(loss["tokens"]))


def score(
    panel: Panel, metrics: dict, context: bool, rho: float | None, dev: bool
) -> dict:
    n = len(panel.labels)
    full, omitted, ratios = {}, [], []
    lm = panel.lm

    def evaluate(retained):
        update = panel.fit_live(retained, metrics, context, rho)
        with panel.apply(update, rho is not None):
            logits = lm.logits(panel.prompts)
        if len(retained) == n:
            full.update(update)
        else:
            i = len(omitted)
            omitted.append(bool(logits[i].argmax() == panel.labels[i]))
        if rho is not None:
            ratios.append(
                [
                    float(
                        (w.double() - lm.layers[i].weight.double()).norm()
                        / lm.layers[i].weight.double().norm()
                    )
                    for i, w in update.items()
                ]
            )
        return panel.hits(logits).tolist(), logits[panel.index, panel.labels].tolist()

    stats = attribute(n, evaluate)
    with panel.apply(full, rho is not None):
        predictions = lm.logits(panel.paras).argmax(1)
        labels = panel.labels.repeat_interleave(2)
        para = (predictions == labels) & (panel.para_base != labels)
        loss = lm.losses(anchors(dev))
    return dict(
        flips=stats.flips,
        causal=stats.causal,
        omitted_hits=omitted,
        interference=stats.interference,
        paraphrase=para.float().view(n, 2).mean(1).tolist(),
        relative_steps=ratios,
        **loss,
    )


def rates(row: dict) -> dict:
    return {
        "flip": mean(row["flips"]),
        "loeo": mean(row["causal"]),
        "paraphrase": mean(row["paraphrase"]),
        "anchor_ppl": ppl(row),
    }


@torch.no_grad()
def develop(lm, settings: dict, fixed: dict) -> tuple[dict, dict]:
    cov, count = moments(lm, fixed["blocks"])
    panel = Panel(lm, associations(True), settings, fixed["blocks"][0])
    base = ppl(lm.losses(anchors(True)))
    grid = []
    for beta in settings["beta"]:
        metrics = calibrations(cov, panel.keys, fixed, beta)
        for rho in settings["rho"]:
            row = score(panel, metrics, True, rho, True)
            grid.append(dict(beta=beta, rho=rho, **rates(row)))
            print("Development", grid[-1], flush=True)
    winner, status = choose(
        grid, base, settings["dev_loeo_floor"], settings["dev_ppl_ratio"]
    )
    best = grid[winner]
    hard = calibrations(cov, panel.keys, fixed, None)
    soft = calibrations(cov, panel.keys, fixed, best["beta"])
    arms = {}
    for i, arm in enumerate(ARMS):
        if i == 3:
            arms[arm] = best
        else:
            arms[arm] = rates(
                score(
                    panel,
                    soft if i == 2 else hard,
                    i == 1,
                    best["rho"] if i == 2 else None,
                    True,
                )
            )
    return {
        "fixed": fixed,
        "anchor_tokens": count,
        "hard_slack": [m.slack for m, _ in hard.values()],
        "base_ppl": base,
        "grid": grid,
        "chosen": winner,
        "status": status,
        "arms": arms,
        "optimization": panel.optimization,
    }, {"hard": hard, "soft": soft}


@torch.no_grad()
def evaluate_panel(
    lm, settings: dict, selection: dict, metrics: dict, previous: dict
) -> list:
    best = selection["grid"][selection["chosen"]]
    start, output = 0, []
    for n in settings["sizes"]:
        group = [r for r in previous["edits"] if r["size"] == n]
        base, single, sequential = group[0], group[1], group[3]
        output.extend((base, single, sequential))
        panel = Panel(
            lm,
            associations(False)[start : start + n],
            settings,
            selection["fixed"]["blocks"][0],
        )
        assert panel.missed.tolist() == base["base_misses"]
        start += n
        for i, arm in enumerate(ARMS):
            row = score(
                panel,
                metrics["soft" if i >= 2 else "hard"],
                i % 2 == 1,
                best["rho"] if i >= 2 else None,
                False,
            )
            print(n, arm, rates(row), flush=True)
            comparisons = {}
            for ref in output[-(3 + i) :]:
                comparisons[ref["arm"]] = summarize(
                    row, ref["items"], settings["bootstrap_draws"], settings["seed"] + n
                )
            output.append(
                {
                    "size": n,
                    "arm": arm,
                    "items": row,
                    "base_misses": panel.missed.tolist(),
                    "optimization": panel.optimization if i % 2 else None,
                    "paired": comparisons,
                }
            )
    return output
