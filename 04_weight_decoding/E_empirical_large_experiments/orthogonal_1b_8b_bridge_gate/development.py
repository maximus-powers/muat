"""Stage 1. Only open splits and the disjoint prose panels are reachable."""

from __future__ import annotations

import json

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from . import content as c
from . import decisions as d
from . import panel
from .compile_receiver import compile_model


def metrics(x: Tensor, y: Tensor) -> d.Report:
    return dict(
        accuracy=d.accuracy(x, y),
        domain=[d.accuracy(a, b) for a, b in zip(x.chunk(5), y.chunk(5), strict=True)],
        choices=x.argmax(1).bincount(minlength=4).tolist(),
    )


def run() -> None:
    if c.LOCK.exists():
        raise PermissionError("Already claimed")
    opened = panel.load_open_splits()
    items = [i for v in opened.values() for i in v]
    train = d.labels(items[d.TRAIN])
    val = d.labels(items[d.VAL])
    screen = train[:150]
    alphas = []
    scores = []
    clrs = []
    report: d.Report = {"models": {}, "controls": {}}
    for name in c.NAMES:
        data = load_file(c.cache(name))
        alpha = d.choose_prior(data, train)
        x = d.score(data, alpha)
        alphas.append(alpha)
        scores.append(x)
        clrs.append(data["clr"].clone())
        report["models"][name] = dict(
            alpha=alpha, screen=metrics(x[:150], screen), val=metrics(x[d.VAL], val)
        )
    logits = torch.stack(scores, 1)
    features = torch.stack(clrs).mean(0)
    router, report["routing"] = d.routing(features, logits, train, val)
    g = d.assign(router, features)
    w = router["weights"][g]
    save_file(router, c.STATE / "router.safetensors")
    flow, report["flow"] = d.flow_setup(clrs[d.LADDER[0]], logits, train, val)
    save_file(flow, c.STATE / "flow.safetensors")
    tag = torch.tensor([panel.DOMAINS.index(i.domain) for i in items])
    oracle = d.lcb(
        (logits[d.TRAIN].argmax(-1) == train[:, None]).double(),
        tag[d.TRAIN],
        5,
        1.0,
        False,
    )
    z = logits[d.VAL]
    controls = {
        "label_free_super_subject": d.mix(z, w[d.VAL]),
        "uniform": z.mean(1),
        "oracle_tag": d.mix(z, oracle[tag[d.VAL]]),
        "shuffled_clusters": d.mix(
            z,
            w[d.VAL][torch.randperm(375, generator=torch.Generator().manual_seed(78))],
        ),
    }
    for k, v in controls.items():
        report["controls"][k] = metrics(v, val)
    report["length"] = {}
    for k, rows in opened.items():
        lengths = torch.tensor([[len(o.encode()) for o in i.options] for i in rows])
        row: d.Report = {"unequal": int((lengths.amax(1) != lengths.amin(1)).sum())}
        if k != "fit":
            winners = lengths == lengths.amin(1, keepdim=True)
            row["shortest_credit"] = float(
                (winners.double() / winners.sum(1, keepdim=True))
                .gather(1, d.labels(list(rows))[:, None])
                .mean()
            )
        report["length"][k] = row
    print(json.dumps(report), flush=True)
    report["receiver"] = compile_model(
        items[d.FIT], items[d.VAL], w[d.FIT].float(), alphas[d.RECEIVER]
    )
    rank = report["receiver"]["rank"]
    for key in (str(rank), *report["receiver"]["controls"]):
        v = d.score(
            load_file(c.STATE / f"validation-{key}.safetensors"), alphas[d.RECEIVER]
        )
        report["controls"]["merged" if key == str(rank) else key] = metrics(v, val)
    (c.HERE / "results/validation_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
