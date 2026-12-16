"""Fit-only panel, intrinsic progression, and label-free query routing."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.fusion import TrajectoryDenoiser, cluster_lcb, orbit_consensus
from behavioral_fingerprinting.active import logdet_panel
from safetensors.torch import load_file, save_file
from torch import Tensor

from capture import BANK
from inference import KL, Row, summarize
from panel import SEEDS, Item, development
from revisions import NAMES
from sources import STATE

FINAL = STATE / "denoiser.safetensors"
BUDGET = 24
Bank = dict[str, Tensor]


def check_bank() -> None:
    records = json.loads(Path("results/bank.json").read_text())
    if len(records) != 18 or len({r["tokenizer"] for r in records}) != 3:
        raise ValueError("incomplete open cohort")
    for i, r in enumerate(records):
        d, m = divmod(i, 3)
        if (r["model"], r["domain"], r["seeds"]) != (NAMES[m], d, list(SEEDS)) or len(
            r["sha256"]
        ) != 6:
            raise ValueError("misordered donor")
        for seed in SEEDS:
            for kind in ("capture", "block"):
                file = BANK / f"{m}-{d}" / f"{seed}-{kind}.safetensors"
                if sha256(file.read_bytes()).hexdigest() != r["sha256"][file.name]:
                    raise ValueError("bank drift")


def bank(indices: list[int], target: str, base: Path = BANK) -> Bank:
    captures = [
        load_file(str(base / f"{m}-{d}" / f"{s}-capture.safetensors"))
        for m in indices
        for d in range(6)
        for s in SEEDS
    ]
    out = {"orbit": torch.stack([x["orbit"] for x in captures], 1)}
    for key in ("probe", "fit", target):
        out[key] = torch.stack(
            [torch.stack([x[key + str(t)] for t in range(3)], 1) for x in captures], 1
        )
    return out


def labels(items: list[Item]) -> Tensor:
    return torch.tensor([row.gold for row in items])


def groups(items: list[Item]) -> Tensor:
    return torch.tensor([row.domain for row in items])


def centered(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def intrinsic(p: Tensor, y: Tensor) -> Tensor:
    # No late-dependent normalization. The first observation has no predecessor.
    loss = -p[torch.arange(len(p)), :, :, y].mean(0)
    change = torch.diff(loss, dim=1, prepend=loss[:, :1])
    return torch.cat(
        (centered(p).permute(1, 2, 0, 3).flatten(2), change.unsqueeze(-1)), 2
    )


def temperatures(mid: Tensor, y: Tensor) -> Tensor:
    grid = torch.tensor(
        [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0], dtype=torch.double
    )
    scores = (mid[None] / grid[:, None, None, None]).log_softmax(-1)
    nll = -scores[:, torch.arange(len(y)), :, y].mean(0)
    return grid[nll.argmin(0)]


def fit(data: Bank, probe: list[Item]) -> tuple[TrajectoryDenoiser, list[int]]:
    torch.manual_seed(3741)
    order = logdet_panel(centered(data["probe"]).flatten(2), BUDGET)
    panel = intrinsic(data["probe"][order], labels(probe)[order]).float().cuda()
    x = centered(data["fit"]).float().cuda()
    model = TrajectoryDenoiser(panel.size(-1), 4).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(500):
        batch = x[torch.randint(len(x), (48,))]
        loss = model.loss(panel, batch, seeds=len(SEEDS), noise=0.025)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        opt.step()
    return model.eval().cpu().double(), order


def divergence(p: Tensor, q: Tensor) -> Tensor:
    return (p * (p.log() - q.log_softmax(-1))).sum(-1).flatten(1).mean(1)


@torch.no_grad()
def predict(
    model: TrajectoryDenoiser, p: Tensor, y: Tensor, x: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    if x.size(2) != 2 or p.size(2) != 2:
        raise ValueError("future exposure")
    features = intrinsic(p, y)
    scaled = x[:, :, 1] / temperatures(p[:, :, 1], y)[None, :, None]
    return model.forecast(features, x), model(features, x), scaled


def outcomes(
    model: TrajectoryDenoiser, order: list[int], data: Bank, probe: list[Item], key: str
) -> Tensor:
    x = centered(data[key])
    pred, recon, temp = predict(
        model, data["probe"][order, :, :2], labels(probe)[order], x[:, :, :2]
    )
    early, mid, late = x.unbind(2)
    p = late.softmax(-1)
    ensemble = (
        x[:, :, :2]
        .softmax(-1)
        .reshape(len(x), -1, 3, 2, 4)
        .mean(2)
        .repeat_interleave(3, 1)
    )
    return torch.stack(
        [divergence(p, q) for q in (mid, temp, 2 * mid - early, pred)]
        + [divergence(ensemble, q) for q in (x[:, :, :2], recon)],
        1,
    )


def route(
    fit_logits: Tensor,
    fit_items: list[Item],
    items: list[Item],
    raw: Tensor,
    orbit: Tensor,
) -> Tensor:
    correct = fit_logits.argmax(-1) == labels(fit_items)[:, None]
    weights = cluster_lcb(correct, groups(fit_items))
    if weights.size(1) != raw.size(1):
        # Transfer the mean fit-family bound per specialization and replica.
        weights = weights.reshape(len(weights), -1, raw.size(1)).mean(1)
    logits, _ = orbit_consensus(weights[groups(items)], raw, orbit, seeds=3)
    return logits.argmax(-1)


def paired(
    items: list[Item], metrics: Tensor, choices: Tensor, raw: Tensor
) -> list[Row]:
    y = labels(items)
    rows = []
    for start in range(0, len(items), 12):
        sl = slice(start, start + 12)
        item = items[start]
        if len({(x.domain, x.family) for x in items[sl]}) != 1:
            raise ValueError("broken cluster")
        row: Row = {
            "domain": item.domain,
            "family": item.family,
            "correct": int((choices[sl] == y[sl]).sum()),
            "specialists": (raw[sl].argmax(-1) == y[sl, None]).sum(0).tolist(),
        }
        row.update(dict(zip(KL, metrics[sl].double().mean(0).tolist(), strict=True)))
        rows.append(row)
    return rows


def run() -> None:
    check_bank()
    parts = development()
    folds: dict[str, Any] = {}
    for m in range(3):
        train = [i for i in range(3) if i != m]
        data = bank(train, "validation")
        model, order = fit(data, parts["probe"])
        test = bank([m], "validation")
        metrics = outcomes(model, order, test, parts["probe"], "validation")
        raw = test["validation"][:, :, 2]
        items = parts["validation"]
        votes = route(data["fit"][:, :, 2], parts["fit"], items, raw, test["orbit"])
        rows = paired(items, metrics, votes, raw)
        summary = summarize(rows, confirm=False)
        folds[NAMES[m]] = {
            "train": [NAMES[i] for i in train],
            "panel": order,
            "rows": rows,
            "summary": summary,
        }
        print(NAMES[m], summary, flush=True)
    model, order = fit(bank([0, 1, 2], "validation"), parts["probe"])
    save_file(model.state_dict(), str(FINAL))
    result = {
        "folds": folds,
        "panel": order,
        "weights": sha256(FINAL.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
    }
    Path("results/development.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
