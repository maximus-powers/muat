"""Freeze fitted tensors before making any validation choices."""

import json
from pathlib import Path
from typing import Any
from collections import Counter
import torch
from safetensors.torch import save_file, load_file, save_model, load_model
from behavioral_algebra import PromptClusters
from analysis_plan import summarize, report, metrics, Row
from bank import ROOT, BANK
from capture import Panel, load_dev
from constructors import (
    BehavioralManifoldAutoencoder,
    Router,
    calibrate,
    train_manifold,
    predict,
    Predictions,
    CONSENSUS,
    MANIFOLD,
    HANDOFF,
    SHUFFLE,
)
from panel import Item, development

RESULT = Path("results")


def write(file: Path, record: Any) -> None:
    file.write_text(
        json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def fit(train: list[Item], dev: Panel, nprobe: int) -> None:
    from purification import verified

    table = verified(train)
    write(ROOT / "verified_targets.json", table)
    n = len(train)
    m = len(table)
    data = dev.steps[:n]
    path = [r.query.text for r in train]
    logits = [
        data[:, :, 3],
        dev.first[:m],
        dev.second[torch.arange(m), torch.tensor([r["intermediate"] for r in table])],
    ]
    path.extend(r["first"] for r in table)
    path.extend(r["second"] for r in table)
    labels = (
        [r.answer for r in train]
        + [r["intermediate"] for r in table]
        + [r["answer"] for r in table]
    )
    router = calibrate(
        path, torch.cat(logits).argmax(-1) == torch.tensor(labels)[:, None]
    )
    probe = data[:nprobe].permute(1, 2, 0, 3).flatten(2).contiguous()
    model = train_manifold(probe, data[nprobe:])
    save_model(model, str(ROOT / "manifold.safetensors"))
    save_file(
        dict(
            probe=probe,
            idf=router.clusters.idf,
            centers=router.clusters.centers,
            bounds=router.bounds,
            precision=router.precision,
        ),
        ROOT / "router.safetensors",
    )


def fitted() -> tuple[Router, BehavioralManifoldAutoencoder, torch.Tensor]:
    t = load_file(ROOT / "router.safetensors")
    model = BehavioralManifoldAutoencoder(t["probe"].size(-1))
    load_model(model, ROOT / "manifold.safetensors")
    return (
        Router(PromptClusters(t["idf"], t["centers"]), t["bounds"], t["precision"]),
        model.eval(),
        t["probe"],
    )


def grade(items: list[Item], pred: Predictions) -> list[Row]:
    y = torch.tensor([r.answer for r in items])
    rows = []
    j = 0
    for i, r in enumerate(items):
        row: Row = dict(
            family=r.family,
            composite=bool(r.query.first),
            correct={k: int(v[i] == y[i]) for k, v in pred.scores.items()},
            kl={k: float(v[i]) for k, v in pred.kl.items()},
            donors=(pred.donors[i] == y[i]).int().tolist(),
            same=(pred.same[i] == y[i]).int().tolist(),
        )
        if r.query.first:
            row["trace"] = {k: v[j].tolist() for k, v in pred.trace.items()}
            row["first_correct"] = (
                (pred.trace["first"][j] == r.intermediate).int().tolist()
            )
            row["hop1"] = {
                k: int(pred.trace[k][j, 0] == r.intermediate)
                for k in (HANDOFF, SHUFFLE)
            }
            j += 1
        rows.append(row)
    return rows


def run() -> None:
    torch.set_num_threads(2)
    probe = development("probe")
    train = probe + development("fit")
    dev = load_dev()
    fit(train, dev, len(probe))
    valid = development("validation")
    n = len(valid)
    m = sum(bool(r.query.first) for r in valid)
    val = Panel(dev.steps[-n:], dev.orbit[-n:], dev.first[-m:], dev.second[-m:])
    pred = predict([r.query for r in valid], val, *fitted())
    rows = grade(valid, pred)
    write(RESULT / "validation_vectors.json", rows)
    comparison = metrics(rows)["all"]["accuracy"]
    choice = max((CONSENSUS, MANIFOLD), key=comparison.__getitem__)
    summary = summarize(rows, choice)
    summary["counts"] = {k: dict(Counter(v.tolist())) for k, v in pred.scores.items()}
    summary["donor_counts"] = [
        torch.bincount(pred.donors[:, i], minlength=4).tolist()
        for i in range(len(BANK))
    ]
    summary["two_hop"] = {
        k: dict(
            first=sum(r["hop1"][k] for r in rows if r["composite"]) / m,
            both=sum(r["hop1"][k] * r["correct"][k] for r in rows if r["composite"])
            / m,
            switch=float((pred.trace[k][:, 1] != pred.trace[k][:, 2]).float().mean()),
        )
        for k in (HANDOFF, SHUFFLE)
    }
    write(RESULT / "validation.json", summary)
    text = report(summary, "Development validation")
    (RESULT / "validation.md").write_text(text)
    print(text)
    print(summary["two_hop"])


if __name__ == "__main__":
    run()
