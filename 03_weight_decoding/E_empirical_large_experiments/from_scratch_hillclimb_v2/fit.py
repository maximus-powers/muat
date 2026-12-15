"""Fit and freeze all five conditions without loading evaluation subjects."""

from __future__ import annotations

import fcntl
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from development import (
    HERE,
    SEEN,
    SPLIT,
    STATE,
    TEACHERS,
    Development,
    batches,
    tensor_hash,
)
from safetensors.torch import load_file, save_file
from weight_decoding import hillclimb_v2
from weight_decoding.hillclimb_v2 import ARMS, Decoder

from tooling.harness.local_study import file_hash

WORK = Path(".local_agent_state/overnight/track3")
CONFIG = HERE.parents[1] / "weight-decoding/configs/hillclimb_v2.json"
PLAN = json.loads(CONFIG.read_text())
SEAL = HERE / "frozen_v2_manifest.json"


def reserve():
    if shutil.disk_usage("/Users/max").free < 25 * 1024**3:
        raise OSError("Less than 25 GiB free")


def sources():
    return {
        p.name: file_hash(p)
        for p in [
            Path(__file__),
            HERE / "development.py",
            Path(hillclimb_v2.__file__),
            CONFIG,
        ]
    }


@torch.no_grad()
def validate(model, data):
    scores = []
    for graph in SEEN:
        p, target = data.validation[graph]
        logits = model(data.probe, p, graph, data.val_images)
        kl = (target.exp() * (target - logits.log_softmax(-1))).sum(-1).mean(-1)
        scores.extend(kl.cpu().tolist())
    if len(scores) != 24 or not all(map(math.isfinite, scores)):
        raise ArithmeticError("Expected 24 finite validation losses")
    return sum(scores) / 24


def train(arm, lr, mechanism, data):
    seed = PLAN["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed + 1)
    model = Decoder(arm, PLAN["fit_penalty"], mechanism=mechanism).to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    steps = PLAN["steps"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    history = []
    best = None
    start = time.monotonic()
    for i, (graph, ids) in enumerate(batches(seed, PLAN["subjects"], steps), 1):
        p = data.training[graph][ids]
        optimizer.zero_grad(set_to_none=True)
        pred = model(
            data.probe, p, graph, augment=rng.random() < PLAN["skip_probability"]
        )
        loss = (4 * p.exp() * (p - (pred / 2).log_softmax(-1))).sum(-1).mean()
        loss.backward()
        optimizer.step()
        schedule.step()
        if i == 1 or i % 50 == 0:
            reserve()
            print(arm, lr, i, float(loss.detach()), round(time.monotonic() - start, 2))
        if i % PLAN["validate_every"] == 0:
            model.eval()
            for penalty in (
                PLAN["ridge_penalties"] if getattr(model, "ridge", False) else [None]
            ):
                model.penalty = penalty
                score = validate(model, data)
                history.append({"step": i, "penalty": penalty, "kl": score})
                print("validation", history[-1])
                if best is None or score < best["kl"]:
                    best = history[-1]
                    weights = {
                        k: v.detach().cpu().contiguous().clone()
                        for k, v in model.state_dict().items()
                    }
            model.penalty = PLAN["fit_penalty"]
            model.train()
    return weights, {
        "arm": arm,
        "lr": lr,
        "mechanism": model.mechanism,
        "history": history,
        "parameters": sum(t.numel() for t in model.parameters()),
        "selected": best,
        "sha256": tensor_hash(weights),
    }


def criterion(item):
    return (
        item["selected"]["kl"],
        item["lr"],
        item["selected"]["step"],
        ARMS.index(item["arm"]),
    )


def recover(item):
    path = WORK / item["file"]
    weights = load_file(path)
    if tensor_hash(weights) != item["sha256"]:
        raise ValueError("Decoder digest changed")
    model = Decoder(
        item["arm"], item["selected"]["penalty"], mechanism=item["mechanism"]
    )
    model.load_state_dict(weights, strict=True)
    return model.to("mps").eval()


def run():
    if SEAL.exists():
        raise FileExistsError("Frozen study exists")
    source = sources()
    data = Development()
    conditions, selected = [], {}
    for index, arm in enumerate(ARMS):
        mechanism = None
        if index == 4:
            mechanism = min((selected[a] for a in ARMS[1:4]), key=criterion)["arm"]
        choices = []
        for j, lr in enumerate(PLAN["learning_rates"]):
            reserve()
            key = f"decoder-{index}-{j}"
            receipt = WORK / f"{key}.json"
            if receipt.exists():
                item = json.loads(receipt.read_text())
                if (
                    item["source"] != source
                    or item["mechanism"] != (mechanism or arm)
                    or item["lr"] != lr
                ):
                    raise ValueError("Cannot reuse a changed condition")
                recover(item)
            else:
                weights, item = train(arm, lr, mechanism, data)
                item.update(file=f"{key}.safetensors", source=source)
                save_file(weights, WORK / item["file"])
                receipt.write_text(json.dumps(item, allow_nan=False))
            choices.append(item)
            conditions.append(item)
            torch.mps.empty_cache()
        selected[arm] = min(choices, key=criterion)
    winner = min((selected[a] for a in ARMS[1:]), key=criterion)
    if source != sources():
        raise RuntimeError("Training source changed")
    for item in conditions:
        recover(item)
    result = {
        "teachers_sha256": TEACHERS,
        "split_sha256": SPLIT,
        "plan": PLAN,
        "conditions": conditions,
        "selected": {a: r["file"] for a, r in selected.items()},
        "control_source": winner["arm"],
        "mean_sha256": tensor_hash({"mean": data.mean}),
        "paired_reference": "Wave0-SANE-ChunkParallel",
        "assignment_panel": "split1",
        "torch": torch.__version__,
        "device": "mps:0",
    }
    with SEAL.open("x") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print("frozen", file_hash(SEAL))


if __name__ == "__main__":
    torch.set_num_threads(3)
    reserve()
    with (STATE / "mac_preflagship.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
