"""Fit on one model tree, freeze validation winners and evaluate within/across trees."""

import argparse
import contextlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_model
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.probex import train_discriminative_probex as upstream
from experiments.probex.muat.model_j import LAYERS, REVISION, load_fold
from experiments.probex.muat_dropin import Descriptor
from experiments.sane.muat.evaluation import (
    MODES,
    classification,
    fit_then_score,
    regression,
    save_report,
    seed_all,
    table,
    validate_partitions,
)

PUBLISHED = {"ResNet": 0.842, "DINO": 0.705}


def variants(mode):
    arms = ["ProbeX", "DSProbe"]
    if mode in ("muat", "ablations"):
        arms.append("MUAT")
    if mode == "ablations":
        arms.extend(["Hybrid", "Shuffled", "Train-Mean"])
        arms.extend(f"{m}-{n}" for m in ("random", "qr") for n in (16, 32, 64))
    return arms


@torch.no_grad()
def predict(model, features):
    """Read the learned representation without altering the classification head."""
    embeddings = []
    handle = model.per_probe_encoders.register_forward_hook(
        lambda module, args, result: embeddings.append(result.cpu())
    )
    try:
        device = next(model.parameters()).device
        logits = torch.cat([model(x.to(device)).cpu() for x in features.split(32)])
        return logits, torch.cat(embeddings)
    finally:
        handle.remove()


@dataclass
class Predictor:
    transform: Descriptor
    model: nn.Module
    readout: Ridge
    epoch: int

    def score(self, fold):
        logits, hidden = predict(self.model, self.transform.transform(fold))
        return {
            **classification(fold.categories, logits),
            **regression(fold.accuracy, self.readout.predict(hidden)),
        }


def train_predictor(train, val, arm, device, args):
    seed_all(args.seed)
    descriptor = Descriptor.fit(train, arm)
    x = descriptor.transform(train)
    model = upstream.probex.ProbeXClassification(
        descriptor.shape, 100, args.n_probes, args.proj_dim, args.rep_dim
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.training_lr, weight_decay=1e-5
    )
    train_loader = DataLoader(
        TensorDataset(x, train.categories), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(descriptor.transform(val), val.categories),
        batch_size=args.batch_size,
    )
    with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "w") as sink:
        args.checkpoint_save_path = str(Path(tmp) / "best.safetensors")
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            *_, epoch = upstream.run_train(
                args,
                model,
                train_loader,
                val_loader,
                nn.BCEWithLogitsLoss(),
                optimizer,
                device,
            )
        load_model(model, args.checkpoint_save_path)
    model.eval().cpu()
    _, hidden = predict(model, x)
    readout = Ridge(alpha=1.0, solver="svd").fit(hidden, train.accuracy)
    return Predictor(descriptor, model, readout, epoch)


def ids(fold):
    return [r["id"] for r in fold.manifest]


def train_tree(family, mode, device):
    train = load_fold(family, "train", device)
    val = load_fold(family, "val", device)
    if set(ids(train)) & set(ids(val)):
        raise ValueError("Training/validation overlap")
    args = upstream.default_argument_parser().parse_args(
        [
            "--input_path",
            ".",
            "--output_path",
            ".",
            "--is_resnet",
            str(family == "ResNet"),
        ]
    )
    predictors = {}
    for arm in variants(mode):
        if arm != "Train-Mean":
            predictors[arm] = train_predictor(train, val, arm, device, args)
    return train, val, predictors


def evaluate(fitted, test, family, transfer=False):
    train, val, predictors = fitted
    manifest = {"train": train.manifest, "val": val.manifest, "test": test.manifest}
    split_hash = validate_partitions(
        {"train": ids(train), "val": ids(val), "test": ids(test)}
    )
    scores = {arm: p.score(test) for arm, p in predictors.items()}
    if "Hybrid" in predictors:
        scores["Train-Mean"] = {
            **classification(
                test.categories,
                (train.categories.mean(0) - 0.5).expand_as(test.categories),
            ),
            **regression(test.accuracy, train.accuracy.mean().expand_as(test.accuracy)),
        }
    return {
        "table": table(
            {} if transfer else {"category accuracy": PUBLISHED[family]},
            scores,
            "ProbeX",
            "MUAT",
        ),
        "split_sha256": split_hash,
        "manifest": manifest,
        "dataset_revision": REVISION,
        "source_layer": LAYERS[family],
        "validation_epochs": {k: p.epoch for k, p in predictors.items()},
        "parameters": {
            k: sum(t.numel() for t in p.model.parameters())
            for k, p in predictors.items()
        },
    }


def run(mode, folder, device="cuda"):
    def fit():
        return {family: train_tree(family, mode, device) for family in LAYERS}

    def score(fitted):
        results = {}
        for family in LAYERS:
            test = load_fold(family, "test", device)
            results[family] = evaluate(fitted[family], test, family)
            if family == "DINO" and mode == "ablations":
                results["ResNet → DINO"] = evaluate(
                    fitted["ResNet"], test, "ResNet", transfer=True
                )
        return results

    results = fit_then_score(fit, score)
    save_report(folder, f"probex-{mode}", results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--confirm-gpu-approved", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_approved:
        parser.error("Use --confirm-gpu-approved for a GPU run")
    run(args.mode, Path("runs/probex"))
