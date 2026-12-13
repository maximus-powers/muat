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
from experiments.probex.muat import concept_models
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
BEHAVIOR = "Concept-Probes"
TRANSFERS = (("ResNet", "DINO"), ("DINO", "ResNet"))
GENERIC_ARMS = ("Generic-Noise-64", "Generic-Hybrid", "Generic-Shuffled")
CONTROL_ARMS = ("Concept-Shuffled", "Concept-Permuted", "Noise-Concept-Stats")


def variants(mode):
    """Weight arms, the concept-targeted arms, then generic and causal ablations."""
    if mode == "confirmatory":
        from experiments.probex.muat.confirmatory import ARMS

        return list(ARMS)
    arms = ["ProbeX", "DSProbe"]
    if mode in ("muat", "ablations"):
        arms.extend([BEHAVIOR, "Concept-Hybrid"])
    if mode == "ablations":
        arms.extend(GENERIC_ARMS)
        arms.extend(f"{m}-{n}" for m in ("random", "qr") for n in (16, 32, 64))
        arms.extend([*CONTROL_ARMS, "Train-Mean"])
    return arms


def uses_concepts(mode):
    return any(arm in concept_models.CONCEPT_ARMS for arm in variants(mode))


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

    def outputs(self, fold):
        logits, hidden = predict(self.model, self.transform.transform(fold))
        accuracy = torch.as_tensor(self.readout.predict(hidden), dtype=torch.float64)
        return logits, accuracy

    def score(self, fold):
        return concept_models.score(self, fold)

    def parameter_count(self):
        return sum(t.numel() for t in self.model.parameters())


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
    """Fit every arm and every fusion weight using training and validation only."""
    concepts = uses_concepts(mode)
    train = load_fold(family, "train", device, concepts=concepts)
    val = load_fold(family, "val", device, concepts=concepts)
    return fit_arms(family, variants(mode), train, val, device)


def training_args(family):
    return upstream.default_argument_parser().parse_args(
        [
            "--input_path",
            ".",
            "--output_path",
            ".",
            "--is_resnet",
            str(family == "ResNet"),
        ]
    )


def fit_arms(family, arms, train, val, device):
    if set(ids(train)) & set(ids(val)):
        raise ValueError("Training/validation overlap")
    args = training_args(family)
    predictors = {}
    for arm in arms:
        if arm != "Train-Mean" and arm not in concept_models.CONCEPT_ARMS:
            predictors[arm] = train_predictor(train, val, arm, device, args)
    predictors.update(
        concept_models.fit_concept_arms(
            arms, train, val, predictors.get("DSProbe"), seed=args.seed
        )
    )
    return train, val, {arm: predictors[arm] for arm in arms if arm in predictors}


def evaluate(fitted, test, family, mode, target=None):
    """Score frozen predictors trained on `family` against a test fold."""
    train, val, predictors = fitted
    transfer = target is not None and target != family
    manifest = {"train": train.manifest, "val": val.manifest, "test": test.manifest}
    split_hash = validate_partitions(
        {"train": ids(train), "val": ids(val), "test": ids(test)}
    )
    scores = {arm: p.score(test) for arm, p in predictors.items()}
    if "Train-Mean" in variants(mode):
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
            BEHAVIOR,
        ),
        "split_sha256": split_hash,
        "manifest": manifest,
        "dataset_revision": REVISION,
        "source_tree": family,
        "target_tree": target or family,
        "source_layer": LAYERS[family],
        "validation_epochs": {k: p.epoch for k, p in predictors.items()},
        "parameters": {k: p.parameter_count() for k, p in predictors.items()},
        "concept_arms": concept_models.describe(predictors),
        "probe_metadata": test.probe_metadata,
    }


def run(mode, folder, device="cuda"):
    """Freeze every tree's predictors before any test fold is opened."""
    if mode == "confirmatory":
        from experiments.probex.muat.confirmatory import run_confirmatory

        return run_confirmatory(folder, device)
    concepts = uses_concepts(mode)

    def fit():
        return {family: train_tree(family, mode, device) for family in LAYERS}

    def score(fitted):
        results, tests = {}, {}
        for family in LAYERS:
            tests[family] = load_fold(family, "test", device, concepts=concepts)
            results[family] = evaluate(fitted[family], tests[family], family, mode)
        if mode == "ablations":
            for source, target in TRANSFERS:
                results[f"{source} → {target}"] = evaluate(
                    fitted[source], tests[target], source, mode, target=target
                )
        return results

    results = fit_then_score(fit, score)
    save_report(folder, f"probex-{mode}", results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(*MODES, "confirmatory"), required=True)
    parser.add_argument("--confirm-gpu-approved", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_approved:
        parser.error("Use --confirm-gpu-approved for a GPU run")
    run(args.mode, Path("runs/probex"))
