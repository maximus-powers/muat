"""Compare SANE property prediction and sampled CIFAR initializations."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from SANE.models.def_downstream_module import DownstreamTaskLearner
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .evaluation import (
    MODES,
    check_split,
    fit_then_score,
    regression,
    save_report,
    seed_all,
    table,
    validate_partitions,
)
from .training import configuration, encode_subjects, generate, pretrain, summarize
from .zoo import ARCHIVES, align, archive, index, read_subjects


def variants(mode):
    arms = ["SANE"]
    if mode in ("muat", "ablations"):
        arms.append("MUAT")
    if mode == "ablations":
        arms.extend(
            [
                "M2",
                "Pullback",
                "Task-Shuffled",
                "Constant-Code",
                "Train-Fold Mean",
                "Hyperparameter Metadata",
            ]
        )
    return arms


def published(name):
    if name == "sample":
        return {}
    resnet = name == "resnet"
    return {
        "accuracy R²": 0.922 if resnet else 0.885,
        "gap R²": 0.879 if resnet else 0.772,
        "sampled accuracy": 0.198 if resnet else 0.563,
        "warm-start accuracy": 0.590 if resnet else 0.582,
    }


def cifar(folder, resnet, train):
    check_split("train" if train else "test")
    dataset = datasets.CIFAR100 if resnet else datasets.CIFAR10
    mean, std = (
        ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        if resnet
        else ([0.4914, 0.4824, 0.4467], [0.2470, 0.2435, 0.2616])
    )
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    data = dataset(str(folder), train=train, download=True, transform=transform)
    return DataLoader(data, batch_size=128, shuffle=train, num_workers=2)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        outputs = model(x.to(device))
        if not outputs.isfinite().all():
            raise ValueError("Nonfinite generated network")
        correct += (outputs.argmax(1).cpu() == y).sum().item()
        total += len(y)
    if not total:
        raise ValueError("Empty evaluation loader")
    return correct / total


def warm_start(network, states, training, test, device):
    raw, tuned = [], []
    for state in states:
        model = network().to(device)
        model.load_state_dict(state, strict=True)
        model.train()
        # Refresh generated BN buffers only on training images.
        if any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()):
            with torch.no_grad():
                for i, (x, _) in enumerate(training):
                    model(x.to(device))
                    if i == 31:
                        break
        raw.append(accuracy(model, test, device))
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        for x, y in training:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        tuned.append(accuracy(model, test, device))
    return {
        "sampled accuracy": float(np.mean(raw)),
        "warm-start accuracy": float(np.mean(tuned)),
    }


def fit_properties(features, train, held, val):
    learner = DownstreamTaskLearner()
    learner.device = torch.device("cpu")
    labels = torch.tensor([s.target for s in train])
    targets = torch.tensor([s.target for s in val])
    regularizers = []
    for y, v in zip(labels.T, targets.T, strict=True):
        # The upstream API requires a test argument even when selecting by validation.
        reg, *_ = learner.compute_closed_form_solution(
            features, y, held, v, held, v, return_reg=True
        )
        regularizers.append(reg)

    def predict(x, targets):
        outputs = []
        for i, (y, reg) in enumerate(zip(labels.T, regularizers, strict=True)):
            _, prediction, *_ = learner.solve_linear_system(
                features,
                y,
                x,
                torch.as_tensor(targets[:, i]),
                regularization=reg,
                return_predictions=True,
            )
            outputs.append(prediction)
        return torch.stack(outputs, dim=1).numpy()

    return predict


def fit_arm(train, val, arm, config):
    seed_all()
    data = encode_subjects(train, arm, config)
    module = pretrain(data, config, arm)
    features, anchors = summarize(module, data, anchors=8)
    validation = encode_subjects(val, arm, config, data)
    held, _ = summarize(module, validation)
    ridge = fit_properties(features, train, held, val)
    samples = generate(module, data, anchors, train[0].state)
    return module, data, ridge, samples


def run_zoo(data, name, mode, folder, device):
    resnet = name == "resnet"
    config = configuration(resnet, device)
    files, parts = index(data, name)
    seed_all()
    train = read_subjects(data, files, parts, "train")
    val = read_subjects(data, files, parts, "val")
    reference = train[0].state
    align(train + val, reference)
    training = cifar(folder, resnet, True)
    test = []
    counts, scores = {}, {}

    def score(frozen):
        module, tokens, ridge, states = frozen
        if not test:
            test.extend(read_subjects(data, files, parts, "test"))
            align(test, reference)
        inputs = encode_subjects(test, arm, config, tokens)
        features, _ = summarize(module, inputs)
        targets = np.array([s.target for s in test])
        predictions = ridge(features, targets)
        metrics = {}
        for i, label in enumerate(("accuracy", "gap")):
            values = regression(targets[:, i], predictions[:, i])
            metrics.update({f"{label} {k}": v for k, v in values.items()})
        counts[arm] = sum(p.numel() for p in module.parameters())
        seed_all()
        metrics.update(
            warm_start(
                train[0].network, states, training, cifar(folder, resnet, False), device
            )
        )
        return metrics

    has_gauge = resnet or any(
        s.config.get("model::nlin") in ("relu", "leakyrelu") for s in train
    )
    meta_varies = len({tuple(s.metadata()) for s in train}) > 1
    skipped = {}
    for arm in variants(mode):
        if arm == "M2" and not has_gauge:
            skipped[arm] = "non-homogeneous GELU activation"
            continue
        if arm == "Hyperparameter Metadata" and not meta_varies:
            skipped[arm] = "constant metadata across single-epoch seed zoo"
            continue
        scores[arm] = fit_then_score(lambda: fit_arm(train, val, arm, config), score)
        gc.collect()
        torch.cuda.empty_cache()
    if len(set(counts.values())) != 1:
        raise ValueError("Unmatched SANE capacity")
    return {
        "table": table(published(name), scores, "SANE", "MUAT"),
        "parameters": counts,
        "skipped_arms": skipped,
        "config": config,
        "subjects": parts,
        "split_sha256": validate_partitions(parts),
        "source": ARCHIVES[name],
    }


def run(mode, folder, device="cuda", zoos=("cnn", "resnet")):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in zoos:
        with archive(name, folder) as data:
            results[name] = run_zoo(data, name, mode, folder, device)
        save_report(folder, f"sane-{mode}", results)
    return results


def main(zoo):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--confirm-gpu-approved", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_approved:
        parser.error("Use --confirm-gpu-approved for a GPU run")
    run(args.mode, "runs/sane", zoos=[zoo])
