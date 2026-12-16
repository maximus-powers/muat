"""Separate task-conditional and all-query estimands on frozen models."""

from dataclasses import dataclass
from statistics import fmean

import torch
from behavioral_refinement import (
    disagreement_probe_selection,
    unobserved_kernel_operator_norm,
)
from torch import Tensor

from .data import CFG, SEED, STATE, Record
from .models import Pair
from .specialists import slots
from .training import cells, name


@dataclass
class Evaluation:
    candidates: Tensor
    committee: Tensor
    readings: Tensor
    inputs: Tensor
    targets: Tensor
    labels: Tensor
    maps: list[list[int]]


def measures(
    pred: Tensor, target: Tensor, truth: Tensor, chance: bool = False
) -> list[float]:
    mask = truth >= 0
    if not mask.any():
        raise ValueError("Empty task")
    kl = (target.softmax(-1) * (target.log_softmax(-1) - pred.log_softmax(-1))).sum(-1)
    choice = pred.argmax(-1)
    agree = (choice == target.argmax(-1)).float()
    accuracy = (choice[mask] == truth[mask]).float().mean()
    return [
        0.1 if chance else float(accuracy),
        float(kl[mask].mean()),
        0.1 if chance else float(agree[mask].mean()),
        float(kl.mean()),
        0.1 if chance else float(agree.mean()),
    ]


def summary(rows: list[list[float]]) -> Record:
    return {"tasks": rows, "macro": [fmean(col) for col in zip(*rows, strict=True)]}


def load(key: str) -> Pair:
    model = Pair().cuda().eval()
    model.load_state_dict(torch.load(STATE / (key + ".pt"), weights_only=True))
    return model


def part_a(model: Pair, data: Evaluation, p: int) -> Record:
    panel = data.candidates[:p]
    rows: dict[str, list[list[float]]] = {}
    initial = Pair().to(panel.device).eval()
    for i, classes in enumerate(data.maps):
        y = data.readings[i, :p]
        truth = slots(classes, data.labels)
        target = data.targets[i]
        blocks = model.blocks(panel, y)
        preds = {
            f"dual_{k}": v
            for k, v in model.receiver.forward_prefixes(
                data.inputs, blocks, [1, 2, 4, 8]
            ).items()
        }
        parallel = model.parallel.forward(model.projector.forward(panel, y))
        preds["parallel_8"] = model.control.forward(data.inputs, parallel)
        preds["initial_dual_8"] = initial.receiver.forward(
            data.inputs, initial.blocks(panel, y)
        )
        preds["uniform_chance"] = torch.zeros_like(target)
        preds["teacher"] = target
        permutation = torch.randperm(
            p, generator=torch.Generator().manual_seed(SEED["draws"] + i)
        )
        for label, other in [
            ("shuffled_probe_logits", y[permutation]),
            ("competent_sibling_swap", data.readings[(i + 1) % len(data.maps), :p]),
        ]:
            preds[label] = model.receiver.forward(
                data.inputs, model.blocks(panel, other)
            )
        for label, values in preds.items():
            rows.setdefault(label, []).append(
                measures(values, target, truth, label == "uniform_chance")
            )
    return {k: summary(v) for k, v in rows.items()}


def part_b(model: Pair, data: Evaluation) -> Record:
    candidate = data.candidates
    if data.committee.shape != (CFG["part_b"]["committee_size"], 1024, 10):
        raise ValueError("Committee must use only training teachers")
    common = disagreement_probe_selection(data.committee, 256, method="variance")
    uniform = torch.arange(256, device=candidate.device)
    subject = []
    for y in data.readings:
        prefixes = model.receiver.forward_prefixes(
            candidate, model.blocks(candidate, y), [1, 4]
        )
        subject.append(
            disagreement_probe_selection(
                prefixes[1], 256, method="prefix_kl", fine=prefixes[4]
            )
        )
    result: Record = {}
    evaluation = data.inputs.double().cpu()
    for label, panels in [
        ("uniform_nested", [uniform] * 8),
        ("committee_variance", [common] * 8),
        ("subject_prefix_kl", subject),
    ]:
        result[label] = {
            "order": [panel.tolist() for panel in panels]
            if panels is subject
            else panels[0].tolist()
        }
        for p in CFG["part_b"]["probes"]:
            rows = []
            norms = []
            for i, order in enumerate(panels):
                idx = order[:p]
                probes = candidate[idx]
                blocks = model.blocks(probes, data.readings[i, idx])
                pred = model.receiver.forward(data.inputs, blocks)
                rows.append(
                    measures(pred, data.targets[i], slots(data.maps[i], data.labels))
                )
                if not i or panels is subject:
                    norms.append(
                        unobserved_kernel_operator_norm(
                            probes.double().cpu(), evaluation
                        )
                    )
            result[label][str(p)] = {
                **summary(rows),
                "kernel_norm": norms,
                "mean_norm": fmean(norms),
                "subject_queries": 1024 if panels is subject else p,
            }
    return result


def difference(grid: Record) -> Record:
    a = grid[name(256, 256, False)]["dual_8"]["tasks"]
    b = grid[name(256, 256, True)]["dual_8"]["tasks"]
    diff = torch.tensor(
        [x[3] - y[3] for x, y in zip(a, b, strict=True)], dtype=torch.float64
    )
    rng = torch.Generator().manual_seed(SEED["bootstrap"])
    samples = diff[torch.randint(len(a), (10000, len(a)), generator=rng)].mean(1)
    return {
        "tasks": diff.tolist(),
        "mean": float(diff.mean()),
        "descriptive_interval": torch.quantile(
            samples, diff.new_tensor([0.025, 0.975])
        ).tolist(),
    }


def select(grid: Record) -> tuple[float, int, int, int]:
    return min(
        (grid[name(p, q, reuse)][f"dual_{k}"]["macro"][3], k, p, q)
        for p, q, reuse in cells()
        if not reuse
        for k in (1, 2, 4, 8)
    )


@torch.no_grad()
def evaluate(data: Evaluation) -> Record:
    grid = {}
    for p, q, reuse in cells():
        key = name(p, q, reuse)
        grid[key] = part_a(load(key), data, p)
    return {
        "metrics": [
            "task_accuracy",
            "task_kl",
            "task_agreement",
            "all_kl",
            "all_agreement",
        ],
        "in_task_counts": [int((slots(c, data.labels) >= 0).sum()) for c in data.maps],
        "part_a": grid,
        "primary": difference(grid),
        "part_b": part_b(load(name(256, 24000, False)), data),
    }
