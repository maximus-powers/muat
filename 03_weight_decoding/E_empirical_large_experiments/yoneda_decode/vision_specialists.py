"""CIFAR-100 specialist cohort, with a held-out fine class per superclass."""

import copy
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn

from weight_decoding.coupled_vjp import functional_kl

from .protocol import CIFAR_REVISION, SEED, vision_plan
from .training import (
    Commit,
    State,
    Task,
    Translator,
    accuracy,
    evaluate,
    fit,
    predict,
    record,
    save_state,
    summarize,
    timed_decode,
)
from .vision_models import (
    CIFARResNet18,
    CIFARViT,
    permute_hidden,
    specialist,
    train_all,
)


def data():
    from datasets import load_dataset

    dataset = load_dataset(
        "uoft-cs/cifar100", revision=CIFAR_REVISION, trust_remote_code=False
    )
    train = dataset["train"]
    plan = vision_plan(train["fine_label"], train["coarse_label"])

    def tensors(split):
        rows = split.with_format("torch", columns=["img", "fine_label"])[:]
        images = rows["img"].cuda().float()
        if images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        return (images / 255 - 0.48) / 0.26, rows["fine_label"].cuda().long()

    return plan, tensors(train), tensors(dataset["test"]), train._fingerprint


def subset(
    split: tuple[Tensor, Tensor], labels: tuple[int, ...]
) -> tuple[Tensor, Tensor]:
    x, y = split
    mapping = y.new_full((100,), -1)
    mapping[list(labels)] = torch.arange(len(labels), device=y.device)
    chosen = mapping[y] >= 0
    return x[chosen], mapping[y[chosen]]


def teachers(
    root: Path, commit: Commit, micro: bool
) -> tuple[nn.Module, Tensor, dict[str, list[Task]], State, dict]:
    plan, train, test, fingerprint = data()
    probes = train[0][list(plan.probes)]
    base_x, base_y = subset(train, plan.seen)
    pretrain_labels = [plan.seen[index] for index in base_y.tolist()]
    assert set(pretrain_labels).isdisjoint(plan.unseen)
    assert len(pretrain_labels) == 40000
    tasks: dict[str, list[Task]] = {"vit": [], "resnet": []}
    report = {
        "plan": asdict(plan), "train_fingerprint": fingerprint,
        "teachers": {}, "gauge": {},
    }
    # Micro-gate evaluates validation tasks 32..33, leaving 40..47 untouched.
    indices = [0, 1, 2, 3, 32, 33] if micro else list(range(48))
    average: State = {}
    for kind, build, epochs in (("vit", CIFARViT, 60), ("resnet", CIFARResNet18, 50)):
        torch.manual_seed(SEED)
        base = build().cuda()
        path = root / f"{kind}.pt"
        if path.exists():
            base.load_state_dict(torch.load(path, weights_only=True))
        else:
            train_all(base, base_x, base_y, epochs, pretrain=True)
            save_state(path, base.state_dict(), commit)
        base.eval()
        for i in indices:
            torch.manual_seed(SEED + i)
            labels = plan.tasks[i]
            inputs, y = subset(test, labels)
            assert len(y) == 1000
            key = f"{kind}_{i}"
            path = root / f"{key}.pt"
            if path.exists():
                row = torch.load(path, weights_only=True)
            else:
                teacher = specialist(base)
                x, target = subset(train, labels)
                assert len(x) == 5000
                loss = train_all(teacher, x, target, 12, pretrain=False)
                response = predict(teacher, {}, (probes,))
                score = predict(teacher, {}, (inputs,)).argmax(1).eq(y).float().mean()
                row = {
                    "response": response.cpu(),
                    "score": score.item(),
                    "loss": loss,
                }
                if kind == "resnet" and i < 32:
                    row["weights"] = {
                        k: v.detach().cpu() for k, v in teacher.state_dict().items()
                    }
                if i >= 40:
                    permute_hidden(teacher)
                    gauge = predict(teacher, {}, (probes,))
                    torch.testing.assert_close(gauge, response, atol=2e-4, rtol=2e-4)
                    row["gauge"] = gauge.cpu()
                save_state(path, row, commit)
                del teacher
            report["teachers"][key] = {k: row[k] for k in ("score", "loss")}
            if i >= 40:
                report["gauge"][key] = row["gauge"].tolist()
            if "weights" in row:
                for name, w in row["weights"].items():
                    gpu_w = w.cuda()
                    if name not in average:
                        average[name] = torch.zeros_like(gpu_w)
                    if gpu_w.is_floating_point():
                        average[name].add_(gpu_w, alpha=1 / 32)
                    else:
                        average[name].copy_(gpu_w)
            resp = row["response"].cuda()
            tasks[kind].append(Task(resp, resp, (inputs,), y))
    return specialist(base, blank=True), probes, tasks, average, report


def kd_curve(
    template: nn.Module, probes: Tensor, task: Task, warm: State | None = None
) -> dict:
    student = copy.deepcopy(template).eval()
    if warm is not None:
        student.load_state_dict(warm, strict=False)
    opt = torch.optim.SGD(student.parameters(), lr=0.001, momentum=0.9)
    steps = (0, 5) if warm is not None else (0, 1, 2, 5, 10, 25, 50, 100)
    result = {}
    elapsed = 0.0
    for k in range(steps[-1] + 1):
        if k in steps:
            result[k] = {"accuracy": accuracy(student, {}, task), "ms": elapsed}
        if k == steps[-1]:
            break
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = functional_kl(student(probes), task.response, 2)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        elapsed += (time.perf_counter() - start) * 1000
    return result


@torch.no_grad()
def collisions(
    template: nn.Module, model: Translator, validation: list[Task], probes: Tensor
) -> list[dict]:
    outputs, scores = [], []
    for task in validation:
        state = model(task.response)
        outputs.append(predict(template, state, (probes,)))
        scores.append(accuracy(template, state, task))
    pairs = []
    for i, j in combinations(range(len(validation)), 2):
        a, b = (validation[t].response.softmax(-1) for t in (i, j))
        x, y = outputs[i], outputs[j]
        pairs.append({
            "pair": [i, j],
            "distance": (a - b).norm().item(),
            "symmetric_kl": ((functional_kl(x, y) + functional_kl(y, x)) / 2).item(),
            "accuracy_gap": abs(scores[i] - scores[j]),
        })
    return pairs


def run_vision(root: Path, commit: Commit, stamp: str) -> dict:
    template, probes, tasks, average, report = teachers(root / stamp, commit, False)
    gauges = report.pop("gauge")
    report["stamp"] = stamp
    train = tasks["resnet"][:32]
    validation = tasks["vit"][32:40]
    same, cross = tasks["resnet"][40:], tasks["vit"][40:]
    model, measured = fit(template, train, (probes,), 16, "fc")
    results = evaluate(model, template, train, cross, measured, "ResNet-18")
    report.update(results)
    report["Yoneda-CoupledVJP-CrossArch"] = results["assignment"]["matched"]
    report["Mean-ArchB-Weights"] = mean(accuracy(template, average, t) for t in cross)
    report["validation_collisions"] = collisions(template, model, validation, probes)
    gauge_results = {}
    for kind, cohort in (("resnet", same), ("vit", cross)):
        scores, permuted, probe_diffs, weight_diffs = [], [], [], []
        for i, task in enumerate(cohort, 40):
            state, _ = timed_decode(model, task.response)
            response = task.response.new_tensor(gauges[f"{kind}_{i}"])
            changed, _ = timed_decode(model, response)
            probe_diffs.append((task.response - response).abs().max().item())
            weight_diffs.append(max(
                (state[k] - changed[k]).abs().max().item() for k in state
            ))
            scores.append(accuracy(template, state, task))
            permuted.append(accuracy(template, changed, task))
        acc_diffs = [abs(a - b) for a, b in zip(scores, permuted, strict=True)]
        gauge_results[kind] = {
            "original": scores,
            "permuted": permuted,
            "max_probe_abs_diff": max(probe_diffs),
            "max_weight_abs_diff": max(weight_diffs),
            "max_accuracy_abs_diff": max(acc_diffs),
        }
        if kind == "resnet":
            report["Yoneda-CoupledVJP-SameArch"] = mean(scores)
        if max(probe_diffs) >= 1e-3 or max(acc_diffs) > 0.01:
            record(root / "gauge_failure.json", gauge_results, commit)
            raise AssertionError("Hidden permutation violated gauge tolerance")
    report["Permuted-Teacher-Weights-GaugeTest"] = gauge_results
    report["direct_kd"] = []
    for task in cross:
        state, elapsed = timed_decode(model, task.response)
        report["direct_kd"].append({
            "direct": kd_curve(template, probes, task),
            "decode_ms": elapsed,
            "warm_start": kd_curve(template, probes, task, state),
        })
        record(root / "vision_partial.json", report, commit)
    local, _ = fit(template, train, (probes,), 16, "fc", coupled=False)
    report["Uncoupled-Window-Ablation"] = mean(
        accuracy(template, timed_decode(local, t.response)[0], t) for t in cross
    )
    record(root / "vision_metrics.json", report, commit)
    summarize(root, stamp, commit)
    return report
