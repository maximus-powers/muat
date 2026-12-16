"""Matched fits and panel-only generation, separate from the validation grader."""

import hashlib
from typing import Any

import torch
from torch import Tensor

from .data import CFG, STATE, Record, digest, moment
from .refinement_arms import Controls, Result, now, panel_solvers
from .rpg_arms import BEHAVIOR, COUNT, NOISE, WIDTH, Codec, create, objective, sample
from .teachers import Bank, logits, receiver

Models = dict[str, tuple[Any, Codec]]
ALIGNED = "canonical_aligned"
PERMUTED = "hidden_permuted"
CROSS = "cross_architecture"


def fit_pair(bank: Bank, p: Tensor, x: Tensor, regime: str) -> tuple[Models, Record]:
    codec = Codec(bank)
    tokens = codec.encode(bank)
    z = moment(p, logits(bank, p))
    t = logits(bank, x)
    models: Models = {}
    records: Record = {}
    for arm in (NOISE, BEHAVIOR):
        net = create(p.device)
        module = receiver().to(p)
        opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], fused=True)
        init = hashlib.sha256(
            b"".join(v.detach().cpu().numpy().tobytes() for v in net.parameters())
        ).hexdigest()
        torch.manual_seed(CFG["generator"])
        schedule = torch.cat(
            [torch.randperm(128) for _ in range(CFG["steps"] * CFG["batch"] // 128)]
        ).reshape(-1, CFG["batch"])
        indices = torch.randint(len(x), (CFG["steps"], CFG["fit_draws"]))
        start = now()
        trace = []
        for i, (tasks, idx) in enumerate(
            zip(schedule.cuda(), indices.cuda(), strict=True)
        ):
            opt.zero_grad(set_to_none=True)
            loss = objective(
                net,
                codec,
                tokens[tasks],
                z[tasks],
                arm,
                module,
                x[idx],
                t[tasks[:, None], idx],
            )
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if (i + 1) % 64 == 0:
                trace.append(float(loss.detach()))
        seconds = now() - start
        models[arm] = (net.eval().requires_grad_(False), codec)
        count = sum(v.numel() for v in net.parameters())
        path = STATE / f"{regime}_{arm}.pt"
        torch.save({"weights": net.state_dict(), "stats": codec.stats}, path)
        records[arm] = {
            "seconds": seconds,
            "steps": len(schedule),
            "examples": schedule.numel(),
            "fit_draws": schedule.numel() * indices.size(1) if arm == BEHAVIOR else 0,
            "loss_every_64": trace,
            "initialization": init,
            "schedule": hashlib.sha256(
                schedule.numpy().tobytes() + indices.numpy().tobytes()
            ).hexdigest(),
            "allocated": count,
            "active": count - net.to_permutation_state.weight.numel(),
            "checkpoint": path.name,
            "sha256": digest(path),
        }
        print(regime, arm, seconds, trace, flush=True)
    if any(
        records[NOISE][k] != records[BEHAVIOR][k]
        for k in ("initialization", "schedule")
    ):
        raise ValueError("Unmatched diffusion arms")
    return models, records


def generate(
    models: Models, controls: Controls, p: Tensor, y: Tensor, x: Tensor
) -> dict[str, Result]:
    start = now()
    z = moment(p, y)
    compression = 1000 * (now() - start) / len(y)
    result = controls.summary(z.cpu(), x.cpu())
    for arm, (net, codec) in models.items():
        start = now()
        receivers = [codec.decode(sample(net, z, seed)) for seed in CFG["draws"]]
        ms = 1000 * (now() - start) / len(y)
        pred = torch.stack([logits(w, x) for w in receivers])
        h = CFG["hidden"]
        recurrent = 2 * (640 * h + COUNT * 8 * h * h)
        denoise = (
            2 * COUNT * (WIDTH * (256 + WIDTH + h) + WIDTH * 3 * (8 + 64 + 64 + 8))
        )
        result[arm] = Result(
            pred, ms, len(receivers) * (recurrent + CFG["ddim_steps"] * denoise), 4810
        )
    for row in result.values():
        row.flops += 2 * 256 * 640
        row.ms += compression
    result.update(panel_solvers(p, y, x))
    result.update(controls.loops(p.cpu(), y.cpu(), x.cpu()))
    result["uniform_chance"] = Result(torch.zeros((1, len(y), len(x), 10)), 0, 0, 0)
    return result


def forward_kl(pred: Tensor, target: Tensor) -> Tensor:
    return (target.softmax(-1) * (target.log_softmax(-1) - pred.log_softmax(-1))).sum(
        -1
    )


def profile(pred: Tensor, truth: Tensor) -> Tensor:
    def center(y: Tensor) -> Tensor:
        conf = y.softmax(-1).amax(-1)
        sd = conf.std(-1, correction=0, keepdim=True)
        return (conf - conf.mean(-1, keepdim=True)) / sd.masked_fill(
            sd <= 1e-8, torch.nan
        )

    return 1 - (center(pred) - center(truth)).square().mean(-1)


def summarize(values: Tensor) -> Record:
    rows = values.double().nanmean(0)

    def finite(v: Tensor) -> float | None:
        return float(v) if v.isfinite() else None

    return {
        "mean": finite(rows.nanmean()),
        "tasks": [finite(v) for v in rows],
        "undefined": int(values.isnan().sum()),
    }


def grade(
    outputs: dict[str, Result],
    truth: Tensor,
    sibling: Tensor,
    labels: Tensor,
    classes: Tensor,
    training: Record,
) -> Record:
    truth, sibling = truth.cpu(), sibling.cpu()
    valid = truth[:, 256:]
    sib = sibling[:, 256:]
    different = valid.argmax(-1) != sib.argmax(-1)
    match = labels.cpu()[None, :, None] == classes[:, None, :]
    mask = match.any(-1)
    records = {}
    for name, r in outputs.items():
        pred = r.prediction.cpu()
        val = pred[:, :, 256:]
        pick = val.argmax(-1)
        pk = forward_kl(pred[:, :, :256], truth[:, :256]).mean(-1)
        all_kl = forward_kl(val, valid)
        vk = all_kl.mean(-1)

        def fraction(v: Tensor, m: Tensor) -> Tensor:
            return (v * m).sum(-1) / m.sum(-1)

        metrics = {
            "panel": pk,
            "validation": vk,
            "gap": vk - pk,
            "agreement": (pick == valid.argmax(-1)).float().mean(-1),
            "accuracy": fraction(pick == match.long().argmax(-1), mask),
            "in_task_kl": fraction(all_kl, mask),
            "profile": profile(val, valid),
            "sibling_kl": forward_kl(val, sib).mean(-1),
            "follow_sibling": fraction(pick == sib.argmax(-1), different),
            "follow_original": fraction(pick == valid.argmax(-1), different),
        }
        if name == "uniform_chance":
            # Expected accuracy and agreement under independent uniform tie breaking.
            for k in ("accuracy", "agreement", "follow_sibling", "follow_original"):
                metrics[k].fill_(0.1)
        family = name.split("/")[0]
        fit = training.get(family, {})
        cost = {
            "ms": r.ms,
            "flops": r.flops,
            "gradient_flops": r.gradient_flops,
            "receiver": r.size,
            "depth_or_steps": r.budget,
            "zero_steps": r.zeros,
            "draws": len(pred) if family.endswith((NOISE, BEHAVIOR)) else 0,
            "reads": 0 if not r.size else 256,
            "active": fit.get("active", 0),
            "allocated": fit.get("allocated", 0),
            "train_seconds": fit.get("seconds", 0.0),
            "train_steps": fit.get("steps", 0),
        }
        if family == "untrained_covariance_z":
            cost["allocated"] = cost["active"] = training["one_shot_parallel_z"][
                "allocated"
            ]
        records[name] = {
            "metrics": {k: summarize(v) for k, v in metrics.items()},
            "draw_task_kl": vk.tolist(),
            "cost": cost,
        }
    return records


def validation(
    models: Models,
    controls: Controls,
    data: Record,
    subject: Bank,
    sibling: Bank,
    training: Record,
) -> Record:
    p = data["candidate"]
    x = torch.cat([p, data["validation"]])
    truth = logits(subject, x)
    other = logits(sibling, x)
    y = truth[:, :256]
    shuffle = torch.randperm(
        256, generator=torch.Generator().manual_seed(CFG["shuffle"])
    )
    out: Record = {}
    for control, read in (
        ("original", y),
        ("same_task_sibling_swap", other[:, :256]),
        ("shuffled_probe_logits", y[:, shuffle]),
    ):
        predictions = generate(models, controls, p, read, x)
        out[control] = grade(
            predictions, truth, other, data["validation_labels"], data["val"], training
        )
    out["disagreement_counts"] = (
        (truth[:, 256:].argmax(-1) != other[:, 256:].argmax(-1)).sum(-1).tolist()
    )
    return out


def selection(records: Record) -> Record:
    result = {}
    for family in (
        "closed_loop_ridge_refiner",
        "closed_loop_ridge_plus_dual",
        "probe_sgd_steps",
    ):
        score, k = min(
            (v["metrics"]["validation"]["mean"], int(key.split("/")[1]))
            for key, v in records["original"].items()
            if key.startswith(family + "/")
        )
        result[family] = {"budget": k, "validation": score}
    return result
