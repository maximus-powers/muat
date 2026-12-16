"""Fixed development schedule. No model selection on validation scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file
from torch import Tensor

from benchmark import DOMAINS, development
from runtime import CLAIM, HERE, STATE, reserve, torch
from solve import (
    ANCHOR,
    VAL,
    Bank,
    branch_rows,
    clr,
    fit,
    gated,
    initial,
    kl,
    logits,
    mine,
    nll,
)

RESULTS = HERE / "results"
ACTIVE = "recursive_active_ratchet_gen"
RANDOM = "recursive_random_ratchet_gen"
SINGLE = "single_generation_matched_budget"


def dump(file: Path, value: Any) -> None:
    file.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def targets(key: str, emissions: Bank) -> dict[str, Tensor]:
    if key == "mamba":
        return {
            "coder": emissions["coder"],
            "pooled": sum(
                [clr(emissions[k]) for k in ("coder", "large", "instruct")],
                torch.zeros_like(emissions["coder"]),
            )
            / 3,
        }
    return {
        "large": emissions["large"],
        "emergence": clr(emissions["smol"])
        + clr(emissions["large"])
        - clr(emissions["mamba"]),
    }


def metrics(pred: Tensor, target: Tensor, answers: Tensor) -> dict[str, Any]:
    loss = kl(target.double(), pred.double()).reshape(-1, 2).mean(1)
    correct = (pred[::2, :10].argmax(1) == answers).double()

    def summary(a: Tensor, b: Tensor) -> dict[str, float]:
        return {"accuracy": float(a.mean()), "kl": float(b.mean())}

    return {
        **summary(correct, loss),
        "domains": {
            d: summary(a, b)
            for d, a, b in zip(DOMAINS, correct.chunk(4), loss.chunk(4), strict=True)
        },
    }


def run(key: str, emissions: Bank) -> list[dict[str, Any]]:
    data = load_file(STATE / f"{key}.safetensors")
    baseline = nll(data, initial(data))
    answers = torch.tensor([a for _, a in development()[192:]])
    val = torch.arange(VAL, ANCHOR)
    order = torch.randperm(4096, generator=torch.Generator().manual_seed(821))
    rows = []
    for task, target in targets(key, emissions).items():

        def report(
            name: str,
            edit: Bank,
            ratio: float,
            scale: float,
            branches: Tensor,
            task: str = task,
            target: Tensor = target,
        ) -> None:
            path = STATE / f"{key}_{task}_{name}.safetensors"
            pred = logits(data, edit, val)
            scores = metrics(pred, target[val], answers)
            save_file(
                {
                    **{k: v.contiguous() for k, v in edit.items()},
                    "branches": branches.clone(),
                },
                str(path),
            )
            row = dict(
                student=key,
                target=task,
                arm=name,
                rank_per_matrix=edit["left"].size(1),
                probes=len(branches),
                anchor_ratio=ratio,
                anchor_nll_base=baseline,
                scale=scale,
                file=path.name,
                **scores,
            )
            rows.append(row)
            print(key, task, name, ratio, scores["accuracy"], scores["kl"], flush=True)

        base = initial(data)
        report(
            "unmodified_mamba_370m" if key == "mamba" else "unmodified_smollm2_360m",
            base,
            1.0,
            0.0,
            order[:0],
        )
        for arm in (
            "compile",
            "shuffled_cross_paradigm_targets",
            "random_mamba_subspaces"
            if key == "mamba"
            else "random_transformer_subspaces",
        ):
            ids = order[:1024]
            labels = (
                ids
                if not arm.startswith("shuffled")
                else ids[
                    torch.randperm(
                        len(ids), generator=torch.Generator().manual_seed(355)
                    )
                ]
            )
            delta = fit(
                data,
                base,
                branch_rows(ids),
                target[branch_rows(labels)].double(),
                1,
                123,
                arm.startswith("random"),
            )
            gen, ratio, scale = gated(data, base, delta, baseline)
            report(arm, gen, ratio, scale, ids)
        if task not in ("coder", "large"):
            continue
        for method in (ACTIVE, RANDOM, SINGLE):
            edit = base
            used = order[:0]
            for step in range(1, 2 if method == SINGLE else 4):
                pool = order[~torch.isin(order, used)]
                if method == ACTIVE and step > 1:
                    batch = mine(data, edit, target, pool)
                else:
                    batch = pool[: 3072 if method == SINGLE else 1024]
                used = torch.cat((used, batch))
                idx = branch_rows(batch)
                delta = fit(
                    data,
                    edit,
                    idx,
                    target[idx].double(),
                    3 if method == SINGLE else 1,
                    121 + 2 * step,
                )
                edit, ratio, scale = gated(data, edit, delta, baseline)
                report(
                    method if method == SINGLE else method + str(step),
                    edit,
                    ratio,
                    scale,
                    used,
                )
    return rows


if __name__ == "__main__":
    if CLAIM.exists():
        raise RuntimeError("Development closed")
    reserve()
    RESULTS.mkdir(exist_ok=True)
    from runtime import MODELS

    emissions = {
        key: load_file(STATE / f"{key}.safetensors")["logits"][:ANCHOR]
        for key in MODELS
    }
    for key in ("mamba", "smol"):
        dump(RESULTS / f"validation_{key}.json", run(key, emissions))
