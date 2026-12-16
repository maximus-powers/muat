"""Shared reporting of behavioral targets and executable receivers."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
from behavioral_refinement import summarize_target_vs_weight_realization
from torch import Tensor

from algebra import Scores, answers, distribution, kl, losses
from benchmark import DOMAINS, Item

Record = dict[str, Any]


def verified(q: Tensor, items: list[Item]) -> Tensor:
    return torch.tensor(
        [
            item.verify(item.query.choices[int(j)])
            for item, j in zip(items, q.argmax(1), strict=True)
        ],
        dtype=torch.double,
    )


def measure(
    q: Tensor,
    items: list[Item],
    target: Tensor,
    raw: Tensor | None = None,
    ratio: float | None = None,
) -> Record:
    correct = verified(q, items)
    domains = correct.view(4, -1).mean(1)
    return {
        "accuracy": float(correct.mean()),
        "domain": dict(zip(DOMAINS, domains.tolist(), strict=True)),
        "kl": float(kl(target, q).mean()),
        "choice_nll": float(losses(q, items).mean()),
        "byte_nll": None
        if raw is None
        else -float(raw[1, torch.arange(len(items)), answers(items)].mean()),
        "ppl_ratio": ratio,
        "collateral_pass": None if ratio is None else ratio <= 1.01,
    }


def observed(items: list[Item], raw: Scores, targets: Scores, best: str) -> Record:
    report: Record = {}
    for k, v in raw.items():
        report[k] = measure(distribution(v, 1), items, targets["super"], v)
    for k, q in targets.items():
        goal = "super"
        for name in ("combined", "code", "math_only", "large", "billion"):
            if k.startswith(name):
                goal = name
        report[k] = measure(
            q,
            items,
            targets[goal],
            raw[best] if k == "best_single_specialist" else None,
        )
    return report


def realization(
    items: list[Item], goal: Tensor, base: Tensor, anchor: float, records: Scores
) -> Record:
    from subspace_decoder import PREFIXES

    ref = measure(distribution(base, 1), items, goal, base, 1.0)
    compiled = measure(goal, items, goal)
    prefixes: Record = {}
    for k in PREFIXES:
        raw = records[f"val{k}"]
        ratio = math.exp(float(records[f"anchor{k}"]) - anchor)
        prefixes[str(k)] = measure(distribution(raw, 1), items, goal, raw, ratio)
    summary = {
        metric: asdict(
            summarize_target_vs_weight_realization(
                ref[metric],
                compiled[metric],
                [row[metric] for row in prefixes.values()],
            )
        )
        for metric in ("kl", "choice_nll")
    }
    return {
        "unmodified_base_receiver": ref,
        "compiled_target": compiled,
        "prefixes": prefixes,
        "decomposition": summary,
    }


def markdown(report: Record) -> str:
    lines = [
        "# Development validation",
        "",
        "All 96 validation items have equal weight. Accuracy and domain columns are fractions. KL is forward divergence in nats from the indicated target. Byte NLL is measured only for native models. Anchor ratios above 1.01 fail the collateral gate.",
        "",
        "## Behavioral observables",
        "",
        "Individual and merge rows use the super target for KL. Analogy and scale controls use their respective compiled target. Scale rows compare open predictions only. Neither larger checkpoint has been scored.",
        "",
    ]
    header = [
        "| Model or target | Acc | Python | SQL | Math | Prose | KL | Choice NLL | Byte NLL | PPL ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def row(name: str, x: Record) -> str:
        numbers = [
            x["accuracy"],
            *[x["domain"][d] for d in DOMAINS],
            x["kl"],
            x["choice_nll"],
            x["byte_nll"],
            x["ppl_ratio"],
        ]
        return (
            "| "
            + name
            + " | "
            + " | ".join("NA" if n is None else f"{n:.6f}" for n in numbers)
            + " |"
        )

    lines += header + [row(k, x) for k, x in report["observed"].items()]
    for name, methods in report["realization"].items():
        first = next(iter(methods.values()))
        lines += [
            "",
            f"## {name}",
            "",
            *header,
            row("Unmodified receiver", first["unmodified_base_receiver"]),
            row("Compiled target", first["compiled_target"]),
        ]
        for method, record in methods.items():
            lines += [
                row(f"{method} at {k}", metrics)
                for k, metrics in record["prefixes"].items()
            ]
    return "\n".join(lines) + "\n"
