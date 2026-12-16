"""Render development tables using only the frozen JSON."""

import json

from .data import ROOT, Record
from .score_frozen import paired_difference


def display(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def table(records: Record, columns: list[str], metrics: bool) -> list[str]:
    out = ["| Arm | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for name, row in records.items():
        if metrics:
            values = [display(row["metrics"][k]["mean"]) for k in columns]
        else:
            values = [
                str(v) if isinstance(v, int) else f"{v:.4f}"
                for v in (row["cost"][k] for k in columns)
            ]
        out.append("| " + name + " | " + " | ".join(values) + " |")
    return [*out, ""]


def render(report: Record) -> str:
    import torch

    lines = [
        "# Development validation",
        "",
        "These are macro means across eight overlapping tasks. Lower forward KL is better. The gap is validation minus probe KL. Accuracy uses only images in the task. Agreement and profile use all validation items. Undefined constant profiles are N/A.",
        "",
        "A swap supplies the sibling panel. Validation KL still grades against the original teacher. Sibling KL grades against the sibling. Follow rates condition on the two teachers disagreeing. The shuffle permutes probe rows without moving their inputs.",
        "",
        "## Canonical pilot",
        "",
        "The paired interval describes task resampling on development data. It cannot establish generalization to sealed tasks.",
        "",
    ]
    original = report["validation"]["canonical_aligned"]["original"]
    contrast = paired_difference(
        *(
            torch.tensor(
                original["rpg_diffusion_" + name]["draw_task_kl"], dtype=torch.float64
            )
            for name in ("behavioral_kl", "noise_mse")
        )
    )
    lines.extend(["| Task | Behavioral minus noise KL |", "|---|---:|"])
    lines.extend(f"| {i + 1} | {v:.6f} |" for i, v in enumerate(contrast["tasks"]))
    lo, hi = contrast["descriptive_95"]
    lines.extend(
        [
            "",
            f"Mean {contrast['mean']:.6f} nats. Descriptive 95% interval [{lo:.6f}, {hi:.6f}].",
            "",
            "### Frozen secondary budgets",
            "",
        ]
    )
    for key, record in report["selection"].items():
        lines.append(
            f"- {key} uses {record['budget']} with validation KL {record['validation']:.6f}."
        )
    for regime, study in report["validation"].items():
        lines.extend(
            [
                "",
                f"## {regime}",
                "",
                "Sibling disagreement counts in task order are "
                + ", ".join(map(str, study["disagreement_counts"]))
                + ".",
                "",
            ]
        )
        if regime == "cross_architecture":
            lines.extend(
                [
                    "Same-layout weight supervision is N/A. These generators were frozen before fitting the deeper subjects.",
                    "",
                ]
            )
        for control in ("original", "same_task_sibling_swap", "shuffled_probe_logits"):
            lines.extend(["### " + control, ""])
            lines.extend(
                table(
                    study[control],
                    [
                        "panel",
                        "validation",
                        "gap",
                        "in_task_kl",
                        "accuracy",
                        "agreement",
                        "profile",
                        "sibling_kl",
                        "follow_sibling",
                        "follow_original",
                    ],
                    True,
                )
            )
        lines.extend(
            [
                "### Original panel costs",
                "",
                "Time is amortized construction time per task. FLOPs are estimates. Zero steps count abstentions over eight paths. The manifest also records swap and shuffle costs.",
                "",
            ]
        )
        lines.extend(
            table(
                study["original"],
                [
                    "receiver",
                    "active",
                    "allocated",
                    "train_steps",
                    "train_seconds",
                    "ms",
                    "flops",
                    "gradient_flops",
                    "draws",
                    "reads",
                    "zero_steps",
                ],
                False,
            )
        )
    return "\n".join(lines)


if __name__ == "__main__":
    results = ROOT / "results"
    (results / "validation.md").write_text(
        render(json.loads((results / "dev_freeze_manifest.json").read_text()))
    )
