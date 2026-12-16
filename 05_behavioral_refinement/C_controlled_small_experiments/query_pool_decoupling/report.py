"""Generate the validation tables from the same record as the freeze."""

from .data import CFG, Record
from .training import cells, name


def metrics(row: Record) -> str:
    acc, kl, agree, all_kl, all_agree = row["macro"]
    return f"{100 * acc:.3f} | {kl:.6f} | {100 * agree:.3f} | {all_kl:.6f} | {100 * all_agree:.3f}"


def validation_markdown(report: Record) -> str:
    counts = ", ".join(map(str, report["in_task_counts"]))
    primary = report["primary"]
    lo, hi = primary["descriptive_interval"]
    columns = "Task acc. | Task KL | Task agr. | All KL | All agr. |"
    lines = [
        "# Validation by panel and fit pool",
        "",
        (
            "Each row averages eight validation tasks. Accuracy and agreement are percentages. KL is in nats. "
            f"All-image metrics use 2,000 images. In-task counts in task order are {counts}."
        ),
        "",
        "## Part A. Disjoint grid and reuse control",
        "",
        (
            f"At 256 probes and 256 fit queries, depth-eight dual all-image KL changed by {primary['mean']:.6f} nats "
            f"from reuse to disjoint supervision. The descriptive 95% task bootstrap interval is [{lo:.6f}, {hi:.6f}]."
        ),
        "",
        f"| P | Fit | Decoder or control | {columns}",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, q, reuse in cells():
        label = "256 reuse" if reuse else str(q)
        for arm, row in report["part_a"][name(p, q, reuse)].items():
            lines.append(f"| {p} | {label} | {arm} | {metrics(row)} |")
    lines.extend(
        [
            "",
            "## Part B. Exploratory panel selection",
            "",
            (
                "The 256-probe, 24,000-query dual decoder runs at depth eight. Reads count subject queries. "
                "The last column averages the unobserved kernel operator norm on the 64 whitened features."
            ),
            "",
            f"| Selection | P | Reads | {columns} Mean norm |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method, entries in report["part_b"].items():
        for p in CFG["part_b"]["probes"]:
            row = entries[str(p)]
            lines.append(
                f"| {method} | {p} | {row['subject_queries']} | {metrics(row)} | {row['mean_norm']:.6f} |"
            )
    return "\n".join(lines) + "\n"
