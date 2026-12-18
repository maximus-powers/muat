"""Reproduce descriptive development comparisons without reading model weights."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from score_frozen import SUITES, verify
from summarize import table


def comparison(m: dict[str, Any]) -> str:
    data = m["results"]
    tracks = m["adaptive"]
    rows = [
        "# Development panel",
        "",
        "Each suite column counts correct items out of 24. GSM8K uses the 1,536-token rerun on the same prompts. The other five suites retain their original measurements. Mean accuracy gives each of the six suites equal weight. EOS and repetition use 128 prompts. Perplexity uses 128 prose passages. MiB counts routed weights, including sinks, and excludes the shared receiver. Linear GFLOP are per token. Stage 2 remains sealed.",
        "",
        "## Selected checkpoint and baselines",
        "",
        table(
            {
                n: data[n]
                for n in (
                    "stock",
                    "stock_32",
                    m["primary"],
                    "mergekit",
                    "full_width",
                    "static",
                )
            }
        ),
        "## Fixed and adaptive sweeps",
        "",
        "These are mean accuracies in percent across all six geometries for each router. Each adaptive trajectory contributes its selected checkpoint once. Several trajectories can retain the same receiver. The last column counts those decisions.",
        "",
        "| Router | One | Four | Eight | Adaptive | Kept stock |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for mode, router, label in [
        ("aligned", "cosine", "Cosine"),
        ("aligned", "lda", "Shrinkage LDA"),
        ("aligned", "ridge", "Ridge"),
        ("aligned", "peer", "Product keys"),
        ("aligned", "shuffled", "Shuffled cosine"),
        ("raw", "cosine", "Unaligned cosine"),
    ]:
        families = [
            f for f in tracks if f.startswith(mode + "_") and f.endswith("_" + router)
        ]
        fixed = [[f + "_" + k for f in families] for k in ("1", "4", "8")]
        adaptive = [tracks[f]["selected"] for f in families]
        rates = [
            f"{100 * mean(data[n]['macro'] for n in names):.2f}"
            for names in [*fixed, adaptive]
        ]
        rows.append(
            "| " + " | ".join([label, *rates, str(adaptive.count("stock"))]) + " |"
        )
    rows.extend(
        [
            "",
            "## Selections by geometry",
            "",
            "| Family | Selected | Damping by sweep | Relative residual | Mean % |",
            "|:--|:--|:--|--:|--:|",
        ]
    )
    for family, t in sorted(tracks.items()):
        name = t["selected"]
        damping = ", ".join(map(str, t["schedule"])) or "None"
        rows.append(
            f"| {family} | {name} | {damping} | {t['residual']:.6f} | {100 * data[name]['macro']:.2f} |"
        )
    rows.extend(
        [
            "",
            "## All serialized checkpoints",
            "",
            "Names give alignment, atom width, real expert count, gate and schedule. A terminal integer is the number of undamped sweeps. Decimal values give the damping sequence. The table includes measured proposals rejected by the controller.",
            "",
            table(data),
        ]
    )
    return "\n".join(rows)


def describe(m: dict[str, Any]) -> None:
    data = m["results"]
    lead = data[m["primary"]]
    print("complete", len(data), "lead", m["primary"])
    print(
        "adaptive sweep counts",
        Counter(len(t["schedule"]) for t in m["adaptive"].values()),
    )
    print(
        "item differences",
        {s: sum(lead[s]["scores"]) - sum(data["stock"][s]["scores"]) for s in SUITES},
    )
    print("linear cost", lead["cost"])
    print(
        "inventory",
        {
            key: sum(r["rechecked"][key] for r in m["checkpoints"].values())
            for key in ["files", "bytes"]
        },
    )
    print("stock sanity", m["stock_standardized_differences"])


if __name__ == "__main__":
    manifest = verify()
    describe(manifest)
    Path("comparison.md").write_text(comparison(manifest))
