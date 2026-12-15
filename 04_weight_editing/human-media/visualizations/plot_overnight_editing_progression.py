"""Render the paired 32-edit results without loading models."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from tooling.prescale_readiness import figures as art
from tooling.prescale_readiness import post_hillclimb_scorecard as report


def plot() -> None:
    models = report.editing(report.Receipts(ROOT))
    fig = art.canvas(
        "Anchor perplexity at 32 edits",
        "Attribution and paraphrase transfer",
        "4C routed edits reached 29/32 strict LOEO on both models. In 4D, five post-subject verb substitutions reduced paraphrase flips on the same subjects.",
    )
    fig.text(0.035, 0.859, "Log scale   /   Lower is better", color=art.MUTED)
    fig.text(
        0.535,
        0.859,
        "Strict LOEO per 32 edits   /   New hits per 64 paraphrases",
        color=art.MUTED,
    )
    ax = art.axes(fig, (0.085, 0.19, 0.38, 0.54), "y")
    ax.set_yscale("log")
    ax.set(xlim=(-0.3, 4.3), ylim=(33, 3250))
    ticks = [50, 100, 200, 500, 1000, 2000]
    ax.set_yticks(ticks, [f"{v:,}" for v in ticks])
    ax.set_xticks(range(5), ["Base", "Sequential", "Bounded", "4C", "4D"])
    for j, (model, title, color, marker) in enumerate(
        (
            ("pythia-70m", "Pythia-70M", art.BLUE, "o"),
            ("SmolLM2-135M", "SmolLM2-135M", art.TEAL, "s"),
        )
    ):
        study = models[model]
        stages = study["stages"]
        ppl = [
            study["base_anchor_ppl"],
            *(stages[v]["anchor_ppl"] for v in ("0.4.0", "0.5.0", "0.5.1", "0.5.2")),
        ]
        ax.plot(range(5), ppl, color=color, lw=2.3, marker=marker, ms=8, label=title)
        ax.axhline(ppl[0], ls="--", lw=1, color=color, alpha=0.6)
        for i, value in enumerate(ppl):
            ax.annotate(
                f"{value:,.1f}",
                (i, value),
                xytext=(0, 11 if j == 0 or i == 1 else -18),
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
        y = 0.526 if j == 0 else 0.18
        fig.text(0.535, y + 0.255, title, weight="bold", size=12)
        inset = art.axes(fig, (0.582, y, 0.38, 0.223), "y")
        inset.set(xlim=(-0.42, 4.42), ylim=(0, 112))
        inset.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        inset.set_xticks(range(5), ["Single", "Sequential", "Bounded", "4C", "4D"])
        for dx, key, denom, label, shade in (
            (-0.205, "strict_loeo", "edits", "Strict LOEO", color),
            (0.205, "paraphrase_flips", "paraphrases", "Paraphrase", art.RUST),
        ):
            counts = [row[key] for row in stages.values()]
            n = study[denom]
            bars = inset.bar(
                [i + dx for i in range(5)],
                [100 * count / n for count in counts],
                width=0.37,
                color=shade,
            )
            inset.bar_label(
                bars,
                labels=[f"{count}/{n}" for count in counts],
                color=shade,
                padding=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
                fontsize=8.5,
                weight="bold",
            )
            fig.text(
                0.815 if dx < 0 else 0.957,
                y + 0.255,
                label,
                color=shade,
                ha="right",
                size=10,
                weight="bold",
            )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.04),
        frameon=False,
        ncols=2,
        borderaxespad=0,
    )
    art.save(fig, HERE / "overnight_editing_progression")


if __name__ == "__main__":
    plot()
