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
    source = report.Receipts(ROOT)
    models = report.editing(source)
    gate = report.paraphrase_scale_gate(source)
    fig = art.canvas(
        "Anchor perplexity at 32 edits",
        "Attribution and paraphrase transfer",
        f"{gate['transfer_status']} for two-wording transfer   /   All ten routes flipped only template 2. "
        "The four-write 410M route doubles the write budget of the 70M reference.",
    )
    fig.set_size_inches(14, 10.4)
    fig.text(
        0.035,
        0.073,
        f"Template 2   /   {gate['templates'][1]}     "
        f"Template 1   /   {gate['templates'][0]} (0/32 in every route)",
        color=art.MUTED,
        size=10.5,
    )
    fig.text(0.035, 0.87, "Log scale   /   Lower is better", color=art.MUTED)
    fig.text(
        0.535,
        0.87,
        "Strict LOEO per 32 edits   /   New hits per 64 paraphrases",
        color=art.MUTED,
    )
    ax = art.axes(fig, (0.085, 0.485, 0.38, 0.285), "y")
    ax.set_yscale("log")
    ax.set(xlim=(-0.3, 4.3), ylim=(26, 3700))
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
        y = 0.68 if j == 0 else 0.485
        fig.text(0.535, y + 0.151, title, weight="bold", size=12)
        inset = art.axes(fig, (0.582, y, 0.38, 0.135), "y")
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
                y + 0.151,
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
    fig.text(
        0.035,
        0.405,
        "Prompt flips by checkpoint and write budget",
        weight="bold",
        size=12,
    )
    fig.text(
        0.535, 0.405, "Subjects reached and anchor perplexity", weight="bold", size=12
    )
    fig.text(
        0.035, 0.366, "Selected routes   /   Two prompts per subject", color=art.MUTED
    )
    ax = art.axes(fig, (0.204, 0.155, 0.258, 0.185), "x")
    ax.set(xlim=(0, 64), ylim=(4.6, -0.6), xticks=[0, 16, 32, 48, 64])
    keys = [
        ("SmolLM2-135M early", "SmolLM2-135M", art.GRAY),
        ("SmolLM2-360M (8 writes) early", "SmolLM2-360M", art.TEAL),
        ("Pythia-70M early", "Pythia-70M", art.GRAY),
        ("Pythia-410M (2 writes) early", "Pythia-410M", art.BLUE),
        ("Pythia-410M (4 writes) early", "Pythia-410M", art.BLUE),
    ]
    columns = (
        (0.535, "Checkpoint"),
        (0.753, "Template 2"),
        (0.841, "Both"),
        (0.959, "PPL / Base"),
    )
    for x, title in columns:
        fig.text(
            x,
            0.366,
            title,
            size=10,
            ha="left" if x == 0.535 else "right",
            color=art.MUTED,
        )
    ax.set_yticks(range(len(keys)), [])
    for i, (key, title, color) in enumerate(keys):
        row = gate["routes"][key]
        writes = len(row["sites"])
        count = row["prompt_flips"]
        ax.barh(i, count, height=0.64, color=color)
        ax.text(-2, i, f"{title}  /  {writes} writes", va="center", ha="right", size=10)
        ax.text(
            count + 1.6,
            i,
            f"{count}/{gate['prompts']}",
            va="center",
            weight="bold",
            size=10,
        )
        values = (
            f"{title.split('-')[-1]}  /  {writes} writes",
            f"{row['template_flips'][1]}/32",
            f"{row['both_hit']}/32",
            f"{row['anchor_ratio']:.3f}x",
        )
        for (x, heading), value in zip(columns, values, strict=True):
            ax.text(
                x,
                i,
                value,
                va="center",
                ha="left" if heading == "Checkpoint" else "right",
                transform=mpl.transforms.blended_transform_factory(
                    fig.transFigure, ax.transData
                ),
                weight="bold" if heading != "Checkpoint" else "normal",
                size=10.5,
                color=art.RUST if heading == "Both" else art.INK,
            )
    art.save(fig, HERE / "overnight_editing_progression")


if __name__ == "__main__":
    plot()
